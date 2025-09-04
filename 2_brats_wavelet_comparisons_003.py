import argparse
import os
import sys
import time
import warnings
import numpy as np
import json
import matplotlib.pyplot as plt

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from monai.apps import DecathlonDataset
from monai.data import ThreadDataLoader, partition_dataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet, UNet
from monai.optimizers import Novograd
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    Spacingd,
    ToDeviced,
    AsDiscrete,
)
from monai.utils import set_determinism


class ConvertToMultiChannelBasedOnBratsClassesd(MapTransform):
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            result = []
            result.append(torch.logical_or(d[key] == 2, d[key] == 3))  # TC
            result.append(torch.logical_or(torch.logical_or(d[key] == 2, d[key] == 3), d[key] == 1))  # WT
            result.append(d[key] == 2)  # ET
            d[key] = torch.stack(result, dim=0)
        return d


class BratsCacheDataset(DecathlonDataset):
    def __init__(self, root_dir, section, transform=None, cache_rate=0.5, num_workers=0, shuffle=False):
        if not os.path.isdir(root_dir):
            raise ValueError("root directory root_dir must be a directory.")
        self.section = section
        self.shuffle = shuffle
        self.val_frac = 0.2
        self.set_random_state(seed=0)
        dataset_dir = root_dir
        if not os.path.exists(dataset_dir):
            raise RuntimeError(f"cannot find dataset directory: {dataset_dir}")
        data = self._generate_data_list(dataset_dir)
        super(DecathlonDataset, self).__init__(data, transform, cache_rate=cache_rate, num_workers=num_workers)

    def _generate_data_list(self, dataset_dir):
        data = super()._generate_data_list(dataset_dir)
        return partition_dataset(
            data=data,
            num_partitions=dist.get_world_size() if dist.is_initialized() else 1,
            shuffle=self.shuffle,
            seed=0,
            drop_last=False,
            even_divisible=self.shuffle,
        )[dist.get_rank() if dist.is_initialized() else 0]


class BratsTrainer:
    def __init__(self, args):
        self.args = args
        self.device = None  # Set in setup
        self.model = None
        self.scaler = None  # Set in setup
        self.train_loader = None
        self.val_loader = None
        self.loss_function = None
        self.optimizer = None
        self.lr_scheduler = None
        self.dice_metric = DiceMetric(include_background=True, reduction="mean")
        self.dice_metric_batch = DiceMetric(include_background=True, reduction="mean_batch")
        self.post_trans = AsDiscrete(threshold=0.5)  # Convert sigmoid outputs to binary labels
        self.best_metric = -1
        self.best_metric_epoch = -1
        self.model_dir = os.path.join(self.args.dir, "best_model")
        self.reports_dir = os.path.join(self.args.dir, "train_reports")
        print(f"Model directory: {self.model_dir}")
        print(f"Reports directory: {self.reports_dir}")
        # Initialize lists to store metrics
        self.train_losses = []
        self.val_dices = []
        self.val_dice_tc = []
        self.val_dice_wt = []
        self.val_dice_et = []

    def setup(self):
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))

        if world_size > 1:
            if torch.cuda.is_available():
                num_gpus = torch.cuda.device_count()
                if world_size > num_gpus:
                    raise RuntimeError(
                        f"Requested {world_size} processes but only {num_gpus} GPUs available. "
                        f"Reduce --nproc_per_node to {num_gpus} or less."
                    )
                self.device = torch.device(f"cuda:{local_rank}")
                torch.cuda.set_device(self.device)
                print(f"Rank {local_rank} assigned to GPU {local_rank}")
            else:
                raise RuntimeError("No GPUs available for distributed training")
            dist.init_process_group(backend="nccl", init_method="env://")
            torch.backends.cudnn.benchmark = True
            self.scaler = torch.GradScaler("cuda")
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            self.scaler = torch.GradScaler("cuda") if torch.cuda.is_available() else None
            print("Running in single-thread mode (no distributed training)")

        if local_rank != 0:
            f = open(os.devnull, "w")
            sys.stdout = sys.stderr = f

        if not os.path.exists(self.args.dir):
            raise FileNotFoundError(f"missing directory {self.args.dir}")

        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

        if os.path.exists(self.model_dir) and not os.listdir(self.model_dir):
            print(f"Model directory {self.model_dir} is empty")

    def get_transforms(self, is_training=True):
        transforms = [
            LoadImaged(keys=["image", "label"]),
            ToDeviced(keys=["image", "label"], device=self.device),
            EnsureChannelFirstd(keys="image"),
            ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        ]
        if is_training:
            transforms.extend([
                RandSpatialCropd(keys=["image", "label"], roi_size=[224, 224, 144], random_size=False),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
                NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
                RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
                RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
            ])
        else:
            transforms.append(NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True))
        return Compose(transforms)

    def setup_data(self):
        train_transforms = self.get_transforms(is_training=True)
        val_transforms = self.get_transforms(is_training=False)

        # Initialize training dataset
        train_dataset = BratsCacheDataset(
            root_dir=self.args.dir,
            transform=train_transforms,
            section="training",
            num_workers=8,
            cache_rate=self.args.cache_rate,
            shuffle=True,
        )
        # Sample a subset of the training dataset
        if self.args.train_sample_ratio < 1.0:
            train_size = max(1, int(len(train_dataset) * self.args.train_sample_ratio))
            train_indices = np.random.choice(len(train_dataset), size=train_size, replace=False)
            train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
            print(f"Using {train_size} samples ({self.args.train_sample_ratio*100:.1f}%) of training dataset")

        self.train_loader = ThreadDataLoader(
            train_dataset,
            num_workers=0,
            batch_size=self.args.batch_size,
            shuffle=True,
        )

        # Initialize validation dataset
        val_dataset = BratsCacheDataset(
            root_dir=self.args.dir,
            transform=val_transforms,
            section="validation",
            num_workers=8,
            cache_rate=self.args.cache_rate,
            shuffle=False,
        )
        # Sample a subset of the validation dataset
        if self.args.val_sample_ratio < 1.0:
            val_size = max(1, int(len(val_dataset) * self.args.val_sample_ratio))
            val_indices = np.random.choice(len(val_dataset), size=val_size, replace=False)
            val_dataset = torch.utils.data.Subset(val_dataset, val_indices)
            print(f"Using {val_size} samples ({self.args.val_sample_ratio*100:.1f}%) of validation dataset")

        self.val_loader = ThreadDataLoader(
            val_dataset,
            num_workers=0,
            batch_size=self.args.batch_size,
            shuffle=False,
        )

    def setup_model(self, distributed=True):
        if self.args.network == "SegResNet":
            self.model = SegResNet(
                blocks_down=[1, 2, 2, 4],
                blocks_up=[1, 1, 1],
                init_filters=16,
                in_channels=4,
                out_channels=3,
                dropout_prob=0.0,
            ).to(self.device)
        else:
            self.model = UNet(
                spatial_dims=3,
                in_channels=4,
                out_channels=3,
                channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2),
                num_res_units=2,
            ).to(self.device)

        if distributed and dist.is_initialized():
            self.model = DistributedDataParallel(self.model, device_ids=[int(os.environ["LOCAL_RANK"])])
        self.loss_function = DiceFocalLoss(
            smooth_nr=1e-5,
            smooth_dr=1e-5,
            squared_pred=True,
            to_onehot_y=False,
            sigmoid=True,
            batch=True,
        )
        self.optimizer = Novograd(self.model.parameters(), lr=self.args.lr)
        self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.args.epochs)

    def train_epoch(self):
        self.model.train()
        epoch_loss = 0
        step = 0
        epoch_len = len(self.train_loader)
        step_start = time.time()

        for batch_data in self.train_loader:
            step += 1
            self.optimizer.zero_grad()
            # Modified to use updated AMP API
            with torch.amp.autocast('cuda') if self.scaler else torch.no_grad():
                outputs = self.model(batch_data["image"])
                loss = self.loss_function(outputs, batch_data["label"])
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            epoch_loss += loss.item()
            print(f"{step}/{epoch_len}, train_loss: {loss.item():.4f}, step time: {(time.time() - step_start):.4f}")
            step_start = time.time()

        self.lr_scheduler.step()
        epoch_loss_avg = epoch_loss / step
        self.train_losses.append(epoch_loss_avg)
        return epoch_loss_avg

    def evaluate(self):
        self.model.eval()
        with torch.no_grad():
            for val_data in self.val_loader:
                # Modified to use updated AMP API
                with torch.amp.autocast('cuda') if self.scaler else torch.no_grad():
                    val_outputs = sliding_window_inference(
                        inputs=val_data["image"],
                        roi_size=(240, 240, 160),
                        sw_batch_size=4,
                        predictor=self.model,
                        overlap=0.6,
                    )
                val_outputs = [self.post_trans(i) for i in decollate_batch(val_outputs)]
                self.dice_metric(y_pred=val_outputs, y=val_data["label"])
                self.dice_metric_batch(y_pred=val_outputs, y=val_data["label"])

            metric = self.dice_metric.aggregate().item()
            metric_batch = self.dice_metric_batch.aggregate()
            metric_tc = metric_batch[0].item()
            metric_wt = metric_batch[1].item()
            metric_et = metric_batch[2].item()
            self.dice_metric.reset()
            self.dice_metric_batch.reset()

        self.val_dices.append(metric)
        self.val_dice_tc.append(metric_tc)
        self.val_dice_wt.append(metric_wt)
        self.val_dice_et.append(metric_et)
        return metric, metric_tc, metric_wt, metric_et

    def save_metrics(self):
        metrics = {
            "epochs": list(range(1, len(self.train_losses) + 1)),
            "train_loss": self.train_losses,
            "val_dice_mean": self.val_dices,
            "val_dice_tc": self.val_dice_tc,
            "val_dice_wt": self.val_dice_wt,
            "val_dice_et": self.val_dice_et,
            "best_dice": self.best_metric,
            "best_dice_epoch": self.best_metric_epoch
        }
        record_path = os.path.join(self.reports_dir, "record.json")
        with open(record_path, "w") as f:
            json.dump(metrics, f, indent=4)
        print(f"Saved metrics to: {record_path}")

    def plot_metrics(self):
        # Modified to use non-interactive Agg backend
        import matplotlib
        matplotlib.use('Agg')  # Set non-interactive backend

        epochs = range(1, len(self.train_losses) + 1)

        # Plot loss
        plt.figure()
        plt.plot(epochs, self.train_losses, label="Training Loss", marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.legend()
        plt.grid(True)
        loss_plot_path = os.path.join(self.reports_dir, "loss.png")
        plt.savefig(loss_plot_path)
        plt.close()
        print(f"Saved loss plot to: {loss_plot_path}")

        # Plot dice metrics
        plt.figure()
        if self.val_dices:
            # Create epoch indices for validation points
            val_epochs = range(self.args.val_interval, len(self.train_losses) + 1, self.args.val_interval)
            if len(val_epochs) > len(self.val_dices):
                val_epochs = val_epochs[:len(self.val_dices)]
            plt.plot(val_epochs, self.val_dices, label="Mean Dice", marker='o')
            plt.plot(val_epochs, self.val_dice_tc, label="Dice TC", marker='s')
            plt.plot(val_epochs, self.val_dice_wt, label="Dice WT", marker='^')
            plt.plot(val_epochs, self.val_dice_et, label="Dice ET", marker='d')
            plt.xlabel("Epoch")
            plt.ylabel("Dice Score")
            plt.title("Validation Dice Scores")
            plt.legend()
            plt.grid(True)
            dice_plot_path = os.path.join(self.reports_dir, "dice.png")
            plt.savefig(dice_plot_path)
            plt.close()
            print(f"Saved dice plot to: {dice_plot_path}")
        else:
            print("Warning: No validation Dice scores available to plot. Check if validation ran (val_interval may be too large).")
            plt.close()

    def run(self):
        self.setup()
        self.setup_data()
        self.setup_model(distributed=True)

        total_start = time.time()
        print(f"time elapsed before training: {time.time() - total_start}")
        train_start = time.time()

        for epoch in range(self.args.epochs):
            epoch_start = time.time()
            print("-" * 10)
            print(f"epoch {epoch + 1}/{self.args.epochs}")
            epoch_loss = self.train_epoch()
            print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")

            if (epoch + 1) % self.args.val_interval == 0:
                metric, metric_tc, metric_wt, metric_et = self.evaluate()
                if metric > self.best_metric:
                    self.best_metric = metric
                    self.best_metric_epoch = epoch + 1
                    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
                        save_path = os.path.join(self.model_dir, "best_metric_model.pth")
                        model_to_save = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
                        torch.save(model_to_save, save_path)
                        print(f"Saved best model to: {save_path} at epoch {epoch + 1}")
                print(
                    f"current epoch: {epoch + 1} current mean dice: {metric:.4f}"
                    f" tc: {metric_tc:.4f} wt: {metric_wt:.4f} et: {metric_et:.4f}"
                    f"\nbest mean dice: {self.best_metric:.4f} at epoch: {self.best_metric_epoch}"
                )

            print(f"time consuming of epoch {epoch + 1} is: {(time.time() - epoch_start):.4f}")

        # Save metrics and plots after training
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            self.save_metrics()
            self.plot_metrics()

        print(
            f"train completed, best_metric: {self.best_metric:.4f} at epoch: {self.best_metric_epoch},"
            f" total train time: {(time.time() - train_start):.4f}"
        )

        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d", "--dir",
        default="/home/nasr/BHR/PRJs/BRTS/data/dataset/wavelet_journey/original_brats/",
        type=str,
        help="directory of Brain Tumor dataset"
    )
    parser.add_argument("--epochs", default=2, type=int, metavar="N", help="number of total epochs to run")
    parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
    parser.add_argument("-b", "--batch_size", default=2, type=int, help="mini-batch size of every GPU")
    parser.add_argument("--seed", default=None, type=int, help="seed for initializing training.")
    parser.add_argument("--cache_rate", type=float, default=0.0, help="larger cache rate relies on enough GPU memory.")
    parser.add_argument("--val_interval", type=int, default=1, help="interval (epochs) between validations")
    parser.add_argument("--network", type=str, default="SegResNet", choices=["UNet", "SegResNet"])
    parser.add_argument("--train_sample_ratio", type=float, default=1, help="ratio of training samples to use (0.0 to 1.0)")
    parser.add_argument("--val_sample_ratio", type=float, default=1, help="ratio of validation samples to use (0.0 to 1.0)")
    args = parser.parse_args()

    if args.seed is not None:
        set_determinism(seed=args.seed)
        warnings.warn(
            "You have chosen to seed training. "
            "This will turn on the CUDNN deterministic setting, "
            "which can slow down your training considerably! "
            "You may see unexpected behavior when restarting "
            "from checkpoints."
        )

    # Validate sample ratios
    if not 0.0 < args.train_sample_ratio <= 1.0:
        raise ValueError("train_sample_ratio must be between 0.0 and 1.0")
    if not 0.0 < args.val_sample_ratio <= 1.0:
        raise ValueError("val_sample_ratio must be between 0.0 and 1.0")

    trainer = BratsTrainer(args)
    trainer.run()


if __name__ == "__main__":
    main()