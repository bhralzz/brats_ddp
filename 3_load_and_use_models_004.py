# single_brats_segmentation.py

import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import nibabel as nib
from scipy.ndimage import binary_closing
from skimage import measure
from monai.transforms import Activations, AsDiscrete, Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, NormalizeIntensityd
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet, UNet
from monai.networks.blocks.convolutions import Convolution
from monai.utils import set_determinism
import glob
from tqdm import tqdm

class BratsSingleSegmentor:
    def __init__(self, model_path, device="cuda:0" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        self.model = None
        self.model_path = model_path
        self.post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    def load_model(self):
        """Load the pre-trained model from the specified path."""
        print(f"Loading model from: {self.model_path}")
        if not os.path.exists(self.model_path):
            print(f"No model found at: {self.model_path}")
            return False
        try:
            torch.serialization.add_safe_globals([
                SegResNet, UNet, Convolution, torch.nn.modules.container.ModuleList,
                torch.nn.modules.activation.ReLU, torch.nn.modules.conv.Conv3d,
                torch.nn.modules.normalization.LayerNorm, torch.nn.modules.batchnorm.BatchNorm3d,
                torch.nn.modules.dropout.Dropout
            ])
            self.model = torch.load(self.model_path, map_location=self.device, weights_only=False)
            self.model.to(self.device)
            self.model.eval()
            print("Model loaded successfully.")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def get_image_transforms(self):
        """Define transforms for input images (4 channels)."""
        return Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        ])

    def remove_small_objects(self, pred_mask, min_size=64):
        """Post-process the predicted mask to remove small objects and smooth."""
        pred_mask = pred_mask.astype(np.uint8)
        result = np.zeros_like(pred_mask)
        for c in range(pred_mask.shape[0]):
            vol = pred_mask[c]
            labeled_vol, num_labels = measure.label(vol, connectivity=1, return_num=True)
            props = measure.regionprops(labeled_vol)
            cleaned_vol = np.zeros_like(vol)
            for prop in props:
                if prop.area >= min_size:
                    cleaned_vol[labeled_vol == prop.label] = 1
            cleaned_vol = binary_closing(cleaned_vol, structure=np.ones((3, 3, 3))).astype(np.uint8)
            result[c] = cleaned_vol
        return result

    def segment_single_sample(self, input_path, output_dir=None):
        """Segment a single .nii.gz file and save results in a neighboring folder."""
        if self.model is None and not self.load_model():
            raise RuntimeError("Model not loaded")

        # Define output directory
        if output_dir is None:
            input_dir = os.path.dirname(input_path)
            filename = os.path.basename(input_path)
            sample_name = os.path.splitext(os.path.splitext(filename)[0])[0]
            output_dir = os.path.join(input_dir, f"{sample_name}_segmented")
        os.makedirs(output_dir, exist_ok=True)
        plots_dir = os.path.join(output_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)

        # Segment the image
        transforms = self.get_image_transforms()
        data = transforms({"image": input_path})
        input_img = data["image"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = sliding_window_inference(
                inputs=input_img,
                roi_size=(240, 240, 160),
                sw_batch_size=4,
                predictor=self.model,
                overlap=0.6,
            )
            outputs = [self.post_trans(i) for i in outputs]
        
        pred_np = outputs[0].cpu().numpy()
        segmented = self.remove_small_objects(pred_np)

        # Save segmented image
        output_path = os.path.join(output_dir, f"{sample_name}_segmented.nii.gz")
        self.save_segmented_image(segmented, output_path)

        # Save 2D visualization frames
        self.save_2d_frames(input_path, segmented, plots_dir, sample_name)

        print(f"Segmentation completed. Results saved in: {output_dir}")
        return segmented

    def save_segmented_image(self, segmented, output_path):
        """Save segmented image as NIfTI file in BraTS format."""
        final_seg = np.zeros(segmented.shape[1:], dtype=np.uint8)
        final_seg[segmented[0] == 1] = 1  # Tumor Core (NCR/NET)
        final_seg[segmented[1] == 1] = 2  # Whole Tumor (Edema)
        final_seg[segmented[2] == 1] = 4  # Enhancing Tumor
        nifti_img = nib.Nifti1Image(final_seg, affine=np.eye(4))
        nib.save(nifti_img, output_path)

    def save_2d_frames(self, input_path, segmented, plots_dir, sample_name):
        """Save unified 2D visualization frames for multiple slices around the maximum tumor area."""
        try:
            image_data = nib.load(input_path).get_fdata()
            final_seg = np.zeros(segmented.shape[1:], dtype=np.uint8)
            final_seg[segmented[0] == 1] = 1  # Tumor Core (NCR/NET)
            final_seg[segmented[1] == 1] = 2  # Whole Tumor (Edema)
            final_seg[segmented[2] == 1] = 4  # Enhancing Tumor

            # Find slice with maximum tumor area
            tumor_slices = np.sum(final_seg > 0, axis=(0, 1))
            max_slice_idx = np.argmax(tumor_slices)
            
            # Define multiple slices to visualize (e.g., 5 slices centered around max tumor slice)
            num_slices = 10
            slice_range = np.arange(max(0, max_slice_idx - num_slices // 2),
                                  min(final_seg.shape[2], max_slice_idx + num_slices // 2 + 1))
            
            for slice_idx in slice_range:
                # Create unified plot with modalities and segmentation
                fig, axes = plt.subplots(2, 4, figsize=(20, 10))
                axes = axes.flatten()
                titles = ["T1", "T2", "T1ce", "FLAIR", "Tumor Core (TC)", "Whole Tumor (WT/Edema)", 
                         "Enhancing Tumor (ET)", "Combined Segmentation"]
                cmaps = ["gray", "gray", "gray", "gray", "Reds", "Blues", "Greens", "jet"]

                # Plot input modalities
                for i in range(4):
                    axes[i].imshow(image_data[:, :, slice_idx, i], cmap=cmaps[i])
                    axes[i].set_title(titles[i])
                    axes[i].axis("off")

                # Plot segmentation channels
                tc_mask = final_seg[:, :, slice_idx] == 1
                wt_mask = final_seg[:, :, slice_idx] == 2
                et_mask = final_seg[:, :, slice_idx] == 4
                masks = [tc_mask, wt_mask, et_mask]
                for i, mask in enumerate(masks, 4):
                    axes[i].imshow(mask, cmap=cmaps[i], interpolation="none")
                    axes[i].set_title(titles[i])
                    axes[i].axis("off")

                # Plot combined segmentation
                axes[7].imshow(final_seg[:, :, slice_idx], cmap=cmaps[7], interpolation="none")
                axes[7].set_title(titles[7])
                axes[7].axis("off")

                plt.suptitle(f"Modalities and Segmentation (Slice {slice_idx})")
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, f"{sample_name}_unified_slice_{slice_idx}.png"))
                plt.close()

        except Exception as e:
            print(f"Error saving 2D frames: {e}")

def main():
    parser = argparse.ArgumentParser(description="Segment a single BraTS .nii.gz file")
    parser.add_argument(
        "-i", "--input",
        default="/home/nasr/BHR/PRJs/BRTS/Data/brats_samples/imagesTr/BRATS_001.nii.gz",
        type=str,
        help="Path to the input .nii.gz file"
    )
    parser.add_argument(
        "-m", "--model",
        default=os.path.join(os.getcwd(), "BRTS/best_model/best_metric_model.pth"),
        type=str,
        help="Path to the pre-trained model file"
    )
    parser.add_argument("--seed", default=None, type=int, help="Seed for random number generation")
    args = parser.parse_args()

    if args.seed is not None:
        set_determinism(seed=args.seed)

    segmentor = BratsSingleSegmentor(args.model)
    segmentor.segment_single_sample(args.input)
    
    path = "/home/nasr/BHR/PRJs/BRTS/Data/brats_samples/imagesTr/"
    nii_files = glob.glob(os.path.join(path, "*.nii.gz"))
    for fpth in tqdm(nii_files):
        segmentor.segment_single_sample(fpth)

if __name__ == "__main__":
    main()