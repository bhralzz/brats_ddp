import os
import shutil
import nibabel as nib
import numpy as np
import pywt
from multiprocessing import Pool
from functools import partial
import time
import logging
import pkg_resources

# Set up logging
logging.basicConfig(filename='denoise_brats.log', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Log pywt version
pywt_version = pkg_resources.get_distribution("pywavelets").version
logging.info(f"PyWavelets version: {pywt_version}")

# Source and destination paths
SRC_DIR = "/home/nasr/BHR/PRJs/BRTS/data/dataset/Task01_BrainTumour/"
DEST_BASE_DIR = "/home/nasr/BHR/PRJs/BRTS/data/dataset/wavelet_journey/"

# List of wavelets and corresponding destination folders
WAVELET_TASKS = [
    {"name": "original_brats", "wavelet": None},
    {"name": "brats_Haar(DB1)", "wavelet": "haar"},
    {"name": "brats_Db2", "wavelet": "db2"},
    {"name": "brats_Bior3.3", "wavelet": "bior3.3"},
    {"name": "brats_Coif1", "wavelet": "coif1"},
    {"name": "brats_Sym4", "wavelet": "sym4"},
    {"name": "brats_Db4", "wavelet": "db4"},
    {"name": "brats_Bior2.2", "wavelet": "bior2.2"},
    {"name": "brats_Coif2", "wavelet": "coif2"},
    {"name": "brats_Sym8", "wavelet": "sym8"},
]

# Determine wavelet mode
try:
    # Test if 'periodic' is supported
    pywt.Modes.modes.index('periodic')
    WAVELET_MODE = 'periodic'
except ValueError:
    # Fallback to 'symmetric' if 'periodic' is not available
    WAVELET_MODE = 'symmetric'
logging.info(f"Using wavelet mode: {WAVELET_MODE}")

# Denoising function for a single .nii.gz file
def denoise_nii_file(args, wavelet):
    src_file, dest_file = args
    if not wavelet:  # No denoising, just copy
        shutil.copy2(src_file, dest_file)
        logging.info(f"Copied {src_file} to {dest_file}")
        return
    try:
        # Load NIfTI file
        img = nib.load(src_file)
        data = img.get_fdata()
        affine = img.affine
        header = img.header

        # Validate input shape
        expected_shape = (240, 240, 155, 4)
        if data.shape != expected_shape:
            logging.warning(f"Unexpected shape {data.shape} for {src_file}, expected {expected_shape}")
            return  # Skip file to avoid shape issues

        # Initialize denoised data
        denoised_data = np.zeros_like(data)

        # Process each channel separately (4 channels)
        for channel in range(data.shape[-1]):
            channel_data = data[..., channel]  # Shape: (240, 240, 155)
            # Perform 3D wavelet decomposition (1 level)
            coeffs = pywt.dwtn(channel_data, wavelet, mode=WAVELET_MODE, axes=(0, 1, 2))
            # Threshold detail coefficients (soft thresholding)
            threshold = np.std(list(coeffs.values())) * 0.5  # Adjustable
            for key, coeff in coeffs.items():
                if key != 'aaa':  # Skip approximation coefficients
                    coeffs[key] = pywt.threshold(coeff, threshold, mode='soft')
            # Reconstruct
            denoised_channel = pywt.idwtn(coeffs, wavelet, mode=WAVELET_MODE, axes=(0, 1, 2))
            
            # Ensure output shape matches input
            z_orig = channel_data.shape[2]
            if denoised_channel.shape[2] != z_orig:
                if denoised_channel.shape[2] > z_orig:
                    denoised_channel = denoised_channel[:, :, :z_orig]
                else:
                    pad_width = z_orig - denoised_channel.shape[2]
                    denoised_channel = np.pad(denoised_channel, ((0, 0), (0, 0), (0, pad_width)), mode='constant')
                logging.warning(f"Adjusted z-dimension from {denoised_channel.shape[2]} to {z_orig} for {src_file}, channel {channel}")

            denoised_data[..., channel] = denoised_channel

        # Save denoised NIfTI
        denoised_img = nib.Nifti1Image(denoised_data, affine, header)
        nib.save(denoised_img, dest_file)
        logging.info(f"Denoised {src_file} with {wavelet} to {dest_file}")
    except Exception as e:
        logging.error(f"Error processing {src_file}: {e}")
        print(f"Error processing {src_file}: {e}")

# Process a single dataset copy
def process_dataset(task):
    dest_dir = os.path.join(DEST_BASE_DIR, task["name"])
    wavelet = task["wavelet"]
    print(f"Processing {task['name']}...")
    logging.info(f"Starting processing for {task['name']} with wavelet {wavelet}")

    # Create destination directory
    os.makedirs(dest_dir, exist_ok=True)

    # Copy all folders and files
    for item in ["imagesTr", "labelsTr", "imagesTs"]:
        src_path = os.path.join(SRC_DIR, item)
        dest_path = os.path.join(dest_dir, item)
        if os.path.exists(src_path):
            shutil.copytree(src_path, dest_path, dirs_exist_ok=True)
            logging.info(f"Copied {src_path} to {dest_path}")
    # Copy data.json
    src_json = os.path.join(SRC_DIR, "data.json")
    dest_json = os.path.join(dest_dir, "data.json")
    if os.path.exists(src_json):
        shutil.copy2(src_json, dest_json)
        logging.info(f"Copied {src_json} to {dest_json}")

    # If no wavelet (original_brats), we're done
    if not wavelet:
        print(f"Completed {task['name']} (copy only)")
        logging.info(f"Completed {task['name']} (copy only)")
        return

    # Denoise imagesTr files
    images_tr_dir = os.path.join(dest_dir, "imagesTr")
    tasks = []
    for file in os.listdir(images_tr_dir):
        if file.endswith(".nii.gz"):
            src_file = os.path.join(SRC_DIR, "imagesTr", file)
            dest_file = os.path.join(images_tr_dir, file)
            tasks.append((src_file, dest_file))

    # Parallel processing
    with Pool(processes=88) as pool:
        pool.map(partial(denoise_nii_file, wavelet=wavelet), tasks)
    print(f"Completed {task['name']} with {wavelet} denoising")
    logging.info(f"Completed {task['name']} with {wavelet} denoising")

def main():
    # Clear the wavelet_journey directory
    if os.path.exists(DEST_BASE_DIR):
        try:
            shutil.rmtree(DEST_BASE_DIR)
            logging.info(f"Cleared directory {DEST_BASE_DIR}")
        except Exception as e:
            logging.error(f"Failed to clear directory {DEST_BASE_DIR}: {e}")
            print(f"Failed to clear directory {DEST_BASE_DIR}: {e}")
            return
    # Recreate the directory
    os.makedirs(DEST_BASE_DIR)
    logging.info(f"Created empty directory {DEST_BASE_DIR}")

    # Process each dataset copy
    start_time = time.time()
    for task in WAVELET_TASKS:
        process_dataset(task)
    total_time = time.time() - start_time
    print(f"Total processing time: {total_time:.2f} seconds")
    logging.info(f"Total processing time: {total_time:.2f} seconds")

if __name__ == "__main__":
    main()