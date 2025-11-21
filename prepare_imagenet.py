#!/usr/bin/env python3
"""
ImageNet Dataset Preparation Script

This script organizes ImageNet validation images into the PyTorch ImageFolder format.

Prerequisites:
1. Download ILSVRC2012_img_val.tar from official ImageNet website
2. Download ILSVRC2012_devkit_t12.tar.gz
3. Extract both files to datasets/imagenet/

Usage:
    python prepare_imagenet.py
"""

import os
import scipy.io
import tqdm
import shutil

if __name__ == '__main__':
    # Configuration
    source_dir = './datasets/imagenet_temp'  # Temporary extraction directory
    target_dir = './datasets/imagenet'  # Final output directory (PyTorch ImageFolder format)

    imagenet_valid_tar_path = os.path.join(source_dir, 'val')  # Directory with extracted validation images
    meta_path = os.path.join(source_dir, 'ILSVRC2012_devkit_t12/data/meta.mat')
    truth_label_path = os.path.join(source_dir, 'ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt')

    print("=" * 80)
    print("ImageNet Validation Dataset Preparation")
    print("=" * 80)
    print(f"Source directory: {source_dir}")
    print(f"  - Validation images: {imagenet_valid_tar_path}")
    print(f"  - Meta file: {meta_path}")
    print(f"  - Label file: {truth_label_path}")
    print(f"\nTarget directory: {target_dir}")
    print("=" * 80)

    # Create target directory
    os.makedirs(target_dir, exist_ok=True)

    # Verify required files exist
    if not os.path.exists(imagenet_valid_tar_path):
        raise FileNotFoundError(f"Validation images directory not found: {imagenet_valid_tar_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Meta file not found: {meta_path}")
    if not os.path.exists(truth_label_path):
        raise FileNotFoundError(f"Ground truth labels not found: {truth_label_path}")

    # Load metadata
    print("\n[1/3] Loading metadata...")
    meta = scipy.io.loadmat(meta_path, squeeze_me=True)
    ilsvrc2012_id_to_wnid = {m[0]: m[1] for m in meta['synsets']}

    # Load ground truth labels
    print("[2/3] Loading ground truth labels...")
    with open(truth_label_path, 'r') as f:
        ilsvrc_ids = tuple(int(ilsvrc_id) for ilsvrc_id in f.read().split('\n')[:-1])

    # Create class directories
    print(f"[3/3] Creating class directories in {target_dir}...")
    for ilsvrc_id in ilsvrc_ids:
        wnid = ilsvrc2012_id_to_wnid[ilsvrc_id]
        os.makedirs(os.path.join(target_dir, wnid), exist_ok=True)

    os.makedirs(target_dir, exist_ok=True)

    # Organize images into class folders
    num_valid_images = 50000
    print(f"\nOrganizing {num_valid_images} validation images into class folders...")

    for valid_id, ilsvrc_id in tqdm.tqdm(zip(range(1, num_valid_images + 1), ilsvrc_ids), total=num_valid_images):
        wnid = ilsvrc2012_id_to_wnid[ilsvrc_id]
        filename = 'ILSVRC2012_val_{}.JPEG'.format(str(valid_id).zfill(8))
        src_path = os.path.join(imagenet_valid_tar_path, filename)
        dst_path = os.path.join(target_dir, wnid, filename)

        if not os.path.exists(src_path):
            print(f"\nWarning: Source file not found: {src_path}")
            continue

        shutil.copyfile(src_path, dst_path)

    print("\n" + "=" * 80)
    print("✓ ImageNet validation dataset preparation completed!")
    print(f"✓ Organized 1,000 class folders in: {target_dir}")
    print(f"✓ Total validation images: {num_valid_images}")
    print("✓ Dataset is ready for PyTorch ImageFolder!")
    print("=" * 80)
    print(f"\n💡 Tip: You can now safely delete the temporary directory:")
    print(f"   rm -rf {source_dir}")
    print("=" * 80)
