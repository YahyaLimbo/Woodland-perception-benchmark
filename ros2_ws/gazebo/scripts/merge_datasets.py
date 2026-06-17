#!/usr/bin/env python3
"""
Dataset Merge Script.

Merges multiple data collection batches into a single clean dataset.
Removes blank segmentation masks and renumbers files sequentially.
Produces a summary report of the merged dataset.
"""

import os
import sys
import shutil
import argparse
import numpy as np

try:
    import cv2
except ImportError:
    print("ERROR: opencv-python required. Install with: pip install opencv-python")
    sys.exit(1)


def is_blank_segmentation(seg_path, blank_threshold=0.995):
    """Check if a segmentation mask is effectively blank (nearly all background)."""
    seg = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
    if seg is None:
        return True  # Can't read = treat as blank
    total = seg.size
    background = np.count_nonzero(seg <= 1)  # classes 0 and 1 are background/sky
    return (background / total) > blank_threshold


def get_class_pixels(seg_path):
    """Count pixels per class in a segmentation mask."""
    seg = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
    if seg is None:
        return {}
    counts = {}
    for c in range(12):
        count = np.count_nonzero(seg == c)
        if count > 0:
            counts[c] = count
    return counts


def main():
    parser = argparse.ArgumentParser(description='Merge multiple dataset batches')
    parser.add_argument('--input-dirs', nargs='+', required=True,
                        help='Input dataset directories to merge')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for merged dataset')
    parser.add_argument('--remove-blank', action='store_true', default=True,
                        help='Remove frames with blank segmentation (default: True)')
    parser.add_argument('--blank-threshold', type=float, default=0.995,
                        help='Threshold for blank detection (default: 0.995 = 99.5%% background)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be done without copying files')
    args = parser.parse_args()

    # Validate input directories
    for d in args.input_dirs:
        if not os.path.isdir(d):
            print(f"ERROR: Directory not found: {d}")
            sys.exit(1)
        if not os.path.isdir(os.path.join(d, 'rgb')):
            print(f"ERROR: No 'rgb' subdirectory in: {d}")
            sys.exit(1)

    # Collect all valid frames from all input directories
    print("=" * 60)
    print("DATASET MERGE TOOL")
    print("=" * 60)

    all_frames = []  # List of (input_dir, filename, class_pixels)
    skipped_blank = 0
    skipped_missing = 0
    skipped_small = 0

    for input_dir in args.input_dirs:
        dir_name = os.path.basename(input_dir.rstrip('/'))
        rgb_dir = os.path.join(input_dir, 'rgb')
        seg_dir = os.path.join(input_dir, 'segmentation')
        depth_dir = os.path.join(input_dir, 'depth')

        files = sorted([f for f in os.listdir(rgb_dir) if f.endswith('.png')])
        dir_kept = 0
        dir_skipped = 0

        print(f"\nProcessing: {dir_name} ({len(files)} images)")

        for f in files:
            rgb_path = os.path.join(rgb_dir, f)
            seg_path = os.path.join(seg_dir, f)
            depth_path = os.path.join(depth_dir, f)

            # Check all modalities exist
            if not os.path.exists(seg_path):
                skipped_missing += 1
                dir_skipped += 1
                continue

            # Check for very small files (likely corrupt)
            if os.path.getsize(seg_path) < 1200:
                skipped_small += 1
                dir_skipped += 1
                continue

            # Check for blank segmentation
            if args.remove_blank and is_blank_segmentation(seg_path, args.blank_threshold):
                skipped_blank += 1
                dir_skipped += 1
                continue

            # Get class distribution for this frame
            class_pixels = get_class_pixels(seg_path)

            has_depth = os.path.exists(depth_path) and os.path.getsize(depth_path) > 1500
            all_frames.append({
                'input_dir': input_dir,
                'filename': f,
                'class_pixels': class_pixels,
                'has_depth': has_depth,
            })
            dir_kept += 1

        print(f"  Kept: {dir_kept}, Skipped: {dir_skipped}")

    print(f"\n{'=' * 60}")
    print(f"TOTAL: {len(all_frames)} valid frames from {len(args.input_dirs)} directories")
    print(f"Skipped: {skipped_blank} blank, {skipped_small} small/corrupt, {skipped_missing} missing seg")
    print(f"{'=' * 60}")

    if len(all_frames) == 0:
        print("No valid frames found. Exiting.")
        sys.exit(1)

    # Class distribution analysis
    CLASS_NAMES = {
        0: 'background', 1: 'sky', 2: 'ulex', 3: 'tree_heather',
        4: 'euca_redgum', 5: 'euca_globulus', 6: 'shrub', 7: 'rocks',
        8: 'scots_pine', 9: 'pinus_pinaster', 10: 'lavender', 11: 'pinus_pinea'
    }

    total_pixels = {c: 0 for c in range(12)}
    images_with_class = {c: 0 for c in range(12)}

    for frame in all_frames:
        for c, count in frame['class_pixels'].items():
            total_pixels[c] += count
            if count > 100:  # meaningful presence
                images_with_class[c] += 1

    # Foreground stats
    fg_total = sum(total_pixels[c] for c in range(2, 12))

    print(f"\nCLASS DISTRIBUTION (merged dataset):")
    print(f"{'Class':<20} {'FG %':>8} {'Images':>8} {'Total Pixels':>14}")
    print("-" * 54)
    for c in range(2, 12):
        fg_pct = (total_pixels[c] / fg_total * 100) if fg_total > 0 else 0
        print(f"{CLASS_NAMES[c]:<20} {fg_pct:>7.2f}% {images_with_class[c]:>8} {total_pixels[c]:>14,}")

    # Copy files
    if args.dry_run:
        print(f"\nDRY RUN: Would create {len(all_frames)} frames in {args.output_dir}/")
        return

    # Create output directories
    os.makedirs(os.path.join(args.output_dir, 'rgb'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'segmentation'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'depth'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'imu'), exist_ok=True)

    print(f"\nCopying {len(all_frames)} frames to {args.output_dir}/...")

    for idx, frame in enumerate(all_frames):
        new_name = f"{idx:06d}.png"
        src_rgb = os.path.join(frame['input_dir'], 'rgb', frame['filename'])
        src_seg = os.path.join(frame['input_dir'], 'segmentation', frame['filename'])
        src_depth = os.path.join(frame['input_dir'], 'depth', frame['filename'])

        dst_rgb = os.path.join(args.output_dir, 'rgb', new_name)
        dst_seg = os.path.join(args.output_dir, 'segmentation', new_name)
        dst_depth = os.path.join(args.output_dir, 'depth', new_name)

        shutil.copy2(src_rgb, dst_rgb)
        shutil.copy2(src_seg, dst_seg)
        if frame['has_depth']:
            shutil.copy2(src_depth, dst_depth)

        if (idx + 1) % 100 == 0:
            print(f"  Copied {idx + 1}/{len(all_frames)}...")

    # Merge IMU data (concatenate all CSVs)
    imu_lines = []
    header = None
    for input_dir in args.input_dirs:
        imu_file = os.path.join(input_dir, 'imu', 'imu_data.csv')
        if os.path.exists(imu_file):
            with open(imu_file, 'r') as f:
                lines = f.readlines()
                if lines:
                    if header is None:
                        header = lines[0]
                        imu_lines.append(header)
                    imu_lines.extend(lines[1:])  # skip header for subsequent files

    if imu_lines:
        imu_out = os.path.join(args.output_dir, 'imu', 'imu_data.csv')
        with open(imu_out, 'w') as f:
            f.writelines(imu_lines)
        print(f"  IMU data merged: {len(imu_lines) - 1} rows")

    print(f"\n{'=' * 60}")
    print(f"DONE! Merged dataset: {len(all_frames)} frames")
    print(f"Output: {args.output_dir}/")
    print(f"  RGB:          {args.output_dir}/rgb/")
    print(f"  Segmentation: {args.output_dir}/segmentation/")
    print(f"  Depth:        {args.output_dir}/depth/")
    print(f"  IMU:          {args.output_dir}/imu/")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
