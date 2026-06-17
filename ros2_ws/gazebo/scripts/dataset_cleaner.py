#!/usr/bin/env python3
"""
Dataset Cleaning Script for Plant Detection Training.

Removes invalid, duplicate, and low-quality images from
the collected dataset. Generates a cleaning report.

Usage:
    python3 dataset_cleaner.py --input dataset
    python3 dataset_cleaner.py --input dataset --dry-run
    python3 dataset_cleaner.py --input dataset --blur-threshold 80 --dup-threshold 3
"""

import argparse
import os
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
import json
from datetime import datetime


# Plant label IDs from Gazebo segmentation (labels 2-11)
PLANT_LABELS = set(range(2, 12))


class DatasetCleaner:
    """Cleans a collected dataset by removing invalid, blurry, and duplicate images."""

    def __init__(self, dataset_dir, dry_run=False, blur_threshold=50.0,
                 dup_threshold=5, dup_hash_size=16):
        self.dataset_dir = Path(dataset_dir)
        self.rgb_dir = self.dataset_dir / 'rgb'
        self.seg_dir = self.dataset_dir / 'segmentation'
        self.depth_dir = self.dataset_dir / 'depth'
        self.dry_run = dry_run
        self.blur_threshold = blur_threshold
        self.dup_threshold = dup_threshold
        self.dup_hash_size = dup_hash_size
        self.report = {
            'removed': defaultdict(list),
        }

    def clean(self):
        """Run all cleaning steps in order."""
        if not self.rgb_dir.exists():
            print(f"Error: RGB directory not found: {self.rgb_dir}")
            return

        images = sorted(self.rgb_dir.glob('*.png'))
        total_before = len(images)
        print(f"Found {total_before} images in {self.rgb_dir}")

        if total_before == 0:
            print("No images to clean.")
            return

        has_seg = self.seg_dir.exists()
        if has_seg:
            print(f"Segmentation directory found: {self.seg_dir}")
        else:
            print("No segmentation directory found, skipping mask checks.")

        # Step 1: Remove corrupt/unreadable images
        print("\n[1/5] Checking for corrupt images...")
        images = self._remove_corrupt(images)

        # Step 2: Remove black/nearly-black images
        print("[2/5] Checking for black images...")
        images = self._remove_black(images)

        # Step 3: Remove images with empty segmentation masks
        if has_seg:
            print("[3/5] Checking for empty segmentation masks...")
            images = self._remove_empty_masks(images)
        else:
            print("[3/5] Skipping mask check (no segmentation dir)")

        # Step 4: Remove blurry images
        print(f"[4/5] Checking for blurry images (threshold={self.blur_threshold})...")
        images = self._remove_blurry(images)

        # Step 5: Remove near-duplicates
        print(f"[5/5] Checking for near-duplicates (threshold={self.dup_threshold})...")
        images = self._remove_duplicates(images)

        total_after = len(images)
        self._save_report(total_before, total_after)

    def _remove_corrupt(self, images):
        """Remove images that can't be read by OpenCV."""
        kept = []
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                self._remove(img_path, 'corrupt')
            else:
                kept.append(img_path)
        return kept

    def _remove_black(self, images, min_intensity=5.0):
        """Remove completely black or nearly black images."""
        kept = []
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img.mean() < min_intensity:
                self._remove(img_path, 'black_image')
            else:
                kept.append(img_path)
        return kept

    def _remove_empty_masks(self, images):
        """Remove images where segmentation mask has no plant labels."""
        kept = []
        for img_path in images:
            seg_path = self.seg_dir / img_path.name
            if not seg_path.exists():
                self._remove(img_path, 'missing_segmentation')
                continue

            seg = cv2.imread(str(seg_path), cv2.IMREAD_UNCHANGED)
            if seg is None:
                self._remove(img_path, 'corrupt_segmentation')
                continue

            # Check if any plant labels (2-11) are present
            if len(seg.shape) == 3:
                seg = seg[:, :, 0]
            unique_labels = set(np.unique(seg).tolist())
            if not PLANT_LABELS.intersection(unique_labels):
                self._remove(img_path, 'no_objects_visible')
            else:
                kept.append(img_path)
        return kept

    def _remove_blurry(self, images):
        """Remove blurry images using Laplacian variance."""
        kept = []
        for img_path in images:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            laplacian_var = cv2.Laplacian(img, cv2.CV_64F).var()
            if laplacian_var < self.blur_threshold:
                self._remove(img_path, 'blurry', f'variance={laplacian_var:.1f}')
            else:
                kept.append(img_path)
        return kept

    def _remove_duplicates(self, images):
        """Remove near-duplicate images using difference hashing."""
        kept = []
        hashes = {}  # hash_value -> img_path
        hash_size = self.dup_hash_size

        for img_path in images:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            resized = cv2.resize(img, (hash_size + 1, hash_size))
            diff = resized[:, 1:] > resized[:, :-1]
            dhash = sum(2**i for i, v in enumerate(diff.flatten()) if v)

            is_dup = False
            for existing_hash, existing_path in hashes.items():
                hamming = bin(dhash ^ existing_hash).count('1')
                if hamming <= self.dup_threshold:
                    self._remove(img_path, 'duplicate',
                                 f'similar to {existing_path.name} (dist={hamming})')
                    is_dup = True
                    break

            if not is_dup:
                hashes[dhash] = img_path
                kept.append(img_path)

        return kept

    def _remove(self, img_path, reason, detail=''):
        """Remove an image and its associated files (seg, depth)."""
        self.report['removed'][reason].append({
            'file': img_path.name,
            'detail': detail,
        })

        if not self.dry_run:
            os.remove(img_path)
            # Remove associated segmentation
            seg_path = self.seg_dir / img_path.name
            if seg_path.exists():
                os.remove(seg_path)
            # Remove associated depth
            depth_path = self.depth_dir / img_path.name
            if depth_path.exists():
                os.remove(depth_path)

    def _save_report(self, total_before, total_after):
        """Save cleaning report as JSON and print summary."""
        total_removed = total_before - total_after

        report_data = {
            'timestamp': datetime.now().isoformat(),
            'dry_run': self.dry_run,
            'settings': {
                'blur_threshold': self.blur_threshold,
                'dup_threshold': self.dup_threshold,
            },
            'total_before': total_before,
            'total_after': total_after,
            'total_removed': total_removed,
            'removal_breakdown': {},
        }

        for reason, entries in self.report['removed'].items():
            report_data['removal_breakdown'][reason] = {
                'count': len(entries),
                'files': [e['file'] for e in entries],
            }

        report_path = self.dataset_dir / 'cleaning_report.json'
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)

        # Print summary
        mode_str = " (DRY RUN)" if self.dry_run else ""
        print(f"\n{'='*50}")
        print(f"Dataset Cleaning Report{mode_str}")
        print(f"{'='*50}")
        print(f"Total before: {total_before}")
        print(f"Total after:  {total_after}")
        print(f"Removed:      {total_removed}")
        if total_removed > 0:
            for reason, entries in self.report['removed'].items():
                print(f"  - {reason}: {len(entries)}")
        print(f"\nReport saved: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Clean dataset by removing invalid, blurry, and duplicate images')
    parser.add_argument('--input', '-i', type=str, default='dataset',
                        help='Dataset directory with rgb/ and segmentation/ folders')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be removed without actually deleting')
    parser.add_argument('--blur-threshold', type=float, default=50.0,
                        help='Laplacian variance threshold for blur detection (default: 50)')
    parser.add_argument('--dup-threshold', type=int, default=5,
                        help='Hamming distance threshold for duplicate detection (default: 5)')

    args = parser.parse_args()

    cleaner = DatasetCleaner(
        dataset_dir=args.input,
        dry_run=args.dry_run,
        blur_threshold=args.blur_threshold,
        dup_threshold=args.dup_threshold,
    )
    cleaner.clean()


if __name__ == '__main__':
    main()
