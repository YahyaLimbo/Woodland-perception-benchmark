#!/usr/bin/env python3
"""
Dataset Converter for Plant Detection Training.

Converts collected Gazebo segmentation data to YOLO and COCO formats
with data augmentation for sim-to-sim transfer.
"""

import os
import json
import random
import argparse
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional


# Label mapping: Gazebo Label ID -> (Class ID, Class Name)
LABEL_MAPPING = {
    2: (0, 'ulex'),
    3: (1, 'tree_heather'),
    4: (2, 'eucalyptus_red_gum'),
    5: (3, 'eucalyptus_globulus'),
    6: (4, 'shrub'),
    7: (5, 'rocks'),
    8: (6, 'scots_pine'),
    9: (7, 'pinus_pinaster'),
    10: (8, 'lavender'),
    11: (9, 'stone_pine'),
}

# Inverse mapping for quick lookups
CLASS_NAMES = {v[0]: v[1] for v in LABEL_MAPPING.values()}
NUM_CLASSES = len(CLASS_NAMES)


class DataAugmenter:
    """Heavy augmentation for sim-to-sim domain gap bridging."""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

    def augment(self, rgb: np.ndarray, seg: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Apply augmentations and return list of (augmented_rgb, augmented_seg) pairs.
        The segmentation mask undergoes only geometric transforms.
        """
        results = [(rgb.copy(), seg.copy())]  # Original

        # Color jitter variations
        for _ in range(2):
            aug_rgb = self._color_jitter(rgb)
            results.append((aug_rgb, seg.copy()))

        # Geometric transforms (applied to both)
        if random.random() > 0.5:
            flipped_rgb = cv2.flip(rgb, 1)
            flipped_seg = cv2.flip(seg, 1)
            results.append((flipped_rgb, flipped_seg))

        # Random rotation
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            rot_rgb, rot_seg = self._rotate(rgb, seg, angle)
            results.append((rot_rgb, rot_seg))

        # Gaussian blur
        if random.random() > 0.5:
            blurred = cv2.GaussianBlur(rgb, (5, 5), random.uniform(0.5, 2.0))
            results.append((blurred, seg.copy()))

        # Random shadow
        if random.random() > 0.5:
            shadowed = self._add_shadow(rgb)
            results.append((shadowed, seg.copy()))

        return results

    def _color_jitter(self, img: np.ndarray) -> np.ndarray:
        """Apply random color jitter."""
        img = img.astype(np.float32)

        # Brightness (±30%)
        brightness = random.uniform(0.7, 1.3)
        img = img * brightness

        # Contrast (±30%)
        contrast = random.uniform(0.7, 1.3)
        mean = img.mean()
        img = (img - mean) * contrast + mean

        # Saturation (±30%)
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = hsv[:, :, 1] * random.uniform(0.7, 1.3)
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Random gamma
        gamma = random.uniform(0.8, 1.2)
        img = np.power(img.astype(np.float32) / 255.0, gamma) * 255.0

        return np.clip(img, 0, 255).astype(np.uint8)

    def _rotate(self, rgb: np.ndarray, seg: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray]:
        """Rotate both images by the same angle."""
        h, w = rgb.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        rotated_rgb = cv2.warpAffine(rgb, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
        rotated_seg = cv2.warpAffine(seg, matrix, (w, h), borderMode=cv2.BORDER_REFLECT,
                                      flags=cv2.INTER_NEAREST)

        return rotated_rgb, rotated_seg

    def _add_shadow(self, img: np.ndarray) -> np.ndarray:
        """Add random shadow to simulate different lighting."""
        h, w = img.shape[:2]
        img = img.astype(np.float32)

        # Random polygon shadow
        num_points = random.randint(3, 5)
        points = np.array([[random.randint(0, w), random.randint(0, h)]
                          for _ in range(num_points)], np.int32)

        mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(mask, [points], 1.0)
        mask = cv2.GaussianBlur(mask, (51, 51), 0)

        shadow_intensity = random.uniform(0.3, 0.7)
        for c in range(3):
            img[:, :, c] = img[:, :, c] * (1 - mask * (1 - shadow_intensity))

        return np.clip(img, 0, 255).astype(np.uint8)


class DatasetConverter:
    """Converts segmentation data to YOLO and COCO formats."""

    def __init__(self, input_dir: str, output_dir: str, augment: bool = True,
                 train_ratio: float = 0.8, seed: int = 42, yolo_format: str = 'polygon'):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.augment = augment
        self.train_ratio = train_ratio
        self.yolo_format = yolo_format  # 'polygon', 'bbox', or 'both'
        self.augmenter = DataAugmenter(seed) if augment else None

        random.seed(seed)
        np.random.seed(seed)

        # Input directories
        self.rgb_dir = self.input_dir / 'rgb'
        self.seg_dir = self.input_dir / 'segmentation'

        # Output directories based on format
        if self.yolo_format == 'both':
            self.yolo_seg_dir = self.output_dir / 'yolo_seg'
            self.yolo_det_dir = self.output_dir / 'yolo_det'
        else:
            self.yolo_dir = self.output_dir / 'yolo'
        self.coco_dir = self.output_dir / 'coco'

    def convert(self):
        """Run the full conversion pipeline."""
        print(f"Converting dataset from {self.input_dir}")
        print(f"Output directory: {self.output_dir}")

        # Get list of images
        image_files = sorted(self.rgb_dir.glob('*.png'))
        if not image_files:
            print("No images found in rgb directory!")
            return

        print(f"Found {len(image_files)} images")

        # Split into train/val
        random.shuffle(image_files)
        split_idx = int(len(image_files) * self.train_ratio)
        train_files = image_files[:split_idx]
        val_files = image_files[split_idx:]

        print(f"Train: {len(train_files)}, Val: {len(val_files)}")

        # Create output directories
        self._create_directories()

        # Convert to YOLO format(s)
        if self.yolo_format == 'both':
            for fmt, ydir in [('polygon', self.yolo_seg_dir), ('bbox', self.yolo_det_dir)]:
                print(f"\nConverting to YOLO {fmt} format...")
                self._convert_yolo(train_files, 'train', ydir, fmt)
                self._convert_yolo(val_files, 'val', ydir, fmt)
                self._create_yolo_yaml(ydir)
        else:
            print(f"\nConverting to YOLO {self.yolo_format} format...")
            self._convert_yolo(train_files, 'train', self.yolo_dir, self.yolo_format)
            self._convert_yolo(val_files, 'val', self.yolo_dir, self.yolo_format)
            self._create_yolo_yaml(self.yolo_dir)

        print("\nConverting to COCO format...")
        self._convert_coco(train_files, 'train')
        self._convert_coco(val_files, 'val')

        print("\nConversion complete!")

    def _create_directories(self):
        """Create output directory structure."""
        # YOLO structure
        if self.yolo_format == 'both':
            yolo_dirs = [self.yolo_seg_dir, self.yolo_det_dir]
        else:
            yolo_dirs = [self.yolo_dir]

        for ydir in yolo_dirs:
            for split in ['train', 'val']:
                (ydir / 'images' / split).mkdir(parents=True, exist_ok=True)
                (ydir / 'labels' / split).mkdir(parents=True, exist_ok=True)

        # COCO structure
        (self.coco_dir / 'images' / 'train').mkdir(parents=True, exist_ok=True)
        (self.coco_dir / 'images' / 'val').mkdir(parents=True, exist_ok=True)
        (self.coco_dir / 'annotations').mkdir(parents=True, exist_ok=True)

    def _convert_yolo(self, image_files: List[Path], split: str,
                      yolo_dir: Path, fmt: str = 'polygon'):
        """Convert images to YOLO format (polygon for segmentation, bbox for detection)."""
        img_count = 0

        for img_path in image_files:
            seg_path = self.seg_dir / img_path.name

            if not seg_path.exists():
                print(f"Warning: No segmentation for {img_path.name}")
                continue

            rgb = cv2.imread(str(img_path))
            seg = cv2.imread(str(seg_path), cv2.IMREAD_UNCHANGED)

            if rgb is None or seg is None:
                continue

            # Get augmented versions
            if self.augment and split == 'train':
                pairs = self.augmenter.augment(rgb, seg)
            else:
                pairs = [(rgb, seg)]

            for aug_idx, (aug_rgb, aug_seg) in enumerate(pairs):
                base_name = img_path.stem
                if aug_idx > 0:
                    out_name = f"{base_name}_aug{aug_idx}"
                else:
                    out_name = base_name

                out_img_path = yolo_dir / 'images' / split / f"{out_name}.png"
                cv2.imwrite(str(out_img_path), aug_rgb)

                # Generate labels based on format
                if fmt == 'bbox':
                    labels = self._seg_to_yolo_bbox(aug_seg, aug_rgb.shape[:2])
                else:
                    labels = self._seg_to_yolo(aug_seg, aug_rgb.shape[:2])

                out_label_path = yolo_dir / 'labels' / split / f"{out_name}.txt"
                with open(out_label_path, 'w') as f:
                    for label in labels:
                        f.write(label + '\n')

                img_count += 1

        print(f"  {split}: {img_count} images")

    def _seg_to_yolo(self, seg: np.ndarray, img_shape: Tuple[int, int]) -> List[str]:
        """Convert segmentation mask to YOLO format with polygons."""
        h, w = img_shape
        labels = []

        # Handle different segmentation encodings
        if len(seg.shape) == 3:
            # Color-encoded segmentation - use first channel or convert
            seg = seg[:, :, 0]

        for gz_label, (class_id, _) in LABEL_MAPPING.items():
            # Find all pixels with this label
            mask = (seg == gz_label).astype(np.uint8)

            if mask.sum() == 0:
                continue

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                # Filter small contours
                area = cv2.contourArea(contour)
                if area < 100:  # Minimum area threshold
                    continue

                # Simplify contour
                epsilon = 0.01 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)

                if len(approx) < 3:
                    continue

                # Normalize coordinates
                points = approx.reshape(-1, 2)
                normalized = []
                for px, py in points:
                    normalized.extend([px / w, py / h])

                # YOLO segmentation format: class_id x1 y1 x2 y2 ... xn yn
                label_str = f"{class_id} " + " ".join(f"{v:.6f}" for v in normalized)
                labels.append(label_str)

        return labels

    def _seg_to_yolo_bbox(self, seg: np.ndarray, img_shape: Tuple[int, int]) -> List[str]:
        """Convert segmentation mask to YOLO bounding box format for object detection."""
        h, w = img_shape
        labels = []

        if len(seg.shape) == 3:
            seg = seg[:, :, 0]

        for gz_label, (class_id, _) in LABEL_MAPPING.items():
            mask = (seg == gz_label).astype(np.uint8)
            if mask.sum() == 0:
                continue

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 100:
                    continue

                x, y, bw, bh = cv2.boundingRect(contour)
                # YOLO bbox format: class_id x_center y_center width height (normalized)
                x_center = (x + bw / 2.0) / w
                y_center = (y + bh / 2.0) / h
                norm_w = bw / w
                norm_h = bh / h
                label_str = f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"
                labels.append(label_str)

        return labels

    def _create_yolo_yaml(self, yolo_dir: Path = None):
        """Create YOLO dataset.yaml file."""
        if yolo_dir is None:
            yolo_dir = self.yolo_dir
        yaml_content = f"""# Plant Detection Dataset
# Generated: {datetime.now().isoformat()}

path: {yolo_dir.absolute()}
train: images/train
val: images/val

# Classes
names:
"""
        for class_id in sorted(CLASS_NAMES.keys()):
            yaml_content += f"  {class_id}: {CLASS_NAMES[class_id]}\n"

        yaml_path = yolo_dir / 'dataset.yaml'
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)

        print(f"  Created {yaml_path}")

    def _convert_coco(self, image_files: List[Path], split: str):
        """Convert images to COCO format."""
        coco_data = {
            "info": {
                "description": "Plant Detection Dataset",
                "date_created": datetime.now().isoformat(),
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": class_id, "name": name, "supercategory": "plant"}
                for class_id, name in CLASS_NAMES.items()
            ]
        }

        annotation_id = 1
        img_id = 1

        for img_path in image_files:
            seg_path = self.seg_dir / img_path.name

            if not seg_path.exists():
                continue

            rgb = cv2.imread(str(img_path))
            seg = cv2.imread(str(seg_path), cv2.IMREAD_UNCHANGED)

            if rgb is None or seg is None:
                continue

            h, w = rgb.shape[:2]

            # Copy image
            out_img_path = self.coco_dir / 'images' / split / img_path.name
            cv2.imwrite(str(out_img_path), rgb)

            # Add image entry
            coco_data["images"].append({
                "id": img_id,
                "file_name": img_path.name,
                "width": w,
                "height": h,
            })

            # Handle different segmentation encodings
            if len(seg.shape) == 3:
                seg = seg[:, :, 0]

            # Generate annotations
            for gz_label, (class_id, _) in LABEL_MAPPING.items():
                mask = (seg == gz_label).astype(np.uint8)

                if mask.sum() == 0:
                    continue

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area < 100:
                        continue

                    # Bounding box
                    x, y, bw, bh = cv2.boundingRect(contour)

                    # Segmentation polygon
                    segmentation = contour.flatten().tolist()

                    coco_data["annotations"].append({
                        "id": annotation_id,
                        "image_id": img_id,
                        "category_id": class_id,
                        "segmentation": [segmentation],
                        "area": float(area),
                        "bbox": [float(x), float(y), float(bw), float(bh)],
                        "iscrowd": 0,
                    })

                    annotation_id += 1

            img_id += 1

        # Save annotations
        ann_path = self.coco_dir / 'annotations' / f'instances_{split}.json'
        with open(ann_path, 'w') as f:
            json.dump(coco_data, f, indent=2)

        print(f"  {split}: {img_id - 1} images, {annotation_id - 1} annotations")


def main():
    parser = argparse.ArgumentParser(description='Convert Gazebo segmentation data to YOLO/COCO formats')
    parser.add_argument('--input', '-i', type=str, default='dataset',
                        help='Input directory with rgb/ and segmentation/ folders')
    parser.add_argument('--output', '-o', type=str, default='dataset_converted',
                        help='Output directory for converted dataset')
    parser.add_argument('--no-augment', action='store_true',
                        help='Disable data augmentation')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='Ratio of training data (default: 0.8)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--format', type=str, default='polygon',
                        choices=['polygon', 'bbox', 'both'],
                        help='YOLO label format: polygon (segmentation), bbox (detection), or both')

    args = parser.parse_args()

    converter = DatasetConverter(
        input_dir=args.input,
        output_dir=args.output,
        augment=not args.no_augment,
        train_ratio=args.train_ratio,
        seed=args.seed,
        yolo_format=args.format
    )

    converter.convert()


if __name__ == '__main__':
    main()
