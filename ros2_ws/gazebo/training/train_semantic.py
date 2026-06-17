#!/usr/bin/env python3
"""
Semantic FPN training for Gazebo forest plant detection.

Matches Isaac Sim's train_semantic.py configuration exactly:
- Semantic FPN with ResNet-50 FPN backbone
- 30,000 iterations, LR=0.001, batch=4
- 12 classes (11 + background) with Isaac Sim naming
- Transfer learning from trained Mask R-CNN backbone
"""

import os
import json
import argparse
import numpy as np
from PIL import Image

import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultTrainer, DefaultPredictor
from detectron2.evaluation import SemSegEvaluator
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.data import DatasetMapper
import detectron2.data.transforms as T

# ============== CONFIGURATION ==============
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
BASE_PATH = os.path.join(project_root, "dataset_yolo/coco")
MASK_DIR = os.path.join(BASE_PATH, "semantic_masks")
OUTPUT_DIR = os.path.join(project_root, "runs/detectron2/semantic_fpn")

# Mask R-CNN backbone for transfer learning
MASK_RCNN_WEIGHTS = os.path.join(project_root, "runs/detectron2/mask_rcnn_v2/model_final.pth")

# 12 classes including background (matching Isaac Sim)
CLASSES = [
    'background',       # 0
    'pinus_pinae',      # 1
    'pinus_pinaster',   # 2
    'scot_pine',        # 3
    'eucalyptus_globulus',  # 4
    'eucalyptus_redgum',    # 5
    'shrub',            # 6
    'lavander',         # 7
    'ulex',             # 8
    'tree_heather',     # 9
    'rock',             # 10
    'ground',           # 11
]
NUM_CLASSES = len(CLASSES)  # 12

# Color palette for visualization (BGR)
COLORS = [
    (0, 0, 0),        # background - black
    (0, 100, 0),      # pinus_pinae - dark green
    (0, 128, 0),      # pinus_pinaster - green
    (34, 139, 34),    # scot_pine - forest green
    (0, 255, 127),    # eucalyptus_globulus - spring green
    (144, 238, 144),  # eucalyptus_redgum - light green
    (107, 142, 35),   # shrub - olive
    (230, 230, 250),  # lavander - lavender
    (255, 215, 0),    # ulex - gold
    (255, 182, 193),  # tree_heather - light pink
    (128, 128, 128),  # rock - gray
    (139, 90, 43),    # ground - brown
]


# ============== DATASET REGISTRATION ==============
def get_semantic_dataset_dicts(split):
    """Create dataset dicts for semantic segmentation."""
    # Read COCO annotation to get image list (ensures same split)
    ann_file = os.path.join(BASE_PATH, f"annotations/instances_{split}.json")
    mask_dir = os.path.join(MASK_DIR, split)

    with open(ann_file, 'r') as f:
        data = json.load(f)

    dataset_dicts = []
    for img in data['images']:
        record = {}

        file_name = img['file_name']
        image_path = os.path.join(BASE_PATH, file_name)

        record["file_name"] = image_path
        record["height"] = img['height']
        record["width"] = img['width']
        record["image_id"] = img['id']

        # Semantic mask path
        mask_filename = os.path.splitext(os.path.basename(file_name))[0] + '.png'
        record["sem_seg_file_name"] = os.path.join(mask_dir, mask_filename)

        dataset_dicts.append(record)

    return dataset_dicts


def register_datasets():
    """Register semantic segmentation datasets."""
    for split in ['train', 'val', 'test']:
        name = f"forest_semantic_{split}"

        if name in DatasetCatalog:
            DatasetCatalog.remove(name)
        if name in MetadataCatalog:
            MetadataCatalog.remove(name)

        DatasetCatalog.register(name, lambda s=split: get_semantic_dataset_dicts(s))
        MetadataCatalog.get(name).set(
            stuff_classes=CLASSES,
            stuff_colors=COLORS,
            ignore_label=255,
            evaluator_type="sem_seg",
        )


# ============== CUSTOM TRAINER ==============
class SemanticTrainer(DefaultTrainer):
    """Trainer for semantic segmentation with augmentation."""

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "eval")
        return SemSegEvaluator(
            dataset_name,
            output_dir=output_folder,
        )

    @classmethod
    def build_train_loader(cls, cfg):
        """Custom train loader with augmentation matching Isaac Sim."""
        mapper = DatasetMapper(
            cfg,
            is_train=True,
            augmentations=[
                T.ResizeShortestEdge(
                    short_edge_length=cfg.INPUT.MIN_SIZE_TRAIN,
                    max_size=cfg.INPUT.MAX_SIZE_TRAIN,
                    sample_style="choice"
                ),
                T.RandomFlip(horizontal=True, vertical=False),
                T.RandomFlip(horizontal=False, vertical=True),
            ]
        )
        return build_detection_train_loader(cfg, mapper=mapper)


# ============== MODEL CONFIGURATION ==============
def get_semantic_fpn_cfg(resume=False):
    """Semantic FPN — matching Isaac Sim's train_semantic.py exactly."""
    cfg = get_cfg()

    # Use Panoptic FPN config as base, override to pure semantic
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"
    ))

    # Override to pure semantic segmentation
    cfg.MODEL.META_ARCHITECTURE = "SemanticSegmentor"
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE = 255
    cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT = 1.0
    cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM = 128
    cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE = 4
    cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ["p2", "p3", "p4", "p5"]
    cfg.MODEL.SEM_SEG_HEAD.NORM = "GN"

    # Dataset
    cfg.DATASETS.TRAIN = ("forest_semantic_train",)
    cfg.DATASETS.TEST = ("forest_semantic_val",)
    cfg.DATALOADER.NUM_WORKERS = 4

    # Weights: use trained Mask R-CNN backbone (transfer learning)
    if os.path.exists(MASK_RCNN_WEIGHTS):
        cfg.MODEL.WEIGHTS = MASK_RCNN_WEIGHTS
        print(f"Using forest-trained backbone from: {MASK_RCNN_WEIGHTS}")
    else:
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"
        )
        print("WARNING: Mask R-CNN weights not found, using COCO pretrained weights")

    # Resolution — matching Isaac Sim
    cfg.INPUT.MIN_SIZE_TRAIN = (640, 704, 768, 832, 896)
    cfg.INPUT.MAX_SIZE_TRAIN = 1024
    cfg.INPUT.MIN_SIZE_TEST = 896
    cfg.INPUT.MAX_SIZE_TEST = 1024

    # Solver — matching Isaac Sim
    cfg.SOLVER.IMS_PER_BATCH = 4
    cfg.SOLVER.BASE_LR = 0.001
    cfg.SOLVER.MAX_ITER = 30000
    cfg.SOLVER.STEPS = (20000, 26000)
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.CHECKPOINT_PERIOD = 5000
    cfg.SOLVER.WARMUP_ITERS = 1000
    cfg.SOLVER.WARMUP_METHOD = "linear"

    # Evaluation — disabled during training (OOM prevention on 12GB GPU)
    cfg.TEST.EVAL_PERIOD = 0

    # Output
    cfg.OUTPUT_DIR = OUTPUT_DIR
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    if resume:
        last_ckpt = os.path.join(cfg.OUTPUT_DIR, "last_checkpoint")
        if os.path.exists(last_ckpt):
            with open(last_ckpt) as f:
                cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, f.read().strip())

    return cfg


# ============== TRAINING ==============
def train(resume=False):
    """Train Semantic FPN."""
    register_datasets()
    cfg = get_semantic_fpn_cfg(resume)

    print("\n" + "=" * 60)
    print("TRAINING: Semantic FPN (Pixel-wise Segmentation)")
    print("=" * 60)
    print(f"Output: {cfg.OUTPUT_DIR}")
    print(f"Num classes: {NUM_CLASSES} (including background)")
    print(f"Classes: {CLASSES}")
    print(f"Resolution: {cfg.INPUT.MIN_SIZE_TRAIN}")
    print(f"Batch size: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"Learning rate: {cfg.SOLVER.BASE_LR}")
    print(f"Max iterations: {cfg.SOLVER.MAX_ITER}")
    print(f"LR steps: {cfg.SOLVER.STEPS}")
    print("=" * 60 + "\n")

    trainer = SemanticTrainer(cfg)
    trainer.resume_or_load(resume=resume)
    trainer.train()

    return cfg


def evaluate(split="test"):
    """Evaluate trained model on specified split."""
    register_datasets()
    cfg = get_semantic_fpn_cfg()
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")

    dataset_name = f"forest_semantic_{split}"
    evaluator = SemSegEvaluator(dataset_name, output_dir=cfg.OUTPUT_DIR)

    from detectron2.evaluation import inference_on_dataset
    predictor = DefaultPredictor(cfg)
    val_loader = build_detection_test_loader(cfg, dataset_name)
    results = inference_on_dataset(predictor.model, val_loader, evaluator)

    print("\n" + "=" * 60)
    print(f"EVALUATION: Semantic FPN on {split}")
    print("=" * 60)
    print(results)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic FPN Training")
    parser.add_argument(
        "--mode",
        choices=["train", "eval"],
        default="train",
        help="Train or evaluate"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint"
    )
    parser.add_argument(
        "--eval-split",
        choices=["val", "test"],
        default="test",
        help="Split to evaluate on"
    )

    args = parser.parse_args()

    if args.mode == "train":
        train(args.resume)
    else:
        evaluate(args.eval_split)
