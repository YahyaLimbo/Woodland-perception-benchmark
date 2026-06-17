#!/usr/bin/env python3
"""
Detectron2 Mask R-CNN training for Gazebo forest plant detection.

Matches Isaac Sim's train_forest_optimized.py configuration exactly:
- Mask R-CNN R-50-FPN-3x
- 40,000 iterations, LR=0.0005, batch=2
- 11 classes with Isaac Sim naming (1-indexed)
- Custom augmentation (flips, brightness, contrast, saturation)
"""

import os
import argparse
import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer, DefaultPredictor
from detectron2.evaluation import COCOEvaluator
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.data import DatasetMapper
import detectron2.data.transforms as T

# ============== CONFIGURATION ==============
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
BASE_PATH = os.path.join(project_root, "dataset_yolo/coco")
OUTPUT_DIR = os.path.join(project_root, "runs/detectron2/mask_rcnn_v2")

# Match Isaac Sim class names exactly (1-indexed)
CLASSES = [
    'pinus_pinae', 'pinus_pinaster', 'scot_pine',
    'eucalyptus_globulus', 'eucalyptus_redgum', 'shrub',
    'lavander', 'ulex', 'tree_heather', 'rock', 'ground'
]
NUM_CLASSES = len(CLASSES)


# ============== DATASET REGISTRATION ==============
def register_datasets():
    """Register train/val/test datasets."""
    for name in ["forest_train", "forest_val", "forest_test"]:
        if name in DatasetCatalog:
            DatasetCatalog.remove(name)
            MetadataCatalog.remove(name)

    register_coco_instances(
        "forest_train", {},
        os.path.join(BASE_PATH, "annotations/instances_train.json"),
        BASE_PATH
    )
    register_coco_instances(
        "forest_val", {},
        os.path.join(BASE_PATH, "annotations/instances_val.json"),
        BASE_PATH
    )
    register_coco_instances(
        "forest_test", {},
        os.path.join(BASE_PATH, "annotations/instances_test.json"),
        BASE_PATH
    )

    for name in ["forest_train", "forest_val", "forest_test"]:
        MetadataCatalog.get(name).thing_classes = CLASSES


# ============== CUSTOM TRAINER WITH AUGMENTATION ==============
class OptimizedTrainer(DefaultTrainer):
    """Trainer with augmentation matching Isaac Sim's OptimizedTrainer."""

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "eval")
        return COCOEvaluator(dataset_name, output_dir=output_folder)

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
                T.RandomBrightness(0.8, 1.2),
                T.RandomContrast(0.8, 1.2),
                T.RandomSaturation(0.8, 1.2),
            ]
        )
        return build_detection_train_loader(cfg, mapper=mapper)


# ============== MODEL CONFIGURATION ==============
def get_mask_rcnn_cfg(resume=False):
    """Mask R-CNN R-50-FPN-3x — matching Isaac Sim exactly."""
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))

    cfg.DATASETS.TRAIN = ("forest_train",)
    cfg.DATASETS.TEST = ("forest_val",)
    cfg.DATALOADER.NUM_WORKERS = 4

    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = NUM_CLASSES

    # ROI settings
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.25

    # Anchors — multi-scale for small objects
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[16, 32], [32, 64], [64, 128], [128, 256], [256, 512]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.5, 1.0, 2.0]]

    # RPN — more proposals for dense scenes
    cfg.MODEL.RPN.PRE_NMS_TOPK_TRAIN = 12000
    cfg.MODEL.RPN.PRE_NMS_TOPK_TEST = 6000
    cfg.MODEL.RPN.POST_NMS_TOPK_TRAIN = 4000
    cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 2000

    # Detection thresholds
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
    cfg.TEST.DETECTIONS_PER_IMAGE = 500

    # Resolution — matching Isaac Sim
    cfg.INPUT.MIN_SIZE_TRAIN = (800, 896)
    cfg.INPUT.MAX_SIZE_TRAIN = 1200
    cfg.INPUT.MIN_SIZE_TEST = 896
    cfg.INPUT.MAX_SIZE_TEST = 1200

    # Solver — matching Isaac Sim
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = 0.0005
    cfg.SOLVER.MAX_ITER = 40000
    cfg.SOLVER.STEPS = (25000, 35000)
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.CHECKPOINT_PERIOD = 5000
    cfg.SOLVER.WARMUP_ITERS = 1000
    cfg.SOLVER.WARMUP_METHOD = "linear"
    cfg.SOLVER.WARMUP_FACTOR = 1.0 / 1000

    # Evaluation — disabled during training to avoid OOM on 12GB GPU
    # Run eval separately after training with --mode eval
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
    """Train Mask R-CNN."""
    register_datasets()
    cfg = get_mask_rcnn_cfg(resume)

    print("\n" + "=" * 60)
    print("TRAINING: Mask R-CNN R-50-FPN-3x (Instance Segmentation)")
    print("=" * 60)
    print(f"Output: {cfg.OUTPUT_DIR}")
    print(f"Resolution: {cfg.INPUT.MIN_SIZE_TRAIN} - {cfg.INPUT.MAX_SIZE_TRAIN}")
    print(f"Batch size: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"Learning rate: {cfg.SOLVER.BASE_LR}")
    print(f"Max iterations: {cfg.SOLVER.MAX_ITER}")
    print(f"LR steps: {cfg.SOLVER.STEPS}")
    print(f"Eval period: {cfg.TEST.EVAL_PERIOD}")
    print(f"Num classes: {NUM_CLASSES}")
    print("=" * 60 + "\n")

    trainer = OptimizedTrainer(cfg)
    trainer.resume_or_load(resume=resume)
    trainer.train()

    return cfg


def evaluate(split="test"):
    """Evaluate trained model on specified split."""
    register_datasets()
    cfg = get_mask_rcnn_cfg()
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")

    dataset_name = f"forest_{split}"
    evaluator = COCOEvaluator(dataset_name, output_dir=cfg.OUTPUT_DIR)

    from detectron2.evaluation import inference_on_dataset
    predictor = DefaultPredictor(cfg)
    val_loader = build_detection_test_loader(cfg, dataset_name)
    results = inference_on_dataset(predictor.model, val_loader, evaluator)

    print("\n" + "=" * 60)
    print(f"EVALUATION: Mask R-CNN on {split}")
    print("=" * 60)
    print(results)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detectron2 Mask R-CNN Training")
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
