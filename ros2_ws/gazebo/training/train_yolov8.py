#!/usr/bin/env python3
"""
YOLOv8 Training Script for Plant Detection.

Trains a YOLOv8 model on the converted dataset with
hyperparameters matched to Isaac Sim (wsl_ws/train_yolo.py + args.yaml).
"""

import argparse
import os
from pathlib import Path
from datetime import datetime

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not installed.")
    print("Install with: pip install ultralytics")
    exit(1)


def train(args):
    """Train YOLOv8 model (detection or segmentation)."""

    task = getattr(args, 'task', 'segment')

    # Model selection based on task
    if task == 'detect':
        model_map = {
            'n': 'yolov8n.pt',
            's': 'yolov8s.pt',
            'm': 'yolov8m.pt',
            'l': 'yolov8l.pt',
            'x': 'yolov8x.pt',
        }
    else:
        model_map = {
            'n': 'yolov8n-seg.pt',
            's': 'yolov8s-seg.pt',
            'm': 'yolov8m-seg.pt',
            'l': 'yolov8l-seg.pt',
            'x': 'yolov8x-seg.pt',
        }

    if args.model in model_map:
        model_name = model_map[args.model]
    else:
        # Assume it's a custom model path
        model_name = args.model

    print(f"\n{'='*60}")
    print(f"Plant Detection YOLOv8 Training ({task})")
    print(f"{'='*60}")
    print(f"Task: {task}")
    print(f"Model: {model_name}")
    print(f"Dataset: {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch}")
    print(f"Image size: {args.imgsz}")
    print(f"{'='*60}\n")

    # Initialize model
    model = YOLO(model_name)

    # Create experiment name
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"plant_{task}_{args.model}_{timestamp}"

    # Training configuration — matched to Isaac Sim (wsl_ws/train_yolo.py + args.yaml)
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'name': exp_name,
        'project': args.project,

        # Optimizer settings — match Isaac Sim exactly
        'optimizer': 'AdamW',
        'lr0': args.lr,           # 0.001 (Isaac Sim default)
        'lrf': 0.01,              # Final LR = lr0 * lrf
        'momentum': 0.937,
        'weight_decay': 0.0005,

        # Learning rate scheduler — Isaac Sim uses step decay, NOT cosine
        'cos_lr': False,

        # Warmup — Isaac Sim uses 3 epochs warmup
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,

        # Augmentation — match Isaac Sim args.yaml exactly
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,           # Was 10.0 — Isaac Sim uses 0.0
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,             # Was 2.0 — Isaac Sim uses 0.0
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,             # Was 0.1 — Isaac Sim uses 0.0
        'copy_paste': 0.0,        # Was 0.1 — Isaac Sim uses 0.0
        'erasing': 0.4,           # NEW — Isaac Sim uses random erasing
        'auto_augment': 'randaugment',  # NEW — Isaac Sim uses randaugment
        'close_mosaic': 10,       # Disable mosaic last 10 epochs

        # Loss weights — match Isaac Sim
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,

        # Training settings
        'patience': 0,            # Disabled -- force full 100 epochs for fair benchmark
        'save': True,
        'save_period': 10,
        'cache': args.cache,
        'device': args.device,
        'workers': args.workers,
        'seed': 0,                # Match Isaac Sim seed
        'exist_ok': True,
        'pretrained': True,

        # Validation
        'val': True,
        'plots': True,

        # Verbosity
        'verbose': True,
    }

    # Resume from checkpoint if specified
    if args.resume:
        train_args['resume'] = True
        print(f"Resuming training from: {args.resume}")

    # Start training
    print("Starting training...")
    results = model.train(**train_args)

    # Print results
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Best model saved to: {model.trainer.best}")
    print(f"Last model saved to: {model.trainer.last}")

    # Export to different formats if requested
    if args.export:
        print("\nExporting model...")
        export_formats = args.export.split(',')

        for fmt in export_formats:
            fmt = fmt.strip()
            print(f"  Exporting to {fmt}...")
            try:
                model.export(format=fmt)
                print(f"  Successfully exported to {fmt}")
            except Exception as e:
                print(f"  Failed to export to {fmt}: {e}")

    return results


def validate(args):
    """Validate a trained model."""
    print(f"\nValidating model: {args.model}")

    model = YOLO(args.model)
    results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )

    return results


def predict(args):
    """Run inference on images."""
    print(f"\nRunning inference with model: {args.model}")

    model = YOLO(args.model)

    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        save=True,
        save_txt=True,
        device=args.device,
    )

    return results


def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Training for Plant Detection')
    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--task', type=str, default='segment',
                              choices=['detect', 'segment'],
                              help='Task type: detect (bbox) or segment (polygon)')
    train_parser.add_argument('--data', '-d', type=str, required=True,
                              help='Path to dataset.yaml')
    train_parser.add_argument('--model', '-m', type=str, default='n',
                              choices=['n', 's', 'm', 'l', 'x'],
                              help='Model size: n(ano), s(mall), m(edium), l(arge), x(large)')
    train_parser.add_argument('--epochs', '-e', type=int, default=100,
                              help='Number of training epochs')
    train_parser.add_argument('--batch', '-b', type=int, default=16,
                              help='Batch size')
    train_parser.add_argument('--imgsz', type=int, default=640,
                              help='Image size')
    train_parser.add_argument('--lr', type=float, default=0.001,
                              help='Initial learning rate (Isaac Sim default: 0.001)')
    train_parser.add_argument('--device', type=str, default='',
                              help='Device to use (cuda:0, cpu, etc.)')
    train_parser.add_argument('--workers', type=int, default=4,
                              help='Number of data loading workers')
    train_parser.add_argument('--cache', action='store_true',
                              help='Cache images in RAM for faster training')
    train_parser.add_argument('--resume', type=str, default='',
                              help='Resume training from checkpoint')
    train_parser.add_argument('--project', type=str, default='runs/detect',
                              help='Project directory for saving results')
    train_parser.add_argument('--export', type=str, default='',
                              help='Export formats after training (comma-separated: onnx,tflite,etc.)')

    # Validate command
    val_parser = subparsers.add_parser('val', help='Validate a trained model')
    val_parser.add_argument('--model', '-m', type=str, required=True,
                            help='Path to trained model weights')
    val_parser.add_argument('--data', '-d', type=str, required=True,
                            help='Path to dataset.yaml')
    val_parser.add_argument('--imgsz', type=int, default=640,
                            help='Image size')
    val_parser.add_argument('--batch', '-b', type=int, default=16,
                            help='Batch size')
    val_parser.add_argument('--device', type=str, default='',
                            help='Device to use')

    # Predict command
    pred_parser = subparsers.add_parser('predict', help='Run inference')
    pred_parser.add_argument('--model', '-m', type=str, required=True,
                             help='Path to trained model weights')
    pred_parser.add_argument('--source', '-s', type=str, required=True,
                             help='Image/video/directory source')
    pred_parser.add_argument('--imgsz', type=int, default=640,
                             help='Image size')
    pred_parser.add_argument('--conf', type=float, default=0.25,
                             help='Confidence threshold')
    pred_parser.add_argument('--iou', type=float, default=0.45,
                             help='IoU threshold for NMS')
    pred_parser.add_argument('--device', type=str, default='',
                             help='Device to use')

    args = parser.parse_args()

    if args.command == 'train':
        train(args)
    elif args.command == 'val':
        validate(args)
    elif args.command == 'predict':
        predict(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
