#!/usr/bin/env python3
"""
Real2Sim Metrics Collection ROS2 Node.

Compares semantic segmentation predictions against Gazebo ground truth
for quantitative Real2Sim evaluation. Computes dual 4-class and 6-class
mIoU, per-class IoU, and pixel accuracy in real-time.

The 6-class taxonomy splits vegetation into tree_canopy, tree_trunk,
and low_vegetation to show the gap between model predictions (4 classes)
and the desired fine-grained ground truth (6 classes).

Subscribes to:
- /semantic_segmentation/prediction — coarse model predictions (8-bit mask)
- /semantic_segmentation — Gazebo ground truth (raw label IDs)
- /camera/image_raw — RGB images (for saving frames)

Publishes:
- /real2sim_metrics/gt_6class_viz — 6-class colored GT (canopy/trunk/low_veg)
- /real2sim_metrics/gt_4class_viz — 4-class colored GT

Saves results to benchmark/results/real2sim_live/{model_name}/
"""

import json
import os
import sys
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

# Get project root (scripts/ is one level deep)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Add benchmark directory to path for class_mapper import
BENCHMARK_DIR = os.path.join(PROJECT_ROOT, "benchmark")
sys.path.insert(0, BENCHMARK_DIR)

try:
    from class_mapper import (
        GAZEBO_RAW_TO_COARSE, remap_mask_lut, remap_gazebo_to_6class,
        remap_gazebo_raw_to_coarse,
        COARSE_6_NAMES, COARSE_6_COLORS_BGR,
    )
    CLASS_MAPPER_AVAILABLE = True
except ImportError:
    print("WARNING: Could not import class_mapper. Using fallback mapping.")
    CLASS_MAPPER_AVAILABLE = False
    GAZEBO_RAW_TO_COARSE = {
        0: 2, 1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1,
        7: 3, 8: 1, 9: 1, 10: 1, 11: 1,
    }

    def remap_mask_lut(mask, lut, default=0):
        out = np.full_like(mask, default, dtype=np.uint8)
        for src, dst in lut.items():
            out[mask == src] = dst
        return out

    def remap_gazebo_to_6class(raw_mask, rgb_bgr=None):
        return remap_mask_lut(raw_mask, GAZEBO_RAW_TO_COARSE, default=0)

    def remap_gazebo_raw_to_coarse(raw_mask, rgb_bgr=None):
        return remap_mask_lut(raw_mask, GAZEBO_RAW_TO_COARSE, default=0)

    COARSE_6_NAMES = ['background', 'tree_canopy', 'tree_trunk',
                      'low_vegetation', 'ground', 'rock_obstacle']
    COARSE_6_COLORS_BGR = [
        (0, 0, 0), (0, 180, 0), (30, 60, 120),
        (80, 200, 80), (43, 90, 139), (128, 128, 128),
    ]

# 4-class defaults
COARSE_4_NAMES = ['background', 'vegetation', 'ground', 'rock_obstacle']
COARSE_4_COLORS_BGR = [
    (0, 0, 0),        # background — black
    (0, 128, 0),      # vegetation — green
    (43, 90, 139),    # ground — brown
    (128, 128, 128),  # rock_obstacle — gray
]


class Real2SimMetricsNode(Node):
    """ROS2 node for comparing predictions against Gazebo ground truth.

    Always computes both 4-class and 6-class metrics simultaneously.
    Publishes 6-class GT visualization for supervisor review.
    """

    def __init__(self):
        super().__init__('real2sim_metrics')

        # Default save directory relative to project root
        default_save_dir = os.path.join(PROJECT_ROOT, 'benchmark/results/real2sim_live')

        # Parameters
        self.declare_parameter('model_name', 'freiburg_semantic_fpn')
        self.declare_parameter('save_dir', default_save_dir)
        self.declare_parameter('save_interval', 10)  # Save every Nth frame
        self.declare_parameter('mode', 'semantic')  # 'semantic' or 'yolo'

        self.model_name = self.get_parameter('model_name').value
        save_dir = self.get_parameter('save_dir').value
        self.save_interval = self.get_parameter('save_interval').value
        self.mode = self.get_parameter('mode').value

        self.output_dir = os.path.join(save_dir, self.model_name)
        self.frames_dir = os.path.join(self.output_dir, 'frames')
        os.makedirs(self.frames_dir, exist_ok=True)

        self.bridge = CvBridge()

        # Dual confusion matrices: 4-class (fair comparison) + 6-class (fine-grained)
        self.cm_4class = np.zeros((4, 4), dtype=np.int64)
        self.cm_6class = np.zeros((6, 6), dtype=np.int64)
        self.frame_count = 0
        self.total_pixels_4 = 0
        self.correct_pixels_4 = 0
        self.total_pixels_6 = 0
        self.correct_pixels_6 = 0

        # Latest messages for synchronized comparison
        self._latest_pred = None
        self._latest_gt = None
        self._latest_rgb = None
        self._pred_stamp = None
        self._gt_stamp = None

        # Subscribe to ground truth (Gazebo semantic segmentation camera)
        self.gt_sub = self.create_subscription(
            Image, '/semantic_segmentation', self.gt_callback, 10)

        # Subscribe to RGB for saving frames
        self.rgb_sub = self.create_subscription(
            Image, '/camera/image_raw', self.rgb_callback, 10)

        if self.mode == 'semantic':
            # Subscribe to semantic predictions
            self.pred_sub = self.create_subscription(
                Image, '/semantic_segmentation/prediction', self.pred_callback, 10)
        else:
            self.get_logger().info("YOLO mode: saving frames only (no pixel-wise metrics)")

        # GT visualization publishers
        self.gt_6class_pub = self.create_publisher(
            Image, '/real2sim_metrics/gt_6class_viz', 10)
        self.gt_4class_pub = self.create_publisher(
            Image, '/real2sim_metrics/gt_4class_viz', 10)

        # Timer to periodically save results
        self.save_timer = self.create_timer(30.0, self.save_results)

        self.get_logger().info("Real2Sim Metrics Node initialized (dual 4/6-class)")
        self.get_logger().info(f"  Model: {self.model_name}")
        self.get_logger().info(f"  Mode: {self.mode}")
        self.get_logger().info(f"  4-class: {COARSE_4_NAMES}")
        self.get_logger().info(f"  6-class: {COARSE_6_NAMES}")
        self.get_logger().info(f"  Output: {self.output_dir}")
        self.get_logger().info(f"  Save interval: every {self.save_interval} frames")

    def gt_callback(self, msg: Image):
        """Receive Gazebo ground truth semantic segmentation."""
        try:
            if msg.encoding in ('mono8', '8UC1'):
                gt_raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            elif msg.encoding in ('mono16', '16UC1'):
                gt_raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono16').astype(np.uint8)
            elif msg.encoding in ('rgb8', 'bgr8'):
                color_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                gt_raw = color_img[:, :, 0]
            else:
                gt_raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
                if gt_raw.ndim == 3:
                    gt_raw = gt_raw[:, :, 0]
                gt_raw = gt_raw.astype(np.uint8)

            self._latest_gt = gt_raw
            self._gt_stamp = msg.header.stamp

            # Always publish GT visualizations regardless of mode
            self._publish_gt_viz(gt_raw, msg.header.stamp)

            self._try_compare()

        except Exception as e:
            self.get_logger().error(f"Failed to process GT: {e}")

    def pred_callback(self, msg: Image):
        """Receive semantic prediction from coarse_semantic_node."""
        try:
            self._latest_pred = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            self._pred_stamp = msg.header.stamp
            self._try_compare()
        except Exception as e:
            self.get_logger().error(f"Failed to process prediction: {e}")

    def rgb_callback(self, msg: Image):
        """Receive RGB image for saving frames."""
        try:
            self._latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            pass

    def _publish_gt_viz(self, gt_raw, stamp):
        """Publish 4-class and 6-class GT visualizations (always, regardless of mode)."""
        rgb = self._latest_rgb  # may be None before first RGB frame — graceful fallback
        gt_4class = remap_gazebo_raw_to_coarse(gt_raw, rgb_bgr=rgb)
        gt_6class = remap_gazebo_to_6class(gt_raw, rgb_bgr=rgb)

        gt_6class_color = self._colorize_mask(gt_6class, COARSE_6_COLORS_BGR)
        gt_4class_color = self._colorize_mask(gt_4class, COARSE_4_COLORS_BGR)

        msg_6 = self.bridge.cv2_to_imgmsg(gt_6class_color, encoding='bgr8')
        msg_4 = self.bridge.cv2_to_imgmsg(gt_4class_color, encoding='bgr8')
        if stamp is not None:
            msg_6.header.stamp = stamp
            msg_4.header.stamp = stamp
        self.gt_6class_pub.publish(msg_6)
        self.gt_4class_pub.publish(msg_4)

    def _try_compare(self):
        """Compare prediction against ground truth if both are available."""
        if self._latest_pred is None or self._latest_gt is None:
            return

        # Check timestamp proximity (allow up to 200ms difference)
        if self._pred_stamp is not None and self._gt_stamp is not None:
            pred_t = self._pred_stamp.sec + self._pred_stamp.nanosec * 1e-9
            gt_t = self._gt_stamp.sec + self._gt_stamp.nanosec * 1e-9
            if abs(pred_t - gt_t) > 0.2:
                return

        pred = self._latest_pred
        gt_raw = self._latest_gt

        # Compute both remappings from raw Gazebo labels (with sky detection)
        rgb = self._latest_rgb
        gt_4class = remap_gazebo_raw_to_coarse(gt_raw, rgb_bgr=rgb)
        gt_6class = remap_gazebo_to_6class(gt_raw, rgb_bgr=rgb)

        # Resize prediction to match GT if needed
        if pred.shape != gt_4class.shape:
            pred = cv2.resize(pred, (gt_4class.shape[1], gt_4class.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        self.frame_count += 1

        # --- 4-class confusion matrix ---
        for true_cls in range(4):
            for pred_cls in range(4):
                count = int(np.sum((gt_4class == true_cls) & (pred == pred_cls)))
                self.cm_4class[true_cls, pred_cls] += count

        correct_4 = int(np.sum(pred == gt_4class))
        self.correct_pixels_4 += correct_4
        self.total_pixels_4 += pred.size

        # --- 6-class confusion matrix ---
        # Predictions are 4-class (0-3), GT is 6-class (0-5)
        # We track where each 4-class prediction lands against 6-class GT
        for true_cls in range(6):
            for pred_cls in range(6):
                if pred_cls >= 4:
                    continue  # Predictions never produce classes 4-5
                count = int(np.sum((gt_6class == true_cls) & (pred == pred_cls)))
                self.cm_6class[true_cls, pred_cls] += count

        correct_6 = int(np.sum(pred == gt_6class))
        self.correct_pixels_6 += correct_6
        self.total_pixels_6 += pred.size

        # Save frames periodically
        if self.frame_count % self.save_interval == 0:
            self._save_frame(pred, gt_4class, gt_6class)

        # Log metrics periodically
        if self.frame_count % 50 == 0:
            self._log_metrics()

        # Consume messages
        self._latest_pred = None
        self._latest_gt = None

    def _save_frame(self, pred, gt_4class, gt_6class):
        """Save prediction, GT (both levels), and RGB as images."""
        frame_id = f"frame_{self.frame_count:05d}"

        pred_color = self._colorize_mask(pred, COARSE_4_COLORS_BGR)
        gt4_color = self._colorize_mask(gt_4class, COARSE_4_COLORS_BGR)
        gt6_color = self._colorize_mask(gt_6class, COARSE_6_COLORS_BGR)

        cv2.imwrite(os.path.join(self.frames_dir, f"{frame_id}_pred.png"), pred_color)
        cv2.imwrite(os.path.join(self.frames_dir, f"{frame_id}_gt4.png"), gt4_color)
        cv2.imwrite(os.path.join(self.frames_dir, f"{frame_id}_gt6.png"), gt6_color)

        if self._latest_rgb is not None:
            cv2.imwrite(os.path.join(self.frames_dir, f"{frame_id}_rgb.png"),
                        self._latest_rgb)

    @staticmethod
    def _colorize_mask(mask, colors):
        """Convert class ID mask to BGR color image."""
        h, w = mask.shape
        color_img = np.zeros((h, w, 3), dtype=np.uint8)
        for cid, color in enumerate(colors):
            color_img[mask == cid] = color
        return color_img

    def _iou_from_cm(self, cm, class_names):
        """Compute per-class IoU and mIoU from a confusion matrix."""
        n = len(class_names)
        per_class_iou = {}
        ious = []

        for cid in range(n):
            tp = cm[cid, cid]
            fp = cm[:, cid].sum() - tp
            fn = cm[cid, :].sum() - tp
            denom = tp + fp + fn

            if denom > 0:
                iou = tp / denom
            else:
                iou = float('nan')

            per_class_iou[class_names[cid]] = round(float(iou) * 100, 2) if not np.isnan(iou) else 0.0
            if not np.isnan(iou):
                ious.append(iou)

        miou = float(np.mean(ious)) * 100 if ious else 0.0
        return round(miou, 2), per_class_iou

    def _compute_metrics(self):
        """Compute dual 4/6-class metrics from accumulated confusion matrices."""
        miou_4, iou_4 = self._iou_from_cm(self.cm_4class, COARSE_4_NAMES)
        miou_6, iou_6 = self._iou_from_cm(self.cm_6class, COARSE_6_NAMES)

        pix_acc_4 = (self.correct_pixels_4 / self.total_pixels_4 * 100) if self.total_pixels_4 > 0 else 0.0
        pix_acc_6 = (self.correct_pixels_6 / self.total_pixels_6 * 100) if self.total_pixels_6 > 0 else 0.0

        return {
            'model_name': self.model_name,
            'mode': self.mode,
            'total_frames': self.frame_count,
            # 4-class metrics (fair comparison — models predict 4 classes)
            'miou_4class': miou_4,
            'pixel_accuracy_4class': round(pix_acc_4, 2),
            'per_class_iou_4class': iou_4,
            'confusion_matrix_4class': self.cm_4class.tolist(),
            # 6-class metrics (fine-grained — shows vegetation subtype gap)
            'miou_6class': miou_6,
            'pixel_accuracy_6class': round(pix_acc_6, 2),
            'per_class_iou_6class': iou_6,
            'confusion_matrix_6class': self.cm_6class.tolist(),
        }

    def _log_metrics(self):
        """Log current metrics to console."""
        metrics = self._compute_metrics()

        iou4_parts = [
            f"{name[:4]}={metrics['per_class_iou_4class'][name]:.1f}%"
            for name in COARSE_4_NAMES
        ]
        iou6_parts = [
            f"{name[:4]}={metrics['per_class_iou_6class'][name]:.1f}%"
            for name in COARSE_6_NAMES
        ]
        self.get_logger().info(
            f"[{self.model_name}] Frame {self.frame_count}: "
            f"4-class mIoU={metrics['miou_4class']:.1f}% | "
            + ", ".join(iou4_parts)
        )
        self.get_logger().info(
            f"  6-class mIoU={metrics['miou_6class']:.1f}% | "
            + ", ".join(iou6_parts)
        )

    def save_results(self):
        """Save accumulated metrics to JSON file."""
        if self.frame_count == 0:
            return

        metrics = self._compute_metrics()
        output_path = os.path.join(self.output_dir, "metrics.json")

        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        self.get_logger().info(f"Saved metrics to {output_path} ({self.frame_count} frames)")

    def destroy_node(self):
        """Save final results before shutdown."""
        if self.frame_count > 0:
            self.save_results()
            self.get_logger().info(f"Final metrics saved. Total frames: {self.frame_count}")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Real2SimMetricsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
