#!/usr/bin/env python3
"""
Coarse Semantic Segmentation ROS2 Node for Real2Sim testing in Gazebo.

Runs Detectron2 Semantic FPN inference on camera images.
Supports 4-class coarse or 6-class fine-grained vegetation taxonomy.
Designed for real-trained models (Freiburg / Goose / Rellis) tested live in simulation.

Publishes:
- /semantic_segmentation/prediction (sensor_msgs/Image) — class ID mask (8-bit)
- /semantic_segmentation/visualization (sensor_msgs/Image) — colored overlay
- /semantic_segmentation/color_mask (sensor_msgs/Image) — pure solid color mask
- /semantic_segmentation/detections (std_msgs/String) — JSON with per-class pixel counts

4-class: background(0), vegetation(1), ground(2), rock_obstacle(3)
6-class: background(0), tree_canopy(1), tree_trunk(2), low_vegetation(3), ground(4), rock_obstacle(5)
"""

import os
import json
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np

# Get project root (scripts/ is one level deep)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

try:
    import torch
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    DETECTRON2_AVAILABLE = True
except ImportError:
    DETECTRON2_AVAILABLE = False
    print("WARNING: detectron2 not installed.")


class CoarseSemanticNode(Node):
    """ROS2 node for real-time semantic segmentation using 4 or 6 classes."""

    # 4 coarse classes (default)
    CLASS_NAMES_4 = [
        'background',       # 0 — sky, void
        'vegetation',       # 1 — all trees, shrubs, grass
        'ground',           # 2 — road, trail, dirt
        'rock_obstacle',    # 3 — rocks, obstacles
    ]
    CLASS_COLORS_4 = [
        (0, 0, 0),        # background — black
        (0, 128, 0),      # vegetation — green
        (43, 90, 139),    # ground — brown (BGR)
        (128, 128, 128),  # rock_obstacle — gray
    ]

    # 6 fine-grained classes
    CLASS_NAMES_6 = [
        'background',       # 0
        'tree_canopy',      # 1
        'tree_trunk',       # 2
        'low_vegetation',   # 3
        'ground',           # 4
        'rock_obstacle',    # 5
    ]
    CLASS_COLORS_6 = [
        (0, 0, 0),          # background — black
        (0, 80, 0),         # tree_canopy — very dark green
        (30, 60, 120),      # tree_trunk — dark brown (BGR)
        (80, 200, 80),      # low_vegetation — light green
        (43, 90, 139),      # ground — brown (BGR)
        (128, 128, 128),    # rock_obstacle — gray
    ]

    def __init__(self):
        super().__init__('semantic_segmentation')

        # Default model path relative to project root
        default_model_path = os.path.join(PROJECT_ROOT, 'benchmark/models/real2sim/freiburg_semantic_fpn/model_final.pth')

        # Parameters
        self.declare_parameter('model_path', default_model_path)
        self.declare_parameter('device', 'cuda:0')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('publish_visualization', True)
        self.declare_parameter('overlay_alpha', 0.6)
        self.declare_parameter('num_classes', 4)

        model_path = self.get_parameter('model_path').value
        self.device = self.get_parameter('device').value
        image_topic = self.get_parameter('image_topic').value
        self.publish_viz = self.get_parameter('publish_visualization').value
        self.alpha = self.get_parameter('overlay_alpha').value
        num_classes = self.get_parameter('num_classes').value

        # Select class names and colors based on num_classes
        if num_classes == 6:
            self.CLASS_NAMES = self.CLASS_NAMES_6
            self.CLASS_COLORS = self.CLASS_COLORS_6
        else:
            self.CLASS_NAMES = self.CLASS_NAMES_4
            self.CLASS_COLORS = self.CLASS_COLORS_4

        self.bridge = CvBridge()
        self.frame_count = 0
        self.total_inference_time = 0.0

        if not DETECTRON2_AVAILABLE:
            self.get_logger().error("detectron2 not available!")
            return

        # Setup model
        self.get_logger().info(f"Loading Coarse Semantic FPN model from: {model_path}")
        self.cfg = self._setup_config(model_path)
        self.predictor = DefaultPredictor(self.cfg)
        self.get_logger().info(f"Model loaded on {self.device} ({len(self.CLASS_NAMES)} classes)")

        # Subscriber
        self.image_sub = self.create_subscription(
            Image, image_topic, self.image_callback, 10)

        # Publishers (same topics as original semantic_node for RViz compatibility)
        self.mask_pub = self.create_publisher(
            Image, '/semantic_segmentation/prediction', 10)

        self.detection_pub = self.create_publisher(
            String, '/semantic_segmentation/detections', 10)

        if self.publish_viz:
            self.viz_pub = self.create_publisher(
                Image, '/semantic_segmentation/visualization', 10)
            self.color_mask_pub = self.create_publisher(
                Image, '/semantic_segmentation/color_mask', 10)

        self.get_logger().info(f"Coarse Semantic Node initialized")
        self.get_logger().info(f"  Subscribing to: {image_topic}")
        self.get_logger().info(f"  Classes: {self.CLASS_NAMES}")

    def _setup_config(self, model_path: str):
        """Setup Detectron2 Semantic FPN config."""
        cfg = get_cfg()

        # Base config
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"
        ))

        # Override to semantic segmentation with 4 coarse classes
        cfg.MODEL.META_ARCHITECTURE = "SemanticSegmentor"
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = len(self.CLASS_NAMES)  # 4
        cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE = 255
        cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT = 1.0
        cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM = 128
        cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE = 4
        cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ["p2", "p3", "p4", "p5"]
        cfg.MODEL.SEM_SEG_HEAD.NORM = "GN"

        # Weights and device
        cfg.MODEL.WEIGHTS = model_path
        cfg.MODEL.DEVICE = self.device

        # Resolution matching training
        cfg.INPUT.MIN_SIZE_TEST = 896
        cfg.INPUT.MAX_SIZE_TEST = 1024

        return cfg

    def image_callback(self, msg: Image):
        """Process incoming image and publish semantic segmentation."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {e}")
            return

        # Run inference
        start_time = time.time()
        outputs = self.predictor(cv_image)
        inference_time = (time.time() - start_time) * 1000  # ms

        self.frame_count += 1
        self.total_inference_time += inference_time

        if self.frame_count == 1:
            self.get_logger().info(
                f"First frame received! Inference running. "
                f"Image size: {cv_image.shape[1]}x{cv_image.shape[0]}, "
                f"Inference: {inference_time:.0f}ms")

        # Get semantic prediction (H, W)
        sem_seg = outputs["sem_seg"].argmax(dim=0).cpu().numpy().astype(np.uint8)

        # Build color mask
        h, w = sem_seg.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        for cid in range(len(self.CLASS_NAMES)):
            mask = sem_seg == cid
            if np.any(mask):
                color_mask[mask] = self.CLASS_COLORS[cid]

        # Publish class ID mask (8-bit, values 0-3)
        mask_msg = self.bridge.cv2_to_imgmsg(sem_seg, encoding='mono8')
        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)

        # Publish per-class pixel counts as JSON
        detection_msg = String()
        class_pixels = {}
        total_pixels = sem_seg.size
        for cid in range(len(self.CLASS_NAMES)):
            count = int(np.sum(sem_seg == cid))
            if count > 0:
                class_pixels[self.CLASS_NAMES[cid]] = {
                    'pixels': count,
                    'percentage': round(count / total_pixels * 100, 2)
                }

        detection_msg.data = json.dumps({
            'timestamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'frame_id': msg.header.frame_id,
            'inference_time_ms': round(inference_time, 1),
            'fps': round(1000 / inference_time, 1) if inference_time > 0 else 0,
            'classes_detected': class_pixels,
        })
        self.detection_pub.publish(detection_msg)

        # Publish visualizations
        if self.publish_viz:
            # Overlay — blended with original image + legend
            viz = self._create_overlay(cv_image, sem_seg, color_mask)
            viz_msg = self.bridge.cv2_to_imgmsg(viz, encoding='bgr8')
            viz_msg.header = msg.header
            self.viz_pub.publish(viz_msg)

            # Pure color mask + legend
            pure_mask = self._create_pure_mask(sem_seg, color_mask)
            pure_msg = self.bridge.cv2_to_imgmsg(pure_mask, encoding='bgr8')
            pure_msg.header = msg.header
            self.color_mask_pub.publish(pure_msg)

        # Log periodically
        if self.frame_count % 30 == 0:
            avg_time = self.total_inference_time / self.frame_count
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            self.get_logger().info(
                f"Frame {self.frame_count}: {inference_time:.0f}ms "
                f"(avg: {avg_time:.0f}ms, {avg_fps:.1f} FPS)")

    def _create_overlay(self, image, sem_seg, color_mask):
        """Create colored semantic overlay on the original image."""
        h, w = sem_seg.shape
        if image.shape[:2] != (h, w):
            image = cv2.resize(image, (w, h))
        overlay = cv2.addWeighted(image, 1 - self.alpha, color_mask, self.alpha, 0)
        overlay = self._add_legend(overlay, sem_seg)
        return overlay

    def _create_pure_mask(self, sem_seg, color_mask):
        """Create pure solid color mask (Cityscapes style)."""
        pure = color_mask.copy()
        pure = self._add_legend(pure, sem_seg)
        return pure

    def _add_legend(self, image, sem_seg):
        """Add class legend to the visualization."""
        h, w = image.shape[:2]
        legend_x = w - 220
        legend_y = 10
        line_height = 22

        unique_classes = np.unique(sem_seg)

        for cid in unique_classes:
            if cid >= len(self.CLASS_NAMES):
                continue

            name = self.CLASS_NAMES[cid]
            color = self.CLASS_COLORS[cid]
            pct = np.sum(sem_seg == cid) / sem_seg.size * 100

            # Draw color box
            cv2.rectangle(image,
                (legend_x, legend_y),
                (legend_x + 15, legend_y + 15),
                color, -1)
            cv2.rectangle(image,
                (legend_x, legend_y),
                (legend_x + 15, legend_y + 15),
                (255, 255, 255), 1)

            # Draw text with background
            text = f"{name}: {pct:.1f}%"
            cv2.putText(image, text,
                (legend_x + 20, legend_y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(image, text,
                (legend_x + 20, legend_y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            legend_y += line_height

        return image


def main(args=None):
    rclpy.init(args=args)
    node = CoarseSemanticNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
