#!/usr/bin/env python3
"""
Semantic Segmentation ROS2 Node for Isaac Sim.

Runs Detectron2 Semantic FPN inference on camera images and publishes:
- /semantic_segmentation/prediction (sensor_msgs/Image) — class ID mask (8-bit)
- /semantic_segmentation/visualization (sensor_msgs/Image) — colored overlay on original image
- /semantic_segmentation/color_mask (sensor_msgs/Image) — pure solid color mask (no original image)
- /semantic_segmentation/detections (std_msgs/String) — JSON with per-class pixel counts

12 classes (including background), matching Isaac Sim naming.
"""

import json
import time
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
from rclpy.qos import qos_profile_sensor_data

try:
    import torch
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    DETECTRON2_AVAILABLE = True
except ImportError:
    DETECTRON2_AVAILABLE = False
    print("WARNING: detectron2 not installed.")


class SemanticSegmentationNode(Node):
    """ROS2 node for real-time semantic segmentation using Semantic FPN."""

    # 12 classes including background
    CLASS_NAMES = [
        'background',           # 0
        'pinus_pinae',          # 1
        'pinus_pinaster',       # 2
        'scot_pine',            # 3
        'eucalyptus_globulus',  # 4
        'eucalyptus_redgum',    # 5
        'shrub',                # 6
        'lavander',             # 7
        'ulex',                 # 8
        'tree_heather',         # 9
        'rock',                 # 10
        'ground',               # 11
    ]

    # BGR colors for visualization (same as Gazebo semantic node)
    CLASS_COLORS = [
        (235, 206, 135),  # background - sky blue
        (0, 165, 255),    # pinus_pinae (stone pine) - orange
        (0, 180, 0),      # pinus_pinaster - green
        (180, 180, 180),  # scot_pine - grey
        (255, 100, 0),    # eucalyptus_globulus - blue
        (0, 0, 255),      # eucalyptus_redgum - red
        (35, 142, 107),   # shrub - olive
        (180, 0, 180),    # lavander - purple
        (0, 215, 255),    # ulex - yellow/gold
        (193, 182, 255),  # tree_heather - light pink
        (128, 128, 128),  # rock - gray
        (43, 90, 139),    # ground - brown
    ]

    def __init__(self):
        super().__init__('semantic_segmentation')

        # Get project root relative to this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
        default_model_path = os.path.join(project_root, 'models/IsaacSim/semantic_fpn_v2/model_final.pth')

        # Parameters — Isaac Sim defaults
        self.declare_parameter('model_path', default_model_path)
        self.declare_parameter('device', 'cuda:0')
        self.declare_parameter('image_topic', '/camera_raw')
        self.declare_parameter('publish_visualization', True)
        self.declare_parameter('overlay_alpha', 0.6)
        self.declare_parameter('fix_sky', True)
        self.declare_parameter('smooth_predictions', True)

        model_path = self.get_parameter('model_path').value
        self.device = self.get_parameter('device').value
        image_topic = self.get_parameter('image_topic').value
        self.publish_viz = self.get_parameter('publish_visualization').value
        self.alpha = self.get_parameter('overlay_alpha').value
        self.fix_sky = self.get_parameter('fix_sky').value
        self.smooth_predictions = self.get_parameter('smooth_predictions').value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.total_inference_time = 0.0

        if not DETECTRON2_AVAILABLE:
            self.get_logger().error("detectron2 not available!")
            return

        # Setup model
        self.get_logger().info(f"Loading Semantic FPN model from: {model_path}")
        self.cfg = self._setup_config(model_path)
        self.predictor = DefaultPredictor(self.cfg)
        self.get_logger().info(f"Model loaded on {self.device}")

        # Subscriber — use BEST_EFFORT (sensor_data) for high-bandwidth Isaac Sim camera feeds
        self.image_sub = self.create_subscription(
            Image, image_topic, self.image_callback, qos_profile_sensor_data)

        # Publishers
        self.mask_pub = self.create_publisher(
            Image, '/semantic_segmentation/prediction', 10)

        self.detection_pub = self.create_publisher(
            String, '/semantic_segmentation/detections', 10)

        if self.publish_viz:
            self.viz_pub = self.create_publisher(
                Image, '/semantic_segmentation/visualization', 10)
            self.color_mask_pub = self.create_publisher(
                Image, '/semantic_segmentation/color_mask', 10)

        self.get_logger().info(f"Semantic Segmentation Node initialized")
        self.get_logger().info(f"  Subscribing to: {image_topic} (Best Effort QoS)")
        self.get_logger().info(f"  Classes: {len(self.CLASS_NAMES)}")
        self.get_logger().info(f"  Post-processing: sky_fix={self.fix_sky}, smooth={self.smooth_predictions}")
        self.get_logger().info(f"  Publishing overlay:    /semantic_segmentation/visualization")

    def _setup_config(self, model_path: str):
        """Setup Detectron2 Semantic FPN config matching training."""
        cfg = get_cfg()

        # Base config
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"
        ))

        # Override to semantic segmentation
        cfg.MODEL.META_ARCHITECTURE = "SemanticSegmentor"
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = len(self.CLASS_NAMES)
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

        # Log first frame to confirm connectivity
        if self.frame_count == 1:
            self.get_logger().info(
                f"First frame received! Inference running. "
                f"Image size: {cv_image.shape[1]}x{cv_image.shape[0]}, "
                f"Inference: {inference_time:.0f}ms")

        # Get semantic prediction (H, W) tensor with class IDs
        sem_seg = outputs["sem_seg"].argmax(dim=0).cpu().numpy().astype(np.uint8)

        # Post-process: fix sky misclassification
        if self.fix_sky:
            sem_seg = self._fix_sky(cv_image, sem_seg)

        # Post-process: smooth predictions
        if self.smooth_predictions:
            sem_seg = self._smooth_predictions(sem_seg)

        # Build color mask once — reused for both overlay and pure mask
        h, w = sem_seg.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        for cid in range(len(self.CLASS_NAMES)):
            mask = sem_seg == cid
            if np.any(mask):
                color_mask[mask] = self.CLASS_COLORS[cid]

        # Publish class ID mask (8-bit, values 0-11)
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
            # 1) Overlay — blended with original image + legend
            viz = self._create_overlay(cv_image, sem_seg, color_mask)
            viz_msg = self.bridge.cv2_to_imgmsg(viz, encoding='bgr8')
            viz_msg.header = msg.header
            self.viz_pub.publish(viz_msg)

            # 2) Pure color mask — solid colors only, like Cityscapes style + legend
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

    def _smooth_predictions(self, sem_seg, kernel_size=11):
        """Smooth noisy predictions using local majority vote (mode filter)."""
        from scipy.ndimage import uniform_filter
        h, w = sem_seg.shape
        num_classes = len(self.CLASS_NAMES)
        vote_map = np.zeros((num_classes, h, w), dtype=np.float32)

        for cid in range(num_classes):
            binary = (sem_seg == cid).astype(np.float32)
            vote_map[cid] = uniform_filter(binary, size=kernel_size, mode='nearest')

        smoothed = np.argmax(vote_map, axis=0).astype(np.uint8)
        return smoothed

    def _fix_sky(self, image, sem_seg):
        """Reclassify sky pixels that the model mis-labels."""
        h, w = sem_seg.shape
        if image.shape[:2] != (h, w):
            img_resized = cv2.resize(image, (w, h))
        else:
            img_resized = image

        hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

        upper_limit = int(h * 0.70)
        bright = hsv[:upper_limit, :, 2] > 110
        low_sat = hsv[:upper_limit, :, 1] < 110
        not_bg = sem_seg[:upper_limit, :] != 0
        not_ground = sem_seg[:upper_limit, :] != 11
        sky_fix = bright & low_sat & not_bg & not_ground
        sem_seg[:upper_limit, :][sky_fix] = 0

        bright_full = hsv[:, :, 2] > 140
        low_sat_full = hsv[:, :, 1] < 80
        not_bg_full = sem_seg != 0
        not_ground_full = sem_seg != 11
        canopy_gap_fix = bright_full & low_sat_full & not_bg_full & not_ground_full
        sem_seg[canopy_gap_fix] = 0

        return sem_seg

    def _create_overlay(self, image, sem_seg, color_mask):
        """Create colored semantic segmentation overlay."""
        h, w = sem_seg.shape
        if image.shape[:2] != (h, w):
            image = cv2.resize(image, (w, h))
        overlay = cv2.addWeighted(image, 1 - self.alpha, color_mask, self.alpha, 0)
        return self._add_legend(overlay, sem_seg)

    def _create_pure_mask(self, sem_seg, color_mask):
        """Create pure solid color mask."""
        pure = color_mask.copy()
        return self._add_legend(pure, sem_seg)

    def _add_legend(self, image, sem_seg):
        """Add class legend to the visualization."""
        h, w = image.shape[:2]
        legend_x, legend_y = w - 220, 10
        unique_classes = np.unique(sem_seg)
        for cid in unique_classes:
            if cid >= len(self.CLASS_NAMES): continue
            name, color = self.CLASS_NAMES[cid], self.CLASS_COLORS[cid]
            pct = np.sum(sem_seg == cid) / sem_seg.size * 100
            cv2.rectangle(image, (legend_x, legend_y), (legend_x + 15, legend_y + 15), color, -1)
            cv2.rectangle(image, (legend_x, legend_y), (legend_x + 15, legend_y + 15), (255, 255, 255), 1)
            text = f"{name}: {pct:.1f}%"
            cv2.putText(image, text, (legend_x + 20, legend_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(image, text, (legend_x + 20, legend_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            legend_y += 22
        return image


def main(args=None):
    rclpy.init(args=args)
    node = SemanticSegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
