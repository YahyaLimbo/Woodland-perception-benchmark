#!/usr/bin/env python3
"""
Semantic Segmentation ROS2 Node for Isaac Sim (6-Class Model).

Runs Detectron2 Semantic FPN inference using the simplified 6-class taxonomy:
0: ground, 1: tree_canopy, 2: tree_trunk, 3: vegetation, 4: sky, 5: obstacle

Optimized for Sim-to-Real 3k models.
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


class SemanticSegmentation6ClassNode(Node):
    """ROS2 node for real-time semantic segmentation using a 6-class Semantic FPN."""

    # 6 classes matching the 3k model taxonomy
    CLASS_NAMES = [
        'sky',           # 0
        'tree_canopy',   # 1
        'tree_trunk',    # 2
        'vegetation',    # 3
        'ground',        # 4
        'obstacle',      # 5
    ]

    # BGR colors for visualization
    CLASS_COLORS = [
        (255, 127, 0),    # 0: sky - azure blue
        (0, 128, 0),      # 1: tree_canopy - green
        (19, 42, 69),     # 2: tree_trunk - dark brown
        (35, 142, 107),   # 3: vegetation - olive
        (19, 69, 139),    # 4: ground - saddle brown
        (128, 128, 128),  # 5: obstacle - gray
    ]

    def __init__(self):
        super().__init__('semantic_segmentation_6class')

        # Get project root
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
        default_model_path = os.path.join(project_root, 'models/IsaacSim/semantic_fpn_6class_v3_final.pth')

        # Parameters
        self.declare_parameter('model_path', default_model_path)
        self.declare_parameter('device', 'cuda:0')
        self.declare_parameter('image_topic', '/camera_raw')
        self.declare_parameter('publish_visualization', True)
        self.declare_parameter('overlay_alpha', 0.6)

        model_path = self.get_parameter('model_path').value
        self.device = self.get_parameter('device').value
        image_topic = self.get_parameter('image_topic').value
        self.publish_viz = self.get_parameter('publish_visualization').value
        self.alpha = self.get_parameter('overlay_alpha').value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.total_inference_time = 0.0

        if not DETECTRON2_AVAILABLE:
            self.get_logger().error("detectron2 not available!")
            return

        # Setup model
        self.get_logger().info(f"Loading 6-Class Model from: {model_path}")
        self.cfg = self._setup_config(model_path)
        self.predictor = DefaultPredictor(self.cfg)
        self.get_logger().info(f"Model loaded on {self.device}")

        # Subscriber (Best Effort)
        self.image_sub = self.create_subscription(
            Image, image_topic, self.image_callback, qos_profile_sensor_data)

        # Publishers
        self.mask_pub = self.create_publisher(
            Image, '/semantic_segmentation/prediction', 10)
        self.viz_pub = self.create_publisher(
            Image, '/semantic_segmentation/visualization', 10)

        self.get_logger().info(f"6-Class Semantic Node initialized")
        self.get_logger().info(f"  Subscribing to: {image_topic} (Best Effort)")

    def _setup_config(self, model_path: str):
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"))
        cfg.MODEL.META_ARCHITECTURE = "SemanticSegmentor"
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 6
        cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE = 255
        cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT = 1.0
        cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM = 128
        cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE = 4
        cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ["p2", "p3", "p4", "p5"]
        cfg.MODEL.SEM_SEG_HEAD.NORM = "GN"
        cfg.MODEL.WEIGHTS = model_path
        cfg.MODEL.DEVICE = self.device
        cfg.INPUT.MIN_SIZE_TEST = 896
        cfg.INPUT.MAX_SIZE_TEST = 1024
        return cfg

    def image_callback(self, msg: Image):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {e}")
            return

        start_time = time.time()
        outputs = self.predictor(cv_image)
        inference_time = (time.time() - start_time) * 1000

        self.frame_count += 1
        self.total_inference_time += inference_time

        sem_seg = outputs["sem_seg"].argmax(dim=0).cpu().numpy().astype(np.uint8)

        # Build color mask
        h, w = sem_seg.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        for cid in range(len(self.CLASS_NAMES)):
            mask = sem_seg == cid
            if np.any(mask):
                color_mask[mask] = self.CLASS_COLORS[cid]

        # Publish prediction
        mask_msg = self.bridge.cv2_to_imgmsg(sem_seg, encoding='mono8')
        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)

        # Publish visualization
        if self.publish_viz:
            if cv_image.shape[:2] != (h, w):
                cv_image = cv2.resize(cv_image, (w, h))
            viz = cv2.addWeighted(cv_image, 1 - self.alpha, color_mask, self.alpha, 0)
            viz = self._add_legend(viz, sem_seg)
            viz_msg = self.bridge.cv2_to_imgmsg(viz, encoding='bgr8')
            viz_msg.header = msg.header
            self.viz_pub.publish(viz_msg)

        if self.frame_count % 30 == 0:
            avg_time = self.total_inference_time / self.frame_count
            self.get_logger().info(f"Frame {self.frame_count}: {inference_time:.0f}ms (avg: {avg_time:.0f}ms)")

    def _add_legend(self, image, sem_seg):
        h, w = image.shape[:2]
        legend_x, legend_y = w - 180, 10
        unique_classes = np.unique(sem_seg)
        for cid in unique_classes:
            if cid >= len(self.CLASS_NAMES): continue
            name, color = self.CLASS_NAMES[cid], self.CLASS_COLORS[cid]
            pct = np.sum(sem_seg == cid) / sem_seg.size * 100
            cv2.rectangle(image, (legend_x, legend_y), (legend_x + 15, legend_y + 15), color, -1)
            cv2.rectangle(image, (legend_x, legend_y), (legend_x + 15, legend_y + 15), (255, 255, 255), 1)
            text = f"{name}: {pct:.1f}%"
            cv2.putText(image, text, (legend_x + 20, legend_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
            cv2.putText(image, text, (legend_x + 20, legend_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            legend_y += 20
        return image


def main(args=None):
    rclpy.init(args=args)
    node = SemanticSegmentation6ClassNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
