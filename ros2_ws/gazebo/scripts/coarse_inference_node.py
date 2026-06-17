#!/usr/bin/env python3
"""
Coarse YOLO Detection ROS2 Node for Real2Sim testing in Gazebo.

Loads a YOLOv8 model trained on 3 coarse detection classes and performs
real-time detection on camera images from Gazebo simulation.

Designed for real-trained models (Freiburg / Goose) tested live in simulation.

3 detection classes: vegetation(0), ground(1), rock_obstacle(2)
(No background class — YOLO detection cannot bbox sky/void.)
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
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not installed.")
    print("Install with: pip install ultralytics")
    exit(1)


# 3 coarse detection classes (matching Real2Sim YOLO training)
CLASS_NAMES = {
    0: 'vegetation',
    1: 'ground',
    2: 'rock_obstacle',
}

# BGR colors for visualization
CLASS_COLORS = {
    0: (0, 128, 0),      # vegetation — green
    1: (43, 90, 139),     # ground — brown (BGR)
    2: (128, 128, 128),   # rock_obstacle — gray
}


class CoarseDetectionNode(Node):
    """ROS2 node for real-time coarse object detection using YOLOv8."""

    def __init__(self):
        super().__init__('plant_detection')

        # Default model path relative to project root
        default_model_path = os.path.join(PROJECT_ROOT, 'benchmark/models/real2sim/freiburg_yolo_20260307_021527/weights/best.pt')

        # Declare parameters
        self.declare_parameter('model_path', default_model_path)
        self.declare_parameter('confidence_threshold', 0.25)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('device', '')  # Auto-select GPU/CPU
        self.declare_parameter('publish_visualization', True)
        self.declare_parameter('image_topic', '/camera/image_raw')

        # Get parameters
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.iou_threshold = self.get_parameter('iou_threshold').get_parameter_value().double_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        self.publish_viz = self.get_parameter('publish_visualization').get_parameter_value().bool_value
        image_topic = self.get_parameter('image_topic').get_parameter_value().string_value

        # Validate model path
        if not model_path:
            self.get_logger().error('No model path specified!')
            raise ValueError('model_path parameter is required')

        # Load model
        self.get_logger().info(f'Loading coarse YOLO model from: {model_path}')
        try:
            self.model = YOLO(model_path)
            if self.device:
                self.model.to(self.device)
            self.get_logger().info('Model loaded successfully (3 coarse classes)')
        except Exception as e:
            self.get_logger().error(f'Failed to load model: {e}')
            raise

        # Initialize CV bridge
        self.bridge = CvBridge()

        # Publishers
        self.detection_pub = self.create_publisher(
            String, '/plant_detection/detections', 10)

        if self.publish_viz:
            self.viz_pub = self.create_publisher(
                Image, '/plant_detection/visualization', 10)

        # Subscriber
        self.image_sub = self.create_subscription(
            Image, image_topic, self.image_callback, 10)

        # Statistics
        self.frame_count = 0
        self.total_inference_time = 0.0

        self.get_logger().info(f'Coarse Detection Node initialized')
        self.get_logger().info(f'  Subscribing to: {image_topic}')
        self.get_logger().info(f'  Classes: {list(CLASS_NAMES.values())}')
        self.get_logger().info(f'  Confidence threshold: {self.conf_threshold}')

    def image_callback(self, msg):
        """Process incoming camera images."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            start_time = time.time()

            results = self.model.predict(
                cv_image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )

            inference_time = time.time() - start_time
            self.total_inference_time += inference_time
            self.frame_count += 1

            # Process results
            detections = self._process_results(results[0], cv_image.shape[:2])

            # Publish detections as JSON
            detection_msg = String()
            detection_msg.data = json.dumps({
                'timestamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                'frame_id': msg.header.frame_id,
                'inference_time_ms': inference_time * 1000,
                'detections': detections,
            })
            self.detection_pub.publish(detection_msg)

            # Publish visualization
            if self.publish_viz:
                viz_image = self._create_visualization(cv_image, results[0])
                viz_msg = self.bridge.cv2_to_imgmsg(viz_image, encoding='bgr8')
                viz_msg.header = msg.header
                self.viz_pub.publish(viz_msg)

            # Log performance periodically
            if self.frame_count % 100 == 0:
                avg_time = self.total_inference_time / self.frame_count
                fps = 1.0 / avg_time if avg_time > 0 else 0
                self.get_logger().info(
                    f'Processed {self.frame_count} frames, '
                    f'avg inference: {avg_time*1000:.1f}ms ({fps:.1f} FPS)')

        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def _process_results(self, result, img_shape):
        """Extract detection information from YOLO results."""
        detections = []
        h, w = img_shape

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes
        masks = result.masks

        for i in range(len(boxes)):
            box = boxes.xyxy[i].cpu().numpy()
            confidence = float(boxes.conf[i].cpu().numpy())
            class_id = int(boxes.cls[i].cpu().numpy())

            detection = {
                'class_id': class_id,
                'class_name': CLASS_NAMES.get(class_id, f'class_{class_id}'),
                'confidence': round(confidence, 3),
                'bbox': {
                    'x1': round(float(box[0]), 1),
                    'y1': round(float(box[1]), 1),
                    'x2': round(float(box[2]), 1),
                    'y2': round(float(box[3]), 1),
                },
                'bbox_normalized': {
                    'x1': round(float(box[0]) / w, 4),
                    'y1': round(float(box[1]) / h, 4),
                    'x2': round(float(box[2]) / w, 4),
                    'y2': round(float(box[3]) / h, 4),
                },
            }

            if masks is not None:
                mask = masks.data[i].cpu().numpy()
                detection['mask_area_pixels'] = int(np.sum(mask > 0.5))
                detection['mask_area_ratio'] = round(float(np.sum(mask > 0.5)) / (h * w), 4)

            detections.append(detection)

        return detections

    def _create_visualization(self, image, result):
        """Create visualization with bounding boxes and segmentation masks."""
        viz = image.copy()

        if result.boxes is None or len(result.boxes) == 0:
            # Still add info text even with no detections
            cv2.putText(viz, 'Detections: 0',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            return viz

        boxes = result.boxes
        masks = result.masks

        # Draw segmentation masks first (underneath boxes)
        if masks is not None:
            for i in range(len(masks)):
                mask = masks.data[i].cpu().numpy()
                class_id = int(boxes.cls[i].cpu().numpy())
                color = CLASS_COLORS.get(class_id, (255, 255, 255))

                mask_resized = cv2.resize(mask, (viz.shape[1], viz.shape[0]))

                overlay = np.zeros_like(viz)
                overlay[mask_resized > 0.5] = color
                viz = cv2.addWeighted(viz, 1.0, overlay, 0.3, 0)

                mask_uint8 = (mask_resized > 0.5).astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(viz, contours, -1, color, 2)

        # Draw bounding boxes and labels
        for i in range(len(boxes)):
            box = boxes.xyxy[i].cpu().numpy().astype(int)
            confidence = float(boxes.conf[i].cpu().numpy())
            class_id = int(boxes.cls[i].cpu().numpy())

            color = CLASS_COLORS.get(class_id, (255, 255, 255))
            class_name = CLASS_NAMES.get(class_id, f'class_{class_id}')

            cv2.rectangle(viz, (box[0], box[1]), (box[2], box[3]), color, 2)

            label = f'{class_name}: {confidence:.2f}'
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(viz,
                (box[0], box[1] - label_h - baseline - 5),
                (box[0] + label_w, box[1]),
                color, -1)
            cv2.putText(viz, label,
                (box[0], box[1] - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.putText(viz, f'Detections: {len(boxes)}',
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return viz


def main(args=None):
    rclpy.init(args=args)

    try:
        node = CoarseDetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
