#!/usr/bin/env python3
"""
Plant Detection Inference Node.

Loads a trained YOLOv8-seg model and performs real-time
plant detection and segmentation on camera images.
"""

import json
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not installed.")
    print("Install with: pip install ultralytics")
    exit(1)


# Class names mapping (must match training)
CLASS_NAMES = {
    0: 'ulex',
    1: 'tree_heather',
    2: 'eucalyptus_red_gum',
    3: 'eucalyptus_globulus',
    4: 'shrub',
    5: 'rocks',
    6: 'scots_pine',
    7: 'pinus_pinaster',
    8: 'lavender',
    9: 'stone_pine',
    10: 'ground',
}

# Colors for visualization (BGR format)
CLASS_COLORS = {
    0: (0, 255, 0),      # ulex - green
    1: (255, 0, 0),      # tree_heather - blue
    2: (0, 0, 255),      # eucalyptus_red_gum - red
    3: (255, 255, 0),    # eucalyptus_globulus - cyan
    4: (0, 255, 255),    # shrub - yellow
    5: (128, 128, 128),  # rocks - gray
    6: (0, 128, 0),      # scots_pine - dark green
    7: (128, 0, 0),      # pinus_pinaster - dark blue
    8: (255, 0, 255),    # lavender - magenta
    9: (0, 128, 128),    # stone_pine - dark yellow
    10: (19, 69, 139),   # ground - brown
}


import os

class PlantDetectionNode(Node):
    def __init__(self):
        super().__init__('plant_detection')

        # Get project root relative to this script (scripts/inference_node.py -> scripts/..)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        default_model_path = os.path.join(project_root, 'runs/detect/runs/detect/plant_detect_m_20260221_205222/weights/best.pt')

        # Declare parameters
        self.declare_parameter('model_path', default_model_path)
        self.declare_parameter('confidence_threshold', 0.25)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('device', '')  # Auto-select GPU/CPU
        self.declare_parameter('publish_visualization', True)
        self.declare_parameter('image_topic', '/camera_raw')

        # Get parameters
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.iou_threshold = self.get_parameter('iou_threshold').get_parameter_value().double_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        self.publish_viz = self.get_parameter('publish_visualization').get_parameter_value().bool_value
        image_topic = self.get_parameter('image_topic').get_parameter_value().string_value

        # Validate model path
        if not model_path:
            self.get_logger().error('No model path specified! Use --ros-args -p model_path:=/path/to/model.pt')
            raise ValueError('model_path parameter is required')

        # Load model
        self.get_logger().info(f'Loading model from: {model_path}')
        try:
            self.model = YOLO(model_path)
            if self.device:
                self.model.to(self.device)
            # Override class names and colors from the model itself
            global CLASS_NAMES, CLASS_COLORS
            if hasattr(self.model, 'names') and self.model.names:
                CLASS_NAMES = self.model.names
                self.get_logger().info(f'Using model class names: {CLASS_NAMES}')
                # Generate distinct colors for each class
                import colorsys
                n = len(CLASS_NAMES)
                CLASS_COLORS = {}
                for i in range(n):
                    hue = i / n
                    r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                    CLASS_COLORS[i] = (int(b * 255), int(g * 255), int(r * 255))  # BGR
            self.get_logger().info('Model loaded successfully')
        except Exception as e:
            self.get_logger().error(f'Failed to load model: {e}')
            raise

        # Initialize CV bridge
        self.bridge = CvBridge()

        # Publishers
        self.detection_pub = self.create_publisher(
            String, '/plant_detection/detections', 10
        )

        if self.publish_viz:
            self.viz_pub = self.create_publisher(
                Image, '/plant_detection/visualization', 10
            )

        # Subscriber — use BEST_EFFORT (sensor_data) for Isaac Sim
        from rclpy.qos import qos_profile_sensor_data
        self.image_sub = self.create_subscription(
            Image, image_topic, self.image_callback, qos_profile_sensor_data
        )

        # Statistics
        self.frame_count = 0
        self.total_inference_time = 0.0

        self.get_logger().info(f'Plant Detection Node initialized')
        self.get_logger().info(f'Subscribing to: {image_topic}')
        self.get_logger().info(f'Confidence threshold: {self.conf_threshold}')

    def image_callback(self, msg):
        """Process incoming camera images."""
        try:
            # Convert ROS image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            # Run inference
            import time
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
                    f'avg inference: {avg_time*1000:.1f}ms ({fps:.1f} FPS)'
                )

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
            # Bounding box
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

            # Add segmentation mask info if available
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
            return viz

        boxes = result.boxes
        masks = result.masks

        # Draw segmentation masks first (underneath boxes)
        if masks is not None:
            for i in range(len(masks)):
                mask = masks.data[i].cpu().numpy()
                class_id = int(boxes.cls[i].cpu().numpy())
                color = CLASS_COLORS.get(class_id, (255, 255, 255))

                # Resize mask to image size
                mask_resized = cv2.resize(mask, (viz.shape[1], viz.shape[0]))

                # Create colored overlay
                overlay = np.zeros_like(viz)
                overlay[mask_resized > 0.5] = color

                # Blend with original image
                viz = cv2.addWeighted(viz, 1.0, overlay, 0.3, 0)

                # Draw mask contours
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

            # Draw box
            cv2.rectangle(viz, (box[0], box[1]), (box[2], box[3]), color, 2)

            # Draw label background
            label = f'{class_name}: {confidence:.2f}'
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                viz,
                (box[0], box[1] - label_h - baseline - 5),
                (box[0] + label_w, box[1]),
                color, -1
            )

            # Draw label text
            cv2.putText(
                viz, label,
                (box[0], box[1] - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )

        # Add frame info
        cv2.putText(
            viz, f'Detections: {len(boxes)}',
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )

        return viz


def main(args=None):
    rclpy.init(args=args)

    try:
        node = PlantDetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
