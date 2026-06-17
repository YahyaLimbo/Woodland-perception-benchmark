#!/usr/bin/env python3
"""
Data Collector Node for Plant Detection Training Pipeline.

Subscribes to RGB camera and semantic segmentation topics,
synchronizes them, and saves paired images for training.
Supports RGB-only mode when segmentation is not available.
Optionally collects depth images and IMU data for SLAM.
Includes duplicate frame filtering to skip near-identical images.
"""

import os
import csv
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
import message_filters
import cv2
import numpy as np
from datetime import datetime


class DataCollector(Node):
    def __init__(self):
        super().__init__('data_collector')

        # Declare parameters
        self.declare_parameter('output_dir', 'dataset')
        self.declare_parameter('capture_interval', 0.5)  # seconds
        self.declare_parameter('rgb_topic', '/camera/image_raw')
        self.declare_parameter('seg_topic', '/semantic_segmentation')
        self.declare_parameter('rgb_only', False)
        self.declare_parameter('max_images', 0)  # 0 = unlimited
        self.declare_parameter('save_depth', False)
        self.declare_parameter('depth_topic', '/depth_camera/image_raw')
        self.declare_parameter('save_imu', False)
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('similarity_threshold', 0.99)

        # Get parameters
        self.output_dir = self.get_parameter('output_dir').get_parameter_value().string_value
        self.capture_interval = self.get_parameter('capture_interval').get_parameter_value().double_value
        self.rgb_topic = self.get_parameter('rgb_topic').get_parameter_value().string_value
        self.seg_topic = self.get_parameter('seg_topic').get_parameter_value().string_value
        self.rgb_only = self.get_parameter('rgb_only').get_parameter_value().bool_value
        self.max_images = self.get_parameter('max_images').get_parameter_value().integer_value
        self.save_depth = self.get_parameter('save_depth').get_parameter_value().bool_value
        self.depth_topic = self.get_parameter('depth_topic').get_parameter_value().string_value
        self.save_imu = self.get_parameter('save_imu').get_parameter_value().bool_value
        self.imu_topic = self.get_parameter('imu_topic').get_parameter_value().string_value
        self.similarity_threshold = self.get_parameter('similarity_threshold').get_parameter_value().double_value

        # Create output directories
        self.rgb_dir = os.path.join(self.output_dir, 'rgb')
        self.seg_dir = os.path.join(self.output_dir, 'segmentation')
        os.makedirs(self.rgb_dir, exist_ok=True)
        if not self.rgb_only:
            os.makedirs(self.seg_dir, exist_ok=True)

        if self.save_depth:
            self.depth_dir = os.path.join(self.output_dir, 'depth')
            os.makedirs(self.depth_dir, exist_ok=True)
            self.latest_depth = None

        if self.save_imu:
            self.imu_dir = os.path.join(self.output_dir, 'imu')
            os.makedirs(self.imu_dir, exist_ok=True)
            self.imu_csv_path = os.path.join(self.imu_dir, 'imu_data.csv')
            self._init_imu_csv()

        # Initialize CV bridge
        self.bridge = CvBridge()

        # Image counter
        self.image_count = self._get_starting_count()
        self.last_capture_time = self.get_clock().now()

        # Duplicate frame detection - store histogram of last saved frame
        self.last_histogram = None
        self.skipped_duplicates = 0

        # Setup depth subscriber (independent, stores latest frame)
        if self.save_depth:
            self.depth_sub = self.create_subscription(
                Image, self.depth_topic, self.depth_callback, 10)
            self.get_logger().info(f'Depth collection enabled on {self.depth_topic}')

        # Setup IMU subscriber (independent, writes to CSV continuously)
        if self.save_imu:
            self.imu_sub = self.create_subscription(
                Imu, self.imu_topic, self.imu_callback, 50)
            self.get_logger().info(f'IMU collection enabled on {self.imu_topic}')

        if self.rgb_only:
            self.rgb_sub = self.create_subscription(
                Image, self.rgb_topic, self.rgb_callback, 10)
            self.get_logger().info('Running in RGB-only mode')
        else:
            self.rgb_sub = message_filters.Subscriber(self, Image, self.rgb_topic)
            self.seg_sub = message_filters.Subscriber(self, Image, self.seg_topic)
            self.sync = message_filters.ApproximateTimeSynchronizer(
                [self.rgb_sub, self.seg_sub],
                queue_size=10,
                slop=0.1
            )
            self.sync.registerCallback(self.sync_callback)
            self.get_logger().info('Running in synchronized RGB+Segmentation mode')

        target_str = f'/{self.max_images}' if self.max_images > 0 else ' (unlimited)'
        self.get_logger().info(f'Data collector initialized')
        self.get_logger().info(f'Output directory: {self.output_dir}')
        self.get_logger().info(f'Capture interval: {self.capture_interval}s')
        self.get_logger().info(f'Similarity threshold: {self.similarity_threshold}')
        self.get_logger().info(f'Target: {target_str}')
        self.get_logger().info(f'Starting from image: {self.image_count:06d}')

    def _get_starting_count(self):
        """Get the next image number based on existing files."""
        existing = []
        if os.path.exists(self.rgb_dir):
            for f in os.listdir(self.rgb_dir):
                if f.endswith('.png'):
                    try:
                        num = int(f.split('.')[0])
                        existing.append(num)
                    except ValueError:
                        pass
        return max(existing) + 1 if existing else 0

    def _init_imu_csv(self):
        """Initialize the IMU CSV file with headers."""
        if not os.path.exists(self.imu_csv_path):
            with open(self.imu_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp_sec', 'timestamp_nanosec',
                    'orientation_x', 'orientation_y', 'orientation_z', 'orientation_w',
                    'angular_vel_x', 'angular_vel_y', 'angular_vel_z',
                    'linear_acc_x', 'linear_acc_y', 'linear_acc_z'
                ])

    def _is_duplicate_frame(self, rgb_image):
        """Check if the current frame is too similar to the last saved frame.

        Uses histogram correlation to compare frames efficiently.
        Returns True if the frame should be skipped (too similar).
        """
        # Compute histogram for the current frame (use HSV for lighting robustness)
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if self.last_histogram is None:
            self.last_histogram = hist
            return False

        # Compare with last saved frame using correlation
        similarity = cv2.compareHist(self.last_histogram, hist, cv2.HISTCMP_CORREL)

        if similarity > self.similarity_threshold:
            self.skipped_duplicates += 1
            if self.skipped_duplicates % 20 == 0:
                self.get_logger().info(
                    f'Skipped {self.skipped_duplicates} duplicate frames so far '
                    f'(last similarity: {similarity:.3f})')
            return True

        self.last_histogram = hist
        return False

    def _check_target_reached(self):
        """Check if we've reached the target number of images."""
        if self.max_images > 0 and self.image_count >= self.max_images:
            self.get_logger().info(
                f'Target reached: {self.max_images} images collected. '
                f'Skipped {self.skipped_duplicates} duplicates. Stopping.')
            raise SystemExit(0)

    def _log_progress(self, filename):
        """Log progress with count."""
        if self.max_images > 0:
            pct = (self.image_count / self.max_images) * 100
            self.get_logger().info(
                f'[{self.image_count}/{self.max_images}] ({pct:.1f}%) Saved: {filename}')
        else:
            self.get_logger().info(f'[{self.image_count}] Saved: {filename}')

    def _save_depth_frame(self, filename):
        """Save the latest depth frame alongside the RGB image."""
        if not self.save_depth or self.latest_depth is None:
            return
        try:
            depth_path = os.path.join(self.depth_dir, filename)
            # Save as 16-bit PNG for depth precision
            if self.latest_depth.dtype == np.float32:
                # Convert float32 meters to uint16 millimeters
                depth_mm = (self.latest_depth * 1000).astype(np.uint16)
                cv2.imwrite(depth_path, depth_mm)
            else:
                cv2.imwrite(depth_path, self.latest_depth)
        except Exception as e:
            self.get_logger().warn(f'Failed to save depth: {e}')

    def depth_callback(self, msg):
        """Store latest depth frame."""
        try:
            if '32' in msg.encoding:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
            elif '16' in msg.encoding:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1')
            else:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f'Depth conversion error: {e}')

    def imu_callback(self, msg):
        """Append IMU data to CSV."""
        try:
            with open(self.imu_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    msg.header.stamp.sec,
                    msg.header.stamp.nanosec,
                    msg.orientation.x, msg.orientation.y,
                    msg.orientation.z, msg.orientation.w,
                    msg.angular_velocity.x, msg.angular_velocity.y,
                    msg.angular_velocity.z,
                    msg.linear_acceleration.x, msg.linear_acceleration.y,
                    msg.linear_acceleration.z,
                ])
        except Exception as e:
            self.get_logger().warn(f'IMU write error: {e}')

    def rgb_callback(self, msg):
        """Callback for RGB-only mode."""
        current_time = self.get_clock().now()
        elapsed = (current_time - self.last_capture_time).nanoseconds / 1e9

        if elapsed < self.capture_interval:
            return

        try:
            rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            # Check for duplicate frame
            if self._is_duplicate_frame(rgb_image):
                self.last_capture_time = current_time
                return

            filename = f'{self.image_count:06d}.png'
            rgb_path = os.path.join(self.rgb_dir, filename)
            cv2.imwrite(rgb_path, rgb_image)

            self._save_depth_frame(filename)

            self.image_count += 1
            self.last_capture_time = current_time
            self._log_progress(filename)
            self._check_target_reached()
        except SystemExit:
            raise
        except Exception as e:
            self.get_logger().error(f'Error saving image: {str(e)}')

    def sync_callback(self, rgb_msg, seg_msg):
        """Callback for synchronized RGB and segmentation images."""
        current_time = self.get_clock().now()
        elapsed = (current_time - self.last_capture_time).nanoseconds / 1e9

        if elapsed < self.capture_interval:
            return

        try:
            rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')

            # Check for duplicate frame
            if self._is_duplicate_frame(rgb_image):
                self.last_capture_time = current_time
                return

            if seg_msg.encoding == 'mono8':
                seg_image = self.bridge.imgmsg_to_cv2(seg_msg, desired_encoding='mono8')
            elif seg_msg.encoding == 'mono16':
                seg_image = self.bridge.imgmsg_to_cv2(seg_msg, desired_encoding='mono16')
            else:
                seg_image = self.bridge.imgmsg_to_cv2(seg_msg, desired_encoding='bgr8')
                seg_image = seg_image[:, :, 2]

            filename = f'{self.image_count:06d}.png'
            rgb_path = os.path.join(self.rgb_dir, filename)
            seg_path = os.path.join(self.seg_dir, filename)

            cv2.imwrite(rgb_path, rgb_image)
            cv2.imwrite(seg_path, seg_image)

            self._save_depth_frame(filename)

            self.image_count += 1
            self.last_capture_time = current_time
            self._log_progress(filename)
            self._check_target_reached()

        except SystemExit:
            raise
        except Exception as e:
            self.get_logger().error(f'Error saving images: {str(e)}')


def main(args=None):
    rclpy.init(args=args)
    node = DataCollector()

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        node.get_logger().info(
            f'Data collection stopped. Total images: {node.image_count}. '
            f'Duplicates skipped: {node.skipped_duplicates}')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
