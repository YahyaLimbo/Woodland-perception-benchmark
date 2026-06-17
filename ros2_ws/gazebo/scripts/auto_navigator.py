#!/usr/bin/env python3
"""
Auto Navigator Node for Data Collection.

Provides autonomous navigation for diverse training data collection.
Supports random walk with obstacle avoidance, waypoint following,
and coverage sweep modes. Includes stuck detection with recovery.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
import random
import math
import time


class AutoNavigator(Node):
    def __init__(self):
        super().__init__('auto_navigator')

        # Declare parameters (use_sim_time is handled automatically by ROS2)
        self.declare_parameter('mode', 'random')  # 'random', 'waypoint', or 'coverage'
        self.declare_parameter('linear_speed', 0.5)
        self.declare_parameter('angular_speed', 0.8)
        self.declare_parameter('obstacle_distance', 1.5)
        self.declare_parameter('loop_waypoints', True)

        # Get parameters
        self.mode = self.get_parameter('mode').get_parameter_value().string_value
        self.linear_speed = self.get_parameter('linear_speed').get_parameter_value().double_value
        self.angular_speed = self.get_parameter('angular_speed').get_parameter_value().double_value
        self.obstacle_distance = self.get_parameter('obstacle_distance').get_parameter_value().double_value
        self.loop_waypoints = self.get_parameter('loop_waypoints').get_parameter_value().bool_value

        # Publisher
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Subscribers
        self.lidar_sub = self.create_subscription(
            LaserScan, '/lidar', self.lidar_callback, 10)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)

        # Rate limiting for odom-driven control loop (wall clock)
        self._last_control_time = time.monotonic()
        self._control_interval = 0.1  # 10Hz

        # State variables
        self.obstacle_detected = False
        self.obstacle_direction = 0  # -1 left, 0 center, 1 right
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.navigation_done = False

        # Random walk state
        self.random_turn_time = 0.0
        self.turning = False
        self.turn_direction = 1

        # Stuck detection (uses wall clock to avoid sim time issues)
        self.stuck_check_x = 0.0
        self.stuck_check_y = 0.0
        self.stuck_check_wall_time = time.monotonic()
        self.stuck_threshold = 0.2  # meters - if moved less than this, we're stuck
        self.stuck_check_interval = 5.0  # seconds between stuck checks
        self.odom_received = False  # don't check stuck until we have odom
        self.recovering = False
        self.recovery_phase = 0  # 0=reverse, 1=turn
        self.recovery_timer = 0.0
        self.stuck_count = 0

        # CLASS-BALANCED waypoints: orbit rare assets from multiple angles
        # Priority: lavender(10) > ulex(2) > tree_heather(3) > scots_pine(8) > rocks(7)
        # 3 orbit points per rare asset, 1 per moderate asset
        if self.mode == 'coverage':
            self.waypoints = self._generate_coverage_waypoints()
        else:
            self.waypoints = self._generate_balanced_waypoints()

        self.current_waypoint_idx = 0
        self.waypoint_tolerance = 1.5

        # No timer - control loop is driven by odom_callback to avoid
        # use_sim_time timer issues in ROS2 Jazzy

        self.get_logger().info(f'Auto navigator initialized in {self.mode} mode')
        self.get_logger().info(f'Total waypoints: {len(self.waypoints)}')

    def _orbit_points(self, cx, cy, radius=3.0, n=3):
        """Generate n waypoints orbiting around (cx, cy) at given radius."""
        points = []
        for i in range(n):
            angle = (2 * math.pi * i) / n + random.uniform(-0.3, 0.3)
            px = cx + radius * math.cos(angle)
            py = cy + radius * math.sin(angle)
            points.append([round(px, 1), round(py, 1)])
        return points

    def _generate_balanced_waypoints(self):
        """Generate waypoints for weak-only world (woodland_rare.sdf).

        Final round — only the 2 weakest classes:
        - Lavender (label 10): 3 orbits — 5.16% (weakest)
        - Ulex (label 2): 3 orbits — 6.75%
        """
        waypoints = []

        # ===== CRITICAL: Lavender (label 10) — 5.16% — 95 instances =====
        lavender_positions = [
            # Original 45
            (24.4, 3.8), (-4.1, -18.1), (15.4, 9.1), (5.7, -18.5),
            (-8.6, 12.3), (5.6, 32.9), (62.4, -29.7), (6.4, 15.2),
            (4.3, -25.1), (69.2, 7.8), (27.5, 23.8), (57.7, -20.7),
            (-6.3, -2.7), (23.1, 0.0), (50.6, 15.5),
            (48.7, -21.4), (19.1, -14.9), (39.5, -34.5), (17.2, -18.8),
            (67.9, -22.9), (56.3, 9.7), (73.5, 35.8), (41.7, -27.5),
            (-12.9, 0.5), (58.8, -28.9), (23.3, -28.5), (12.9, -34.6),
            (63.7, -25.1), (53.0, -32.4), (21.4, -22.2), (1.1, -16.4),
            (53.4, -16.2), (18.0, 19.5), (33.5, 35.4), (29.0, -3.4),
            (40.2, -18.7), (66.2, -7.0), (-1.3, 14.5), (61.5, -9.6),
            (2.9, -25.7), (-5.3, -15.4), (0.5, -2.3), (-4.5, 9.0),
            (21.3, 15.1), (11.0, -13.9),
            # 50 new
            (69.5, -32.7), (73.5, -31.3), (71.6, -26.9),
            (7.0, 18.2), (11.6, 22.4), (-5.9, -27.7), (75.1, -7.2),
            (6.5, 5.0), (8.1, 2.3), (12.3, 1.0), (-2.8, 4.1),
            (18.5, 1.7), (61.9, -36.6), (31.0, -28.3), (44.3, -37.8),
            (63.8, -15.2), (30.1, -21.6), (67.1, 30.3), (11.9, 12.9),
            (39.8, -23.5), (53.6, 5.5), (-14.9, -10.7), (-13.2, 34.7),
            (64.1, 27.4), (42.5, -33.1), (9.8, -18.3), (51.3, 15.8),
            (65.3, -28.5), (22.9, -32.8), (4.7, 2.9), (-12.6, -20.1),
            (43.5, 5.9), (4.8, 9.2), (57.8, -34.5), (0.0, 0.0),
            (7.3, -0.8), (19.0, -13.1), (16.2, 20.7), (65.5, 31.9),
            (40.3, -4.7), (12.3, 37.5), (66.1, 16.4), (62.6, -24.7),
            (50.2, 33.4), (-12.8, 13.0), (16.4, 8.9), (-3.0, 14.6),
            (56.4, 25.6), (37.3, -29.6), (61.0, 16.6),
        ]
        for x, y in lavender_positions:
            waypoints.extend(self._orbit_points(x, y, radius=3.0, n=3))

        # ===== CRITICAL: Ulex (label 2) — 6.75% — 85 instances =====
        ulex_positions = [
            # Original 45
            (7.5, 34.2), (24.9, 29.6), (34.5, -31.2), (74.9, 27.7),
            (72.2, 34.5), (60.0, -22.5), (28.7, -19.0), (21.1, -30.6),
            (19.1, 35.9), (8.9, 23.8), (26.0, -3.3), (71.2, 33.0),
            (35.0, 18.9), (-1.1, -12.7), (72.2, 8.4),
            (6.7, -7.2), (18.5, -8.6), (21.5, 3.2), (26.1, 10.5),
            (35.5, 13.6), (44.6, 7.2), (30.6, -1.7), (1.6, 18.4),
            (-0.8, 22.2), (-12.2, 18.9), (-7.1, 9.2), (70.3, -0.9),
            (73.3, 4.8), (62.8, -0.7), (47.6, 34.2), (-3.2, 29.8),
            (39.0, 21.0), (39.7, -4.4), (-6.3, -24.2), (0.7, -21.7),
            (56.8, 27.7), (1.7, -29.6), (10.9, 8.9), (5.4, 0.7),
            (17.4, -10.9), (49.9, -5.1), (25.0, -11.6), (43.9, 14.0),
            (13.0, 30.6), (49.9, -18.6),
            # 40 new
            (67.3, -29.5), (47.6, 34.2), (-3.2, 29.8), (39.0, 21.0),
            (61.3, 10.3), (33.3, 35.5), (19.1, 6.4), (48.4, -31.6),
            (5.5, -13.3), (-7.8, -17.5), (-5.9, -14.2), (42.2, -7.6),
            (18.3, -19.3), (9.0, 35.2), (43.3, 10.7), (0.4, 19.7),
            (-0.3, -6.5), (74.1, 13.0), (35.1, 16.3), (60.9, 23.2),
            (5.6, -32.6), (13.4, -14.9), (4.0, 35.7), (63.9, -11.4),
            (44.0, -5.3), (67.3, -0.6), (35.5, -15.3),
            (12.7, -30.7), (64.6, 34.0), (-7.3, 1.4), (-8.8, 22.0),
            (53.9, -25.4), (27.8, 6.2), (11.3, 4.0), (11.5, -8.5),
            (5.8, -3.5), (57.5, 17.4), (15.6, -23.3), (71.1, -9.8),
            (-6.7, -27.7),
        ]
        for x, y in ulex_positions:
            waypoints.extend(self._orbit_points(x, y, radius=3.0, n=3))

        # Shuffle to avoid predictable patterns and mix classes
        random.shuffle(waypoints)

        self.get_logger().info(
            f'Generated {len(waypoints)} weak-class waypoints: '
            f'lavender={len(lavender_positions)*3}, '
            f'ulex={len(ulex_positions)*3}'
        )
        return waypoints

    def _generate_coverage_waypoints(self):
        """Generate a lawnmower sweep pattern covering the entire map."""
        waypoints = []
        x_min, x_max = -15.0, 78.0
        y_min, y_max = -40.0, 40.0
        step = 8.0  # meters between sweep lines
        y = y_min
        forward = True
        while y <= y_max:
            if forward:
                waypoints.append([x_min, y])
                waypoints.append([x_max, y])
            else:
                waypoints.append([x_max, y])
                waypoints.append([x_min, y])
            forward = not forward
            y += step
        return waypoints

    def lidar_callback(self, msg):
        """Process LIDAR data for obstacle detection."""
        if len(msg.ranges) == 0:
            return

        num_ranges = len(msg.ranges)
        third = num_ranges // 3

        left_ranges = [r for r in msg.ranges[:third] if r > msg.range_min and r < msg.range_max]
        center_ranges = [r for r in msg.ranges[third:2*third] if r > msg.range_min and r < msg.range_max]
        right_ranges = [r for r in msg.ranges[2*third:] if r > msg.range_min and r < msg.range_max]

        left_min = min(left_ranges) if left_ranges else float('inf')
        center_min = min(center_ranges) if center_ranges else float('inf')
        right_min = min(right_ranges) if right_ranges else float('inf')

        if center_min < self.obstacle_distance:
            self.obstacle_detected = True
            if left_min < right_min:
                self.obstacle_direction = 1  # Turn right
            else:
                self.obstacle_direction = -1  # Turn left
        elif left_min < self.obstacle_distance * 0.7:
            self.obstacle_detected = True
            self.obstacle_direction = 1
        elif right_min < self.obstacle_distance * 0.7:
            self.obstacle_detected = True
            self.obstacle_direction = -1
        else:
            self.obstacle_detected = False
            self.obstacle_direction = 0

    def odom_callback(self, msg):
        """Update current position from odometry and drive control loop."""
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

        # Initialize stuck detection on first odom message
        if not self.odom_received:
            self.odom_received = True
            self.stuck_check_x = self.current_x
            self.stuck_check_y = self.current_y
            self.stuck_check_wall_time = time.monotonic()
            self.get_logger().info(
                f'First odom received at ({self.current_x:.1f}, {self.current_y:.1f}). Starting navigation.')

        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)

        # Rate-limited control loop driven by odom (wall clock)
        now = time.monotonic()
        if now - self._last_control_time >= self._control_interval:
            self._last_control_time = now
            self.control_loop()

    def _check_stuck(self):
        """Check if the robot is stuck and initiate recovery if needed."""
        if not self.odom_received:
            return

        now = time.monotonic()
        elapsed = now - self.stuck_check_wall_time

        if elapsed < self.stuck_check_interval:
            return

        dx = self.current_x - self.stuck_check_x
        dy = self.current_y - self.stuck_check_y
        distance_moved = math.sqrt(dx * dx + dy * dy)

        if distance_moved < self.stuck_threshold:
            self.stuck_count += 1
            self.get_logger().warn(
                f'Stuck detected! Moved only {distance_moved:.2f}m in {elapsed:.1f}s '
                f'(count: {self.stuck_count}). Initiating recovery.')
            self.recovering = True
            self.recovery_phase = 0
            self.recovery_timer = 0.0
        else:
            self.stuck_count = 0

        # Update check position and time
        self.stuck_check_x = self.current_x
        self.stuck_check_y = self.current_y
        self.stuck_check_wall_time = now

    def _recovery_behavior(self):
        """Execute recovery: reverse, then turn randomly."""
        twist = Twist()
        self.recovery_timer += 0.1

        if self.recovery_phase == 0:
            # Phase 0: Reverse for 1.5 seconds
            twist.linear.x = -self.linear_speed
            twist.angular.z = 0.0
            if self.recovery_timer > 1.5:
                self.recovery_phase = 1
                self.recovery_timer = 0.0
                self.turn_direction = random.choice([-1, 1])
        elif self.recovery_phase == 1:
            # Phase 1: Turn randomly for 1.5-3 seconds (more if repeatedly stuck)
            turn_duration = 1.5 + (self.stuck_count * 0.5)
            turn_duration = min(turn_duration, 4.0)
            twist.linear.x = 0.0
            twist.angular.z = self.angular_speed * self.turn_direction * 1.5
            if self.recovery_timer > turn_duration:
                self.recovering = False
                self.recovery_phase = 0
                self.recovery_timer = 0.0
                self.get_logger().info('Recovery complete, resuming navigation.')

        self.cmd_vel_pub.publish(twist)

    def control_loop(self):
        """Main control loop - runs at 10Hz."""
        if self.navigation_done:
            return

        # Check if stuck (unless already recovering)
        if not self.recovering:
            self._check_stuck()

        # Execute recovery if stuck
        if self.recovering:
            self._recovery_behavior()
            return

        if self.mode == 'random':
            self.random_walk()
        else:
            self.waypoint_navigation()

    def random_walk(self):
        """Random walk with obstacle avoidance and speed variation."""
        twist = Twist()

        if self.obstacle_detected:
            # Slow down and steer around obstacle (don't stop completely)
            twist.linear.x = self.linear_speed * 0.3
            twist.angular.z = self.angular_speed * self.obstacle_direction * 1.2
            self.turning = True
            self.random_turn_time = 0.0
        elif self.turning:
            self.random_turn_time += 0.1
            if self.random_turn_time > random.uniform(0.3, 0.8):
                self.turning = False
            # Keep moving forward while turning
            twist.linear.x = self.linear_speed * 0.5
            twist.angular.z = self.angular_speed * self.turn_direction
        else:
            if random.random() < 0.01:
                self.turning = True
                self.turn_direction = random.choice([-1, 1])
                self.random_turn_time = 0.0

            # Vary speed slightly for data diversity
            twist.linear.x = self.linear_speed * random.uniform(0.8, 1.3)
            twist.angular.z = random.uniform(-0.15, 0.15)

        self.cmd_vel_pub.publish(twist)

    def waypoint_navigation(self):
        """Navigate through predefined waypoints."""
        if not self.waypoints:
            return

        twist = Twist()
        target = self.waypoints[self.current_waypoint_idx]

        dx = target[0] - self.current_x
        dy = target[1] - self.current_y
        distance = math.sqrt(dx * dx + dy * dy)
        target_angle = math.atan2(dy, dx)

        if distance < self.waypoint_tolerance:
            next_idx = self.current_waypoint_idx + 1
            if next_idx >= len(self.waypoints):
                if self.loop_waypoints:
                    next_idx = 0
                    self.get_logger().info('Completed waypoint circuit, looping...')
                else:
                    self.get_logger().info('All waypoints reached. Navigation complete.')
                    self.stop()
                    self.navigation_done = True
                    return
            self.current_waypoint_idx = next_idx
            self.get_logger().info(
                f'Waypoint {self.current_waypoint_idx}/{len(self.waypoints)}: '
                f'{self.waypoints[self.current_waypoint_idx]}')
            return

        angle_error = target_angle - self.current_yaw
        while angle_error > math.pi:
            angle_error -= 2 * math.pi
        while angle_error < -math.pi:
            angle_error += 2 * math.pi

        if self.obstacle_detected:
            # Slow down and steer around obstacle (don't stop)
            twist.linear.x = self.linear_speed * 0.2
            twist.angular.z = self.angular_speed * self.obstacle_direction * 1.2
        else:
            if abs(angle_error) > 0.3:
                twist.linear.x = self.linear_speed * 0.3
                twist.angular.z = self.angular_speed * (1 if angle_error > 0 else -1)
            else:
                twist.linear.x = self.linear_speed
                twist.angular.z = angle_error * 2.0

        self.cmd_vel_pub.publish(twist)

    def stop(self):
        """Stop the robot."""
        twist = Twist()
        self.cmd_vel_pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = AutoNavigator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Navigation stopped')
        node.stop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
