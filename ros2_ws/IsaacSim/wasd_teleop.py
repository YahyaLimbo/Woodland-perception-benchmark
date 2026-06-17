#!/usr/bin/env python3
import sys, termios, tty, select
import rclpy
from geometry_msgs.msg import Twist

KEYS = {'w': (0.3, 0.0), 's': (-0.3, 0.0),
        'a': (0.0, 0.8),  'd': (0.0, -0.8),
        ' ': (0.0, 0.0)}

def getkey():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        r, _, _ = select.select([sys.stdin], [], [], 0.1)
        return sys.stdin.read(1) if r else ''
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

def main():
    rclpy.init()
    node = rclpy.create_node('wasd_teleop')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)
    print("WASD to drive, SPACE to stop, Ctrl+C to quit")
    try:
        while rclpy.ok():
            k = getkey()
            if k in KEYS:
                t = Twist()
                t.linear.x, t.angular.z = KEYS[k]
                pub.publish(t)
            elif k == '\x03':  # Ctrl+C
                break
    finally:
        pub.publish(Twist())  # stop
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
