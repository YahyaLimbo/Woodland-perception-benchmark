#!/usr/bin/env python3
"""
Gazebo Benchmark ROS 2 Node — Semantic Segmentation (Detectron2)

Captures system performance + simulation metrics while Semantic FPN inference runs.

Subscribes to:
    /clock                                  - Simulation time → RTF calculation
    /semantic_segmentation/detections       - Detectron2 inference times & class pixel counts

Logs to CSV:
    CPU, RAM, GPU, RTF, semantic inference time, FPS, classes detected, pixel coverage

Usage:
    # Terminal 1 (Docker): Launch Gazebo
    docker exec -it gazebo_jazzy ./run_simulation2.sh

    # Terminal 2 (Host): Launch semantic segmentation
    ./run_semantic_inference.sh

    # Terminal 3 (Host): Start benchmark
    python3 scripts/benchmark_gazebo_semantic_node.py \\
        --name gazebo_woodland_semantic --duration 60
"""

import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

import psutil
import subprocess
import csv
import time
import json
import argparse
import os
from datetime import datetime

# Get project root (scripts/ is one level deep)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


class GazeboSemanticBenchmarkNode(Node):
    def __init__(self, args):
        super().__init__("gazebo_semantic_benchmark_logger")

        self.test_name = args.name
        self.duration = args.duration
        self.interval = args.interval
        self.output_dir = args.output_dir

        os.makedirs(self.output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(self.output_dir, f"{self.test_name}_{timestamp}.csv")

        self.fieldnames = [
            "elapsed_s",
            "timestamp",
            # System
            "cpu_total_percent",
            "cpu_per_core_max_percent",
            "ram_used_mb",
            "ram_total_mb",
            "ram_percent",
            # GPU
            "gpu_util_percent",
            "gpu_mem_used_mb",
            "gpu_mem_total_mb",
            "gpu_temp_c",
            "gpu_power_w",
            # Simulation
            "rtf",
            "sim_time_s",
            # Semantic segmentation inference
            "semantic_inference_ms",
            "semantic_fps",
            "semantic_classes_detected",
            "semantic_frames_total",
        ]

        # Clock tracking for RTF
        self.sim_time_s = 0.0
        self.prev_sim_time_s = 0.0
        self.clock_received = False

        # Semantic tracking
        self.semantic_inference_ms = 0.0
        self.semantic_fps = 0.0
        self.semantic_classes_detected = 0
        self.semantic_frames_total = 0
        self.semantic_received = False

        # Subscribe to /clock
        self.clock_sub = self.create_subscription(
            Clock, "/clock", self.clock_callback, 10
        )

        # Subscribe to semantic segmentation detections
        self.det_sub = self.create_subscription(
            String, "/semantic_segmentation/detections", self.detection_callback, 10
        )

        # Open CSV
        self.csvfile = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(self.csvfile, fieldnames=self.fieldnames)
        self.writer.writeheader()

        # Initialize
        psutil.cpu_percent(percpu=True)
        self.start_time = time.time()
        self.prev_wall_time = time.time()
        self.sample_count = 0

        # Timer for periodic logging
        self.timer = self.create_timer(self.interval, self.log_sample)

        self.get_logger().info("=" * 60)
        self.get_logger().info(f"  GAZEBO SEMANTIC BENCHMARK (ROS 2 Node)")
        self.get_logger().info(f"  Test: {self.test_name}")
        self.get_logger().info(f"  Duration: {'until Ctrl+C' if self.duration == 0 else f'{self.duration}s'}")
        self.get_logger().info(f"  Output: {self.csv_path}")
        self.get_logger().info(f"  RTF source: /clock")
        self.get_logger().info(f"  Semantic source: /semantic_segmentation/detections")
        self.get_logger().info("=" * 60)

    def clock_callback(self, msg):
        self.sim_time_s = msg.clock.sec + msg.clock.nanosec * 1e-9
        if not self.clock_received:
            self.clock_received = True
            self.get_logger().info(f"  /clock received! Sim time: {self.sim_time_s:.3f}s")

    def detection_callback(self, msg):
        try:
            data = json.loads(msg.data)
            self.semantic_inference_ms = data.get("inference_time_ms", 0.0)
            self.semantic_fps = data.get("fps", 0.0)
            self.semantic_classes_detected = len(data.get("classes_detected", {}))
            self.semantic_frames_total += 1
            if not self.semantic_received:
                self.semantic_received = True
                self.get_logger().info(
                    f"  Semantic detections received! "
                    f"Inference: {self.semantic_inference_ms:.1f}ms, "
                    f"FPS: {self.semantic_fps:.1f}, "
                    f"Classes: {self.semantic_classes_detected}"
                )
        except json.JSONDecodeError:
            pass

    def get_gpu_stats(self):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                parts = [p.strip() for p in result.stdout.strip().split(",")]
                return {
                    "gpu_util_percent": float(parts[0]),
                    "gpu_mem_used_mb": float(parts[1]),
                    "gpu_mem_total_mb": float(parts[2]),
                    "gpu_temp_c": float(parts[3]),
                    "gpu_power_w": float(parts[4]),
                }
        except Exception:
            pass
        return {
            "gpu_util_percent": -1,
            "gpu_mem_used_mb": -1,
            "gpu_mem_total_mb": -1,
            "gpu_temp_c": -1,
            "gpu_power_w": -1,
        }

    def log_sample(self):
        elapsed = time.time() - self.start_time

        if self.duration > 0 and elapsed >= self.duration:
            self.finish()
            return

        current_wall_time = time.time()
        wall_dt = current_wall_time - self.prev_wall_time

        # CPU
        per_core = psutil.cpu_percent(percpu=True)
        cpu_total = sum(per_core) / len(per_core)
        cpu_max_core = max(per_core)

        # RAM
        ram = psutil.virtual_memory()

        # GPU
        gpu = self.get_gpu_stats()

        # RTF from /clock
        sim_dt = self.sim_time_s - self.prev_sim_time_s
        if wall_dt > 0 and sim_dt > 0:
            rtf = sim_dt / wall_dt
        else:
            rtf = 0.0

        self.prev_sim_time_s = self.sim_time_s
        self.prev_wall_time = current_wall_time

        row = {
            "elapsed_s": round(elapsed, 2),
            "timestamp": datetime.now().isoformat(),
            "cpu_total_percent": round(cpu_total, 1),
            "cpu_per_core_max_percent": round(cpu_max_core, 1),
            "ram_used_mb": round(ram.used / (1024 * 1024), 1),
            "ram_total_mb": round(ram.total / (1024 * 1024), 1),
            "ram_percent": round(ram.percent, 1),
            "gpu_util_percent": gpu["gpu_util_percent"],
            "gpu_mem_used_mb": gpu["gpu_mem_used_mb"],
            "gpu_mem_total_mb": gpu["gpu_mem_total_mb"],
            "gpu_temp_c": gpu["gpu_temp_c"],
            "gpu_power_w": gpu["gpu_power_w"],
            "rtf": round(rtf, 4),
            "sim_time_s": round(self.sim_time_s, 3),
            "semantic_inference_ms": round(self.semantic_inference_ms, 2),
            "semantic_fps": round(self.semantic_fps, 2),
            "semantic_classes_detected": self.semantic_classes_detected,
            "semantic_frames_total": self.semantic_frames_total,
        }

        self.writer.writerow(row)
        self.csvfile.flush()
        self.sample_count += 1

        clk = "ok" if self.clock_received else "waiting"
        sem = "ok" if self.semantic_received else "waiting"
        print(
            f"  [{self.sample_count:>4d}] "
            f"CPU: {cpu_total:5.1f}% | "
            f"RAM: {ram.percent:4.1f}% | "
            f"GPU: {gpu['gpu_util_percent']:5.1f}% {gpu['gpu_temp_c']:.0f}°C | "
            f"RTF: {rtf:5.3f} | "
            f"SemSeg: {self.semantic_inference_ms:6.1f}ms ({self.semantic_fps:5.1f}fps) {self.semantic_classes_detected}cls | "
            f"clk:{clk} sem:{sem}",
            end="\r",
        )

    def finish(self):
        self.csvfile.close()
        self.timer.cancel()
        elapsed = time.time() - self.start_time
        print("\n")
        print("=" * 60)
        print(f"  DONE — {self.sample_count} samples in {round(elapsed, 1)}s")
        print(f"  Semantic frames processed: {self.semantic_frames_total}")
        print(f"  Saved to: {self.csv_path}")
        print("=" * 60)
        raise SystemExit


def main():
    parser = argparse.ArgumentParser(description="Gazebo Semantic Benchmark ROS 2 Node")
    parser.add_argument("--name", required=True, help="Test name (e.g., gazebo_woodland_semantic)")
    parser.add_argument("--duration", type=int, default=0, help="Duration in seconds (0 = until Ctrl+C)")
    parser.add_argument("--interval", type=float, default=1.0, help="Sampling interval in seconds")
    
    # Default output dir relative to project root
    default_output_dir = os.path.join(PROJECT_ROOT, "benchmark/results/benchmarks")
    parser.add_argument("--output-dir", default=default_output_dir, help="Output directory")
    args, unknown = parser.parse_known_args()

    rclpy.init()
    node = GazeboSemanticBenchmarkNode(args)

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.csvfile.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
