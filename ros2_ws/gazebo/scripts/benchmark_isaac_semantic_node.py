#!/usr/bin/env python3
"""
Isaac Sim Benchmark ROS 2 Node — Semantic Segmentation (Detectron2)

Captures system performance + simulation metrics while Semantic FPN inference runs.

Subscribes to:
    /topic                                  - RTF (Float32) from Isaac Sim Generic Publisher
    /semantic_segmentation/detections       - Detectron2 inference times & class pixel counts

Logs to CSV:
    CPU, RAM, GPU, RTF, semantic inference time, FPS, classes detected, pixel coverage

Usage:
    # Terminal 1: Isaac Sim running with ROS 2 bridge + RTF publisher
    # Terminal 2: ./run_semantic_inference_isaac.sh
    # Terminal 3: python3 benchmark_isaac_semantic_node.py --name isaac_woodland_semantic --duration 60
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

import psutil
import subprocess
import csv
import time
import json
import argparse
import os
from datetime import datetime


ISAAC_FPS_FILE = "/tmp/isaac_benchmark_fps.json"


class IsaacSemanticBenchmarkNode(Node):
    def __init__(self, args):
        super().__init__("isaac_semantic_benchmark")

        self.test_name = args.name
        self.duration = args.duration
        self.interval = args.interval
        self.output_dir = args.output_dir

        os.makedirs(self.output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(self.output_dir, f"{self.test_name}_{timestamp}.csv")

        self.fieldnames = [
            "elapsed_s", "timestamp",
            # System
            "cpu_total_percent", "cpu_per_core_max_percent",
            "ram_used_mb", "ram_total_mb", "ram_percent",
            # GPU
            "gpu_util_percent", "gpu_mem_used_mb", "gpu_mem_total_mb",
            "gpu_temp_c", "gpu_power_w",
            # Simulation
            "rtf", "fps", "frame_time_ms",
            # Semantic inference
            "semantic_inference_ms", "classes_detected", "total_pixels_classified",
            # Simulator process
            "sim_process_name", "sim_cpu_percent", "sim_ram_mb",
        ]

        # RTF tracking
        self.rtf = 0.0
        self.rtf_received = False

        # Semantic tracking
        self.last_semantic_data = {}
        self.semantic_received = False

        # Subscribe to RTF
        self.rtf_sub = self.create_subscription(
            Float32, "/topic", self.rtf_callback, 10)

        # Subscribe to semantic detections
        self.semantic_sub = self.create_subscription(
            String, "/semantic_segmentation/detections", self.semantic_callback, 10)

        # Open CSV
        self.csvfile = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(self.csvfile, fieldnames=self.fieldnames)
        self.writer.writeheader()

        # Initialize
        psutil.cpu_percent(percpu=True)
        self.start_time = time.time()
        self.sample_count = 0

        # Isaac process names
        self.isaac_processes = ["isaac", "kit", "omni", "carb"]

        # Timer
        self.timer = self.create_timer(self.interval, self.log_sample)

        self.get_logger().info("=" * 60)
        self.get_logger().info("  ISAAC SIM SEMANTIC BENCHMARK")
        self.get_logger().info(f"  Test: {self.test_name}")
        self.get_logger().info(f"  Duration: {'Ctrl+C' if self.duration == 0 else f'{self.duration}s'}")
        self.get_logger().info(f"  Output: {self.csv_path}")
        self.get_logger().info(f"  RTF: /topic | Semantic: /semantic_segmentation/detections")
        self.get_logger().info("=" * 60)

    def rtf_callback(self, msg):
        self.rtf = msg.data
        if not self.rtf_received:
            self.rtf_received = True
            self.get_logger().info(f"  RTF received: {self.rtf:.4f}")

    def semantic_callback(self, msg):
        try:
            self.last_semantic_data = json.loads(msg.data)
            if not self.semantic_received:
                self.semantic_received = True
                self.get_logger().info("  Semantic detections received!")
        except json.JSONDecodeError:
            pass

    def get_gpu_stats(self):
        try:
            result = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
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
        return {"gpu_util_percent": -1, "gpu_mem_used_mb": -1, "gpu_mem_total_mb": -1,
                "gpu_temp_c": -1, "gpu_power_w": -1}

    def get_isaac_fps(self):
        fps, frame_time_ms = -1.0, -1.0
        try:
            if os.path.exists(ISAAC_FPS_FILE):
                if time.time() - os.path.getmtime(ISAAC_FPS_FILE) < 5.0:
                    with open(ISAAC_FPS_FILE) as f:
                        data = json.load(f)
                    fps = data.get("fps", -1.0)
                    frame_time_ms = data.get("frame_time_ms", -1.0)
        except Exception:
            pass
        return fps, frame_time_ms

    def get_process_stats(self):
        stats = {}
        for proc in psutil.process_iter(["pid", "name", "cmdline", "cpu_percent", "memory_info"]):
            try:
                name = proc.info["name"].lower()
                cmdline = " ".join(proc.info["cmdline"]).lower() if proc.info["cmdline"] else ""
                for pname in self.isaac_processes:
                    if pname in name or pname in cmdline:
                        key = pname
                        if key not in stats:
                            stats[key] = {"cpu": 0.0, "ram_mb": 0.0}
                        stats[key]["cpu"] += proc.info["cpu_percent"] or 0.0
                        mem = proc.info["memory_info"]
                        if mem:
                            stats[key]["ram_mb"] += mem.rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return stats

    def log_sample(self):
        elapsed = time.time() - self.start_time

        if self.duration > 0 and elapsed >= self.duration:
            self.finish()
            return

        # CPU
        per_core = psutil.cpu_percent(percpu=True)
        cpu_total = sum(per_core) / len(per_core)
        cpu_max_core = max(per_core)

        # RAM
        ram = psutil.virtual_memory()

        # GPU
        gpu = self.get_gpu_stats()

        # FPS
        fps, frame_time_ms = self.get_isaac_fps()

        # Process stats
        proc_stats = self.get_process_stats()
        sim_name, sim_cpu, sim_ram = "", 0.0, 0.0
        for pname, pstats in proc_stats.items():
            sim_cpu += pstats["cpu"]
            sim_ram += pstats["ram_mb"]
            if pstats["cpu"] > 0:
                sim_name = pname if not sim_name else sim_name + "+" + pname

        # Semantic data
        sem_inf_ms = self.last_semantic_data.get("inference_time_ms", -1)
        classes_det = self.last_semantic_data.get("num_classes_detected", 0)
        total_px = self.last_semantic_data.get("total_pixels", 0)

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
            "rtf": round(self.rtf, 4),
            "fps": round(fps, 2),
            "frame_time_ms": round(frame_time_ms, 2),
            "semantic_inference_ms": round(sem_inf_ms, 2) if sem_inf_ms > 0 else -1,
            "classes_detected": classes_det,
            "total_pixels_classified": total_px,
            "sim_process_name": sim_name,
            "sim_cpu_percent": round(sim_cpu, 1),
            "sim_ram_mb": round(sim_ram, 1),
        }

        self.writer.writerow(row)
        self.csvfile.flush()
        self.sample_count += 1

        rtf_str = f"{self.rtf:6.3f}" if self.rtf_received else " wait"
        sem_str = f"{sem_inf_ms:6.1f}" if self.semantic_received else "  wait"
        print(
            f"  [{self.sample_count:>4d}] "
            f"CPU:{cpu_total:5.1f}% | "
            f"GPU:{gpu['gpu_util_percent']:5.1f}% | "
            f"RTF:{rtf_str} | "
            f"FPS:{fps:6.1f} | "
            f"Sem:{sem_str}ms | "
            f"Cls:{classes_det}",
            end="\r",
        )

    def finish(self):
        self.csvfile.close()
        self.timer.cancel()
        elapsed = time.time() - self.start_time
        print("\n")
        print("=" * 60)
        print(f"  DONE — {self.sample_count} samples in {round(elapsed, 1)}s")
        print(f"  Saved to: {self.csv_path}")
        print("=" * 60)
        raise SystemExit


def main():
    parser = argparse.ArgumentParser(description="Isaac Sim Semantic Benchmark")
    parser.add_argument("--name", required=True, help="Test name")
    parser.add_argument("--duration", type=int, default=0, help="Duration (0=Ctrl+C)")
    parser.add_argument("--interval", type=float, default=1.0, help="Sample interval")
    # Default output directory relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_output_dir = os.path.join(project_root, "benchmarks")

    parser.add_argument("--output-dir", default=default_output_dir)
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = IsaacSemanticBenchmarkNode(args)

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
