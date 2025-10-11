#!/usr/bin/env python3
"""
Real-time Terminal Dashboard for TRM Training Monitoring
Displays GPU metrics from both master and worker pods in a visual curses UI.
"""

import curses
import subprocess
import time
import re
import os
import argparse
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Default label selectors (adjust if your manifests change)
APP_LABEL = os.environ.get("TRM_APP_LABEL", "trm-production-docker")
MASTER_SELECTOR = os.environ.get("TRM_MASTER_SELECTOR", f"app={APP_LABEL},role=master")
WORKER_SELECTOR = os.environ.get("TRM_WORKER_SELECTOR", f"app={APP_LABEL},role=worker")

# Optional explicit pod overrides via env
MASTER_POD = os.environ.get("TRM_MASTER_POD", "")
WORKER_POD = os.environ.get("TRM_WORKER_POD", "")

class GPUMetrics:
    """Store metrics for a single GPU"""
    def __init__(self, index: int, name: str, util_gpu: int, util_mem: int,
                 mem_used: int, mem_total: int, temp: int, power: float, power_limit: float):
        self.index = index
        self.name = name
        self.util_gpu = util_gpu
        self.util_mem = util_mem
        self.mem_used = mem_used
        self.mem_total = mem_total
        self.temp = temp
        self.power = power
        self.power_limit = power_limit

def query_gpu_metrics(pod_name: str) -> List[GPUMetrics]:
    """Query GPU metrics from a pod using nvidia-smi"""
    try:
        cmd = [
            "kubectl", "exec", pod_name, "--",
            "nvidia-smi",
            "--query-gpu=index,gpu_name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return []

        metrics = []
        for line in result.stdout.strip().split('\n'):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 9:
                metrics.append(GPUMetrics(
                    index=int(parts[0]),
                    name=parts[1],
                    util_gpu=int(parts[2]),
                    util_mem=int(parts[3]),
                    mem_used=int(float(parts[4])),
                    mem_total=int(float(parts[5])),
                    temp=int(parts[6]),
                    power=float(parts[7]),
                    power_limit=float(parts[8])
                ))
        return metrics
    except Exception as e:
        return []

def query_training_progress(pod_name: str) -> Optional[Dict[str, str]]:
    """Extract training progress from recent logs"""
    try:
        cmd = ["kubectl", "logs", pod_name, "--tail=50"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return None

        # Look for progress pattern like: "0%|          | 530/361049 [03:56<44:18:32,  2.26it/s]"
        lines = result.stdout.strip().split('\n')
        for line in reversed(lines):
            match = re.search(r'(\d+)/(\d+)\s+\[.*?<(.*?),\s*([\d.]+)it/s\]', line)
            if match:
                current = match.group(1)
                total = match.group(2)
                eta = match.group(3)
                speed = match.group(4)
                return {
                    'current': current,
                    'total': total,
                    'eta': eta,
                    'speed': speed,
                    'percent': f"{100 * int(current) / int(total):.2f}"
                }
        return None
    except Exception:
        return None

def discover_pod_by_label(selector: str) -> Optional[str]:
    """Discover a Running pod name by label selector."""
    try:
        # Prefer Running pods
        cmd = [
            "kubectl", "get", "pod", "-l", selector,
            "-o", "jsonpath={.items[?(@.status.phase=='Running')].metadata.name}"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and result.stdout.strip():
            # If multiple names, take the first
            name = result.stdout.strip().split()[0]
            return name
        # Fallback to first item
        cmd = ["kubectl", "get", "pod", "-l", selector, "-o", "jsonpath={.items[0].metadata.name}"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception:
        pass
    return None

def get_pod_node(pod_name: str) -> Optional[str]:
    try:
        cmd = ["kubectl", "get", "pod", pod_name, "-o", "jsonpath={.spec.nodeName}"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception:
        pass
    return None

def get_color_pair(util: int) -> int:
    """Return color pair based on utilization level"""
    if util >= 90:
        return 3  # Red
    elif util >= 70:
        return 2  # Yellow
    else:
        return 1  # Green

def safe_addstr(stdscr, y: int, x: int, text: str, attr=0):
    """Safely add string to screen, catching errors at terminal edges"""
    try:
        stdscr.addstr(y, x, text, attr)
    except curses.error:
        pass  # Ignore errors from writing at terminal edges

def draw_progress_bar(stdscr, y: int, x: int, width: int, percent: float, color_pair: int):
    """Draw a text-based progress bar"""
    filled = int(width * percent / 100)
    bar = '█' * filled + '░' * (width - filled)
    safe_addstr(stdscr, y, x, bar, curses.color_pair(color_pair))

def main(stdscr, master_override: Optional[str] = None, worker_override: Optional[str] = None):
    """Main curses application"""
    # Initialize colors
    curses.start_color()
    curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)   # Low util
    curses.init_pair(2, curses.COLOR_YELLOW, curses.COLOR_BLACK)  # Medium util
    curses.init_pair(3, curses.COLOR_RED, curses.COLOR_BLACK)     # High util
    curses.init_pair(4, curses.COLOR_CYAN, curses.COLOR_BLACK)    # Headers
    curses.init_pair(5, curses.COLOR_WHITE, curses.COLOR_BLACK)   # Normal text

    # Set up non-blocking input
    stdscr.nodelay(True)
    curses.curs_set(0)  # Hide cursor

    refresh_interval = 5  # seconds
    last_refresh = 0

    # Resolve pods at startup
    master_pod = master_override or MASTER_POD or discover_pod_by_label(MASTER_SELECTOR) or "<unknown>"
    worker_pod = worker_override or WORKER_POD or discover_pod_by_label(WORKER_SELECTOR) or "<unknown>"
    master_node = get_pod_node(master_pod) if master_pod and master_pod != "<unknown>" else None
    worker_node = get_pod_node(worker_pod) if worker_pod and worker_pod != "<unknown>" else None

    while True:
        current_time = time.time()

        # Check for keyboard input
        try:
            key = stdscr.getch()
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('r') or key == ord('R'):
                # Force refresh and re-discover pods
                last_refresh = 0
                mp = discover_pod_by_label(MASTER_SELECTOR) or master_pod
                wp = discover_pod_by_label(WORKER_SELECTOR) or worker_pod
                if mp != master_pod:
                    master_pod = mp
                    master_node = get_pod_node(master_pod)
                if wp != worker_pod:
                    worker_pod = wp
                    worker_node = get_pod_node(worker_pod)
        except:
            pass

        # Refresh data if needed
        if current_time - last_refresh >= refresh_interval:
            stdscr.clear()

            # Get terminal dimensions
            max_y, max_x = stdscr.getmaxyx()

            # Check minimum size
            if max_x < 80 or max_y < 30:
                stdscr.addstr(0, 0, "Terminal too small!")
                stdscr.addstr(1, 0, f"Need: 80x30, Have: {max_x}x{max_y}")
                stdscr.addstr(2, 0, "Please resize your terminal.")
                stdscr.addstr(3, 0, "Press 'q' to quit.")
                stdscr.refresh()
                time.sleep(0.1)
                continue

            # Header
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            header_width = min(120, max_x)

            try:
                stdscr.addstr(0, 0, "═" * header_width, curses.color_pair(4))
                stdscr.addstr(1, 0, f"  TRM Training Monitor - 16×H200 GPU Cluster", curses.color_pair(4) | curses.A_BOLD)

                # Only show timestamp if there's room
                timestamp_text = f"Updated: {timestamp}"
                if max_x >= 110:
                    stdscr.addstr(1, max_x - len(timestamp_text) - 2, timestamp_text, curses.color_pair(5))
            except curses.error:
                pass  # Ignore errors from writing at edge

            try:
                stdscr.addstr(2, 0, "═" * header_width, curses.color_pair(4))
            except curses.error:
                pass

            # Query metrics
            master_gpus = query_gpu_metrics(master_pod)
            worker_gpus = query_gpu_metrics(worker_pod)
            progress = query_training_progress(master_pod)

            row = 4

            # Training progress
            if progress:
                safe_addstr(stdscr, row, 0, "Training Progress:", curses.color_pair(4) | curses.A_BOLD)
                row += 1
                safe_addstr(stdscr, row, 2, f"Step: {progress['current']}/{progress['total']} ({progress['percent']}%)")
                safe_addstr(stdscr, row, 50, f"Speed: {progress['speed']} it/s")
                safe_addstr(stdscr, row, 75, f"ETA: {progress['eta']}")
                row += 1
                # Progress bar (adjust width based on terminal size)
                bar_width = min(100, max_x - 4)
                draw_progress_bar(stdscr, row, 2, bar_width, float(progress['percent']), 1)
                row += 2

            safe_addstr(stdscr, row, 0, "─" * header_width, curses.color_pair(5))
            row += 1

            # Master GPUs
            master_suffix = f" - {master_node}" if master_node else ""
            safe_addstr(stdscr, row, 0, f"MASTER POD ({master_pod}){master_suffix}", curses.color_pair(4) | curses.A_BOLD)
            row += 1
            safe_addstr(stdscr, row, 0, "GPU  Util   Memory          Temp   Power     ", curses.color_pair(4))
            row += 1

            if master_gpus:
                for gpu in master_gpus:
                    color = get_color_pair(gpu.util_gpu)
                    safe_addstr(stdscr, row, 0, f" {gpu.index}  ")
                    draw_progress_bar(stdscr, row, 5, 20, gpu.util_gpu, color)
                    safe_addstr(stdscr, row, 26, f"{gpu.util_gpu:3d}%", curses.color_pair(color))
                    safe_addstr(stdscr, row, 32, f"{gpu.mem_used:5d}/{gpu.mem_total:5d} MB")
                    safe_addstr(stdscr, row, 53, f"{gpu.temp:2d}°C")
                    safe_addstr(stdscr, row, 60, f"{gpu.power:6.1f}/{gpu.power_limit:6.1f} W")
                    row += 1
            else:
                safe_addstr(stdscr, row, 0, "  [Unable to query metrics]", curses.color_pair(3))
                row += 1

            row += 1
            safe_addstr(stdscr, row, 0, "─" * header_width, curses.color_pair(5))
            row += 1

            # Worker GPUs
            worker_suffix = f" - {worker_node}" if worker_node else ""
            safe_addstr(stdscr, row, 0, f"WORKER POD ({worker_pod}){worker_suffix}", curses.color_pair(4) | curses.A_BOLD)
            row += 1
            safe_addstr(stdscr, row, 0, "GPU  Util   Memory          Temp   Power     ", curses.color_pair(4))
            row += 1

            if worker_gpus:
                for gpu in worker_gpus:
                    color = get_color_pair(gpu.util_gpu)
                    safe_addstr(stdscr, row, 0, f" {gpu.index}  ")
                    draw_progress_bar(stdscr, row, 5, 20, gpu.util_gpu, color)
                    safe_addstr(stdscr, row, 26, f"{gpu.util_gpu:3d}%", curses.color_pair(color))
                    safe_addstr(stdscr, row, 32, f"{gpu.mem_used:5d}/{gpu.mem_total:5d} MB")
                    safe_addstr(stdscr, row, 53, f"{gpu.temp:2d}°C")
                    safe_addstr(stdscr, row, 60, f"{gpu.power:6.1f}/{gpu.power_limit:6.1f} W")
                    row += 1
            else:
                safe_addstr(stdscr, row, 0, "  [Unable to query metrics]", curses.color_pair(3))
                row += 1

            row += 1
            safe_addstr(stdscr, row, 0, "═" * header_width, curses.color_pair(4))
            row += 1

            # Summary stats
            if master_gpus and worker_gpus:
                all_gpus = master_gpus + worker_gpus
                avg_util = sum(g.util_gpu for g in all_gpus) / len(all_gpus)
                total_mem_used = sum(g.mem_used for g in all_gpus)
                total_mem = sum(g.mem_total for g in all_gpus)
                avg_temp = sum(g.temp for g in all_gpus) / len(all_gpus)
                total_power = sum(g.power for g in all_gpus)

                safe_addstr(stdscr, row, 0, "Cluster Summary:", curses.color_pair(4) | curses.A_BOLD)
                row += 1
                safe_addstr(stdscr, row, 2, f"Avg GPU Utilization: {avg_util:.1f}%")
                safe_addstr(stdscr, row, 40, f"Total Memory: {total_mem_used}/{total_mem} MB ({100*total_mem_used/total_mem:.1f}%)")
                row += 1
                safe_addstr(stdscr, row, 2, f"Avg Temperature: {avg_temp:.1f}°C")
                safe_addstr(stdscr, row, 40, f"Total Power Draw: {total_power:.1f} W")
                row += 1

            row += 1
            safe_addstr(stdscr, row, 0, "Controls: [Q]uit | [R]efresh | Auto-refresh every 5s", curses.color_pair(5))

            stdscr.refresh()
            last_refresh = current_time

        # Sleep briefly to avoid busy-waiting
        time.sleep(0.1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TRM GPU monitoring dashboard (curses)")
    parser.add_argument("--master", dest="master", help="Master pod name (overrides autodiscovery)", default=None)
    parser.add_argument("--worker", dest="worker", help="Worker pod name (overrides autodiscovery)", default=None)
    args = parser.parse_args()

    try:
        curses.wrapper(lambda stdscr: main(stdscr, master_override=args.master, worker_override=args.worker))
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
