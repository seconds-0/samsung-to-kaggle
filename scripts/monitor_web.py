#!/usr/bin/env python3
"""
HTML Web Dashboard for TRM Training Monitoring
Generates an auto-refreshing HTML dashboard showing GPU metrics from both pods.

Usage:
    # Generate HTML file and serve via HTTP
    python3 scripts/monitor_web.py --serve --port 8000

    # Just generate HTML file (refresh manually in browser)
    python3 scripts/monitor_web.py --output dashboard.html

    # Continuous update mode (regenerate every 30 seconds)
    python3 scripts/monitor_web.py --output dashboard.html --watch --interval 30
"""

import subprocess
import re
import argparse
import time
import http.server
import socketserver
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Pod names - update these if your pod names change
MASTER_POD = "trm-production-master-docker-kdvbt"
WORKER_POD = "trm-production-worker-docker-jpnrf"
WANDB_URL = "https://wandb.ai/seconds-0-domus-magna-inc/trm-arc2/runs/g5p4sb9z"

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
        print(f"Error querying {pod_name}: {e}")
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

def get_util_color(util: int) -> str:
    """Return color class based on utilization"""
    if util >= 90:
        return "high"
    elif util >= 70:
        return "medium"
    else:
        return "low"

def generate_html(master_gpus: List[GPUMetrics], worker_gpus: List[GPUMetrics],
                  progress: Optional[Dict], refresh_interval: int = 30) -> str:
    """Generate HTML dashboard"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Calculate summary stats
    all_gpus = master_gpus + worker_gpus if master_gpus and worker_gpus else []
    if all_gpus:
        avg_util = sum(g.util_gpu for g in all_gpus) / len(all_gpus)
        total_mem_used = sum(g.mem_used for g in all_gpus)
        total_mem = sum(g.mem_total for g in all_gpus)
        avg_temp = sum(g.temp for g in all_gpus) / len(all_gpus)
        total_power = sum(g.power for g in all_gpus)
    else:
        avg_util = total_mem_used = total_mem = avg_temp = total_power = 0

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="refresh" content="{refresh_interval}">
    <title>TRM Training Monitor - 16×H200 Cluster</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: #ffffff;
            padding: 20px;
            min-height: 100vh;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        header {{
            text-align: center;
            margin-bottom: 30px;
        }}
        h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        .timestamp {{
            color: #b8d4ff;
            font-size: 0.9em;
        }}
        .summary-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .card {{
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }}
        .card h3 {{
            color: #b8d4ff;
            font-size: 0.9em;
            margin-bottom: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .card .value {{
            font-size: 2em;
            font-weight: bold;
            margin-bottom: 5px;
        }}
        .card .subtitle {{
            color: #b8d4ff;
            font-size: 0.85em;
        }}
        .progress-section {{
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 12px;
            padding: 25px;
            margin-bottom: 30px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }}
        .progress-bar {{
            background: rgba(0, 0, 0, 0.3);
            border-radius: 20px;
            height: 30px;
            margin: 15px 0;
            overflow: hidden;
            position: relative;
        }}
        .progress-fill {{
            background: linear-gradient(90deg, #00d4ff, #0099ff);
            height: 100%;
            border-radius: 20px;
            transition: width 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            font-size: 0.85em;
        }}
        .gpu-section {{
            margin-bottom: 30px;
        }}
        .gpu-section h2 {{
            margin-bottom: 15px;
            color: #b8d4ff;
            font-size: 1.3em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
        }}
        thead {{
            background: rgba(0, 0, 0, 0.3);
        }}
        th, td {{
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }}
        th {{
            color: #b8d4ff;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.85em;
            letter-spacing: 0.5px;
        }}
        tr:hover {{
            background: rgba(255, 255, 255, 0.05);
        }}
        .util-cell {{
            font-weight: bold;
        }}
        .util-low {{ color: #00ff88; }}
        .util-medium {{ color: #ffaa00; }}
        .util-high {{ color: #ff4444; }}
        .mini-bar {{
            display: inline-block;
            width: 60px;
            height: 8px;
            background: rgba(0, 0, 0, 0.3);
            border-radius: 4px;
            margin-left: 10px;
            vertical-align: middle;
            overflow: hidden;
        }}
        .mini-bar-fill {{
            height: 100%;
            border-radius: 4px;
            transition: width 0.3s ease;
        }}
        .mini-bar-fill.low {{ background: #00ff88; }}
        .mini-bar-fill.medium {{ background: #ffaa00; }}
        .mini-bar-fill.high {{ background: #ff4444; }}
        .wandb-link {{
            display: inline-block;
            margin-top: 15px;
            padding: 10px 20px;
            background: rgba(255, 255, 255, 0.2);
            color: white;
            text-decoration: none;
            border-radius: 6px;
            transition: background 0.2s;
        }}
        .wandb-link:hover {{
            background: rgba(255, 255, 255, 0.3);
        }}
        footer {{
            text-align: center;
            margin-top: 30px;
            color: #b8d4ff;
            font-size: 0.85em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🚀 TRM Training Monitor</h1>
            <div class="timestamp">Last updated: {timestamp} | Auto-refresh: {refresh_interval}s</div>
        </header>

        <div class="summary-cards">
            <div class="card">
                <h3>Total GPUs</h3>
                <div class="value">16</div>
                <div class="subtitle">NVIDIA H200 (141GB)</div>
            </div>
            <div class="card">
                <h3>Avg Utilization</h3>
                <div class="value">{avg_util:.1f}%</div>
                <div class="subtitle">Across all GPUs</div>
            </div>
            <div class="card">
                <h3>Total Memory</h3>
                <div class="value">{total_mem_used/1024:.0f} GB</div>
                <div class="subtitle">Used of {total_mem/1024:.0f} GB total</div>
            </div>
            <div class="card">
                <h3>Avg Temperature</h3>
                <div class="value">{avg_temp:.0f}°C</div>
                <div class="subtitle">Cluster average</div>
            </div>
            <div class="card">
                <h3>Total Power</h3>
                <div class="value">{total_power/1000:.1f} kW</div>
                <div class="subtitle">Current draw</div>
            </div>
        </div>
"""

    if progress:
        html += f"""
        <div class="progress-section">
            <h2 style="margin-bottom: 15px;">Training Progress</h2>
            <div style="display: flex; justify-content: space-between; margin-bottom: 10px;">
                <div>Step: {int(progress['current']):,} / {int(progress['total']):,}</div>
                <div>Speed: {progress['speed']} it/s</div>
                <div>ETA: {progress['eta']}</div>
            </div>
            <div class="progress-bar">
                <div class="progress-fill" style="width: {progress['percent']}%">
                    {progress['percent']}%
                </div>
            </div>
            <a href="{WANDB_URL}" target="_blank" class="wandb-link">📊 View on Weights & Biases →</a>
        </div>
"""

    # Master GPUs table
    html += f"""
        <div class="gpu-section">
            <h2>🖥️ MASTER POD ({MASTER_POD}) - Node: gd956ec</h2>
            <table>
                <thead>
                    <tr>
                        <th>GPU</th>
                        <th>Model</th>
                        <th>Utilization</th>
                        <th>Memory</th>
                        <th>Temperature</th>
                        <th>Power</th>
                    </tr>
                </thead>
                <tbody>
"""

    if master_gpus:
        for gpu in master_gpus:
            util_class = get_util_color(gpu.util_gpu)
            html += f"""
                    <tr>
                        <td><strong>GPU {gpu.index}</strong></td>
                        <td>{gpu.name}</td>
                        <td class="util-cell util-{util_class}">
                            {gpu.util_gpu}%
                            <div class="mini-bar">
                                <div class="mini-bar-fill {util_class}" style="width: {gpu.util_gpu}%"></div>
                            </div>
                        </td>
                        <td>{gpu.mem_used:,} / {gpu.mem_total:,} MB ({100*gpu.mem_used/gpu.mem_total:.1f}%)</td>
                        <td>{gpu.temp}°C</td>
                        <td>{gpu.power:.1f} / {gpu.power_limit:.0f} W</td>
                    </tr>
"""
    else:
        html += """
                    <tr>
                        <td colspan="6" style="text-align: center; color: #ff4444;">Unable to query metrics</td>
                    </tr>
"""

    html += """
                </tbody>
            </table>
        </div>
"""

    # Worker GPUs table
    html += f"""
        <div class="gpu-section">
            <h2>🖥️ WORKER POD ({WORKER_POD}) - Node: gd90782</h2>
            <table>
                <thead>
                    <tr>
                        <th>GPU</th>
                        <th>Model</th>
                        <th>Utilization</th>
                        <th>Memory</th>
                        <th>Temperature</th>
                        <th>Power</th>
                    </tr>
                </thead>
                <tbody>
"""

    if worker_gpus:
        for gpu in worker_gpus:
            util_class = get_util_color(gpu.util_gpu)
            html += f"""
                    <tr>
                        <td><strong>GPU {gpu.index}</strong></td>
                        <td>{gpu.name}</td>
                        <td class="util-cell util-{util_class}">
                            {gpu.util_gpu}%
                            <div class="mini-bar">
                                <div class="mini-bar-fill {util_class}" style="width: {gpu.util_gpu}%"></div>
                            </div>
                        </td>
                        <td>{gpu.mem_used:,} / {gpu.mem_total:,} MB ({100*gpu.mem_used/gpu.mem_total:.1f}%)</td>
                        <td>{gpu.temp}°C</td>
                        <td>{gpu.power:.1f} / {gpu.power_limit:.0f} W</td>
                    </tr>
"""
    else:
        html += """
                    <tr>
                        <td colspan="6" style="text-align: center; color: #ff4444;">Unable to query metrics</td>
                    </tr>
"""

    html += """
                </tbody>
            </table>
        </div>

        <footer>
            <p>TRM (Tiny Recursive Models) - ARC Prize 2025 | Non-invasive monitoring via kubectl</p>
        </footer>
    </div>
</body>
</html>
"""

    return html

def update_dashboard(output_file: str, refresh_interval: int):
    """Fetch metrics and generate HTML"""
    print(f"Querying metrics from pods...")
    master_gpus = query_gpu_metrics(MASTER_POD)
    worker_gpus = query_gpu_metrics(WORKER_POD)
    progress = query_training_progress(MASTER_POD)

    html = generate_html(master_gpus, worker_gpus, progress, refresh_interval)

    with open(output_file, 'w') as f:
        f.write(html)

    print(f"Dashboard updated: {output_file}")
    return html

def serve_dashboard(output_file: str, port: int, refresh_interval: int):
    """Serve dashboard via HTTP and continuously update it"""
    output_path = Path(output_file).resolve()

    # Initial generation
    update_dashboard(str(output_path), refresh_interval)

    # Start background updater
    def updater():
        while True:
            time.sleep(refresh_interval)
            try:
                update_dashboard(str(output_path), refresh_interval)
            except Exception as e:
                print(f"Error updating dashboard: {e}")

    update_thread = threading.Thread(target=updater, daemon=True)
    update_thread.start()

    # Serve via HTTP
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(output_path.parent), **kwargs)

    with socketserver.TCPServer(("", port), Handler) as httpd:
        print(f"\n🚀 Dashboard server running at http://localhost:{port}/{output_path.name}")
        print(f"   Auto-refreshing every {refresh_interval} seconds")
        print(f"   Press Ctrl+C to stop\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")

def main():
    parser = argparse.ArgumentParser(description="TRM Training Web Dashboard")
    parser.add_argument('--output', '-o', default='trm_dashboard.html',
                        help='Output HTML file path (default: trm_dashboard.html)')
    parser.add_argument('--interval', '-i', type=int, default=30,
                        help='Auto-refresh interval in seconds (default: 30)')
    parser.add_argument('--serve', '-s', action='store_true',
                        help='Serve dashboard via HTTP server')
    parser.add_argument('--port', '-p', type=int, default=8000,
                        help='HTTP server port (default: 8000)')
    parser.add_argument('--watch', '-w', action='store_true',
                        help='Continuously regenerate HTML file (without HTTP server)')

    args = parser.parse_args()

    if args.serve:
        serve_dashboard(args.output, args.port, args.interval)
    elif args.watch:
        print(f"Watching mode: regenerating {args.output} every {args.interval} seconds")
        print("Press Ctrl+C to stop\n")
        try:
            while True:
                update_dashboard(args.output, args.interval)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        # Single generation
        update_dashboard(args.output, args.interval)
        print(f"\nOpen {args.output} in your browser to view the dashboard.")
        print(f"The page will auto-refresh every {args.interval} seconds.")

if __name__ == "__main__":
    main()
