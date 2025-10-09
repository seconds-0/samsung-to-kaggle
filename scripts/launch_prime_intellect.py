#!/usr/bin/env python3
"""
Launch Prime Intellect 4xH100 instance for TRM training smoke test
"""
import os
import sys
import json
import time
import requests
from datetime import datetime

# Configuration
PI_TOKEN = "pit_e3646eeed3fe83075f182d8a33212a690f852e20a17572f713cdd4028543390f"
BASE_URL = "https://api.primeintellect.ai/api/v1"

# Instance configuration (from availability query: gpu_4x_h100)
POD_CONFIG = {
    "pod": {
        "name": f"trm-smoke-test-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        "cloudId": "gpu_4x_h100",
        "gpuType": "H100_80GB",
        "socket": "PCIe",
        "gpuCount": 4,
        "image": "ubuntu_22_cuda_12",  # Or cuda_12_1_pytorch_2_4
        "dataCenterId": "us-central-3",
        "country": "US",
        "security": "secure_cloud",
        "diskSize": 5000,  # 5TB default
        "maxPrice": 10.0,  # Max price per hour (allow up to $10/hr)
        "autoRestart": False,
    },
    "provider": {
        "type": "massedcompute"
    }
}

def create_pod():
    """Create a new pod instance"""
    headers = {
        "Authorization": f"Bearer {PI_TOKEN}",
        "Content-Type": "application/json"
    }

    print(f"🚀 Creating pod: {POD_CONFIG['pod']['name']}")
    print(f"   Config: 4×H100-80GB @ US-Central-3 ($7.56/hr)")
    print()

    response = requests.post(
        f"{BASE_URL}/pods/",
        headers=headers,
        json=POD_CONFIG
    )

    if response.status_code == 201:
        pod = response.json()
        print(f"✅ Pod created successfully!")
        print(f"   Pod ID: {pod.get('id', 'N/A')}")
        print(f"   Status: {pod.get('status', 'N/A')}")
        return pod
    else:
        print(f"❌ Failed to create pod")
        print(f"   Status: {response.status_code}")
        print(f"   Response: {response.text}")
        sys.exit(1)

def get_pod_status(pod_id):
    """Get pod status and details"""
    headers = {
        "Authorization": f"Bearer {PI_TOKEN}"
    }

    response = requests.get(
        f"{BASE_URL}/pods/{pod_id}",
        headers=headers
    )

    if response.status_code == 200:
        return response.json()
    else:
        print(f"⚠️  Failed to get pod status: {response.status_code}")
        return None

def wait_for_pod_ready(pod_id, timeout=600):
    """Wait for pod to be ready"""
    print(f"\n⏳ Waiting for pod to be ready (timeout: {timeout}s)...")
    start_time = time.time()

    while time.time() - start_time < timeout:
        pod = get_pod_status(pod_id)
        if not pod:
            time.sleep(10)
            continue

        status = pod.get('status', 'unknown')
        print(f"   Status: {status} ({int(time.time() - start_time)}s elapsed)")

        if status.lower() in ['running', 'ready']:
            print(f"✅ Pod is ready!")
            return pod
        elif status.lower() in ['failed', 'error']:
            print(f"❌ Pod failed to start")
            return None

        time.sleep(10)

    print(f"⚠️  Timeout waiting for pod to be ready")
    return None

def display_ssh_instructions(pod):
    """Display SSH connection instructions"""
    print("\n" + "="*60)
    print("📋 POD CONNECTION INFORMATION")
    print("="*60)
    print(f"Pod ID: {pod.get('id', 'N/A')}")
    print(f"Name: {pod.get('name', 'N/A')}")
    print(f"Status: {pod.get('status', 'N/A')}")

    # SSH connection info
    ssh_info = pod.get('sshConnection', {})
    if ssh_info:
        print(f"\n🔑 SSH Connection:")
        print(f"   Host: {ssh_info.get('host', 'N/A')}")
        print(f"   Port: {ssh_info.get('port', 'N/A')}")
        print(f"   User: {ssh_info.get('user', 'root')}")
        print(f"   Command: ssh -p {ssh_info.get('port', 'N/A')} {ssh_info.get('user', 'root')}@{ssh_info.get('host', 'N/A')}")

    # Jupyter (if available)
    jupyter_url = pod.get('jupyterUrl')
    if jupyter_url:
        print(f"\n📓 Jupyter: {jupyter_url}")

    print("\n" + "="*60)
    print("📝 NEXT STEPS")
    print("="*60)
    print("1. SSH into the instance:")
    if ssh_info:
        print(f"   ssh -p {ssh_info.get('port', 'N/A')} {ssh_info.get('user', 'root')}@{ssh_info.get('host', 'N/A')}")
    print()
    print("2. Download and run the bootstrap script:")
    print("   curl -o /tmp/bootstrap.sh https://raw.githubusercontent.com/seconds-0/samsung-to-kaggle/master/scripts/bootstrap_h100_smoke_test.sh")
    print("   chmod +x /tmp/bootstrap.sh")
    print("   /tmp/bootstrap.sh 2>&1 | tee /workspace/bootstrap.log")
    print()
    print("3. Start the 30-minute smoke test (instructions printed by bootstrap)")
    print()
    print("4. Monitor training at: https://wandb.ai")
    print()
    print("5. After 30 minutes, download checkpoint:")
    print("   scp -P {port} root@{host}:/workspace/checkpoints/smoke_test/step_* ./")
    print()
    print("6. Destroy the pod to stop charges:")
    print(f"   curl -X DELETE -H 'Authorization: Bearer $PI_TOKEN' {BASE_URL}/pods/{pod.get('id', 'POD_ID')}")
    print("="*60)

def main():
    print("🎯 TRM Smoke Test - Prime Intellect 4×H100 Launcher")
    print("="*60)

    # Create pod
    pod = create_pod()
    pod_id = pod.get('id')

    # Wait for pod to be ready
    ready_pod = wait_for_pod_ready(pod_id)

    if ready_pod:
        display_ssh_instructions(ready_pod)

        # Save pod info to file
        pod_info_file = "/tmp/trm_pod_info.json"
        with open(pod_info_file, 'w') as f:
            json.dump(ready_pod, f, indent=2)
        print(f"\n💾 Pod info saved to: {pod_info_file}")
    else:
        print("\n❌ Failed to launch pod. Check Prime Intellect dashboard:")
        print("   https://app.primeintellect.ai/dashboard")
        sys.exit(1)

if __name__ == "__main__":
    main()
