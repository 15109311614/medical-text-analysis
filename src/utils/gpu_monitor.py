"""GPU memory monitoring utilities."""

import subprocess
import re
from typing import Optional


def get_gpu_memory_used() -> Optional[float]:
    """Get current GPU memory usage in GB using nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return float(result.stdout.strip()) / 1024.0
    except Exception:
        pass
    return None


def get_gpu_memory_total() -> Optional[float]:
    """Get total GPU memory in GB."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return float(result.stdout.strip()) / 1024.0
    except Exception:
        pass
    return None


def get_gpu_info() -> dict:
    """Get comprehensive GPU information."""
    used = get_gpu_memory_used()
    total = get_gpu_memory_total()
    info = {
        "gpu_memory_used_gb": round(used, 2) if used else None,
        "gpu_memory_total_gb": round(total, 2) if total else None,
        "gpu_memory_free_gb": round(total - used, 2) if (used and total) else None,
    }
    return info
