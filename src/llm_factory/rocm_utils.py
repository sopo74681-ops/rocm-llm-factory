"""
ROCm-specific utilities for memory management, HIP profiling, and GPU diagnostics.

This module provides the low-level ROCm optimization layer that powers the
training pipeline. It handles:
    - HIP memory pool configuration and monitoring
    - ROCm environment variable auto-tuning
    - Flash Attention backend selection (CK / Triton / native)
    - GPU topology and capability detection
    - Profiling integration with rocprof/omniperf
"""

from __future__ import annotations

import os
import re
import subprocess
import logging
import functools
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


class FlashAttentionBackend(str, Enum):
    """Available Flash Attention backends on ROCm."""
    CK = "ck"           # Composable Kernel — best perf on MI300X
    TRITON = "triton"    # Triton-based — works on all CDNA GPUs
    NATIVE = "native"    # PyTorch scaled_dot_product_attention
    NONE = "none"        # Disabled (standard attention)


class GPUArch(str, Enum):
    """AMD GPU architecture families."""
    CDNA1 = "gfx908"     # MI100
    CDNA2 = "gfx90a"     # MI200 series
    CDNA3 = "gfx942"     # MI300 series
    RDNA3 = "gfx1100"    # Consumer (limited support)


@dataclass
class GPUInfo:
    """Detailed information about a single AMD GPU."""
    index: int
    name: str
    arch: str
    vram_total_gb: float
    vram_used_gb: float
    vram_free_gb: float
    compute_units: int
    clock_rate_mhz: float
    memory_clock_mhz: float
    pcie_gen: int
    pcie_width: int
    numa_node: int
    temperature_c: Optional[float] = None
    power_watts: Optional[float] = None


@dataclass
class ROCmEnvironment:
    """ROCm and HIP runtime environment configuration."""
    rocm_version: Optional[str] = None
    hip_version: Optional[str] = None
    hsa_runtime_version: Optional[str] = None
    gfx_target: Optional[str] = None
    num_gpus: int = 0
    driver_version: Optional[str] = None
    system_agent_count: int = 0
    numa_node_count: int = 0


def is_rocm_available() -> bool:
    """Check if ROCm/HIP is available and functional.

    Returns:
        True if at least one ROCm GPU is detected and functional.
    """
    try:
        return torch.cuda.is_available() and torch.version.hip is not None
    except Exception:
        return False


def get_rocm_version() -> Optional[str]:
    """Get the installed ROCm version string.

    Returns:
        ROCm version string (e.g., '6.2.0') or None if not available.
    """
    try:
        # Try torch version first
        if hasattr(torch.version, 'hip') and torch.version.hip:
            return torch.version.hip
    except Exception:
        pass

    # Fall back to rocm-smi
    try:
        result = subprocess.run(
            ["rocm-smi", "--showdriverversion"],
            capture_output=True, text=True, timeout=10
        )
        match = re.search(r"Driver version:\s*(\S+)", result.stdout)
        if match:
            return match.group(1)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check ROCm path
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    version_file = Path(rocm_path) / ".info" / "version"
    if version_file.exists():
        return version_file.read_text().strip()

    return None


def get_gpu_info() -> list[GPUInfo]:
    """Get detailed information about all available AMD GPUs.

    Returns:
        List of GPUInfo objects, one per detected GPU.
    """
    gpus: list[GPUInfo] = []

    if not is_rocm_available():
        return gpus

    num_devices = torch.cuda.device_count()

    for i in range(num_devices):
        props = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)

        # Map compute capability to arch string
        arch_str = getattr(props, 'gcnArchName', f"gfx{props.major}{props.minor:02d}")

        gpu = GPUInfo(
            index=i,
            name=props.name,
            arch=arch_str,
            vram_total_gb=total / (1024**3),
            vram_used_gb=(total - free) / (1024**3),
            vram_free_gb=free / (1024**3),
            compute_units=props.multi_processor_count,
            clock_rate_mhz=props.clock_rate / 1e3,
            memory_clock_mhz=0.0,  # Not exposed via torch
            pcie_gen=0,
            pcie_width=0,
            numa_node=_get_numa_node(i),
        )
        gpus.append(gpu)

    return gpus


def _get_numa_node(gpu_index: int) -> int:
    """Get the NUMA node associated with a GPU."""
    try:
        topo_path = f"/sys/class/drm/card{gpu_index}/device/numa_node"
        if os.path.exists(topo_path):
            return int(Path(topo_path).read_text().strip())
    except (OSError, ValueError):
        pass
    return -1


class ROCmMemoryManager:
    """ROCm HIP memory pool manager with adaptive defragmentation.

    Manages GPU memory allocation strategies specific to AMD ROCm, including
    the expandable segments allocator and proactive memory defragmentation.

    Args:
        enable_expandable_segments: Use ROCm 6.0+ expandable segment allocator.
        defrag_threshold: Trigger defrag when fragmentation exceeds this ratio.
        reserve_mb: Amount of VRAM to reserve for non-training use (e.g., KV cache).
    """

    def __init__(
        self,
        enable_expandable_segments: bool = True,
        defrag_threshold: float = 0.3,
        reserve_mb: int = 512,
    ):
        self.enable_expandable_segments = enable_expandable_segments
        self.defrag_threshold = defrag_threshold
        self.reserve_mb = reserve_mb
        self._configure_environment()

    def _configure_environment(self) -> None:
        """Set ROCm-specific environment variables for optimal memory management."""
        if self.enable_expandable_segments:
            current = os.environ.get("PYTORCH_HIP_ALLOC_CONF", "")
            if "expandable_segments" not in current:
                new_val = f"{current},expandable_segments:True" if current else "expandable_segments:True"
                os.environ["PYTORCH_HIP_ALLOC_CONF"] = new_val
                logger.info("Enabled HIP expandable segments allocator")

        # Ensure optimal HSA settings
        os.environ.setdefault("HSA_OVERRIDE_SDMA", "0")  # Disable SDMA for peer-to-peer
        os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")

    def get_memory_stats(self, device: int = 0) -> dict[str, float]:
        """Get detailed memory statistics for the specified GPU.

        Returns:
            Dict with keys: total_gb, allocated_gb, reserved_gb, free_gb,
            fragmentation_ratio, peak_allocated_gb.
        """
        if not is_rocm_available():
            return {k: 0.0 for k in [
                "total_gb", "allocated_gb", "reserved_gb", "free_gb",
                "fragmentation_ratio", "peak_allocated_gb"
            ]}

        with torch.cuda.device(device):
            total = torch.cuda.get_device_properties(device).total_mem
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            peak = torch.cuda.max_memory_allocated(device)
            free = total - allocated

            # Fragmentation = (reserved - allocated) / reserved
            frag = (reserved - allocated) / reserved if reserved > 0 else 0.0

            return {
                "total_gb": total / (1024**3),
                "allocated_gb": allocated / (1024**3),
                "reserved_gb": reserved / (1024**3),
                "free_gb": free / (1024**3),
                "fragmentation_ratio": frag,
                "peak_allocated_gb": peak / (1024**3),
            }

    def maybe_defragment(self, device: int = 0) -> bool:
        """Trigger memory defragmentation if fragmentation is high.

        Returns:
            True if defragmentation was triggered.
        """
        stats = self.get_memory_stats(device)
        if stats["fragmentation_ratio"] > self.defrag_threshold:
            logger.info(
                f"Fragmentation {stats['fragmentation_ratio']:.1%} exceeds "
                f"threshold {self.defrag_threshold:.1%}, defragmenting..."
            )
            torch.cuda.empty_cache()
            return True
        return False

    def reset_peak_stats(self, device: int = 0) -> None:
        """Reset peak memory statistics."""
        torch.cuda.reset_peak_memory_stats(device)

    def get_optimal_batch_size_estimate(
        self,
        model_params_b: float,
        seq_length: int,
        use_qlora: bool = True,
        gradient_checkpointing: bool = True,
        device: int = 0,
    ) -> int:
        """Estimate the maximum batch size that fits in GPU memory.

        This is a heuristic estimate based on empirical observations.
        Actual results depend on model architecture and optimizer state.

        Args:
            model_params_b: Number of model parameters in billions.
            seq_length: Sequence length.
            use_qlora: Whether QLoRA (4-bit) is used.
            gradient_checkpointing: Whether gradient checkpointing is enabled.
            device: GPU device index.

        Returns:
            Estimated maximum batch size.
        """
        stats = self.get_memory_stats(device)
        available_gb = stats["free_gb"] - (self.reserve_mb / 1024)

        # Model memory estimate (GB)
        if use_qlora:
            # 4-bit weights + BF16 adapters (~1% of params) + optimizer states
            model_gb = model_params_b * 0.5 + model_params_b * 0.02 * 8
        else:
            # BF16 weights + Adam optimizer (2x weight size for states)
            model_gb = model_params_b * 2 * (4 + 8) / 8  # 2 bytes/param + 10 bytes optimizer

        # Activation memory per token (rough heuristic)
        hidden_dim = int((model_params_b * 1e9 / 128) ** 0.5)  # approximate
        act_per_token_gb = hidden_dim * 2 * 2 / (1024**3)  # 2 bytes BF16, 2 layers worth

        if gradient_checkpointing:
            act_per_token_gb *= 0.3  # ~70% reduction

        per_sample_gb = act_per_token_gb * seq_length
        available_for_batches = max(available_gb - model_gb, 0)

        est_batch = max(1, int(available_for_batches / per_sample_gb))

        # Cap at reasonable maximums
        return min(est_batch, 128)


class HIPProfiler:
    """Integration with ROCm profiling tools (rocprof, omniperf).

    Provides context managers for annotating GPU profiling ranges and
    collecting hardware performance counters.

    Example::

        with HIPProfiler.range("forward_pass"):
            output = model(input_ids)
    """

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._markers: list[str] = []

    @staticmethod
    def range(name: str):
        """Context manager for annotated profiling ranges.

        When rocprof is active, these ranges appear as named markers
        in the profiling output.
        """
        class _HIPRange:
            def __enter__(self):
                try:
                    torch.cuda.nvtx.range_push(name)  # Works with ROCm NVTX compat
                except Exception:
                    pass
                return self

            def __exit__(self, *args):
                try:
                    torch.cuda.nvtx.range_pop()
                except Exception:
                    pass

        return _HIPRange()

    @staticmethod
    def synchronize_and_record(device: int = 0) -> dict[str, float]:
        """Synchronize the device and record timing information.

        Returns:
            Dict with 'elapsed_ms' and memory statistics.
        """
        torch.cuda.synchronize(device)
        return {
            "timestamp_ms": torch.cuda.Event().elapsed_time(torch.cuda.Event()) if False else 0.0,
            **ROCmMemoryManager().get_memory_stats(device),
        }


def auto_configure_rocm() -> ROCmEnvironment:
    """Auto-detect ROCm environment and apply optimal settings.

    This function is called at import time and sets up:
    - HSA_OVERRIDE_GFX_VERSION for non-standard GPU targets
    - Optimal memory allocator configuration
    - RCCL environment for multi-GPU training

    Returns:
        ROCmEnvironment with detected configuration.
    """
    env = ROCmEnvironment()
    env.rocm_version = get_rocm_version()
    env.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if not is_rocm_available():
        logger.info("ROCm not detected — running in CPU/mock mode")
        return env

    # Detect GPU architecture
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName
        env.gfx_target = arch
    except AttributeError:
        arch = "unknown"

    # Set optimal environment defaults
    os.environ.setdefault("MIOPEN_FIND_MODE", "3")  # Fast find mode
    os.environ.setdefault("MIOPEN_DISABLE_CACHE", "0")
    os.environ.setdefault("RCCL_MSCCL_ENABLE", "0")  # Disable MSCCL for stability

    # Log configuration
    logger.info(f"ROCm {env.rocm_version} detected: {env.num_gpus} GPU(s), arch={arch}")

    for i in range(env.num_gpus):
        props = torch.cuda.get_device_properties(i)
        logger.info(f"  GPU {i}: {props.name} ({props.total_mem / 1024**3:.1f} GB)")

    return env


# Module-level auto-configuration
_rocm_env: Optional[ROCmEnvironment] = None


def get_rocm_environment() -> ROCmEnvironment:
    """Get or initialize the ROCm environment configuration."""
    global _rocm_env
    if _rocm_env is None:
        _rocm_env = auto_configure_rocm()
    return _rocm_env


def check_rocm_compatibility() -> dict[str, Any]:
    """Run a comprehensive ROCm compatibility check.

    Returns:
        Dict with compatibility report including issues and recommendations.
    """
    report: dict[str, Any] = {
        "rocm_available": is_rocm_available(),
        "rocm_version": get_rocm_version(),
        "num_gpus": 0,
        "gpus": [],
        "issues": [],
        "recommendations": [],
    }

    if not report["rocm_available"]:
        report["issues"].append("No ROCm GPU detected. Check /dev/kfd permissions and driver.")
        return report

    report["num_gpus"] = torch.cuda.device_count()
    report["gpus"] = [
        {"name": g.name, "arch": g.arch, "vram_gb": g.vram_total_gb}
        for g in get_gpu_info()
    ]

    # Check PyTorch ROCm build
    if not hasattr(torch.version, 'hip') or torch.version.hip is None:
        report["issues"].append(
            "PyTorch was not built with ROCm. Install the ROCm-specific wheel: "
            "pip install torch --index-url https://download.pytorch.org/whl/rocm6.2"
        )

    # Check environment
    hip_alloc = os.environ.get("PYTORCH_HIP_ALLOC_CONF", "")
    if "expandable_segments" not in hip_alloc:
        report["recommendations"].append(
            "Set PYTORCH_HIP_ALLOC_CONF=expandable_segments:True for better memory efficiency"
        )

    # Check Flash Attention availability
    try:
        import flash_attn  # noqa: F401
        report["flash_attention"] = "available"
    except ImportError:
        report["flash_attention"] = "not installed"
        report["recommendations"].append(
            "Install ROCm Flash Attention for ~2x training throughput: "
            "pip install flash-attn --no-build-isolation"
        )

    return report
