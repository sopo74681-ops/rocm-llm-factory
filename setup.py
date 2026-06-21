#!/usr/bin/env python3
"""
ROCm LLM Factory - Memory-efficient LLM fine-tuning for AMD ROCm GPUs.

Supports QLoRA, LoRA, and full fine-tuning with ROCm-specific optimizations
including HIP memory management, CK Flash Attention, and multi-GPU training.
"""

from setuptools import setup, find_packages
from pathlib import Path
import re

# Read version from __init__.py
init_file = Path(__file__).parent / "src" / "llm_factory" / "__init__.py"
version = re.search(r'__version__\s*=\s*"([^"]+)"', init_file.read_text()).group(1)

# Read long description from README
long_description = Path("README.md").read_text(encoding="utf-8")

# Core dependencies (install_requires)
core_deps = [
    "torch>=2.1.0",
    "transformers>=4.40.0",
    "peft>=0.10.0",
    "datasets>=2.18.0",
    "accelerate>=0.29.0",
    "tokenizers>=0.19.0",
    "trl>=0.8.0",
    "safetensors>=0.4.0",
    "pydantic>=2.0.0",
    "pyyaml>=6.0",
    "click>=8.0.0",
    "rich>=13.0.0",
    "numpy>=1.24.0",
    "tqdm>=4.66.0",
    "psutil>=5.9.0",
    "packaging>=23.0",
    "huggingface-hub>=0.22.0",
    "sentencepiece>=0.2.0",
    "protobuf>=4.25.0",
]

setup(
    name="rocm-llm-factory",
    version=version,
    author="AMD AI Research Labs",
    author_email="rocm-llm-factory@amd.com",
    description="Memory-efficient LLM fine-tuning framework for AMD ROCm GPUs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/amd-labs/rocm-llm-factory",
    project_urls={
        "Bug Tracker": "https://github.com/amd-labs/rocm-llm-factory/issues",
        "Documentation": "https://amd-labs.github.io/rocm-llm-factory/",
        "Source Code": "https://github.com/amd-labs/rocm-llm-factory",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10,<3.13",
    install_requires=core_deps,
    extras_require={
        "quantization": [
            "bitsandbytes>=0.43.0",
            "auto-gptq>=0.7.0",
            "autoawq>=0.2.0",
        ],
        "distributed": [
            "deepspeed>=0.14.0",
        ],
        "tracking": [
            "tensorboard>=2.16.0",
            "wandb>=0.16.0",
            "mlflow>=2.12.0",
        ],
        "dev": [
            "pytest>=8.0.0",
            "pytest-cov>=5.0.0",
            "pytest-xdist>=3.5.0",
            "ruff>=0.4.0",
            "mypy>=1.9.0",
            "pre-commit>=3.7.0",
            "black>=24.0.0",
            "isort>=5.13.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=2.0.0",
            "sphinx-autodoc-typehints>=2.0.0",
            "myst-parser>=3.0.0",
        ],
        "all": [
            "bitsandbytes>=0.43.0",
            "auto-gptq>=0.7.0",
            "autoawq>=0.2.0",
            "deepspeed>=0.14.0",
            "tensorboard>=2.16.0",
            "wandb>=0.16.0",
            "mlflow>=2.12.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "llm-factory=llm_factory.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Hardware :: GPU",
    ],
    keywords=[
        "llm",
        "fine-tuning",
        "rocm",
        "amd",
        "qlora",
        "lora",
        "gpu",
        "hip",
        "instinct",
        "mi300x",
    ],
)
