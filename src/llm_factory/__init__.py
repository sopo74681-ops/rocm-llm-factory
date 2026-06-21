"""
ROCm LLM Factory
=================

A production-grade framework for memory-efficient fine-tuning of Large Language
Models on AMD ROCm GPUs. Supports QLoRA, LoRA, full fine-tuning, GPTQ/AWQ
quantization, and multi-GPU distributed training.

Example usage::

    from llm_factory import LLMTrainer, DataPipeline, ModelQuantizer

    trainer = LLMTrainer.from_config("configs/llama_7b_qlora.yaml")
    data = DataPipeline(dataset="tatsu-lab/alpaca", template="alpaca")
    trainer.train(data)
"""

__version__ = "0.5.0"
__author__ = "AMD AI Research Labs"
__license__ = "MIT"

from llm_factory.trainer import LLMTrainer
from llm_factory.data_pipeline import DataPipeline
from llm_factory.quantizer import ModelQuantizer
from llm_factory.rocm_utils import ROCmMemoryManager, get_rocm_version, is_rocm_available

__all__ = [
    "LLMTrainer",
    "DataPipeline",
    "ModelQuantizer",
    "ROCmMemoryManager",
    "get_rocm_version",
    "is_rocm_available",
]
