"""Tests for LLM Factory trainer and data pipeline."""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestTrainConfig:
    def test_default_config(self):
        from src.llm_factory.trainer import TrainConfig
        cfg = TrainConfig()
        assert cfg.num_train_epochs == 3
        assert cfg.learning_rate == 2e-4
        assert cfg.gradient_checkpointing is True

    def test_custom_config(self):
        from src.llm_factory.trainer import TrainConfig
        cfg = TrainConfig(num_train_epochs=5, learning_rate=1e-5, bf16=False)
        assert cfg.num_train_epochs == 5
        assert cfg.learning_rate == 1e-5
        assert cfg.bf16 is False


class TestDataPipeline:
    def test_format_alpaca_prompt(self):
        from src.llm_factory.data_pipeline import format_alpaca_prompt
        sample = {"instruction": "Translate to French", "input": "Hello", "output": "Bonjour"}
        result = format_alpaca_prompt(sample)
        assert "### Instruction:" in result
        assert "Translate to French" in result
        assert "### Input:" in result
        assert "### Response:" in result

    def test_format_alpaca_no_input(self):
        from src.llm_factory.data_pipeline import format_alpaca_prompt
        sample = {"instruction": "Explain AI", "input": "", "output": "AI is..."}
        result = format_alpaca_prompt(sample)
        assert "### Input:" not in result

    def test_format_sharegpt(self):
        from src.llm_factory.data_pipeline import format_sharegpt_prompt
        sample = {"conversations": [
            {"from": "human", "value": "Hi"},
            {"from": "gpt", "value": "Hello!"},
        ]}
        result = format_sharegpt_prompt(sample)
        assert "### Human:" in result
        assert "### Assistant:" in result

    def test_text_dataset(self):
        from src.llm_factory.data_pipeline import TextDataset
        encodings = [
            {"input_ids": torch.zeros(10, dtype=torch.long), "labels": torch.zeros(10, dtype=torch.long)},
            {"input_ids": torch.ones(10, dtype=torch.long), "labels": torch.ones(10, dtype=torch.long)},
        ]
        ds = TextDataset(encodings)
        assert len(ds) == 2
        assert ds[0]["input_ids"].sum() == 0
        assert ds[1]["input_ids"].sum() == 10


class TestQuantConfig:
    def test_default_quant_config(self):
        from src.llm_factory.quantizer import QuantConfig
        cfg = QuantConfig()
        assert cfg.method == "gptq"
        assert cfg.bits == 4
        assert cfg.group_size == 128

    def test_awq_config(self):
        from src.llm_factory.quantizer import QuantConfig
        cfg = QuantConfig(method="awq", bits=8)
        assert cfg.method == "awq"
        assert cfg.bits == 8


class TestROCmUtils:
    def test_setup_rocm_env(self):
        from src.llm_factory.rocm_utils import setup_rocm_env
        # Should not raise
        setup_rocm_env({"hip_visible_devices": "0"})

    def test_get_memory_info_no_gpu(self):
        from src.llm_factory.rocm_utils import get_rocm_memory_info
        # Should return empty dict if no GPU
        info = get_rocm_memory_info()
        assert isinstance(info, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
