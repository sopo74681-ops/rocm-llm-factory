"""Example: Fine-tune LLaMA 7B with QLoRA on ROCm."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml
import logging
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.llm_factory.trainer import Trainer, TrainConfig
from src.llm_factory.data_pipeline import DataPipeline, DataConfig
from src.llm_factory.rocm_utils import setup_rocm_env, get_rocm_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    # Load config
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/llama_7b_qlora.yaml"
    cfg = load_config(config_path)

    # Setup ROCm
    rocm_env = cfg.get("rocm", {})
    setup_rocm_env(rocm_env)
    device = get_rocm_device()
    logger.info(f"using device: {device}")

    # Load tokenizer
    model_name = cfg["model"]["name"]
    logger.info(f"loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Quantization config
    qcfg = cfg.get("quantization", {})
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=qcfg.get("load_in_4bit", True),
        bnb_4bit_compute_dtype=getattr(__import__("torch"), qcfg.get("bnb_4bit_compute_dtype", "bfloat16")),
        bnb_4bit_use_double_quant=qcfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_quant_type=qcfg.get("bnb_4bit_quant_type", "nf4"),
    )

    # Load model
    logger.info(f"loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=getattr(__import__("torch"), cfg["model"].get("torch_dtype", "bfloat16")),
    )

    # Prepare for QLoRA
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # LoRA config
    lora_cfg = cfg.get("lora", {})
    lora_config = LoraConfig(
        r=lora_cfg.get("r", 64),
        lora_alpha=lora_cfg.get("lora_alpha", 16),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
    )

    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    logger.info(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    # Data pipeline
    data_cfg = DataConfig(**cfg.get("data", {}))
    pipeline = DataPipeline(data_cfg, tokenizer)
    train_loader, val_loader = pipeline.get_dataloaders(
        batch_size=cfg["training"].get("per_device_train_batch_size", 4)
    )

    # Training config
    train_cfg = TrainConfig(**{k: v for k, v in cfg["training"].items() if k in TrainConfig.__dataclass_fields__})

    # Train
    trainer = Trainer(model, train_cfg, tokenizer=tokenizer)
    trainer.train(train_loader, val_loader)

    logger.info("training complete!")


if __name__ == "__main__":
    main()
