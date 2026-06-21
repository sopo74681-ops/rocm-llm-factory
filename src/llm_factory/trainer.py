"""
Core training module for ROCm LLM Factory.

Provides the LLMTrainer class that orchestrates the full fine-tuning pipeline
including model loading, LoRA/QLoRA injection, data loading, and the training
loop with ROCm-specific optimizations.

Typical usage::

    trainer = LLMTrainer.from_config("configs/llama_7b_qlora.yaml")
    trainer.train(data_pipeline)

    # Or manually:
    trainer = LLMTrainer(model_name="meta-llama/Llama-3.1-8B", lora_config={...})
    trainer.train(dataset, num_epochs=3)
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import time
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

import torch
import torch.nn as nn
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from llm_factory.rocm_utils import (
    FlashAttentionBackend,
    HIPProfiler,
    ROCmMemoryManager,
    get_rocm_environment,
    is_rocm_available,
)
from llm_factory.data_pipeline import DataPipeline

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Configuration dataclasses
# ─────────────────────────────────────────────────────────────────────

@dataclass
class LoRAConfig:
    """Configuration for Low-Rank Adaptation."""
    r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: str = "CAUSAL_LM"
    use_rslora: bool = False  # Rank-stabilized LoRA


@dataclass
class QuantizationConfig:
    """Configuration for model quantization during training."""
    method: Literal["bnb_4bit", "bnb_8bit", "none"] = "bnb_4bit"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class TrainingConfig:
    """Training hyperparameters and settings."""
    num_epochs: int = 3
    per_device_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2.0e-4
    lr_scheduler: Literal["cosine", "linear", "constant", "cosine_with_restarts"] = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    gradient_checkpointing_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"use_reentrant": False}
    )
    max_steps: Optional[int] = None
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 3
    logging_steps: int = 10
    seed: int = 42
    dataloader_num_workers: int = 4
    neftune_noise_alpha: Optional[float] = None  # NEFTune


@dataclass
class ROCmConfig:
    """ROCm-specific configuration."""
    flash_attention: FlashAttentionBackend = FlashAttentionBackend.CK
    memory_allocator: str = "expandable_segments"
    hip_graphs: bool = False  # HIP graphs (experimental)
    compile_model: bool = False  # torch.compile with ROCm backend
    compile_mode: str = "reduce-overhead"
    numa_aware: bool = True
    profile: bool = False
    profile_steps: int = 100


@dataclass
class ExperimentConfig:
    """Experiment tracking and output configuration."""
    output_dir: str = "./outputs"
    run_name: Optional[str] = None
    report_to: list[str] = field(default_factory=lambda: ["tensorboard"])
    hub_model_id: Optional[str] = None
    push_to_hub: bool = False


# ─────────────────────────────────────────────────────────────────────
# Main Trainer
# ─────────────────────────────────────────────────────────────────────

class LLMTrainer:
    """Production-grade LLM fine-tuning trainer for AMD ROCm GPUs.

    Handles the complete training lifecycle:
        1. Model loading with optional quantization
        2. LoRA/QLoRA adapter injection
        3. Dataset tokenization and batching
        4. Mixed-precision training loop
        5. Evaluation, checkpointing, and logging

    Args:
        model_name: HuggingFace model identifier or local path.
        lora_config: LoRA adapter configuration.
        quantization_config: Quantization settings for QLoRA.
        training_config: Training hyperparameters.
        rocm_config: ROCm-specific optimization settings.
        experiment_config: Output and tracking configuration.
    """

    def __init__(
        self,
        model_name: str,
        lora_config: Optional[LoRAConfig] = None,
        quantization_config: Optional[QuantizationConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        rocm_config: Optional[ROCmConfig] = None,
        experiment_config: Optional[ExperimentConfig] = None,
    ):
        self.model_name = model_name
        self.lora_config = lora_config or LoRAConfig()
        self.quant_config = quantization_config or QuantizationConfig()
        self.train_config = training_config or TrainingConfig()
        self.rocm_config = rocm_config or ROCmConfig()
        self.exp_config = experiment_config or ExperimentConfig()

        # Internal state
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizerBase] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler = None
        self.memory_manager: Optional[ROCmMemoryManager] = None
        self._global_step: int = 0
        self._epoch: int = 0
        self._best_eval_loss: float = float("inf")
        self._train_losses: list[float] = []
        self._eval_losses: list[float] = []
        self._wandb_run = None
        self._tb_writer = None

        # Distributed state
        self._is_distributed = dist.is_initialized()
        self._local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self._world_size = dist.get_world_size() if self._is_distributed else 1
        self._is_main = self._local_rank == 0

        # ROCm environment
        self._rocm_env = get_rocm_environment()

    @classmethod
    def from_config(cls, config_path: str) -> LLMTrainer:
        """Create a trainer from a YAML configuration file.

        Args:
            config_path: Path to YAML configuration file.

        Returns:
            Configured LLMTrainer instance.
        """
        with open(config_path) as f:
            raw = yaml.safe_load(f)

        model_name = raw["model"]["name"]

        lora_config = LoRAConfig(**raw.get("lora", {}))
        quant_config = QuantizationConfig(**raw.get("quantization", {}))
        train_config = TrainingConfig(**raw.get("training", {}))
        rocm_config = ROCmConfig(**{
            k: FlashAttentionBackend(v) if k == "flash_attention" else v
            for k, v in raw.get("rocm", {}).items()
        })
        exp_config = ExperimentConfig(**raw.get("experiment", {}))

        return cls(
            model_name=model_name,
            lora_config=lora_config,
            quantization_config=quant_config,
            training_config=train_config,
            rocm_config=rocm_config,
            experiment_config=exp_config,
        )

    # ─────────────────────────────────────────────────────────────
    # Model Setup
    # ─────────────────────────────────────────────────────────────

    def _setup_memory_manager(self) -> None:
        """Initialize ROCm memory manager with configured settings."""
        self.memory_manager = ROCmMemoryManager(
            enable_expandable_segments=(
                self.rocm_config.memory_allocator == "expandable_segments"
            ),
        )
        if self._is_main:
            stats = self.memory_manager.get_memory_stats(0)
            logger.info(f"GPU Memory: {stats['total_gb']:.1f} GB total, "
                        f"{stats['free_gb']:.1f} GB available")

    def _load_tokenizer(self) -> PreTrainedTokenizerBase:
        """Load and configure the tokenizer."""
        logger.info(f"Loading tokenizer: {self.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right",
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Optimize tokenizer thread count for ROCm systems
        tokenizer.model_max_length = 4096  # Will be overridden by data pipeline

        return tokenizer

    def _build_quantization_config(self):
        """Build transformers BitsAndBytes config for QLoRA."""
        if self.quant_config.method == "none":
            return None

        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise ImportError(
                "bitsandbytes is required for quantization. Install with: "
                "pip install bitsandbytes"
            )

        compute_dtype = getattr(torch, self.quant_config.bnb_4bit_compute_dtype)

        if self.quant_config.method == "bnb_4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type=self.quant_config.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.quant_config.bnb_4bit_use_double_quant,
            )
        elif self.quant_config.method == "bnb_8bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(f"Unknown quantization method: {self.quant_config.method}")

    def _load_model(self) -> PreTrainedModel:
        """Load the base model with optional quantization and ROCm optimizations.

        Returns:
            The loaded (and optionally quantized) model.
        """
        logger.info(f"Loading model: {self.model_name}")

        # Determine compute dtype
        if self.train_config.bf16:
            dtype = torch.bfloat16
        elif self.train_config.fp16:
            dtype = torch.float16
        else:
            dtype = torch.float32

        # Build model kwargs
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": dtype,
            "device_map": "auto" if not self._is_distributed else {"": self._local_rank},
        }

        # Add quantization config
        bnb_config = self._build_quantization_config()
        if bnb_config is not None:
            model_kwargs["quantization_config"] = bnb_config

        # Configure Flash Attention
        if self.rocm_config.flash_attention != FlashAttentionBackend.NONE:
            model_kwargs["attn_implementation"] = "flash_attention_2"
            logger.info(f"Using Flash Attention backend: {self.rocm_config.flash_attention.value}")

        # Load model
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)

        # Prepare for k-bit training if quantized
        if bnb_config is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=self.train_config.gradient_checkpointing,
                gradient_checkpointing_kwargs=self.train_config.gradient_checkpointing_kwargs,
            )
        else:
            # Enable gradient checkpointing for non-quantized models
            if self.train_config.gradient_checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=self.train_config.gradient_checkpointing_kwargs,
                )

        # Enable input gradients (required for LoRA with gradient checkpointing)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        return model

    def _inject_lora(self, model: PreTrainedModel) -> PeftModel:
        """Inject LoRA adapters into the model.

        Args:
            model: The base model (optionally quantized).

        Returns:
            Model with LoRA adapters applied.
        """
        logger.info(
            f"Injecting LoRA: r={self.lora_config.r}, "
            f"alpha={self.lora_config.lora_alpha}, "
            f"targets={self.lora_config.target_modules}"
        )

        peft_config = LoraConfig(
            r=self.lora_config.r,
            lora_alpha=self.lora_config.lora_alpha,
            lora_dropout=self.lora_config.lora_dropout,
            target_modules=self.lora_config.target_modules,
            bias=self.lora_config.bias,
            task_type=TaskType.CAUSAL_LM,
            use_rslora=self.lora_config.use_rslora,
        )

        model = get_peft_model(model, peft_config)

        # Log trainable parameter count
        trainable, total = self._count_parameters(model)
        if self._is_main:
            logger.info(f"Trainable parameters: {trainable:,} / {total:,} "
                        f"({100 * trainable / total:.2f}%)")

        return model

    @staticmethod
    def _count_parameters(model: nn.Module) -> tuple[int, int]:
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        return trainable, total

    # ─────────────────────────────────────────────────────────────
    # Optimizer & Scheduler
    # ─────────────────────────────────────────────────────────────

    def _create_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Create AdamW optimizer with proper weight decay handling."""
        # Separate parameters that should/shouldn't have weight decay
        decay_params = []
        no_decay_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if any(nd in name for nd in ["bias", "LayerNorm", "layernorm", "norm"]):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer_groups = [
            {"params": decay_params, "weight_decay": self.train_config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(
            optimizer_groups,
            lr=self.train_config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        return optimizer

    def _create_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        num_training_steps: int,
    ):
        """Create learning rate scheduler."""
        num_warmup_steps = int(num_training_steps * self.train_config.warmup_ratio)

        scheduler_map = {
            "cosine": get_cosine_schedule_with_warmup,
            "linear": get_linear_schedule_with_warmup,
        }

        scheduler_fn = scheduler_map.get(
            self.train_config.lr_scheduler,
            get_cosine_schedule_with_warmup,
        )

        return scheduler_fn(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )

    # ─────────────────────────────────────────────────────────────
    # Mixed Precision
    # ─────────────────────────────────────────────────────────────

    def _get_amp_context(self):
        """Get the appropriate mixed-precision autocast context."""
        if not is_rocm_available():
            return nullcontext()

        if self.train_config.bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        elif self.train_config.fp16:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _get_grad_scaler(self):
        """Get gradient scaler for FP16 training (not needed for BF16)."""
        if self.train_config.fp16 and not self.train_config.bf16:
            return torch.amp.GradScaler("cuda")
        return None

    # ─────────────────────────────────────────────────────────────
    # Checkpointing
    # ─────────────────────────────────────────────────────────────

    def _save_checkpoint(self, step: int, eval_loss: Optional[float] = None) -> str:
        """Save a training checkpoint.

        Saves:
        - LoRA adapter weights (via PEFT)
        - Optimizer and scheduler state
        - Training state (step, epoch, losses)
        - Configuration snapshot

        Returns:
            Path to the saved checkpoint directory.
        """
        checkpoint_dir = Path(self.exp_config.output_dir) / f"checkpoint-{step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save PEFT adapter
        if isinstance(self.model, PeftModel):
            self.model.save_pretrained(str(checkpoint_dir))
        else:
            torch.save(self.model.state_dict(), checkpoint_dir / "model.pt")

        # Save tokenizer
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(str(checkpoint_dir))

        # Save training state
        state = {
            "global_step": self._global_step,
            "epoch": self._epoch,
            "best_eval_loss": self._best_eval_loss,
            "train_losses": self._train_losses[-100:],  # Keep last 100
            "eval_losses": self._eval_losses,
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "random_state": torch.random.get_rng_state().tolist(),
        }
        if eval_loss is not None:
            state["eval_loss"] = eval_loss

        torch.save(state, checkpoint_dir / "training_state.pt")

        # Save config
        import json
        config_snapshot = {
            "model_name": self.model_name,
            "lora": self.lora_config.__dict__,
            "quantization": self.quant_config.__dict__,
            "training": self.train_config.__dict__,
            "rocm": {k: v.value if isinstance(v, FlashAttentionBackend) else v
                     for k, v in self.rocm_config.__dict__.items()},
        }
        (checkpoint_dir / "config_snapshot.json").write_text(
            json.dumps(config_snapshot, indent=2)
        )

        # Rotate old checkpoints
        self._rotate_checkpoints()

        if self._is_main:
            logger.info(f"Checkpoint saved: {checkpoint_dir}")

        return str(checkpoint_dir)

    def _rotate_checkpoints(self) -> None:
        """Remove old checkpoints beyond save_total_limit."""
        if self.train_config.save_total_limit is None or self.train_config.save_total_limit < 1:
            return

        output_dir = Path(self.exp_config.output_dir)
        checkpoints = sorted(
            [d for d in output_dir.iterdir() if d.name.startswith("checkpoint-")],
            key=lambda d: int(d.name.split("-")[-1]),
        )

        while len(checkpoints) > self.train_config.save_total_limit:
            oldest = checkpoints.pop(0)
            logger.info(f"Removing old checkpoint: {oldest}")
            import shutil
            shutil.rmtree(oldest)

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Resume training from a checkpoint."""
        ckpt_dir = Path(checkpoint_path)

        state = torch.load(ckpt_dir / "training_state.pt", weights_only=False)
        self._global_step = state["global_step"]
        self._epoch = state["epoch"]
        self._best_eval_loss = state.get("best_eval_loss", float("inf"))

        if self.optimizer and state.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if self.scheduler and state.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(state["scheduler_state_dict"])

        logger.info(
            f"Resumed from checkpoint step {self._global_step}, "
            f"epoch {self._epoch}, best eval loss {self._best_eval_loss:.4f}"
        )

    # ─────────────────────────────────────────────────────────────
    # Experiment Tracking
    # ─────────────────────────────────────────────────────────────

    def _setup_tracking(self) -> None:
        """Initialize experiment tracking backends (W&B, TensorBoard, MLflow)."""
        if not self._is_main:
            return

        for tracker in self.exp_config.report_to:
            if tracker == "wandb":
                try:
                    import wandb
                    self._wandb_run = wandb.init(
                        project="rocm-llm-factory",
                        name=self.exp_config.run_name,
                        config={
                            "model": self.model_name,
                            "lora": self.lora_config.__dict__,
                            "training": self.train_config.__dict__,
                        },
                        resume="allow",
                    )
                    logger.info("W&B tracking initialized")
                except Exception as e:
                    logger.warning(f"Failed to initialize W&B: {e}")

            elif tracker == "tensorboard":
                try:
                    from torch.utils.tensorboard import SummaryWriter
                    tb_dir = Path(self.exp_config.output_dir) / "tb_logs"
                    self._tb_writer = SummaryWriter(str(tb_dir))
                    logger.info(f"TensorBoard logs: {tb_dir}")
                except Exception as e:
                    logger.warning(f"Failed to initialize TensorBoard: {e}")

            elif tracker == "mlflow":
                try:
                    import mlflow
                    mlflow.set_experiment("rocm-llm-factory")
                    mlflow.start_run(run_name=self.exp_config.run_name)
                    mlflow.log_params({
                        "model": self.model_name,
                        "lora_r": self.lora_config.r,
                        "lr": self.train_config.learning_rate,
                        "batch_size": self.train_config.per_device_batch_size,
                    })
                    logger.info("MLflow tracking initialized")
                except Exception as e:
                    logger.warning(f"Failed to initialize MLflow: {e}")

    def _log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log metrics to all active tracking backends."""
        if not self._is_main:
            return

        if self._wandb_run is not None:
            import wandb
            wandb.log(metrics, step=step)

        if self._tb_writer is not None:
            for key, value in metrics.items():
                self._tb_writer.add_scalar(key, value, step)

        try:
            import mlflow
            mlflow.log_metrics(metrics, step=step)
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────
    # Training Loop
    # ─────────────────────────────────────────────────────────────

    def train(
        self,
        data: Union[DataPipeline, Dataset, str],
        eval_data: Optional[Union[DataPipeline, Dataset]] = None,
        resume_from_checkpoint: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run the full training pipeline.

        Args:
            data: Training data as DataPipeline, Dataset, or HF dataset name.
            eval_data: Optional evaluation data.
            resume_from_checkpoint: Path to checkpoint directory for resuming.

        Returns:
            Dict with training summary (losses, metrics, paths).
        """
        training_start = time.time()

        # ── Setup Phase ──
        self._setup_memory_manager()
        self._setup_tracking()

        # Set random seed
        torch.manual_seed(self.train_config.seed)
        if is_rocm_available():
            torch.cuda.manual_seed_all(self.train_config.seed)

        # Load model and tokenizer
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()
        self.model = self._inject_lora(self.model)

        # Move to device
        device = torch.device("cuda" if is_rocm_available() else "cpu")
        if not isinstance(self.model, PeftModel):
            self.model = self.model.to(device)

        # Ensure model is in training mode
        self.model.train()

        # ── Data Setup ──
        if isinstance(data, str):
            data = DataPipeline(dataset=data, tokenizer=self.tokenizer)
        if isinstance(data, DataPipeline):
            data.tokenizer = self.tokenizer
            data = data.build()

        train_dataloader = DataLoader(
            data,
            batch_size=self.train_config.per_device_batch_size,
            shuffle=True,
            num_workers=self.train_config.dataloader_num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=self._default_collate_fn,
        )

        eval_dataloader = None
        if eval_data is not None:
            if isinstance(eval_data, DataPipeline):
                eval_data.tokenizer = self.tokenizer
                eval_data = eval_data.build()
            eval_dataloader = DataLoader(
                eval_data,
                batch_size=self.train_config.per_device_batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True,
                collate_fn=self._default_collate_fn,
            )

        # ── Optimizer & Scheduler ──
        num_update_steps = (
            len(train_dataloader)
            * self.train_config.num_epochs
            // self.train_config.gradient_accumulation_steps
        )
        if self.train_config.max_steps is not None:
            num_update_steps = min(num_update_steps, self.train_config.max_steps)

        self.optimizer = self._create_optimizer(self.model)
        self.scheduler = self._create_scheduler(self.optimizer, num_update_steps)

        # Resume from checkpoint
        if resume_from_checkpoint:
            self._load_checkpoint(resume_from_checkpoint)

        # ── Gradient Scaler ──
        scaler = self._get_grad_scaler()
        amp_ctx = self._get_amp_context()

        # ── torch.compile (experimental for ROCm) ──
        if self.rocm_config.compile_model and hasattr(torch, "compile"):
            logger.info(f"Compiling model with mode={self.rocm_config.compile_mode}")
            try:
                self.model = torch.compile(
                    self.model,
                    mode=self.rocm_config.compile_mode,
                    backend="inductor",
                )
            except Exception as e:
                logger.warning(f"torch.compile failed, continuing without: {e}")

        # ── Profiling ──
        profiler = None
        if self.rocm_config.profile:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if is_rocm_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profiler = torch.profiler.profile(
                activities=activities,
                schedule=torch.profiler.schedule(
                    wait=10, warmup=5,
                    active=self.rocm_config.profile_steps, repeat=1
                ),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(
                    str(Path(self.exp_config.output_dir) / "profiler")
                ),
                record_shapes=True,
                profile_memory=True,
            )

        # ── Training Loop ──
        logger.info("=" * 60)
        logger.info("Starting Training")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Epochs: {self.train_config.num_epochs}")
        logger.info(f"  Batch size (per device): {self.train_config.per_device_batch_size}")
        logger.info(f"  Gradient accumulation steps: {self.train_config.gradient_accumulation_steps}")
        logger.info(f"  Effective batch size: {self._effective_batch_size}")
        logger.info(f"  Total update steps: {num_update_steps}")
        logger.info(f"  Learning rate: {self.train_config.learning_rate}")
        logger.info(f"  Mixed precision: {'BF16' if self.train_config.bf16 else 'FP16' if self.train_config.fp16 else 'FP32'}")
        logger.info("=" * 60)

        if profiler:
            profiler.__enter__()

        try:
            for epoch in range(self.train_config.num_epochs):
                self._epoch = epoch
                epoch_loss = 0.0
                epoch_steps = 0

                for batch_idx, batch in enumerate(train_dataloader):
                    # Move batch to device
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                             for k, v in batch.items()}

                    with HIPProfiler.range("forward"):
                        with amp_ctx:
                            outputs = self.model(**batch)
                            loss = outputs.loss / self.train_config.gradient_accumulation_steps

                    if profiler:
                        profiler.step()

                    # Backward pass
                    with HIPProfiler.range("backward"):
                        if scaler is not None:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()

                    # Optimizer step (after accumulation)
                    if (batch_idx + 1) % self.train_config.gradient_accumulation_steps == 0:
                        with HIPProfiler.range("optimizer_step"):
                            # Gradient clipping
                            if self.train_config.max_grad_norm > 0:
                                if scaler is not None:
                                    scaler.unscale_(self.optimizer)
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(),
                                    self.train_config.max_grad_norm,
                                )

                            # Optimizer step
                            if scaler is not None:
                                scaler.step(self.optimizer)
                                scaler.update()
                            else:
                                self.optimizer.step()

                            self.scheduler.step()
                            self.optimizer.zero_grad(set_to_none=True)

                            self._global_step += 1

                            # Memory management
                            if self.memory_manager and self._global_step % 50 == 0:
                                self.memory_manager.maybe_defragment(0)

                        # Logging
                        real_loss = loss.item() * self.train_config.gradient_accumulation_steps
                        epoch_loss += real_loss
                        epoch_steps += 1
                        self._train_losses.append(real_loss)

                        if self._global_step % self.train_config.logging_steps == 0:
                            avg_loss = sum(self._train_losses[-20:]) / len(self._train_losses[-20:])
                            lr = self.scheduler.get_last_lr()[0]

                            mem_stats = (
                                self.memory_manager.get_memory_stats(0)
                                if self.memory_manager else {}
                            )

                            metrics = {
                                "train/loss": real_loss,
                                "train/avg_loss": avg_loss,
                                "train/learning_rate": lr,
                                "train/epoch": epoch + (batch_idx + 1) / len(train_dataloader),
                                "train/global_step": self._global_step,
                                "memory/allocated_gb": mem_stats.get("allocated_gb", 0),
                                "memory/peak_gb": mem_stats.get("peak_allocated_gb", 0),
                            }
                            self._log_metrics(metrics, self._global_step)

                            if self._is_main and self._global_step % (self.train_config.logging_steps * 5) == 0:
                                logger.info(
                                    f"Step {self._global_step}/{num_update_steps} | "
                                    f"Loss: {real_loss:.4f} | Avg: {avg_loss:.4f} | "
                                    f"LR: {lr:.2e} | "
                                    f"Mem: {mem_stats.get('allocated_gb', 0):.1f}GB"
                                )

                        # Evaluation
                        if (eval_dataloader is not None and
                                self._global_step % self.train_config.eval_steps == 0):
                            eval_loss = self._evaluate(eval_dataloader, device, amp_ctx)
                            self._eval_losses.append(eval_loss)
                            self._log_metrics({"eval/loss": eval_loss}, self._global_step)

                            if eval_loss < self._best_eval_loss:
                                self._best_eval_loss = eval_loss
                                if self._is_main:
                                    self._save_checkpoint(self._global_step, eval_loss)

                            self.model.train()

                        # Periodic checkpoint
                        if self._global_step % self.train_config.save_steps == 0:
                            if self._is_main:
                                self._save_checkpoint(self._global_step)

                        # Max steps check
                        if (self.train_config.max_steps is not None and
                                self._global_step >= self.train_config.max_steps):
                            break

                # End of epoch
                avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
                if self._is_main:
                    logger.info(f"Epoch {epoch + 1} complete — avg loss: {avg_epoch_loss:.4f}")

                if (self.train_config.max_steps is not None and
                        self._global_step >= self.train_config.max_steps):
                    break

        finally:
            if profiler:
                profiler.__exit__(None, None, None)

        # ── Save Final Model ──
        if self._is_main:
            final_dir = Path(self.exp_config.output_dir) / "final"
            self._save_final_model(str(final_dir))

        # ── Cleanup ──
        training_time = time.time() - training_start
        summary = {
            "model": self.model_name,
            "total_steps": self._global_step,
            "total_epochs": self._epoch + 1,
            "final_train_loss": self._train_losses[-1] if self._train_losses else 0,
            "best_eval_loss": self._best_eval_loss,
            "training_time_seconds": training_time,
            "training_time_human": _format_duration(training_time),
            "output_dir": self.exp_config.output_dir,
        }

        if self._is_main:
            logger.info("=" * 60)
            logger.info("Training Complete")
            for k, v in summary.items():
                logger.info(f"  {k}: {v}")
            logger.info("=" * 60)

        # Save training summary
        if self._is_main:
            summary_path = Path(self.exp_config.output_dir) / "training_summary.json"
            summary_path.write_text(json.dumps(summary, indent=2))

        return summary

    def _evaluate(
        self,
        eval_dataloader: DataLoader,
        device: torch.device,
        amp_ctx,
    ) -> float:
        """Run evaluation loop and return average loss."""
        self.model.eval()
        total_loss = 0.0
        total_steps = 0

        with torch.no_grad():
            for batch in eval_dataloader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                with amp_ctx:
                    outputs = self.model(**batch)
                total_loss += outputs.loss.item()
                total_steps += 1

                if total_steps >= 50:  # Limit eval steps for speed
                    break

        avg_loss = total_loss / max(total_steps, 1)
        if self._is_main:
            logger.info(f"  Eval loss: {avg_loss:.4f} ({total_steps} steps)")
        return avg_loss

    def _save_final_model(self, output_dir: str) -> None:
        """Save the final trained model (merged or adapter-only)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        if isinstance(self.model, PeftModel):
            # Save adapter
            self.model.save_pretrained(str(out))
            # Also try to save a merged model
            try:
                merged_dir = out / "merged"
                merged_model = self.model.merge_and_unload()
                merged_model.save_pretrained(str(merged_dir))
                self.tokenizer.save_pretrained(str(merged_dir))
                logger.info(f"Merged model saved: {merged_dir}")
            except Exception as e:
                logger.warning(f"Could not save merged model: {e}")
        else:
            self.model.save_pretrained(str(out))

        if self.tokenizer:
            self.tokenizer.save_pretrained(str(out))

        logger.info(f"Final model saved: {out}")

    def _default_collate_fn(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        """Default collation for tokenized sequences."""
        keys = batch[0].keys()
        collated = {}
        for key in keys:
            values = [item[key] for item in batch]
            if isinstance(values[0], torch.Tensor):
                collated[key] = torch.stack(values)
            else:
                collated[key] = torch.tensor(values)
        return collated

    @property
    def _effective_batch_size(self) -> int:
        """Calculate the effective batch size across all devices."""
        return (
            self.train_config.per_device_batch_size
            * self.train_config.gradient_accumulation_steps
            * self._world_size
        )

    # ─────────────────────────────────────────────────────────────
    # Inference Helpers
    # ─────────────────────────────────────────────────────────────

    def predict(self, prompt: str, max_new_tokens: int = 256, **kwargs) -> str:
        """Generate text from the fine-tuned model.

        Args:
            prompt: Input text prompt.
            max_new_tokens: Maximum number of tokens to generate.
            **kwargs: Additional generation kwargs (temperature, top_p, etc.)

        Returns:
            Generated text string.
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call train() or load a checkpoint first.")

        self.model.eval()
        device = next(self.model.parameters()).device

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": kwargs.get("do_sample", True),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "top_k": kwargs.get("top_k", 50),
            "repetition_penalty": kwargs.get("repetition_penalty", 1.1),
        }

        with torch.no_grad():
            with self._get_amp_context():
                outputs = self.model.generate(**inputs, **gen_kwargs)

        # Decode only the new tokens
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


def _format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
