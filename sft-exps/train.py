#!/usr/bin/env python

import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional

from accelerate import PartialState
from datasets import Dataset, load_dataset
from peft import LoraConfig
import torch
from torch.optim import Optimizer
from transformers import AutoTokenizer, HfArgumentParser, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from precond_opt import RightPrecondWrapper


LOGGER = logging.getLogger("openmath2_trl")
PROMPT_TEMPLATE = (
    "Solve the following math problem. "
    "Make sure to put the answer (and only answer) inside \\boxed{{}}.\n\n{}"
)
LORA_LINEAR_NAME_MARKERS = (".lora_A.", ".lora_B.")
SUPPORTED_OPTIMIZER_TYPES = {"adamw"}


@dataclass
class ScriptArguments:
    output_dir: str = field(default="outputs/openmath-llama31-8b-lora")
    model_name_or_path: str = field(default="meta-llama/Llama-3.1-8B")
    chat_template_path: str = field(default="meta-llama/Llama-3.1-8B-Instruct")
    dataset_name: str = field(default="nvidia/OpenMathInstruct-2")
    dataset_split: str = field(default="train_1M")
    deepspeed_config: str = field(default="configs/deepspeed_zero3.json")
    max_length: int = field(default=4096)
    packing: bool = field(default=True)
    learning_rate: float = field(default=2e-5)
    lr_scheduler_type: str = field(default="constant")
    weight_decay: float = field(default=0.01)
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.98)
    adam_epsilon: float = field(default=1e-8)
    optimizer_type: str = field(default="adamw")
    num_train_epochs: float = field(default=2.0)
    bf16: bool = field(default=True)
    effective_batch_size: int = field(default=512)
    per_device_train_batch_size: int = field(
        default=0,
        metadata={"help": "Per-device micro-batch size. Use 0 to auto-select the largest conservative value."},
    )
    gradient_checkpointing: bool = field(default=True)
    gradient_checkpointing_use_reentrant: bool = field(default=True)
    dataset_num_proc: Optional[int] = field(default=None)
    dataloader_num_workers: int = field(default=4)
    logging_steps: int = field(default=10)
    save_total_limit: int = field(default=3)
    max_steps: int = field(default=-1)
    seed: int = field(default=42)
    report_to: str = field(default="none")
    attn_implementation: str = field(default="flash_attention_2")
    ddp_timeout: int = field(default=14400)
    resume_from_checkpoint: Optional[str] = field(default=None)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    )
    use_precond_optimizer: bool = field(default=True)
    precond_damping: float = field(default=1e-4)
    precond_damping_mode: str = field(default="trace")
    precond_jitter_scale: float = field(default=1e-4)
    precond_max_backoff: int = field(default=3)
    precond_sync_stats_ddp: bool = field(default=True)
    precond_approx_mode: str = field(default="full")
    precond_block_size: int = field(default=128)


def configure_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )


def initialize_distributed_state(ddp_timeout: int) -> PartialState:
    return PartialState(timeout=timedelta(seconds=ddp_timeout))


def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def compute_gradient_accumulation_steps(
    effective_batch_size: int,
    per_device_train_batch_size: int,
    world_size: int,
) -> int:
    denom = per_device_train_batch_size * world_size
    if effective_batch_size % denom != 0:
        raise ValueError(
            "effective_batch_size must be divisible by "
            f"per_device_train_batch_size * WORLD_SIZE. Got "
            f"{effective_batch_size} vs {per_device_train_batch_size} * {world_size}."
        )
    return effective_batch_size // denom


def format_prompt(problem: str) -> str:
    return PROMPT_TEMPLATE.format(problem)


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def get_local_gpu_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    total_memory = torch.cuda.get_device_properties(get_local_rank()).total_memory
    return total_memory / (1024 ** 3)


def suggest_per_device_train_batch_size(
    max_length: int,
    gpu_memory_gb: float,
    *,
    use_precond_optimizer: bool,
    precond_approx_mode: str,
) -> int:
    if gpu_memory_gb <= 0:
        return 1
    if use_precond_optimizer and precond_approx_mode == "full":
        if max_length >= 2048:
            return 1
        return 2
    if max_length >= 4096:
        if gpu_memory_gb >= 120:
            return 16
        if gpu_memory_gb >= 80:
            return 8
        if gpu_memory_gb >= 48:
            return 4
        if gpu_memory_gb >= 32:
            return 2
        return 1
    if max_length >= 2048:
        if gpu_memory_gb >= 80:
            return 16
        if gpu_memory_gb >= 48:
            return 8
        if gpu_memory_gb >= 32:
            return 4
        return 2
    if gpu_memory_gb >= 80:
        return 32
    if gpu_memory_gb >= 48:
        return 16
    if gpu_memory_gb >= 32:
        return 8
    return 4


def resolve_per_device_train_batch_size(args: ScriptArguments, world_size: int) -> int:
    if args.per_device_train_batch_size > 0:
        resolved_batch_size = args.per_device_train_batch_size
    else:
        gpu_memory_gb = get_local_gpu_memory_gb()
        resolved_batch_size = suggest_per_device_train_batch_size(
            args.max_length,
            gpu_memory_gb,
            use_precond_optimizer=args.use_precond_optimizer,
            precond_approx_mode=args.precond_approx_mode,
        )
        LOGGER.info(
            "Auto-selected per-device batch size=%s from local GPU memory %.1f GiB at max_length=%s",
            resolved_batch_size,
            gpu_memory_gb,
            args.max_length,
        )

    while resolved_batch_size > 1 and args.effective_batch_size % (resolved_batch_size * world_size) != 0:
        resolved_batch_size -= 1

    if args.effective_batch_size % (resolved_batch_size * world_size) != 0:
        raise ValueError(
            "Could not resolve a per-device batch size that preserves the requested effective batch size. "
            f"effective_batch_size={args.effective_batch_size}, world_size={world_size}, "
            f"resolved_per_device_train_batch_size={resolved_batch_size}"
        )

    return resolved_batch_size


def convert_openmath_row(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": [
            {
                "role": "user",
                "content": format_prompt(example["problem"]),
            }
        ],
        "completion": [
            {
                "role": "assistant",
                "content": example["generated_solution"],
            }
        ],
    }


def load_openmath_dataset(dataset_name: str, split: str, num_proc: Optional[int]) -> Dataset:
    state = PartialState()
    with state.main_process_first():
        dataset = load_dataset(dataset_name, split=split)
        dataset = dataset.map(
            convert_openmath_row,
            remove_columns=dataset.column_names,
            num_proc=num_proc,
            desc="Converting OpenMathInstruct-2 rows to prompt-completion format",
        )
    return dataset


def make_lora_config(args: ScriptArguments) -> LoraConfig:
    target_modules = [module.strip() for module in args.lora_target_modules.split(",") if module.strip()]
    # Keep the full embedding matrix frozen. If cloning the instruct chat template introduces
    # new tokens, TRL marks only those added embedding rows trainable and adds lm_head when needed.
    return LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )


def deepspeed_config_uses_builtin_optimizer(deepspeed_config_path: str) -> bool:
    config = json.loads(Path(deepspeed_config_path).read_text(encoding="utf-8"))
    return "optimizer" in config


def validate_training_configuration(args: ScriptArguments) -> None:
    if args.optimizer_type not in SUPPORTED_OPTIMIZER_TYPES:
        raise ValueError(
            f"optimizer_type must be one of {sorted(SUPPORTED_OPTIMIZER_TYPES)}. Got {args.optimizer_type!r}."
        )
    if not args.use_precond_optimizer:
        return
    if args.gradient_checkpointing and not args.gradient_checkpointing_use_reentrant:
        raise ValueError(
            "precond_opt requires reentrant activation checkpointing when gradient checkpointing is enabled. "
            "The non-reentrant path can double-count preconditioner statistics during recomputation."
        )
    if deepspeed_config_uses_builtin_optimizer(args.deepspeed_config):
        raise ValueError(
            "precond_opt wraps the Hugging Face optimizer. Remove the `optimizer` section from the DeepSpeed "
            "config or disable `use_precond_optimizer`."
        )


def is_lora_linear_module(name: str, module: torch.nn.Module) -> bool:
    weight = getattr(module, "weight", None)
    return (
        isinstance(module, torch.nn.Linear)
        and bool(name)
        and any(marker in name for marker in LORA_LINEAR_NAME_MARKERS)
        and weight is not None
        and weight.requires_grad
    )


def collect_lora_linear_module_names(model: torch.nn.Module) -> list[str]:
    return [
        name
        for name, module in model.named_modules()
        if is_lora_linear_module(name, module)
    ]


def wrap_lora_optimizer_with_preconditioner(
    model: torch.nn.Module,
    base_optimizer: Optimizer,
    args: ScriptArguments,
) -> RightPrecondWrapper:
    target_names = collect_lora_linear_module_names(model)
    if not target_names:
        raise ValueError(
            "No trainable LoRA linear layers were found for precond_opt. "
            "Expected PEFT LoRA submodules such as `*.lora_A.<adapter>` and `*.lora_B.<adapter>`."
        )

    optimizer = RightPrecondWrapper(
        model=model,
        base_optimizer=base_optimizer,
        damping=args.precond_damping,
        damping_mode=args.precond_damping_mode,
        jitter_scale=args.precond_jitter_scale,
        max_backoff=args.precond_max_backoff,
        include_names=target_names,
        sync_stats_ddp=args.precond_sync_stats_ddp,
        approx_mode=args.precond_approx_mode,
        block_size=args.precond_block_size,
    )

    hooked_names = [name for name, _, _ in optimizer.hooked_layers]
    missing = sorted(set(target_names) - set(hooked_names))
    extra = sorted(set(hooked_names) - set(target_names))
    if missing or extra:
        problems = []
        if missing:
            problems.append(f"missing={missing}")
        if extra:
            problems.append(f"extra={extra}")
        raise RuntimeError(
            "precond_opt did not wrap exactly the LoRA linear layers. " + "; ".join(problems)
        )

    LOGGER.info(
        "Wrapped %s LoRA linear layers with precond_opt (approx_mode=%s, block_size=%s)",
        len(hooked_names),
        args.precond_approx_mode,
        args.precond_block_size,
    )
    return optimizer


class PreconditionedLoRASFTTrainer(SFTTrainer):
    def __init__(self, *args: Any, script_args: ScriptArguments, **kwargs: Any) -> None:
        self.script_args = script_args
        super().__init__(*args, **kwargs)

    def create_optimizer(self) -> Optimizer:
        if self.optimizer is not None:
            return self.optimizer

        optimizer = super().create_optimizer()
        if not self.script_args.use_precond_optimizer:
            self.optimizer = optimizer
            return optimizer
        if isinstance(optimizer, RightPrecondWrapper):
            return optimizer
        self.optimizer = wrap_lora_optimizer_with_preconditioner(self.model, optimizer, self.script_args)
        return self.optimizer


class MilestoneSaveCallback(TrainerCallback):
    def __init__(self, fractions: tuple[float, ...] = (0.1, 0.5, 1.0)) -> None:
        self.fractions = fractions
        self.milestones: tuple[int, ...] = ()

    def on_train_begin(self, args, state, control, **kwargs):
        total_steps = int(state.max_steps)
        self.milestones = tuple(
            sorted({max(1, math.ceil(total_steps * fraction)) for fraction in self.fractions})
        )
        if state.is_world_process_zero:
            LOGGER.info("Checkpoint milestones: %s of total_steps=%s", self.milestones, total_steps)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if int(state.global_step) in self.milestones:
            control.should_save = True
        return control


def build_sft_config(args: ScriptArguments, gradient_accumulation_steps: int) -> SFTConfig:
    run_name = Path(args.output_dir).name
    return SFTConfig(
        output_dir=args.output_dir,
        deepspeed=args.deepspeed_config,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=0,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon,
        num_train_epochs=args.num_train_epochs,
        bf16=args.bf16,
        max_length=args.max_length,
        packing=args.packing,
        completion_only_loss=True,
        assistant_only_loss=False,
        chat_template_path=args.chat_template_path,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": args.gradient_checkpointing_use_reentrant},
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy="no",
        save_total_limit=args.save_total_limit,
        max_steps=args.max_steps,
        save_safetensors=True,
        ddp_timeout=args.ddp_timeout,
        report_to=args.report_to,
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        dataset_num_proc=args.dataset_num_proc,
        remove_unused_columns=True,
        run_name=run_name,
        model_init_kwargs={
            "dtype": "bfloat16" if args.bf16 else "float32",
            "attn_implementation": args.attn_implementation,
            "low_cpu_mem_usage": True,
        },
    )


def save_resolved_config(
    args: ScriptArguments,
    world_size: int,
    gradient_accumulation_steps: int,
) -> None:
    state = PartialState()
    if not state.is_main_process:
        return
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = asdict(args)
    resolved["world_size"] = world_size
    resolved["gradient_accumulation_steps"] = gradient_accumulation_steps
    resolved_path = output_dir / "resolved_config.json"
    resolved_path.write_text(json.dumps(resolved, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    configure_logging()
    parser = HfArgumentParser(ScriptArguments)
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))[0]
    else:
        args = parser.parse_args_into_dataclasses()[0]
    validate_training_configuration(args)

    state = initialize_distributed_state(args.ddp_timeout)
    set_seed(args.seed)

    world_size = get_world_size()
    args.per_device_train_batch_size = resolve_per_device_train_batch_size(args, world_size)
    gradient_accumulation_steps = compute_gradient_accumulation_steps(
        effective_batch_size=args.effective_batch_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        world_size=world_size,
    )
    save_resolved_config(args, world_size, gradient_accumulation_steps)

    LOGGER.info("Loading dataset %s[%s]", args.dataset_name, args.dataset_split)
    train_dataset = load_openmath_dataset(
        dataset_name=args.dataset_name,
        split=args.dataset_split,
        num_proc=args.dataset_num_proc,
    )

    LOGGER.info("Loading tokenizer %s", args.chat_template_path)
    tokenizer = AutoTokenizer.from_pretrained(args.chat_template_path, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    peft_config = make_lora_config(args)
    sft_config = build_sft_config(args, gradient_accumulation_steps)

    LOGGER.info(
        "Starting LoRA training with world_size=%s, per_device_batch=%s, grad_accum=%s, effective_batch=%s",
        world_size,
        args.per_device_train_batch_size,
        gradient_accumulation_steps,
        args.effective_batch_size,
    )
    trainer = PreconditionedLoRASFTTrainer(
        model=args.model_name_or_path,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        script_args=args,
        callbacks=[MilestoneSaveCallback()],
    )
    trainer.model.config.use_cache = False

    if state.is_main_process and hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()
    if state.is_main_process and hasattr(trainer.model, "peft_config"):
        peft_config = trainer.model.peft_config[trainer.model.active_adapter]
        trainable_token_indices = getattr(peft_config, "trainable_token_indices", None)
        if trainable_token_indices:
            LOGGER.info(
                "Chat-template-added embedding rows are trainable through PEFT trainable_token_indices=%s",
                trainable_token_indices,
            )
        else:
            LOGGER.info("No tokenizer rows were added by the cloned chat template; embed_tokens stays frozen.")

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    trainer.save_state()


if __name__ == "__main__":
    main()
