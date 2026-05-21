#!/usr/bin/env python

import json
import logging
import os
import shlex
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import torch
from transformers import HfArgumentParser


LOGGER = logging.getLogger("openmath2_eval")

BASE_MODEL = "meta-llama/Llama-3.1-8B"
INSTRUCT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_ADAPTER_PATH = "outputs/openmath-llama31-8b-lora"
DEFAULT_TASKS = "standard_math"
DEFAULT_MAX_MODEL_LEN = 32768
LONG_CONTEXT_MIN_MODEL_LEN = 32768
VLLM_SCORING_SLACK_TOKENS = 1
MERGED_VLLM_DIRNAME = "merged_vllm"

# ---------------------------------------------------------------------------
# Task aliases used by --tasks argument (comma-separated).
#
# Math benchmarks:
#   standard_math         : GSM8K + MATH-500 (0-shot, exact_match)
#   standard_math_minerva : GSM8K + MATH-500 (Minerva 4-shot + math_verify;
#                           requires `pip install lm-eval[math]`)
#   leaderboard_math      : HF Open LLM Leaderboard v2 MATH-hard subtask group
#   aime2024              : AIME 2024 (30 problems, exact_match)
#   aime2025              : AIME 2025 (exact_match)
#   aime_all              : Historical AIME 1983-2024 (exact_match)
#   hard_math             : AIME 2024 + MATH-hard leaderboard group
#
#   NOTE: AMC 2023 and Omni-MATH are not registered tasks in the current
#   lm-evaluation-harness install. To evaluate on them, add their YAML task
#   definitions under lm_eval/tasks/ and reference them directly by task name.
#
# General capability benchmarks (HF Leaderboard v2):
#   mmlu_pro  : MMLU-Pro 5-shot, 10-way MC (acc)
#   ifeval    : Instruction Following Eval, prompt+instruction level (strict acc)
#   bbh       : Big-Bench Hard 3-shot CoT (acc_norm)
#   gpqa      : GPQA Diamond zero-shot (acc_norm)
#   musr      : MuSR multistep soft reasoning (acc_norm)
#   leaderboard : Full HF Open LLM Leaderboard v2 suite (all six tasks above)
# ---------------------------------------------------------------------------
TASK_ALIASES: dict[str, list[str]] = {
    # Math
    "standard_math":         ["gsm8k", "hendrycks_math500"],
    "standard_math_minerva": ["gsm8k", "minerva_math500"],
    "gsm8k":                 ["gsm8k"],
    "gsm8k_cot":             ["gsm8k_cot"],           # 8-shot CoT
    "gsm8k_cot_zeroshot":    ["gsm8k_cot_zeroshot"],  # 0-shot CoT
    "math500":               ["hendrycks_math500"],
    "math-500":              ["hendrycks_math500"],
    "minerva_math500":       ["minerva_math500"],
    "leaderboard_math":      ["leaderboard_math_hard"],
    "aime2024":              ["aime24"],
    "aime2025":              ["aime25"],
    "aime_all":              ["aime"],
    "hard_math":             ["aime24", "leaderboard_math_hard"],
    # General capability (HF Leaderboard v2)
    "mmlu_pro":              ["leaderboard_mmlu_pro"],
    "ifeval":                ["leaderboard_instruction_following"],
    "bbh":                   ["leaderboard_bbh"],
    "gpqa":                  ["leaderboard_gpqa"],
    "musr":                  ["leaderboard_musr"],
    "leaderboard":           ["leaderboard"],
    # Combined suites
    "math_and_general":      [
        "gsm8k", 
        "gsm8k_cot", "gsm8k_cot_zeroshot", 
        "minerva_math500", 
        "aime24", "aime25",
        # "leaderboard_mmlu_pro", 
        "leaderboard_instruction_following",
        # "leaderboard_bbh", "leaderboard_gpqa", "leaderboard_musr", 
        "leaderboard_math_hard"
    ],
}

# Primary metric to surface per task in the comparison table.
# lm_eval metric keys follow the pattern "<metric_name>,<filter_name>".
PREFERRED_METRICS: dict[str, str] = {
    # Math
    "gsm8k":                              "exact_match,flexible-extract",
    "gsm8k_cot":                          "exact_match,flexible-extract",
    "gsm8k_cot_zeroshot":                 "exact_match,flexible-extract",
    "hendrycks_math500":                  "exact_match,none",
    "minerva_math500":                    "math_verify,none",
    "leaderboard_math_hard":              "exact_match,none",
    "aime24":                             "exact_match,none",
    "aime25":                             "exact_match,none",
    "aime":                               "exact_match,none",
    # General capability (HF Leaderboard v2)
    "leaderboard_mmlu_pro":               "acc,none",
    "leaderboard_instruction_following":  "prompt_level_strict_acc,none",
    "leaderboard_bbh":                    "acc_norm,none",
    "leaderboard_gpqa":                   "acc_norm,none",
    "leaderboard_musr":                   "acc_norm,none",
}


@dataclass
class EvalArguments:
    model_variant: str = field(default="finetuned")
    tasks: str = field(default=DEFAULT_TASKS)
    output_path: Optional[str] = field(default=None)
    base_model_name_or_path: str = field(default=BASE_MODEL)
    instruct_model_name_or_path: str = field(default=INSTRUCT_MODEL)
    adapter_path: str = field(default=DEFAULT_ADAPTER_PATH)
    tensor_parallel_size: int = field(default=0)
    enforce_eager: bool = field(default=True)
    batch_size: str = field(default="auto")
    max_batch_size: int = field(default=64)
    max_model_len: int = field(default=DEFAULT_MAX_MODEL_LEN)
    max_gen_toks: int = field(default=4096)
    gpu_memory_utilization: float = field(default=0.9)
    dtype: str = field(default="bfloat16")
    num_fewshot: Optional[int] = field(default=None)
    limit: Optional[str] = field(default=None)
    log_samples: bool = field(default=False)
    write_out: bool = field(default=False)
    trust_remote_code: bool = field(default=False)
    verbosity: str = field(default="INFO")
    # max_gen_toks here overrides per-task yaml values (e.g. aime24 sets 32768).
    # Without this override, max_ctx_len = max_model_len - task_max_gen_toks goes
    # negative, causing lm_eval to slice the prompt to an empty list and vLLM to
    # raise "The decoder prompt cannot be empty".
    gen_kwargs: str = field(default="temperature=0.0,top_p=1.0,max_gen_toks=4096")
    chat_mode: str = field(default="auto")
    run_all_variants: bool = field(default=False)
    dry_run: bool = field(default=False)


@dataclass
class ModelSpec:
    label: str
    pretrained: str
    tokenizer: str
    apply_chat_template: bool
    lora_local_path: Optional[str] = None
    max_lora_rank: Optional[int] = None


def configure_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )


def resolve_tasks(task_string: str) -> list[str]:
    resolved: list[str] = []
    for raw_name in task_string.split(","):
        name = raw_name.strip()
        if not name:
            continue
        resolved.extend(TASK_ALIASES.get(name, [name]))
    if not resolved:
        raise ValueError("No evaluation tasks were resolved from --tasks.")
    return resolved


def normalize_gen_kwargs(gen_kwargs: Optional[str]) -> Optional[str]:
    """
    lm_eval expects --gen_kwargs in "key=value,key=value" form.

    Accept either that format directly or a JSON object string for convenience.
    """
    if gen_kwargs is None:
        return None

    raw = gen_kwargs.strip()
    if not raw:
        return None

    if raw.startswith("{"):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("--gen_kwargs JSON input must decode to an object.")
        return ",".join(f"{key}={json.dumps(value)}" for key, value in parsed.items())

    return raw


def task_uses_prompt_logprobs(task_name: str) -> bool:
    return (
        task_name == "leaderboard_mmlu_pro"
        or task_name.startswith("leaderboard_bbh")
        or task_name.startswith("leaderboard_gpqa")
        or task_name.startswith("leaderboard_musr")
    )


def finetuned_vllm_requires_merged_model(task_string: str) -> bool:
    return any(task_uses_prompt_logprobs(task_name) for task_name in resolve_tasks(task_string))


def resolve_effective_max_model_len(task_string: str, requested_max_model_len: int) -> int:
    """
    Mixed benchmark suites can hit long prompts on leaderboard/general tasks.

    Also reserve one token for vLLM's loglikelihood/scoring path, which otherwise
    errors when a prompt lands exactly on max_model_len.
    """
    resolved_tasks = set(resolve_tasks(task_string))
    needs_long_context = bool(
        resolved_tasks
        & {
            "aime24",
            "aime25",
            "aime",
            "leaderboard_mmlu_pro",
            "leaderboard_instruction_following",
            "leaderboard_bbh",
            "leaderboard_gpqa",
            "leaderboard_musr",
        }
    )

    effective = requested_max_model_len
    if needs_long_context and effective < LONG_CONTEXT_MIN_MODEL_LEN:
        LOGGER.info(
            "Increasing max_model_len from %d to %d for long-context evaluation tasks.",
            effective,
            LONG_CONTEXT_MIN_MODEL_LEN,
        )
        effective = LONG_CONTEXT_MIN_MODEL_LEN

    return effective + VLLM_SCORING_SLACK_TOKENS


def resolve_torch_dtype(dtype_name: str) -> Optional[torch.dtype]:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_name)


def resolve_tensor_parallel_size(requested_size: int) -> int:
    if requested_size > 0:
        return requested_size
    if not torch.cuda.is_available():
        return 1
    return max(1, torch.cuda.device_count())


def infer_lora_rank(adapter_path: Path) -> int:
    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_config_path.is_file():
        return 64
    config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    return int(config.get("r", 64))


def has_local_tokenizer(path: Path) -> bool:
    return (path / "tokenizer.json").is_file() or (path / "tokenizer_config.json").is_file()


def has_complete_merged_model(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_weights = (path / "model.safetensors").is_file() or (path / "model.safetensors.index.json").is_file()
    return has_weights and (path / "config.json").is_file() and has_local_tokenizer(path)


def merged_model_is_fresh(adapter_path: Path, merged_dir: Path) -> bool:
    if not has_complete_merged_model(merged_dir):
        return False

    source_files = [
        path
        for path in adapter_path.iterdir()
        if path.is_file()
    ]
    merged_files = [
        path
        for path in merged_dir.iterdir()
        if path.is_file()
    ]
    if not source_files or not merged_files:
        return False

    newest_source_mtime = max(path.stat().st_mtime for path in source_files)
    newest_merged_mtime = max(path.stat().st_mtime for path in merged_files)
    return newest_merged_mtime >= newest_source_mtime


def materialize_merged_vllm_model(
    adapter_path: Path,
    tokenizer_source: str,
    dtype_name: str,
    trust_remote_code: bool,
    dry_run: bool,
) -> Path:
    merged_dir = adapter_path / MERGED_VLLM_DIRNAME
    if merged_model_is_fresh(adapter_path, merged_dir):
        return merged_dir

    if dry_run:
        LOGGER.info(
            "Would materialize merged finetuned model at %s for vLLM prompt-logprob tasks.",
            merged_dir,
        )
        return merged_dir

    LOGGER.info(
        "Materializing merged finetuned model at %s because vLLM LoRA prompt-logprob "
        "evaluation is broken for these tasks.",
        merged_dir,
    )
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    torch_dtype = resolve_torch_dtype(dtype_name)
    model = AutoPeftModelForCausalLM.from_pretrained(
        str(adapter_path),
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    merged_model = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(
        merged_dir,
        safe_serialization=True,
        max_shard_size="5GB",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=trust_remote_code,
    )
    tokenizer.save_pretrained(merged_dir)
    return merged_dir


def resolve_chat_mode(chat_mode: str, default_value: bool) -> bool:
    normalized = chat_mode.lower()
    if normalized == "auto":
        return default_value
    if normalized == "on":
        return True
    if normalized == "off":
        return False
    raise ValueError(f"Unsupported chat_mode={chat_mode!r}. Use one of: auto, on, off.")


def build_model_spec(args: EvalArguments) -> ModelSpec:
    variant = args.model_variant.lower()
    if variant == "base":
        return ModelSpec(
            label="llama31-8b-base",
            pretrained=args.base_model_name_or_path,
            tokenizer=args.base_model_name_or_path,
            apply_chat_template=resolve_chat_mode(args.chat_mode, False),
        )
    if variant == "instruct":
        return ModelSpec(
            label="llama31-8b-instruct",
            pretrained=args.instruct_model_name_or_path,
            tokenizer=args.instruct_model_name_or_path,
            apply_chat_template=resolve_chat_mode(args.chat_mode, True),
        )
    if variant == "finetuned":
        adapter_path = Path(args.adapter_path).expanduser().resolve()
        if not adapter_path.exists():
            raise FileNotFoundError(f"LoRA adapter path does not exist: {adapter_path}")
        tokenizer_path = str(adapter_path if has_local_tokenizer(adapter_path) else args.instruct_model_name_or_path)
        if finetuned_vllm_requires_merged_model(args.tasks):
            merged_dir = materialize_merged_vllm_model(
                adapter_path=adapter_path,
                tokenizer_source=tokenizer_path,
                dtype_name=args.dtype,
                trust_remote_code=args.trust_remote_code,
                dry_run=args.dry_run,
            )
            return ModelSpec(
                label=adapter_path.name,
                pretrained=str(merged_dir),
                tokenizer=str(merged_dir),
                apply_chat_template=resolve_chat_mode(args.chat_mode, True),
            )
        return ModelSpec(
            label=adapter_path.name,
            pretrained=args.base_model_name_or_path,
            tokenizer=tokenizer_path,
            apply_chat_template=resolve_chat_mode(args.chat_mode, True),
            lora_local_path=str(adapter_path),
            max_lora_rank=infer_lora_rank(adapter_path),
        )
    raise ValueError("model_variant must be one of: base, instruct, finetuned")


def build_model_args(args: EvalArguments, spec: ModelSpec) -> dict[str, object]:
    effective_max_model_len = resolve_effective_max_model_len(args.tasks, args.max_model_len)
    model_args: dict[str, object] = {
        "pretrained": spec.pretrained,
        "tokenizer": spec.tokenizer,
        "dtype": args.dtype,
        "tensor_parallel_size": resolve_tensor_parallel_size(args.tensor_parallel_size),
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": effective_max_model_len,
        "max_gen_toks": args.max_gen_toks,
        "enforce_eager": args.enforce_eager,
        "trust_remote_code": args.trust_remote_code,
    }
    if spec.lora_local_path is not None:
        model_args["lora_local_path"] = spec.lora_local_path
        model_args["max_lora_rank"] = spec.max_lora_rank
    return model_args


def _lm_eval_env() -> dict[str, str]:
    """Return an environment suitable for running lm_eval with vLLM tensor parallelism.

    vLLM spawns worker processes for tensor-parallel inference. If the parent process
    has already initialised CUDA (even implicitly via torch), the default fork-based
    multiprocessing start method will fail with:
        RuntimeError: Cannot re-initialize CUDA in forked subprocess.
    Setting VLLM_WORKER_MULTIPROC_METHOD=spawn avoids this.
    """
    return {**os.environ, "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}


def serialize_model_args(model_args: dict[str, object]) -> str:
    """Serialize model_args to lm_eval's expected comma-separated key=value format."""
    parts = []
    for k, v in model_args.items():
        if v is None:
            continue
        str_val = "True" if v is True else "False" if v is False else str(v)
        parts.append(f"{k}={str_val}")
    return ",".join(parts)


def build_output_path(args: EvalArguments, spec: ModelSpec) -> str:
    if args.output_path is not None:
        return args.output_path
    task_suffix = "_".join(resolve_tasks(args.tasks))
    return str(Path("eval_results") / f"{spec.label}_{task_suffix}")


def build_lm_eval_command(args: EvalArguments) -> list[str]:
    spec = build_model_spec(args)
    tasks = resolve_tasks(args.tasks)
    model_args = build_model_args(args, spec)
    output_path = build_output_path(args, spec)
    gen_kwargs = normalize_gen_kwargs(args.gen_kwargs)

    command = [
        "lm_eval",
        "--model",
        "vllm",
        "--tasks",
        ",".join(tasks),
        "--model_args",
        serialize_model_args(model_args),
        "--batch_size",
        args.batch_size,
        "--max_batch_size",
        str(args.max_batch_size),
        "--output_path",
        output_path,
        "--verbosity",
        args.verbosity,
    ]
    if gen_kwargs is not None:
        command.extend(["--gen_kwargs", gen_kwargs])
    if spec.apply_chat_template:
        command.append("--apply_chat_template")
    if args.log_samples:
        command.append("--log_samples")
    if args.write_out:
        command.append("--write_out")
    if args.num_fewshot is not None:
        command.extend(["--num_fewshot", str(args.num_fewshot)])
    if args.limit is not None:
        command.extend(["--limit", args.limit])
    if args.trust_remote_code:
        command.append("--trust_remote_code")
    return command


def find_latest_results_json(output_dir: Path) -> Optional[Path]:
    """Find the most recently written results_*.json inside an lm_eval output directory."""
    candidates = sorted(
        output_dir.rglob("results_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def parse_results_json(path: Path) -> dict[str, dict[str, float]]:
    """
    Parse an lm_eval results JSON and return {task_name: {metric_key: score}}.
    Excludes alias keys and stderr entries.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    results: dict[str, dict[str, float]] = {}
    for task_name, metrics in data.get("results", {}).items():
        task_scores: dict[str, float] = {}
        for metric_key, value in metrics.items():
            if metric_key == "alias" or "stderr" in metric_key:
                continue
            if isinstance(value, (int, float)):
                task_scores[metric_key] = float(value)
        results[task_name] = task_scores
    return results


def print_comparison_table(result_paths: dict[str, Path], tasks: list[str]) -> None:
    """
    Parse lm_eval result JSONs for each variant and print a Markdown comparison table.

    Args:
        result_paths: Maps variant label (e.g. "base") to its lm_eval --output_path directory.
        tasks: Resolved lm_eval task names that were evaluated.
    """
    # Load scores per variant
    variant_scores: dict[str, dict[str, dict[str, float]]] = {}
    for variant, output_dir in result_paths.items():
        results_file = find_latest_results_json(output_dir)
        if results_file is None:
            LOGGER.warning("No results JSON found in %s for variant %r", output_dir, variant)
            continue
        variant_scores[variant] = parse_results_json(results_file)

    if not variant_scores:
        LOGGER.warning("No results to compare.")
        return

    variants = list(variant_scores.keys())

    # Build rows: (task, metric, {variant: score})
    rows: list[tuple[str, str, dict[str, float]]] = []
    for task in tasks:
        preferred = PREFERRED_METRICS.get(task)
        # Collect all metric keys seen across variants for this task
        all_metrics: set[str] = set()
        for scores in variant_scores.values():
            all_metrics.update(scores.get(task, {}).keys())

        if preferred and preferred in all_metrics:
            metric = preferred
        elif all_metrics:
            metric = sorted(all_metrics)[0]
        else:
            continue

        row: dict[str, float] = {}
        for v in variants:
            row[v] = variant_scores[v].get(task, {}).get(metric, float("nan"))
        rows.append((task, metric, row))

    if not rows:
        LOGGER.warning("No metric data found to display.")
        return

    # Column widths
    task_w = max(len("Task"), max(len(t) for t, _, _ in rows))
    metric_w = max(len("Metric"), max(len(m) for _, m, _ in rows))
    col_w = max(8, max(len(v) for v in variants))

    header = f"| {'Task':<{task_w}} | {'Metric':<{metric_w}} | " + " | ".join(f"{v:>{col_w}}" for v in variants) + " |"
    sep = f"|-{'-' * task_w}-|-{'-' * metric_w}-|" + "".join(f"-{'-' * col_w}-|" for _ in variants)

    print("\n" + header)
    print(sep)
    for task, metric, scores in rows:
        score_cells = " | ".join(
            f"{scores[v] * 100:>{col_w - 1}.2f}%" if not (scores[v] != scores[v]) else f"{'N/A':>{col_w}}"
            for v in variants
        )
        print(f"| {task:<{task_w}} | {metric:<{metric_w}} | {score_cells} |")
    print()


def run_single_variant(args: EvalArguments, variant: str) -> Optional[Path]:
    """
    Run lm_eval for one model variant.

    Returns the output directory Path used, or None on dry_run.
    """
    variant_args = replace(args, model_variant=variant)
    spec = build_model_spec(variant_args)
    output_path = Path(build_output_path(variant_args, spec))

    command = build_lm_eval_command(variant_args)
    LOGGER.info("[%s] Running evaluation command:\n%s", variant, shlex.join(command))

    if args.dry_run:
        return None

    subprocess.run(command, check=True, env=_lm_eval_env())
    return output_path


def run_all_variants(args: EvalArguments) -> None:
    """Run base, instruct, and finetuned variants sequentially, then print a comparison table."""
    result_paths: dict[str, Path] = {}

    for variant in ("base", "instruct", "finetuned"):
        if variant == "finetuned":
            adapter = Path(args.adapter_path).expanduser().resolve()
            if not adapter.exists():
                LOGGER.warning("Skipping finetuned: adapter not found at %s", adapter)
                continue

        output_dir = run_single_variant(args, variant)
        if output_dir is not None:
            result_paths[variant] = output_dir

    if not args.dry_run and result_paths:
        print_comparison_table(result_paths, resolve_tasks(args.tasks))


def main() -> None:
    configure_logging()
    parser = HfArgumentParser(EvalArguments)
    args = parser.parse_args_into_dataclasses()[0]

    if args.run_all_variants:
        run_all_variants(args)
    else:
        command = build_lm_eval_command(args)
        LOGGER.info("Running evaluation command:\n%s", shlex.join(command))
        if not args.dry_run:
            subprocess.run(command, check=True, env=_lm_eval_env())


if __name__ == "__main__":
    main()
