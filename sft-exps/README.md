# OpenMathInstruct-2 TRL Recipe

Minimal training and evaluation scaffold for LoRA fine-tuning on the
`nvidia/OpenMathInstruct-2` `train_1M` recipe.

The core setup uses:

- base model: `meta-llama/Llama-3.1-8B`
- tokenizer and chat template source: `meta-llama/Llama-3.1-8B-Instruct`
- trainer: `trl.SFTTrainer`
- distributed stack: DeepSpeed
- prompt-completion loss on completion tokens only
- LoRA fine-tuning only
- AdamW and preconditioned AdamW optimizer paths
- `precond_opt.RightPrecondWrapper` on LoRA linear layers only

## Layout

```text
openmath2-trl/
  train.py                  # TRL SFT training entrypoint
  eval_math.py              # lm-eval/vLLM evaluation entrypoint
  precond_opt.py            # right-preconditioned optimizer wrapper
  configs/                  # training and DeepSpeed configs
  scripts/train_base.sh     # AdamW LoRA launch wrapper
  scripts/train_lora.sh     # preconditioned AdamW LoRA launch wrapper
  scripts/eval.sh           # evaluation launch wrapper
  requirements.txt
```

## Installation

Use Python 3.11 and install a CUDA-compatible PyTorch build before installing the
remaining dependencies.

```bash
pip install -r requirements.txt
```

You also need Hugging Face access to:

- `meta-llama/Llama-3.1-8B`
- `meta-llama/Llama-3.1-8B-Instruct`
- `nvidia/OpenMathInstruct-2`

## Training

AdamW LoRA baseline:

```bash
bash scripts/train_base.sh
```

Preconditioned AdamW LoRA:

```bash
bash scripts/train_lora.sh
```

Manual launch with any config:

```bash
torchrun --standalone --nproc_per_node=8 train.py configs/train_precond_full.json
```

Available training configs:

- `configs/train_base.json`
- `configs/train_precond_full.json`

## Evaluation

Evaluate the finetuned LoRA adapter:

```bash
python eval_math.py --model_variant finetuned
```

Evaluate the base or instruct model:

```bash
python eval_math.py --model_variant base
python eval_math.py --model_variant instruct
```

Useful overrides:

- `--tasks gsm8k,hendrycks_math500`
- `--adapter_path outputs/openmath-llama31-8b-lora`
- `--tensor_parallel_size 8`
- `--limit 50`
- `--log_samples true`
- `--dry_run true`

The wrapper forwards all arguments to `eval_math.py`:

```bash
bash scripts/eval.sh --model_variant finetuned --tasks standard_math
```

## Notes

- `train.py` writes `resolved_config.json` into the output directory before training starts.
- Full fine-tuning is intentionally not supported; LoRA is enabled by construction.
- The embedding matrix is left frozen for LoRA. If cloning the instruct chat template adds tokenizer rows, TRL marks only those rows trainable and saves `lm_head` when needed.
- `optimizer_type=adamw` uses Hugging Face / TRL AdamW. With `use_precond_optimizer=true`, it is wrapped with `precond_opt.RightPrecondWrapper`.
- For preconditioning, use reentrant activation checkpointing so activation statistics are not double-counted during recomputation.
