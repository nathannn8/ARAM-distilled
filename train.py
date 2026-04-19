"""
QLoRA fine-tuning for ARAM-Distilled audit agent.
Optimized for RTX 3050 (8GB VRAM) using Unsloth.

Usage:
    python train.py
    python train.py --resume  # continue from latest checkpoint
    python train.py --model google/gemma-3-4b-it
"""
import os
import sys
import json

# Fix Windows default codec (cp1252) breaking TRL jinja template reads
os.environ.setdefault("PYTHONUTF8", "1")

from dotenv import load_dotenv
load_dotenv()
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# VRAM guard — abort early if GPU not available
# ---------------------------------------------------------------------------

def check_vram(min_gb: float = 6.0) -> float:
    import torch
    if not torch.cuda.is_available():
        log.error("CUDA not available — run setup_env.py first to install CUDA PyTorch")
        sys.exit(1)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    log.info(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram:.1f} GB")
    if vram < min_gb:
        log.error(f"Insufficient VRAM: {vram:.1f}GB < {min_gb}GB minimum")
        sys.exit(1)
    return vram


# ---------------------------------------------------------------------------
# VRAM-safe training configuration (sized for 8GB)
# ---------------------------------------------------------------------------

def get_training_config(vram_gb: float) -> dict:
    if vram_gb >= 10:
        return dict(max_seq_length=3072, batch_size=2, grad_accum=4)
    elif vram_gb >= 8:
        return dict(max_seq_length=2048, batch_size=1, grad_accum=8)
    elif vram_gb >= 6:
        return dict(max_seq_length=1536, batch_size=1, grad_accum=4)
    else:
        return dict(max_seq_length=1024, batch_size=1, grad_accum=2)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset(data_file: str, tokenizer, max_seq_length: int):
    from datasets import Dataset

    examples = []
    with open(data_file) as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                if "messages" in item:
                    examples.append(item)
            except json.JSONDecodeError:
                continue

    if not examples:
        raise ValueError(f"No valid examples found in {data_file}")

    log.info(f"Loaded {len(examples)} training examples")

    # Gemma3 returns a Gemma3Processor (multimodal); extract the text tokenizer
    tok = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer

    def format_example(item):
        text = tok.apply_chat_template(
            item["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    formatted = [format_example(ex) for ex in examples]

    def token_count(text):
        return len(tok.encode(text))

    filtered = [f for f in formatted if token_count(f["text"]) <= max_seq_length]
    log.info(f"After length filtering: {len(filtered)} examples (max_seq={max_seq_length})")

    return Dataset.from_list(filtered)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(
    model_name: str,
    data_file: str,
    output_dir: str,
    resume: bool,
    hf_token: str,
):
    import torch
    from unsloth import FastLanguageModel
    from trl import SFTTrainer, SFTConfig

    vram_gb = check_vram()
    cfg = get_training_config(vram_gb)
    log.info(f"Training config: {cfg}")

    checkpoint_dir = Path(output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Find latest checkpoint for resumption
    resume_from = None
    if resume:
        checkpoints = sorted(checkpoint_dir.glob("checkpoint-*"))
        if checkpoints:
            resume_from = str(checkpoints[-1])
            log.info(f"Resuming from: {resume_from}")
        else:
            log.info("No checkpoint found — starting fresh")

    # Authenticate with HuggingFace (required for gated models like Gemma)
    if hf_token:
        from huggingface_hub import login
        login(token=hf_token, add_to_git_credential=False)
        log.info("HuggingFace login successful")
    else:
        log.error("HUGGING_FACE_API_KEY missing — cannot download gated model")
        sys.exit(1)

    # Load model + tokenizer via Unsloth (handles 4-bit quant automatically)
    log.info(f"Loading model: {model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=cfg["max_seq_length"],
        dtype=None,           # auto-detect (bfloat16 on Ampere+)
        load_in_4bit=True,    # NF4 quantization — mandatory for 8GB VRAM
        token=hf_token,
    )

    # Apply LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Unsloth's memory-efficient checkpointing
        random_state=42,
        use_rslora=False,
        loftq_config=None,
    )

    log.info("LoRA adapters applied")
    model.print_trainable_parameters()

    # Load dataset
    dataset = load_dataset(data_file, tokenizer, cfg["max_seq_length"])

    # Check VRAM before training
    torch.cuda.empty_cache()
    used = torch.cuda.memory_allocated() / 1e9
    free = vram_gb - used
    log.info(f"VRAM before training: {used:.1f}GB used, {free:.1f}GB free")
    if free < 1.5:
        log.warning(f"Low free VRAM ({free:.1f}GB) — reducing batch config")
        cfg["batch_size"] = 1
        cfg["max_seq_length"] = min(cfg["max_seq_length"], 1024)

    training_args = SFTConfig(
        output_dir=str(checkpoint_dir),
        num_train_epochs=6,
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        warmup_steps=5,
        learning_rate=1e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_steps=50,
        save_total_limit=3,
        optim="adamw_8bit",              # 8-bit Adam saves ~1GB
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
        max_seq_length=cfg["max_seq_length"],
        dataset_text_field="text",
        packing=False,                   # disable packing to avoid OOM spikes
        resume_from_checkpoint=resume_from,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    log.info("Starting training...")
    try:
        trainer.train(resume_from_checkpoint=resume_from)
    except torch.cuda.OutOfMemoryError as e:
        log.error(f"OOM during training: {e}")
        log.error("Recommended actions:")
        log.error("  1. Reduce max_seq_length (try 1024)")
        log.error("  2. Reduce gradient_accumulation_steps")
        log.error("  3. Run: python train.py --seq-len 1024")
        torch.cuda.empty_cache()
        raise

    # Save final adapter
    final_adapter_dir = Path(output_dir) / "final_adapter"
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))
    log.info(f"Adapter saved to: {final_adapter_dir}")

    # Merge skipped — adapter loads directly and works for inference
    log.info("Training complete. Use model_output/final_adapter for inference.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-3-4b-it",
                        help="HF model ID. For Gemma 4 2B use: google/gemma-4-2b-it")
    parser.add_argument("--data", default="audit_data.jsonl")
    parser.add_argument("--output", default="model_output")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--seq-len", type=int, default=None, help="Override max sequence length")
    args = parser.parse_args()

    hf_token = os.getenv("HUGGING_FACE_API_KEY", "").strip()
    if not hf_token:
        log.warning("HUGGING_FACE_API_KEY not set — private model access may fail")

    if not Path(args.data).exists():
        log.error(f"Training data not found: {args.data}")
        log.error("Run generate_data.py first")
        sys.exit(1)

    train(
        model_name=args.model,
        data_file=args.data,
        output_dir=args.output,
        resume=args.resume,
        hf_token=hf_token,
    )


if __name__ == "__main__":
    main()
