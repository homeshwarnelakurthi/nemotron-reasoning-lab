"""CLI: LoRA fine-tune Nemotron-3-Nano-30B on the SFT dataset.

Everything is driven by a YAML config (see ``configs/lora_sft.yaml``).
Two constraints worth knowing about:

- The competition harness serves adapters with vLLM at ``max_lora_rank
  32``, so rank must stay <= 32.
- Nemotron 3 Nano is a hybrid Mamba/Transformer MoE. vLLM's LoRA runtime
  only applies adapters to attention projections, so we restrict
  ``target_modules`` to q/k/v/o by default — adapting other modules would
  train weights the serving stack silently ignores.

Usage:
    python -m nemotron_lab.train.train_lora --config configs/lora_sft.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/lora_sft.yaml"))
    args = ap.parse_args()

    import torch
    import yaml
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lora_cfg = cfg["lora"]
    if lora_cfg["r"] > 32:
        raise ValueError("LoRA rank must be <= 32 for the vLLM serving harness")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=cfg.get("attn_implementation", "eager"),
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
    )

    dataset = load_dataset(
        "json",
        data_files={"train": cfg["data"]["train"], "eval": cfg["data"]["val"]},
    )

    sft_config = SFTConfig(
        output_dir=cfg["output_dir"],
        max_length=cfg["max_seq_length"],
        packing=False,
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation"],
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_ratio=cfg["warmup_ratio"],
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_strategy="epoch",
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        seed=cfg.get("seed", 42),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()

    adapter_dir = Path(cfg["output_dir"]) / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
