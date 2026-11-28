"""Train an optional local response-style adapter from reviewed, grounded Q&A.

The model is not a legal source of truth. At inference it must still use this
project's RAG context and abstention rules. This script never uploads data or
publishes checkpoints.
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
from pathlib import Path

import yaml
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


SYSTEM = (
    "Provide general Indian legal information, not legal advice. Use only the supplied "
    "source context; if it is insufficient, say so and do not guess laws, sections, "
    "deadlines, or outcomes. Answer in the user's language and cite only supplied sources."
)


def read_reviewed(path: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        required = ("source_id", "question", "context", "answer", "citations", "review_status")
        missing = [field for field in required if field not in row]
        if missing:
            raise ValueError(f"{row.get('id', '<unknown>')}: missing {missing}")
        if row["review_status"] != "approved":
            raise ValueError(f"{row.get('id', '<unknown>')}: training accepts approved rows only")
        if not row["citations"]:
            raise ValueError(f"{row.get('id', '<unknown>')}: every training answer must include source citations")
    return rows


def as_chat_text(row: dict, tokenizer) -> str:
    user = (
        "<retrieved_context>\n" + row["context"] + "\n</retrieved_context>\n\n"
        "<user_question>\n" + row["question"] + "\n</user_question>"
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": row["answer"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="training/config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_rows, val_rows = read_reviewed(cfg["train_file"]), read_reviewed(cfg["validation_file"])
    if not train_rows or not val_rows:
        raise SystemExit("Non-empty reviewed train and validation datasets are required")
    train_sources = {row["source_id"] for row in train_rows}
    val_sources = {row["source_id"] for row in val_rows}
    if train_sources & val_sources:
        raise SystemExit("Source leakage: train and validation share source_id values")

    random.seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant_config = BitsAndBytesConfig(
        load_in_4bit=cfg["load_in_4bit"],
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    train_set = Dataset.from_list([{"text": as_chat_text(row, tokenizer)} for row in train_rows])
    val_set = Dataset.from_list([{"text": as_chat_text(row, tokenizer)} for row in val_rows])
    config_values = dict(
        output_dir=cfg["output_dir"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        seed=cfg["seed"],
        report_to="none",
        packing=False,
    )
    config_params = inspect.signature(SFTConfig).parameters
    if "dataset_text_field" in config_params:
        config_values["dataset_text_field"] = "text"
    if "max_seq_length" in config_params:
        config_values["max_seq_length"] = cfg["max_seq_length"]
    elif "max_length" in config_params:
        config_values["max_length"] = cfg["max_seq_length"]
    if "eval_strategy" not in config_params and "evaluation_strategy" in config_params:
        config_values["evaluation_strategy"] = config_values.pop("eval_strategy")
    training_args = SFTConfig(**config_values)
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    tokenizer_arg = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_set,
        eval_dataset=val_set,
        args=training_args,
        **{tokenizer_arg: tokenizer},
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    Path(cfg["output_dir"], "dataset_manifest.json").write_text(json.dumps({
        "base_model": cfg["base_model"],
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "train_source_count": len(train_sources),
        "validation_source_count": len(val_sources),
        "seed": cfg["seed"],
        "note": "This adapter is not a legal knowledge base; use RAG and frozen evaluation at inference.",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
