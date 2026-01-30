#!/usr/bin/env python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 禁用 GPU

import torch
import logging
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification, Trainer, TrainingArguments, default_data_collator
import datasets
import evaluate
from peft import PeftModel
from datasets import load_dataset

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

adalora_path = "./test_output_peft"
lora_path = "./test_output_lora"
task_name = "sst2"

raw_datasets = load_dataset("nyu-mll/glue", task_name)
metric = evaluate.load("glue", task_name)

def preprocess(examples, tokenizer):
    if task_name == "sst2":
        return tokenizer(examples["sentence"], truncation=True, padding="max_length", max_length=128)
    else:
        raise NotImplementedError

def evaluate_adapter(adapter_path, adapter_name):
    logger.info(f"=== Evaluating {adapter_name} ===")

    config = AutoConfig.from_pretrained("bert-base-uncased", num_labels=2)
    base_model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", config=config)

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.to("cpu")  # 🔥 強制 CPU

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)

    tokenized_datasets = raw_datasets.map(lambda x: preprocess(x, tokenizer), batched=True)

    # ⚠️ 這裡不給 Trainer device
    training_args = TrainingArguments(
        output_dir="./temp",  # 不會真的存
        per_device_eval_batch_size=8,
        no_cuda=True  # 🔥 強制 CPU
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=default_data_collator
    )

    outputs = trainer.predict(tokenized_datasets["validation"])
    preds = outputs.predictions.argmax(axis=1)
    labels = tokenized_datasets["validation"]["label"]

    accuracy = (preds == labels).mean()
    logger.info(f"{adapter_name} Accuracy: {accuracy:.4f}")
    return accuracy

# =========================
# 執行比較
# =========================
acc_adalora = evaluate_adapter(adalora_path, "AdaLoRA")
acc_lora = evaluate_adapter(lora_path, "LoRA")

print("===================================")
print(f"AdaLoRA Accuracy: {acc_adalora:.4f}")
print(f"LoRA Accuracy: {acc_lora:.4f}")
print("===================================")
