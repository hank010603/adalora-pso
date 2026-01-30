#!/usr/bin/env python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 強制 CPU

import torch
import logging
import json
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification, Trainer, TrainingArguments, default_data_collator
from peft import PeftModel
from datasets import load_dataset

# =====================
# Logger
# =====================
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# =====================
# 路徑設定
# =====================
adalora_path = "./test_output_peft"
lora_path    = "./test_output_lora"
task_name    = "sst2"

# =====================
# 載入資料集
# =====================
raw_datasets = load_dataset("nyu-mll/glue", task_name)

# =====================
# 前處理
# =====================
def preprocess(examples, tokenizer):
    return tokenizer(examples["sentence"], truncation=True, padding="max_length", max_length=128)

# =====================
# 評估函數：會遍歷 checkpoint
# =====================
def evaluate_checkpoints(model_dir, model_name="Model"):
    checkpoints = sorted(
        [os.path.join(model_dir, d) for d in os.listdir(model_dir) if d.startswith("checkpoint")],
        key=lambda x: int(x.split("-")[-1])
    )
    logger.info(f"=== Evaluating {model_name} ({len(checkpoints)} checkpoints) ===")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)
    tokenized_datasets = raw_datasets.map(lambda x: preprocess(x, tokenizer), batched=True)
    tokenized_datasets.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    accuracies = []

    for i, ckpt in enumerate(checkpoints, 1):
        logger.info(f"[{model_name}] Evaluating checkpoint {i}/{len(checkpoints)}: {ckpt.split(os.sep)[-1]}")

        config = AutoConfig.from_pretrained("bert-base-uncased", num_labels=2)
        base_model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", config=config)
        model = PeftModel.from_pretrained(base_model, ckpt)
        model = model.to("cpu")
        model.eval()

        training_args = TrainingArguments(
            output_dir="./temp",
            per_device_eval_batch_size=8,
            no_cuda=True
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
        acc = float((preds == labels).mean())
        logger.info(f"{model_name} checkpoint {i} accuracy: {acc:.4f}")
        accuracies.append(acc)

    return accuracies

# =====================
# 執行比較
# =====================
acc_adalora = evaluate_checkpoints(adalora_path, "AdaLoRA")
acc_lora    = evaluate_checkpoints(lora_path, "LoRA")

# =====================
# 畫圖
# =====================
epochs = list(range(1, len(acc_adalora)+1))
plt.figure(figsize=(8,5))
plt.plot(epochs, acc_adalora, label="AdaLoRA", marker='o')
plt.plot(epochs, acc_lora, label="LoRA", marker='s')
plt.xlabel("Epoch (Checkpoint)")
plt.ylabel("Accuracy")
plt.title("AdaLoRA vs LoRA Accuracy Convergence")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("adalora_vs_lora_accuracy_curve.png")
plt.show()

# =====================
# 存成 JSON
# =====================
results = {
    "AdaLoRA": acc_adalora,
    "LoRA": acc_lora
}
with open("adalora_vs_lora_results.json", "w") as f:
    json.dump(results, f, indent=4)

logger.info("All done! Results saved to JSON and figure.")
print("===================================")
print(f"AdaLoRA final Accuracy: {acc_adalora[-1]:.4f}")
print(f"LoRA final Accuracy: {acc_lora[-1]:.4f}")
print("===================================")
