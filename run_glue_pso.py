#!/usr/bin/env python
import logging
import sys
import os

# ------------------------
# Force CPU only
# ------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 禁用 GPU
import torch

from dataclasses import dataclass, field
from typing import Optional

import evaluate
import numpy as np
from datasets import load_dataset
from torch.utils.data import DataLoader

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
    TrainerCallback,
)

from loralib.loralib.adalora_PSO import PSORankAllocator, compute_orth_regu, SVDLinear

from transformers.utils import check_min_version
check_min_version("4.36.0")

logger = logging.getLogger(__name__)

# ------------------------
# GLUE task mapping
# ------------------------
task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

# =========================
# Arguments
# =========================
@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "Pretrained model name or path"})


@dataclass
class DataTrainingArguments:
    task_name: Optional[str] = field(default=None)
    max_seq_length: int = field(default=128)
    pad_to_max_length: bool = field(default=True)
    overwrite_cache: bool = field(default=False)
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate training set to this number of examples (for quick testing)"}
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate evaluation set to this number of examples (for quick testing)"}
    )


@dataclass
class LoraArguments:
    apply_adalora: bool = field(default=True, metadata={"help": "Apply AdaLoRA"})
    use_pso: bool = field(default=True, metadata={"help": "Use PSO rank allocation"})
    force_cpu: bool = field(default=True, metadata={"help": "Force using CPU instead of GPU"})

    lora_r: int = field(default=8)
    target_rank: int = field(default=2)
    lora_alpha: int = field(default=16)
    lora_module: str = field(default="query,value")

    init_warmup: int = field(default=0)
    final_warmup: int = field(default=0)
    mask_interval: int = field(default=50)

    beta1: float = field(default=0.85)
    beta2: float = field(default=0.85)
    reg_orth_coef: float = field(default=0.1)

# =========================
# Callback for PSO
# =========================
class PSOCallback(TrainerCallback):
    def __init__(self, pso_allocator):
        self.pso_allocator = pso_allocator

    def on_step_end(self, args, state, control, **kwargs):
        model = kwargs["model"]
        self.pso_allocator.update_particles(model)
        self.pso_allocator.get_best_rank_mask(model)

# =========================
# Main
# =========================
def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, LoraArguments))
    model_args, data_args, training_args, lora_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.setLevel(training_args.get_process_log_level())
    set_seed(training_args.seed)

    os.makedirs(training_args.output_dir, exist_ok=True)

    # -------------------------
    # Force CPU device
    # -------------------------
    device = torch.device("cpu")
    print(f"Using device: {device}")
    training_args.no_cuda = True
    training_args.fp16 = False
    training_args.bf16 = False

    # =========================
    # Dataset
    raw_datasets = load_dataset("nyu-mll/glue", data_args.task_name)
    is_regression = data_args.task_name == "stsb"
    num_labels = 1 if is_regression else len(raw_datasets["train"].features["label"].names)

    # =========================
    # Model & Tokenizer
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, num_labels=num_labels)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_args.model_name_or_path, config=config)
    model.to(device)

    # =========================
    # Apply AdaLoRA
    if lora_args.apply_adalora:
        for name, module in model.named_modules():
            if any(x in name for x in lora_args.lora_module.split(",")):
                if isinstance(module, torch.nn.Linear):
                    parent = model
                    name_parts = name.split(".")
                    for p in name_parts[:-1]:
                        parent = getattr(parent, p)
                    setattr(parent, name_parts[-1], SVDLinear(
                        module.in_features,
                        module.out_features,
                        r=lora_args.lora_r,
                        lora_alpha=lora_args.lora_alpha
                    ))
        print("🔥 AdaLoRA applied")

    # =========================
    # Preprocess
    sentence1_key, sentence2_key = task_to_keys[data_args.task_name]

    def preprocess(examples):
        args_tuple = (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        return tokenizer(*args_tuple,
                         truncation=True,
                         padding="max_length" if data_args.pad_to_max_length else False,
                         max_length=data_args.max_seq_length)

    # ✅ 實際執行 tokenization
    raw_datasets = raw_datasets.map(preprocess, batched=True)
    raw_datasets = raw_datasets.map(lambda x: {"labels": x["label"]}, batched=True)

    # ✅ 移除原始文字欄位，只保留模型需要的欄位
    columns_to_remove = [sentence1_key]
    if sentence2_key:
        columns_to_remove.append(sentence2_key)
    columns_to_remove.extend(["label", "idx"])
    raw_datasets = raw_datasets.remove_columns(
        [c for c in columns_to_remove if c in raw_datasets["train"].column_names]
    )

    # ✅ 限制訓練/驗證樣本數（用於快速測試）
    if data_args.max_train_samples is not None:
        max_train_samples = min(len(raw_datasets["train"]), data_args.max_train_samples)
        raw_datasets["train"] = raw_datasets["train"].select(range(max_train_samples))
        print(f"📉 Training samples limited to {max_train_samples}")

    if data_args.max_eval_samples is not None:
        eval_key = "validation_matched" if data_args.task_name == "mnli" else "validation"
        max_eval_samples = min(len(raw_datasets[eval_key]), data_args.max_eval_samples)
        raw_datasets[eval_key] = raw_datasets[eval_key].select(range(max_eval_samples))
        print(f"📉 Eval samples limited to {max_eval_samples}")

    # =========================
    # Trainer
    metric = evaluate.load("glue", data_args.task_name)

    def compute_metrics(p: EvalPrediction):
        # ✅ 支援分類和回歸任務
        if is_regression:
            preds = p.predictions.flatten()
        else:
            preds = np.argmax(p.predictions, axis=1)
        return metric.compute(predictions=preds, references=p.label_ids)

    data_collator = default_data_collator if data_args.pad_to_max_length else DataCollatorWithPadding(tokenizer)

    # ✅ 處理 MNLI 的驗證集名稱
    if data_args.task_name == "mnli":
        eval_dataset = raw_datasets["validation_matched"]
    else:
        eval_dataset = raw_datasets["validation"]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=raw_datasets["train"],
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # =========================
    # PSO AdaLoRA
    if lora_args.use_pso:
        criterion = torch.nn.CrossEntropyLoss()
        data_loader = DataLoader(
            raw_datasets["train"],
            batch_size=training_args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=default_data_collator  # ✅ 這裡修正了
        )

        total_step = len(data_loader) * training_args.num_train_epochs

        pso_allocator = PSORankAllocator(
            model=model,
            device=device,
            num_particles=10,
            w=0.5, c1=0.8, c2=0.9,
            criterion=criterion,
            data_loader=data_loader,
            lora_r=8,
            target_rank=4,
            init_warmup=0,
            final_warmup=0,
            mask_interval=1,
            beta1=0.9,
            beta2=0.9,
            total_step=total_step,
        )
        trainer.add_callback(PSOCallback(pso_allocator))

    # =========================
    # Train / Eval
    if training_args.do_train:
        trainer.train()
        trainer.save_model()

    if training_args.do_eval:
        eval_results = trainer.evaluate()
        print(f"\n🎯 Evaluation Results: {eval_results}")
        
        # 儲存評估結果
        import json
        eval_output_file = os.path.join(training_args.output_dir, "eval_results.json")
        with open(eval_output_file, "w") as f:
            json.dump(eval_results, f, indent=2)
        print(f"📁 Results saved to {eval_output_file}")


if __name__ == "__main__":
    main()
