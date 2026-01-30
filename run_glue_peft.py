#!/usr/bin/env python
# run_glue_peft.py
# ==============================================================================
# Complete AdaLoRA/LoRA script for GLUE benchmark using Hugging Face PEFT library
# Fixes: MNLI validation split, Regression tasks, Classifier unfreezing
# ==============================================================================

import logging
import os
import sys
import json
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

import evaluate
from datasets import load_dataset

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from transformers.utils import check_min_version

# Check Transformers version
check_min_version("4.36.0")

logger = logging.getLogger(__name__)

# =========================
# AdaLoRA Callback for rank update
# =========================
class AdaLoraCallback(TrainerCallback):
    """
    Callback for AdaLoRA to update rank budget during training.
    """
    def on_step_begin(self, args, state, control, model=None, **kwargs):
        # 嘗試從 trainer 傳入的 model 中找到 AdaLoRA 的 update 方法
        # PEFT 的模型通常包在 model.base_model 或 model 本身
        target_model = model
        
        if hasattr(target_model, "base_model"):
            target_model = target_model.base_model
            
        if hasattr(target_model, "update_and_allocate"):
            try:
                target_model.update_and_allocate(state.global_step)
            except Exception as e:
                pass # 忽略因為 step 尚未達到 warmup 的錯誤
        return control

# =========================
# 🔥 Custom Trainer for AdaLoRA Loss
# =========================
class AdaLoraTrainer(Trainer):
    """
    自定義 Trainer，用於在訓練步驟中加入 AdaLoRA 的正交正則化 Loss。
    """
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 1. 呼叫原始 Trainer 計算主要的 CrossEntropy/MSE Loss
        if num_items_in_batch is not None:
             loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        else:
             loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
        
        # 2. 🔥 關鍵：手動加上 AdaLoRA 的正交正則化 Loss
        # 這是 PEFT 官方 AdaLoRA 模型暴露出的方法
        regu_loss = 0
        try:
            # 檢查路徑 1: model 本身 (有些版本 PEFT 直接暴露)
            if hasattr(model, "get_orth_regu_loss"):
                regu_loss = model.get_orth_regu_loss()
            # 檢查路徑 2: model.base_model (標準 PEFT 封裝)
            elif hasattr(model, "base_model") and hasattr(model.base_model, "get_orth_regu_loss"):
                regu_loss = model.base_model.get_orth_regu_loss()
            
            loss += regu_loss
        except AttributeError:
            pass

        return (loss, outputs) if return_outputs else loss

# =========================
# GLUE task mapping
# =========================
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
    task_name: str = field(metadata={"help": "The name of the glue task to train on (mrpc, sst2, etc.)."})
    max_seq_length: int = field(default=128)
    pad_to_max_length: bool = field(default=True)
    overwrite_cache: bool = field(default=False)

@dataclass
class LoraArguments:
    apply_lora: bool = field(default=False)
    apply_adalora: bool = field(default=False)
    use_gpu: bool = field(default=False, metadata={"help": "Use GPU if available"})

    lora_r: int = field(default=12, metadata={"help": "Initial rank for AdaLoRA"})
    target_rank: int = field(default=8, metadata={"help": "Target average rank"})
    lora_alpha: int = field(default=32, metadata={"help": "Scaling factor"})
    lora_module: str = field(default="query,value", metadata={"help": "Modules to apply LoRA/AdaLoRA"})

    init_warmup: int = field(default=500, metadata={"help": "Initial warmup steps for AdaLoRA"})
    final_warmup: int = field(default=1000, metadata={"help": "Final fine-tuning steps for AdaLoRA"})
    mask_interval: int = field(default=10, metadata={"help": "Pruning frequency"})

    beta1: float = field(default=0.85, metadata={"help": "Sensitivity smoothing coefficient"})
    beta2: float = field(default=0.85, metadata={"help": "Uncertainty smoothing coefficient"})
    reg_orth_coef: float = field(default=0.5, metadata={"help": "Orthogonal regularization weight"})

# =========================
# Main Function
# =========================
def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, LoraArguments))
    model_args, data_args, training_args, lora_args = parser.parse_args_into_dataclasses()

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.setLevel(training_args.get_process_log_level())
    set_seed(training_args.seed)
    os.makedirs(training_args.output_dir, exist_ok=True)

    # Device Setup
    if lora_args.use_gpu and torch.cuda.is_available():
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"💻 Using CPU")
        if not torch.cuda.is_available():
            training_args.no_cuda = True

    # =========================
    # Dataset Loading
    # =========================
    raw_datasets = load_dataset("glue", data_args.task_name)

    is_regression = data_args.task_name == "stsb"
    num_labels = 1 if is_regression else len(raw_datasets["train"].features["label"].names)

    # =========================
    # Model & Tokenizer
    # =========================
    config = AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task=data_args.task_name,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path,
        config=config,
    )

    # =========================
    # 🔥 Apply LoRA / AdaLoRA
    # =========================
    if lora_args.apply_lora:
        from peft import get_peft_model, TaskType

        # ✅ 計算 Total Steps (AdaLoRA 必須)
        train_batch_size = training_args.per_device_train_batch_size * max(1, training_args._n_gpu)
        effective_batch_size = train_batch_size * training_args.gradient_accumulation_steps
        steps_per_epoch = len(raw_datasets["train"]) // effective_batch_size
        total_step = int(steps_per_epoch * training_args.num_train_epochs)

        if lora_args.apply_adalora:
            from peft import AdaLoraConfig
            logger.info(f"🔥 Applying AdaLoRA (Total Steps: {total_step})")
            
            peft_config = AdaLoraConfig(
                task_type=TaskType.SEQ_CLS, 
                r=lora_args.lora_r,
                target_r=lora_args.target_rank,
                lora_alpha=lora_args.lora_alpha,
                target_modules=lora_args.lora_module.split(","),
                init_r=lora_args.lora_r,
                tinit=lora_args.init_warmup,
                tfinal=lora_args.final_warmup,
                deltaT=lora_args.mask_interval,
                beta1=lora_args.beta1,
                beta2=lora_args.beta2,
                orth_reg_weight=lora_args.reg_orth_coef,
                total_step=total_step,
            )
        else:
            from peft import LoraConfig
            logger.info("🔥 Applying Standard LoRA")
            peft_config = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=lora_args.lora_r,
                lora_alpha=lora_args.lora_alpha,
                target_modules=lora_args.lora_module.split(","),
            )

        model = get_peft_model(model, peft_config)
        
        # =========================================================
        # 🚑 終極補丁：手動解鎖分類頭
        # =========================================================
        print("\n🚑 FORCE UNFREEZING CLASSIFIER HEAD (MANUAL MODE)...")
        active_count = 0
        for name, param in model.named_parameters():
            if "classifier" in name or "score" in name:
                param.requires_grad = True
                active_count += 1
        
        if active_count > 0:
            print(f"✅ Successfully unfrozen {active_count} classifier parameters.")
        else:
            print("⚠️ WARNING: No classifier parameters found to unfreeze! Check your model structure.")

        model.print_trainable_parameters()

    # =========================
    # Preprocess
    # =========================
    sentence1_key, sentence2_key = task_to_keys[data_args.task_name]

    def preprocess(examples):
        args = (
            (examples[sentence1_key],)
            if sentence2_key is None
            else (examples[sentence1_key], examples[sentence2_key])
        )
        return tokenizer(
            *args,
            truncation=True,
            padding="max_length" if data_args.pad_to_max_length else False,
            max_length=data_args.max_seq_length,
        )

    raw_datasets = raw_datasets.map(
        preprocess,
        batched=True,
        load_from_cache_file=not data_args.overwrite_cache,
    )

    # =========================
    # Trainer & Metrics
    # =========================
    metric = evaluate.load("glue", data_args.task_name)

    def compute_metrics(p: EvalPrediction):
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        
        # 🔥 修正：根據是否為回歸任務決定如何取值
        if is_regression:
            preds = np.squeeze(preds) # STS-B (Float)
        else:
            preds = np.argmax(preds, axis=1) # MRPC, MNLI (Integer Class)
            
        return metric.compute(predictions=preds, references=p.label_ids)

    data_collator = (
        default_data_collator
        if data_args.pad_to_max_length
        else DataCollatorWithPadding(tokenizer)
    )

    # 準備 Callbacks
    callbacks = []
    if lora_args.apply_lora and lora_args.apply_adalora:
        callbacks.append(AdaLoraCallback())
        logger.info("🔥 Added AdaLoraCallback for rank update")

    # 選擇 Trainer
    TrainerClass = AdaLoraTrainer if (lora_args.apply_lora and lora_args.apply_adalora) else Trainer

    training_args.do_train = True
    training_args.do_eval = True

    # 🔥 FIX: 針對 MNLI 任務選擇正確的驗證集
    # MNLI 沒有 'validation'，只有 'validation_matched' 和 'validation_mismatched'
    if data_args.task_name == "mnli":
        eval_dataset = raw_datasets["validation_matched"]
        print(f"ℹ️ MNLI Task Detected: Using 'validation_matched' as eval_dataset")
    else:
        eval_dataset = raw_datasets["validation"]

    trainer = TrainerClass(
        model=model,
        args=training_args,
        train_dataset=raw_datasets["train"],
        eval_dataset=eval_dataset, # 使用修正後的變數
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    # =========================
    # Execution
    # =========================
    if training_args.do_train:
        trainer.train()

        # 儲存模型
        if lora_args.apply_lora:
            model.save_pretrained(training_args.output_dir)
            tokenizer.save_pretrained(training_args.output_dir)
        else:
            trainer.save_model()

    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        eval_results = trainer.evaluate()
        print(f"\n🎯 Evaluation Results: {eval_results}")
        
        with open(os.path.join(training_args.output_dir, "eval_results.json"), "w") as f:
            json.dump(eval_results, f, indent=2)

        if lora_args.apply_adalora:
            print("\n📊 Final Model Statistics (Trainable Params):")
            model.print_trainable_parameters()

if __name__ == "__main__":
    main()