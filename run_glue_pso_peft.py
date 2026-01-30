#!/usr/bin/env python
"""
AdaLoRA + PSO 使用 PEFT 套件
輸出 PEFT adapter 格式，可與 LoRA 和 AdaLoRA 公平比較
"""
import logging
import sys
import os
import json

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

from peft import (
    get_peft_model,
    AdaLoraConfig,
    TaskType,
)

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
    use_pso: bool = field(default=True, metadata={"help": "Use PSO rank allocation"})
    use_gpu: bool = field(default=False, metadata={"help": "Use GPU if available"})

    # AdaLoRA 參數
    init_r: int = field(default=12, metadata={"help": "Initial rank for AdaLoRA"})
    target_r: int = field(default=4, metadata={"help": "Target average rank"})
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.1)
    target_modules: str = field(default="query,value", metadata={"help": "Modules to apply AdaLoRA"})

    # AdaLoRA 排程參數
    tinit: int = field(default=200, metadata={"help": "Initial warmup steps"})
    tfinal: int = field(default=1000, metadata={"help": "Final warmup steps"})
    deltaT: int = field(default=10, metadata={"help": "Interval between rank updates"})
    beta1: float = field(default=0.85)
    beta2: float = field(default=0.85)
    orth_reg_weight: float = field(default=0.5, metadata={"help": "Orthogonal regularization weight"})

    # PSO 參數
    num_particles: int = field(default=5, metadata={"help": "Number of PSO particles"})
    pso_w: float = field(default=0.5, metadata={"help": "PSO inertia weight"})
    pso_c1: float = field(default=0.8, metadata={"help": "PSO cognitive coefficient"})
    pso_c2: float = field(default=0.9, metadata={"help": "PSO social coefficient"})
    pso_warmup_ratio: float = field(default=0.3, metadata={"help": "PSO only active during first X% of training (0.3 = 30%)"})
    pso_update_interval: int = field(default=50, metadata={"help": "Steps between PSO updates"})


# =========================
# PSO Rank Allocator for PEFT AdaLoRA
# =========================
class PEFTPSORankAllocator:
    """
    PSO-based rank allocator for PEFT AdaLoRA.
    Uses particle swarm optimization to find optimal rank distribution.
    """
    def __init__(
        self,
        model,
        num_particles: int = 5,
        w: float = 0.5,
        c1: float = 0.8,
        c2: float = 0.9,
        criterion=None,
        data_loader=None,
        device=None,
        target_rank: int = 4,
        init_rank: int = 12,
    ):
        self.model = model
        self.num_particles = num_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.criterion = criterion
        self.data_loader = data_loader
        self.device = device if device is not None else next(model.parameters()).device
        self.target_rank = target_rank
        self.init_rank = init_rank
        
        # 找出所有 AdaLoRA 層的名稱
        self.layer_names = []
        for name, module in model.named_modules():
            if hasattr(module, 'lora_E'):  # AdaLoRA 特有的參數
                self.layer_names.append(name)
        
        if len(self.layer_names) == 0:
            logger.warning("No AdaLoRA layers found! PSO will not be applied.")
            return
            
        print(f"🔍 Found {len(self.layer_names)} AdaLoRA layers for PSO optimization")
        
        # 初始化粒子
        self.particles = []
        self.velocities = []
        self.pbest = []
        self.pbest_score = []
        self.gbest = None
        self.gbest_score = float("inf")
        
        for _ in range(num_particles):
            # 每個粒子是一個 rank 分配向量
            ranks = torch.randint(1, init_rank + 1, (len(self.layer_names),), device=self.device)
            self.particles.append(ranks.float())
            self.velocities.append(torch.zeros_like(ranks, dtype=torch.float, device=self.device))
            self.pbest.append(ranks.float().clone())
            self.pbest_score.append(float("inf"))

    def evaluate_particle(self, particle):
        """評估一個粒子的 fitness（loss 值）"""
        if len(self.layer_names) == 0:
            return float("inf")
            
        # 保存原始 lora_E
        backup_E = {}
        for name, param in self.model.named_parameters():
            if 'lora_E' in name:
                backup_E[name] = param.data.clone()
        
        # 套用 particle 的 rank mask
        layer_idx = 0
        for name, module in self.model.named_modules():
            if hasattr(module, 'lora_E') and layer_idx < len(particle):
                rank_val = max(1, int(particle[layer_idx].item()))
                # 對 lora_E 進行 mask
                for param_name, param in module.named_parameters():
                    if 'lora_E' in param_name:
                        with torch.no_grad():
                            vals = param.abs().view(-1)
                            if len(vals) > rank_val:
                                sorted_vals, _ = torch.sort(vals, descending=True)
                                threshold = sorted_vals[min(rank_val, len(sorted_vals) - 1)]
                                param.data.masked_fill_(param.abs() < threshold, 0.0)
                layer_idx += 1
        
        # 計算 loss
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in self.data_loader:
                labels = batch["labels"].to(self.device)
                inputs = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                
                outputs = self.model(**inputs)
                logits = outputs.logits
                loss = self.criterion(logits, labels)
                total_loss = loss.item()
                break  # 只用一個 batch 評估
        
        # 還原模型
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in backup_E:
                    param.data.copy_(backup_E[name])
        
        self.model.train()
        return total_loss

    def update_particles(self):
        """更新所有粒子的位置和速度"""
        if len(self.layer_names) == 0:
            return
            
        for i in range(self.num_particles):
            fitness = self.evaluate_particle(self.particles[i])
            
            # 更新 pbest
            if fitness < self.pbest_score[i]:
                self.pbest_score[i] = fitness
                self.pbest[i] = self.particles[i].clone()
            
            # 更新 gbest
            if fitness < self.gbest_score:
                self.gbest_score = fitness
                self.gbest = self.particles[i].clone()
        
        # 更新速度和位置
        if self.gbest is not None:
            for i in range(self.num_particles):
                r1 = torch.rand(len(self.layer_names), device=self.device)
                r2 = torch.rand(len(self.layer_names), device=self.device)
                
                self.velocities[i] = (
                    self.w * self.velocities[i] +
                    self.c1 * r1 * (self.pbest[i] - self.particles[i]) +
                    self.c2 * r2 * (self.gbest - self.particles[i])
                )
                self.particles[i] = (self.particles[i] + self.velocities[i]).clamp(min=1, max=self.init_rank)

    def apply_best_rank(self):
        """將最佳 rank 分配套用到模型"""
        if self.gbest is None or len(self.layer_names) == 0:
            return
            
        layer_idx = 0
        for name, module in self.model.named_modules():
            if hasattr(module, 'lora_E') and layer_idx < len(self.gbest):
                rank_val = max(1, int(self.gbest[layer_idx].item()))
                for param_name, param in module.named_parameters():
                    if 'lora_E' in param_name:
                        with torch.no_grad():
                            vals = param.abs().view(-1)
                            if len(vals) > rank_val:
                                sorted_vals, _ = torch.sort(vals, descending=True)
                                threshold = sorted_vals[min(rank_val, len(sorted_vals) - 1)]
                                param.data.masked_fill_(param.abs() < threshold, 0.0)
                layer_idx += 1


# =========================
# Callback for PSO (Early-stage only)
# =========================
class PSOCallback(TrainerCallback):
    """
    PSO Callback 改進版：只在訓練初期運作
    - warmup_ratio: PSO 只在前 X% 的訓練步驟中更新
    - 之後固定最佳 rank 分配，讓模型正常收斂
    """
    def __init__(self, pso_allocator, update_interval: int = 50, total_steps: int = 1000, warmup_ratio: float = 0.3):
        self.pso_allocator = pso_allocator
        self.update_interval = update_interval
        self.total_steps = total_steps
        self.warmup_ratio = warmup_ratio
        self.pso_end_step = int(total_steps * warmup_ratio)
        self.pso_active = True
        print(f"🐝 PSO active for first {self.pso_end_step} steps ({warmup_ratio*100:.0f}% of training)")

    def on_step_end(self, args, state, control, **kwargs):
        # 檢查是否還在 PSO 活躍階段
        if state.global_step >= self.pso_end_step:
            if self.pso_active:
                # PSO 階段結束，套用最佳 rank 並固定
                print(f"\n🔒 PSO phase ended at step {state.global_step}. Fixing best rank allocation.")
                self.pso_allocator.apply_best_rank()
                self.pso_active = False
            return
        
        # 每隔一定步數更新 PSO
        if state.global_step % self.update_interval == 0 and state.global_step > 0:
            self.pso_allocator.update_particles()
            if state.global_step % (self.update_interval * 5) == 0:
                print(f"\n📊 PSO Update @ step {state.global_step}/{self.pso_end_step} - Best fitness: {self.pso_allocator.gbest_score:.4f}")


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
    # Device setup
    # -------------------------
    if lora_args.use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        training_args.no_cuda = True
        training_args.fp16 = False
        training_args.bf16 = False
        print(f"💻 Using CPU")

    # =========================
    # Dataset
    # =========================
    raw_datasets = load_dataset("nyu-mll/glue", data_args.task_name)
    is_regression = data_args.task_name == "stsb"
    num_labels = 1 if is_regression else len(raw_datasets["train"].features["label"].names)

    # 計算 total_step（AdaLoRA 需要）
    train_dataset_size = len(raw_datasets["train"])
    if data_args.max_train_samples is not None:
        train_dataset_size = min(train_dataset_size, data_args.max_train_samples)
    total_step = int((train_dataset_size / training_args.per_device_train_batch_size) * training_args.num_train_epochs)
    print(f"📊 Total training steps: {total_step}")

    # 自動調整 AdaLoRA 排程參數，確保 tinit + tfinal < total_step
    tinit = min(lora_args.tinit, max(1, total_step // 5))  # 前 20% 為 warmup
    tfinal = min(lora_args.tfinal, max(1, total_step // 5))  # 後 20% 為 final
    deltaT = max(1, min(lora_args.deltaT, total_step // 10))  # 確保至少更新幾次
    
    # 確保有足夠的 budgeting phase
    if tinit + tfinal >= total_step:
        tinit = max(1, total_step // 4)
        tfinal = max(1, total_step // 4)
    
    print(f"📊 AdaLoRA schedule: tinit={tinit}, tfinal={tfinal}, deltaT={deltaT}")

    # =========================
    # Model & Tokenizer
    # =========================
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, num_labels=num_labels)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_args.model_name_or_path, config=config)

    # =========================
    # Apply PEFT AdaLoRA
    # =========================
    target_modules = [m.strip() for m in lora_args.target_modules.split(",")]
    
    adalora_config = AdaLoraConfig(
        task_type=TaskType.SEQ_CLS,
        lora_alpha=lora_args.lora_alpha,
        lora_dropout=lora_args.lora_dropout,
        target_modules=target_modules,
        init_r=lora_args.init_r,
        target_r=lora_args.target_r,
        tinit=tinit,
        tfinal=tfinal,
        deltaT=deltaT,
        beta1=lora_args.beta1,
        beta2=lora_args.beta2,
        orth_reg_weight=lora_args.orth_reg_weight,
        total_step=total_step,
    )
    
    model = get_peft_model(model, adalora_config)
    model.to(device)
    
    print("🔥 PEFT AdaLoRA applied!")
    model.print_trainable_parameters()

    # =========================
    # Preprocess
    # =========================
    sentence1_key, sentence2_key = task_to_keys[data_args.task_name]

    def preprocess(examples):
        args_tuple = (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        return tokenizer(*args_tuple,
                         truncation=True,
                         padding="max_length" if data_args.pad_to_max_length else False,
                         max_length=data_args.max_seq_length)

    raw_datasets = raw_datasets.map(preprocess, batched=True)
    raw_datasets = raw_datasets.map(lambda x: {"labels": x["label"]}, batched=True)

    # 移除原始文字欄位
    columns_to_remove = [sentence1_key]
    if sentence2_key:
        columns_to_remove.append(sentence2_key)
    columns_to_remove.extend(["label", "idx"])
    raw_datasets = raw_datasets.remove_columns(
        [c for c in columns_to_remove if c in raw_datasets["train"].column_names]
    )

    # 限制樣本數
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
    # Trainer setup
    # =========================
    metric = evaluate.load("glue", data_args.task_name)

    def compute_metrics(p: EvalPrediction):
        if is_regression:
            preds = p.predictions.flatten()
        else:
            preds = np.argmax(p.predictions, axis=1)
        return metric.compute(predictions=preds, references=p.label_ids)

    data_collator = default_data_collator if data_args.pad_to_max_length else DataCollatorWithPadding(tokenizer)

    if data_args.task_name == "mnli":
        eval_dataset = raw_datasets["validation_matched"]
    else:
        eval_dataset = raw_datasets["validation"]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=raw_datasets["train"],
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # =========================
    # PSO Callback
    # =========================
    if lora_args.use_pso:
        criterion = torch.nn.CrossEntropyLoss()
        pso_data_loader = DataLoader(
            raw_datasets["train"],
            batch_size=training_args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=default_data_collator
        )
        
        pso_allocator = PEFTPSORankAllocator(
            model=model,
            num_particles=lora_args.num_particles,
            w=lora_args.pso_w,
            c1=lora_args.pso_c1,
            c2=lora_args.pso_c2,
            criterion=criterion,
            data_loader=pso_data_loader,
            device=device,
            target_rank=lora_args.target_r,
            init_rank=lora_args.init_r,
        )
        
        # 使用改進版 PSO Callback（只在訓練初期運作）
        trainer.add_callback(PSOCallback(
            pso_allocator, 
            update_interval=lora_args.pso_update_interval,
            total_steps=total_step,
            warmup_ratio=lora_args.pso_warmup_ratio
        ))
        print(f"🐝 PSO enabled with {lora_args.num_particles} particles")

    # =========================
    # Train / Eval
    # =========================
    if training_args.do_train:
        trainer.train()
        
        # 儲存 PEFT adapter
        model.save_pretrained(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)
        print(f"💾 PEFT adapter saved to {training_args.output_dir}")

    if training_args.do_eval:
        eval_results = trainer.evaluate()
        print(f"\n🎯 Evaluation Results: {eval_results}")
        
        # 儲存評估結果
        eval_output_file = os.path.join(training_args.output_dir, "eval_results.json")
        with open(eval_output_file, "w") as f:
            json.dump(eval_results, f, indent=2)
        print(f"📁 Results saved to {eval_output_file}")

    # 印出可訓練參數統計
    print("\n📊 Final Model Statistics:")
    model.print_trainable_parameters()


if __name__ == "__main__":
    main()
