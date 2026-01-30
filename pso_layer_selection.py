#!/usr/bin/env python
"""
PSO Layer Selection LoRA
========================
用 PSO 選擇「哪些層需要加 LoRA」，而不是所有層都加。

設計理念：
- AdaLoRA 用 SVD 評估每層重要性，動態調整 rank
- PSO-LoRA 用 PSO 搜索「哪些層最重要」，只在重要層加 LoRA
- 目標：用更少參數達到相同或更好效果

參數量對比（BERT-base, 24 個可選層）：
- LoRA (全層 r=8): 24 × 8 × 768 × 2 = 294,912
- AdaLoRA (最終 r≈2): ~73,728
- PSO-LoRA (選 12 層 r=4): 12 × 4 × 768 × 2 = 73,728 ✓
"""
import logging
import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import evaluate
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from datetime import datetime
from copy import deepcopy

from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
    EvalPrediction,
)

from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
)

logger = logging.getLogger(__name__)

# GLUE task mapping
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


class PSOLayerSelection:
    """
    PSO 選擇哪些層需要 LoRA
    
    粒子 = [0.7, 0.3, 0.8, ...] (24維，每個值 0~1)
    解碼 = 值 > 0.5 的層加 LoRA
    
    Fitness = accuracy + λ * (1 - 參數量/預算)
    """
    
    def __init__(
        self,
        model_name: str,
        task_name: str,
        tokenizer,
        train_dataset,
        eval_dataset,
        device,
        num_layers: int = 12,
        modules_per_layer: List[str] = ["query", "value"],
        lora_rank: int = 4,  # 固定 rank
        lora_alpha: int = 16,
        num_particles: int = 8,
        num_iterations: int = 10,
        eval_steps: int = 300,
        learning_rate: float = 3e-5,
        target_num_layers: int = 12,  # 目標選擇的層數
        w: float = 0.6,
        c1: float = 1.5,
        c2: float = 1.5,
    ):
        self.model_name = model_name
        self.task_name = task_name
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.device = device
        self.num_layers = num_layers
        self.modules_per_layer = modules_per_layer
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.num_particles = num_particles
        self.num_iterations = num_iterations
        self.eval_steps = eval_steps
        self.learning_rate = learning_rate
        self.target_num_layers = target_num_layers
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # 總共可選的層數
        self.total_modules = num_layers * len(modules_per_layer)  # 24
        
        # 計算參數量
        self.params_per_module = lora_rank * 768 * 2  # rank × hidden × 2
        self.target_params = target_num_layers * self.params_per_module
        
        print(f"目標層數: {target_num_layers}/{self.total_modules}")
        print(f"目標參數量: {self.target_params:,}")
        
        # 初始化 PSO
        self.particles = []
        self.velocities = []
        self.pbest = []
        self.pbest_scores = []
        self.gbest = None
        self.gbest_score = 0.0
        self.history = []
        
        self._init_particles()
    
    def _init_particles(self):
        """初始化粒子群"""
        for i in range(self.num_particles):
            # 每個粒子是一個 24 維向量 (0~1)
            # 初始化時讓大約 target_num_layers 個值 > 0.5
            particle = np.random.uniform(0, 1, self.total_modules)
            
            # 第一個粒子：均勻選擇（每隔一個選一個）
            if i == 0:
                particle = np.array([0.7 if j % 2 == 0 else 0.3 for j in range(self.total_modules)])
            
            # 第二個粒子：只選前半層
            if i == 1:
                particle = np.array([0.8 if j < self.total_modules // 2 else 0.2 for j in range(self.total_modules)])
            
            # 第三個粒子：只選後半層
            if i == 2:
                particle = np.array([0.2 if j < self.total_modules // 2 else 0.8 for j in range(self.total_modules)])
            
            velocity = np.zeros(self.total_modules)
            
            self.particles.append(particle)
            self.velocities.append(velocity)
            self.pbest.append(particle.copy())
            self.pbest_scores.append(0.0)
    
    def _decode_particle(self, particle: np.ndarray) -> List[str]:
        """將粒子解碼為要使用的模組列表"""
        # 選擇值 > 0.5 的層
        selected = []
        
        for layer_idx in range(self.num_layers):
            for mod_idx, mod_name in enumerate(self.modules_per_layer):
                idx = layer_idx * len(self.modules_per_layer) + mod_idx
                if particle[idx] > 0.5:
                    # BERT 的模組名稱格式
                    full_name = f"encoder.layer.{layer_idx}.attention.self.{mod_name}"
                    selected.append(mod_name)  # PEFT 只需要 query/value
        
        # 去重
        selected = list(set(selected))
        return selected if selected else ["query"]  # 至少要有一個
    
    def _get_layer_pattern(self, particle: np.ndarray) -> List[int]:
        """獲取要應用 LoRA 的層索引"""
        layers = []
        for layer_idx in range(self.num_layers):
            # 檢查這一層的任一模組是否被選中
            for mod_idx in range(len(self.modules_per_layer)):
                idx = layer_idx * len(self.modules_per_layer) + mod_idx
                if particle[idx] > 0.5:
                    layers.append(layer_idx)
                    break
        return layers
    
    def _count_selected(self, particle: np.ndarray) -> int:
        """計算選中的模組數"""
        return np.sum(particle > 0.5)
    
    def evaluate_particle(self, particle: np.ndarray) -> float:
        """評估一個粒子的 fitness"""
        selected_count = self._count_selected(particle)
        layers_to_use = self._get_layer_pattern(particle)
        
        # 計算參數量
        total_params = selected_count * self.params_per_module
        
        print(f"  選中 {selected_count}/{self.total_modules} 層, params={total_params:,}", end="")
        
        # 如果沒有選中任何層，返回低分
        if selected_count == 0:
            print(" → Skip (無選中層)")
            return 0.0
        
        try:
            # 載入模型
            config = AutoConfig.from_pretrained(self.model_name, num_labels=2)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, config=config
            )
            
            # 根據選中的層創建 LoRA 配置
            target_modules = self._decode_particle(particle)
            
            peft_config = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout=0.1,
                target_modules=target_modules,
                layers_to_transform=layers_to_use if layers_to_use else None,
            )
            
            model = get_peft_model(model, peft_config)
            model.to(self.device)
            
            # 訓練
            training_args = TrainingArguments(
                output_dir="./pso_layer_temp",
                num_train_epochs=1,
                max_steps=self.eval_steps,
                per_device_train_batch_size=16,
                per_device_eval_batch_size=32,
                learning_rate=self.learning_rate,
                logging_steps=9999,
                save_strategy="no",
                report_to="none",
                no_cuda=(self.device.type == "cpu"),
            )
            
            metric = evaluate.load("glue", self.task_name)
            
            def compute_metrics(p: EvalPrediction):
                preds = np.argmax(p.predictions, axis=1)
                result = metric.compute(predictions=preds, references=p.label_ids)
                return result
            
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                processing_class=self.tokenizer,
                data_collator=default_data_collator,
                compute_metrics=compute_metrics,
            )
            
            trainer.train()
            eval_results = trainer.evaluate()
            
            # 根據任務選擇指標
            if self.task_name == "mrpc":
                accuracy = eval_results.get('eval_f1', eval_results.get('eval_accuracy', 0.0))
            else:
                accuracy = eval_results.get('eval_accuracy', 0.0)
            
            # 計算 fitness：accuracy + 參數效率獎勵
            param_ratio = total_params / self.target_params
            if param_ratio <= 1.0:
                # 未超預算，給獎勵
                efficiency_bonus = 0.02 * (1 - param_ratio)  # 最多 +2%
            else:
                # 超預算，給懲罰
                efficiency_bonus = -0.05 * (param_ratio - 1)  # 超過越多扣越多
            
            fitness = accuracy + efficiency_bonus
            
            print(f" → Acc/F1: {accuracy:.4f}, Fitness: {fitness:.4f}")
            
            # 清理
            del model, trainer
            torch.cuda.empty_cache()
            
            return fitness
            
        except Exception as e:
            print(f" → Error: {e}")
            import traceback
            traceback.print_exc()
            return 0.0
    
    def update_particles(self):
        """更新粒子位置和速度"""
        for i in range(self.num_particles):
            r1, r2 = np.random.random(self.total_modules), np.random.random(self.total_modules)
            
            # 速度更新
            cognitive = self.c1 * r1 * (self.pbest[i] - self.particles[i])
            social = self.c2 * r2 * (self.gbest - self.particles[i])
            self.velocities[i] = self.w * self.velocities[i] + cognitive + social
            
            # 限制速度
            self.velocities[i] = np.clip(self.velocities[i], -0.3, 0.3)
            
            # 位置更新
            self.particles[i] = np.clip(self.particles[i] + self.velocities[i], 0, 1)
    
    def search(self) -> Tuple[np.ndarray, float]:
        """執行 PSO 搜索"""
        print("\n" + "="*70)
        print("🔍 PSO Layer Selection: 搜索最重要的層")
        print("="*70)
        print(f"Particles: {self.num_particles}")
        print(f"Iterations: {self.num_iterations}")
        print(f"Total modules: {self.total_modules}")
        print(f"Target layers: {self.target_num_layers}")
        print(f"LoRA rank: {self.lora_rank}")
        print("="*70)
        
        for iteration in range(self.num_iterations):
            print(f"\n📍 Iteration {iteration + 1}/{self.num_iterations}")
            print("-"*50)
            
            for i in range(self.num_particles):
                print(f"Particle {i + 1}:", end="")
                
                fitness = self.evaluate_particle(self.particles[i])
                
                # 更新 pbest
                if fitness > self.pbest_scores[i]:
                    self.pbest_scores[i] = fitness
                    self.pbest[i] = self.particles[i].copy()
                
                # 更新 gbest
                if fitness > self.gbest_score:
                    self.gbest_score = fitness
                    self.gbest = self.particles[i].copy()
            
            # 記錄歷史
            if self.gbest is not None:
                self.history.append({
                    'iteration': iteration + 1,
                    'gbest_score': self.gbest_score,
                    'selected_count': int(self._count_selected(self.gbest)),
                })
            
            print(f"\n🏆 Best so far: {self.gbest_score:.4f}")
            
            if iteration < self.num_iterations - 1:
                self.update_particles()
        
        print("\n" + "="*70)
        print("✅ Search Complete!")
        print("="*70)
        print(f"Best Fitness: {self.gbest_score:.4f}")
        print(f"Selected layers: {self._count_selected(self.gbest)}/{self.total_modules}")
        
        # 顯示選中的層
        print("\n📊 Best Layer Configuration:")
        for layer_idx in range(self.num_layers):
            q_idx = layer_idx * 2
            v_idx = layer_idx * 2 + 1
            q_selected = "✓" if self.gbest[q_idx] > 0.5 else "✗"
            v_selected = "✓" if self.gbest[v_idx] > 0.5 else "✗"
            print(f"  Layer {layer_idx}: query={q_selected}, value={v_selected}")
        
        return self.gbest, self.gbest_score


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--task_name", type=str, default="mrpc")
    parser.add_argument("--num_particles", type=int, default=8)
    parser.add_argument("--num_iterations", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=300)
    parser.add_argument("--use_gpu", action="store_true", default=False)
    parser.add_argument("--output_dir", type=str, default="./pso_layer_output")
    parser.add_argument("--full_train_epochs", type=int, default=10)
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--target_layers", type=int, default=12, help="目標選擇的層數")
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    if args.use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("💻 Using CPU")
    
    # 載入資料
    print("\n📂 Loading dataset...")
    raw_datasets = load_dataset("nyu-mll/glue", args.task_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    
    sentence1_key, sentence2_key = task_to_keys[args.task_name]
    
    def preprocess(examples):
        args_tuple = (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        return tokenizer(*args_tuple, truncation=True, padding="max_length", max_length=128)
    
    raw_datasets = raw_datasets.map(preprocess, batched=True)
    raw_datasets = raw_datasets.map(lambda x: {"labels": x["label"]}, batched=True)
    
    columns_to_remove = [sentence1_key]
    if sentence2_key:
        columns_to_remove.append(sentence2_key)
    columns_to_remove.extend(["label", "idx"])
    raw_datasets = raw_datasets.remove_columns(
        [c for c in columns_to_remove if c in raw_datasets["train"].column_names]
    )
    
    train_dataset = raw_datasets["train"]
    eval_dataset = raw_datasets["validation"]
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Eval samples: {len(eval_dataset)}")
    
    # PSO 搜索
    searcher = PSOLayerSelection(
        model_name=args.model_name,
        task_name=args.task_name,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        device=device,
        num_layers=12,
        modules_per_layer=["query", "value"],
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        num_particles=args.num_particles,
        num_iterations=args.num_iterations,
        eval_steps=args.eval_steps,
        learning_rate=args.learning_rate,
        target_num_layers=args.target_layers,
    )
    
    best_particle, best_score = searcher.search()
    
    # 儲存搜索結果
    search_results = {
        'best_particle': best_particle.tolist(),
        'best_score': best_score,
        'selected_count': int(searcher._count_selected(best_particle)),
        'history': searcher.history,
        'args': vars(args),
        'timestamp': datetime.now().isoformat()
    }
    
    with open(os.path.join(args.output_dir, "search_results.json"), "w") as f:
        json.dump(search_results, f, indent=2)
    
    # ===== 完整訓練 =====
    print("\n" + "="*70)
    print("🚀 Full Training with Best Layer Configuration")
    print("="*70)
    
    # 獲取最佳配置
    target_modules = searcher._decode_particle(best_particle)
    layers_to_use = searcher._get_layer_pattern(best_particle)
    
    print(f"Target modules: {target_modules}")
    print(f"Layers to use: {layers_to_use}")
    
    # 載入模型
    is_regression = args.task_name == "stsb"
    num_labels = 1 if is_regression else 2
    
    config = AutoConfig.from_pretrained(args.model_name, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=config)
    
    # 創建 PEFT 配置
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        target_modules=target_modules,
        layers_to_transform=layers_to_use if layers_to_use else None,
    )
    
    model = get_peft_model(model, peft_config)
    model.to(device)
    model.print_trainable_parameters()
    
    # 完整訓練
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.full_train_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=args.learning_rate,
        logging_steps=100,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1" if args.task_name == "mrpc" else "accuracy",
        report_to="none",
        no_cuda=(device.type == "cpu"),
    )
    
    metric = evaluate.load("glue", args.task_name)
    
    def compute_metrics(p: EvalPrediction):
        if is_regression:
            preds = p.predictions.flatten()
        else:
            preds = np.argmax(p.predictions, axis=1)
        return metric.compute(predictions=preds, references=p.label_ids)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )
    
    trainer.train()
    
    # 最終評估
    eval_results = trainer.evaluate()
    print(f"\n🎯 Final Evaluation Results: {eval_results}")
    
    # 計算最終參數量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 儲存最終結果
    final_results = {
        'best_layer_config': {
            'target_modules': target_modules,
            'layers_to_use': layers_to_use,
            'selected_count': int(searcher._count_selected(best_particle)),
        },
        'search_best_score': best_score,
        'final_eval_results': eval_results,
        'trainable_params': trainable_params,
    }
    
    with open(os.path.join(args.output_dir, "final_results.json"), "w") as f:
        json.dump(final_results, f, indent=2)
    
    # 儲存模型
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print(f"\n💾 Results saved to {args.output_dir}")
    print("\n📊 Summary:")
    print(f"  PSO Search Best: {best_score:.4f}")
    print(f"  Full Training:   {eval_results.get('eval_f1', eval_results.get('eval_accuracy', 'N/A'))}")
    print(f"  Selected Layers: {searcher._count_selected(best_particle)}/{searcher.total_modules}")
    print(f"  Trainable Params: {trainable_params:,}")


if __name__ == "__main__":
    main()
