#!/usr/bin/env python
"""
Dynamic PSO-LoRA
================
在訓練過程中用 PSO 動態調整每層的重要性（scaling）。

與之前失敗嘗試的差異：
- 不直接修改梯度或 rank
- 只調整每層的 scaling factor (0~1)
- 每 N 步評估一次，不是每步都改
- 使用驗證集 loss 作為 fitness（更穩定）

設計：
- 所有層都有 LoRA（結構固定）
- PSO 控制每層的 importance_weight (0~1)
- output = original + importance_weight * lora_output
- 重要的層 weight → 1，不重要的層 weight → 0
"""
import logging
import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import evaluate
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
    TrainerCallback,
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


class DynamicPSO:
    """
    輕量級 PSO 用於動態調整 layer importance
    """
    def __init__(
        self,
        num_dims: int,
        num_particles: int = 5,
        w: float = 0.5,
        c1: float = 1.0,
        c2: float = 1.0,
    ):
        self.num_dims = num_dims
        self.num_particles = num_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # 初始化粒子（importance weights 在 0~1 之間）
        self.particles = np.random.uniform(0.3, 1.0, (num_particles, num_dims))
        self.velocities = np.zeros((num_particles, num_dims))
        
        # 第一個粒子全 1（baseline）
        self.particles[0] = np.ones(num_dims)
        
        self.pbest = self.particles.copy()
        self.pbest_scores = np.zeros(num_particles)
        self.gbest = self.particles[0].copy()
        self.gbest_score = 0.0
        
        self.current_idx = 0
    
    def get_current_weights(self) -> np.ndarray:
        """獲取當前粒子的 weights"""
        return self.particles[self.current_idx]
    
    def update_fitness(self, fitness: float):
        """更新當前粒子的 fitness 並移動到下一個"""
        idx = self.current_idx
        
        # 更新 pbest
        if fitness > self.pbest_scores[idx]:
            self.pbest_scores[idx] = fitness
            self.pbest[idx] = self.particles[idx].copy()
        
        # 更新 gbest
        if fitness > self.gbest_score:
            self.gbest_score = fitness
            self.gbest = self.particles[idx].copy()
        
        # 移動到下一個粒子
        self.current_idx = (self.current_idx + 1) % self.num_particles
        
        # 如果完成一輪，更新所有粒子位置
        if self.current_idx == 0:
            self._update_particles()
    
    def _update_particles(self):
        """更新所有粒子的位置和速度"""
        for i in range(self.num_particles):
            r1 = np.random.random(self.num_dims)
            r2 = np.random.random(self.num_dims)
            
            cognitive = self.c1 * r1 * (self.pbest[i] - self.particles[i])
            social = self.c2 * r2 * (self.gbest - self.particles[i])
            
            self.velocities[i] = self.w * self.velocities[i] + cognitive + social
            self.velocities[i] = np.clip(self.velocities[i], -0.2, 0.2)
            
            self.particles[i] = self.particles[i] + self.velocities[i]
            self.particles[i] = np.clip(self.particles[i], 0.0, 1.0)
        
        # 保持第一個粒子為 baseline
        self.particles[0] = np.ones(self.num_dims)


class DynamicPSOCallback(TrainerCallback):
    """
    Trainer callback 用於動態 PSO 調整
    """
    def __init__(
        self,
        model,
        pso: DynamicPSO,
        eval_dataset,
        tokenizer,
        update_interval: int = 100,
        num_layers: int = 12,
    ):
        self.model = model
        self.pso = pso
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.update_interval = update_interval
        self.num_layers = num_layers
        
        # 儲存每層的 original scaling
        self.original_scalings = {}
        self._save_original_scalings()
        
        self.history = []
        self.step_count = 0
    
    def _save_original_scalings(self):
        """保存原始的 scaling 值"""
        for name, module in self.model.named_modules():
            if hasattr(module, 'scaling'):
                self.original_scalings[name] = module.scaling.copy() if isinstance(module.scaling, dict) else module.scaling
    
    def _apply_importance_weights(self, weights: np.ndarray):
        """應用 importance weights 到每層"""
        layer_idx = 0
        for name, module in self.model.named_modules():
            if hasattr(module, 'scaling') and 'lora' in name.lower():
                # 獲取層號
                for i in range(self.num_layers):
                    if f'layer.{i}.' in name or f'layers.{i}.' in name:
                        # query 和 value 分開的 weight
                        if 'query' in name:
                            weight_idx = i * 2
                        elif 'value' in name:
                            weight_idx = i * 2 + 1
                        else:
                            continue
                        
                        if weight_idx < len(weights):
                            # 調整 scaling
                            importance = weights[weight_idx]
                            if isinstance(module.scaling, dict):
                                for key in module.scaling:
                                    module.scaling[key] = self.original_scalings[name][key] * importance
                            else:
                                module.scaling = self.original_scalings[name] * importance
                        break
    
    def _quick_eval(self) -> float:
        """快速評估當前配置"""
        self.model.eval()
        
        # 只用一小部分資料評估
        eval_subset = self.eval_dataset.select(range(min(100, len(self.eval_dataset))))
        
        total_loss = 0
        count = 0
        
        with torch.no_grad():
            for i in range(0, len(eval_subset), 16):
                batch_indices = range(i, min(i + 16, len(eval_subset)))
                batch = {k: torch.tensor([eval_subset[j][k] for j in batch_indices]).to(self.model.device)
                        for k in ['input_ids', 'attention_mask', 'token_type_ids', 'labels']
                        if k in eval_subset[0]}
                
                outputs = self.model(**batch)
                total_loss += outputs.loss.item()
                count += 1
        
        self.model.train()
        
        avg_loss = total_loss / max(count, 1)
        # 轉換為 fitness（loss 越低越好）
        fitness = 1.0 / (1.0 + avg_loss)
        return fitness
    
    def on_step_end(self, args, state, control, **kwargs):
        self.step_count += 1
        
        if self.step_count % self.update_interval == 0:
            # 獲取當前 PSO weights
            weights = self.pso.get_current_weights()
            
            # 應用到模型
            self._apply_importance_weights(weights)
            
            # 評估
            fitness = self._quick_eval()
            
            # 更新 PSO
            self.pso.update_fitness(fitness)
            
            # 計算當前選中的層數（weight > 0.5）
            selected = np.sum(weights > 0.5)
            
            # 記錄
            self.history.append({
                'step': self.step_count,
                'fitness': fitness,
                'gbest_score': self.pso.gbest_score,
                'selected_layers': int(selected),
            })
            
            # 輸出進度
            if self.step_count % (self.update_interval * 5) == 0:
                print(f"\n[PSO] Step {self.step_count}: fitness={fitness:.4f}, gbest={self.pso.gbest_score:.4f}, selected={selected}/24")
    
    def on_train_end(self, args, state, control, **kwargs):
        """訓練結束時應用最佳配置"""
        print(f"\n[PSO] 訓練結束，應用最佳配置 (gbest_score={self.pso.gbest_score:.4f})")
        self._apply_importance_weights(self.pso.gbest)
        
        # 顯示最終選擇
        selected = np.sum(self.pso.gbest > 0.5)
        print(f"[PSO] 最終選中 {selected}/24 層")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--task_name", type=str, default="mrpc")
    parser.add_argument("--use_gpu", action="store_true", default=False)
    parser.add_argument("--output_dir", type=str, default="./dynamic_pso_output")
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--pso_particles", type=int, default=5)
    parser.add_argument("--pso_interval", type=int, default=50, help="每多少步更新一次 PSO")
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
    
    # 載入模型
    is_regression = args.task_name == "stsb"
    num_labels = 1 if is_regression else 2
    
    config = AutoConfig.from_pretrained(args.model_name, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=config)
    
    # LoRA 配置（所有層都加）
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        target_modules=["query", "value"],
    )
    
    model = get_peft_model(model, peft_config)
    model.to(device)
    model.print_trainable_parameters()
    
    # 初始化 PSO（24 維：12 層 × 2 模組）
    pso = DynamicPSO(
        num_dims=24,
        num_particles=args.pso_particles,
    )
    
    # 創建 callback
    pso_callback = DynamicPSOCallback(
        model=model,
        pso=pso,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        update_interval=args.pso_interval,
        num_layers=12,
    )
    
    # 訓練設置
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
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
        callbacks=[pso_callback],
    )
    
    print("\n" + "="*70)
    print("🚀 Dynamic PSO-LoRA Training")
    print("="*70)
    print(f"PSO Particles: {args.pso_particles}")
    print(f"PSO Update Interval: {args.pso_interval} steps")
    print("="*70)
    
    trainer.train()
    
    # 最終評估
    eval_results = trainer.evaluate()
    print(f"\n🎯 Final Evaluation Results: {eval_results}")
    
    # 計算選中的層
    selected_layers = np.sum(pso.gbest > 0.5)
    
    # 顯示最終配置
    print("\n📊 Final Layer Importance (gbest):")
    for i in range(12):
        q_weight = pso.gbest[i * 2]
        v_weight = pso.gbest[i * 2 + 1]
        q_status = "✓" if q_weight > 0.5 else "✗"
        v_status = "✓" if v_weight > 0.5 else "✗"
        print(f"  Layer {i}: query={q_weight:.2f} {q_status}, value={v_weight:.2f} {v_status}")
    
    # 儲存結果
    final_results = {
        'eval_results': eval_results,
        'gbest': pso.gbest.tolist(),
        'gbest_score': pso.gbest_score,
        'selected_layers': int(selected_layers),
        'pso_history': pso_callback.history,
        'args': vars(args),
    }
    
    with open(os.path.join(args.output_dir, "final_results.json"), "w") as f:
        json.dump(final_results, f, indent=2)
    
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print(f"\n💾 Results saved to {args.output_dir}")
    print("\n📊 Summary:")
    print(f"  Final Accuracy: {eval_results.get('eval_accuracy', 'N/A')}")
    print(f"  Final F1: {eval_results.get('eval_f1', 'N/A')}")
    print(f"  Selected Layers: {selected_layers}/24")
    print(f"  PSO gbest score: {pso.gbest_score:.4f}")


if __name__ == "__main__":
    main()
