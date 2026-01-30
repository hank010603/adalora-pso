#!/usr/bin/env python
"""
PSO-LoRA: 用 PSO 取代 SVD 做自適應 Rank 分配

核心概念：
- 不用 AdaLoRA 的 SVD 重要性評估
- 用 PSO 搜索「每一層的最佳 rank」
- 每層可以有不同的 rank，實現真正的自適應

與 AdaLoRA 的差異：
- AdaLoRA: 訓練中用 SVD 動態調整 rank（可能干擾訓練）
- PSO-LoRA: 訓練前用 PSO 找最佳配置，訓練時 rank 固定（穩定）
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

import torch.nn.functional as F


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


class LoRALayer(nn.Module):
    """單層 LoRA 實現"""
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: int = 16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 0
        
        if rank > 0:
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.lora_A = None
            self.lora_B = None
    
    def forward(self, x: torch.Tensor, original_output: torch.Tensor) -> torch.Tensor:
        if self.rank > 0 and self.lora_A is not None:
            lora_output = F.linear(F.linear(x, self.lora_A), self.lora_B)
            return original_output + lora_output * self.scaling
        return original_output


class PSOLoRAModel(nn.Module):
    """
    PSO-LoRA 模型：每層有獨立的 rank
    """
    def __init__(
        self,
        base_model: nn.Module,
        target_modules: List[str],
        rank_config: Dict[str, int],  # {module_name: rank}
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
    ):
        super().__init__()
        self.base_model = base_model
        self.target_modules = target_modules
        self.rank_config = rank_config
        self.lora_alpha = lora_alpha
        self.lora_dropout = nn.Dropout(lora_dropout)
        
        # 凍結基礎模型
        for param in self.base_model.parameters():
            param.requires_grad = False
        
        # 為每個目標模組創建 LoRA 層
        self.lora_layers = nn.ModuleDict()
        self._inject_lora_layers()
        
    def _inject_lora_layers(self):
        """注入 LoRA 層到目標模組"""
        for name, module in self.base_model.named_modules():
            for target in self.target_modules:
                if target in name and isinstance(module, nn.Linear):
                    # 獲取這一層的 rank
                    rank = self.rank_config.get(name, 8)  # 預設 rank=8
                    
                    # 創建 LoRA 層
                    lora_key = name.replace(".", "_")
                    self.lora_layers[lora_key] = LoRALayer(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        rank=rank,
                        alpha=self.lora_alpha,
                    )
                    
                    # 儲存原始 forward
                    original_forward = module.forward
                    lora_layer = self.lora_layers[lora_key]
                    dropout = self.lora_dropout
                    
                    # 替換 forward
                    def make_new_forward(orig_fwd, lora, drop):
                        def new_forward(x):
                            orig_out = orig_fwd(x)
                            return lora(drop(x), orig_out)
                        return new_forward
                    
                    module.forward = make_new_forward(original_forward, lora_layer, dropout)
    
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None, **kwargs):
        # 過濾掉 Trainer 傳入但 base_model 不接受的參數
        kwargs.pop('num_items_in_batch', None)
        return self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
        )
    
    def get_trainable_parameters(self):
        """獲取可訓練參數數量"""
        total = 0
        trainable = 0
        for name, param in self.named_parameters():
            total += param.numel()
            if param.requires_grad:
                trainable += param.numel()
        return trainable, total
    
    def print_trainable_parameters(self):
        trainable, total = self.get_trainable_parameters()
        print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {100 * trainable / total:.4f}")


class PSOLayerRankSearch:
    """
    PSO 搜索每層的最佳 Rank
    
    粒子 = 一組 rank 配置 {layer_name: rank}
    fitness = 驗證集準確率（超過預算則懲罰）
    """
    
    def __init__(
        self,
        model_name: str,
        task_name: str,
        tokenizer,
        train_dataset,
        eval_dataset,
        device,
        target_modules: List[str],
        num_layers: int,  # transformer 層數
        num_particles: int = 5,
        num_iterations: int = 10,
        eval_steps: int = 200,
        rank_bounds: Tuple[int, int] = (1, 16),
        lora_alpha: int = 16,
        learning_rate: float = 2e-5,
        param_budget: int = None,  # 參數預算限制
        param_penalty: float = 0.5,  # 超過預算的懲罰係數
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
        self.target_modules = target_modules
        self.num_layers = num_layers
        self.num_particles = num_particles
        self.num_iterations = num_iterations
        self.eval_steps = eval_steps
        self.rank_bounds = rank_bounds
        self.lora_alpha = lora_alpha
        self.learning_rate = learning_rate
        self.param_budget = param_budget  # 參數預算
        self.param_penalty = param_penalty  # 懲罰係數
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # 獲取所有需要配置 rank 的層名稱
        self.layer_names = self._get_layer_names()
        print(f"發現 {len(self.layer_names)} 個可配置層")
        
        # 計算基準參數量（rank=8 時）
        self.baseline_params = len(self.layer_names) * 8 * 768 * 2  # 294,912
        if self.param_budget is None:
            self.param_budget = self.baseline_params  # 預設預算 = LoRA 標準參數量
        print(f"參數預算: {self.param_budget:,} (基準: {self.baseline_params:,})")
        
        # 初始化 PSO
        self.particles = []
        self.velocities = []
        self.pbest = []
        self.pbest_scores = []
        self.gbest = None
        self.gbest_score = 0.0
        self.history = []
        
        self._init_particles()
    
    def _get_layer_names(self) -> List[str]:
        """獲取所有目標層的名稱"""
        config = AutoConfig.from_pretrained(self.model_name, num_labels=2)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name, config=config)
        
        layer_names = []
        for name, module in model.named_modules():
            for target in self.target_modules:
                if target in name and isinstance(module, nn.Linear):
                    layer_names.append(name)
        
        del model
        return layer_names
    
    def _init_particles(self):
        """初始化粒子群"""
        low, high = self.rank_bounds
        
        for i in range(self.num_particles):
            # 每個粒子是一個 rank 配置字典
            particle = {}
            velocity = {}
            
            for layer_name in self.layer_names:
                # 隨機初始化 rank
                particle[layer_name] = np.random.uniform(low, high)
                velocity[layer_name] = 0.0
            
            self.particles.append(particle)
            self.velocities.append(velocity)
            self.pbest.append(particle.copy())
            self.pbest_scores.append(0.0)
        
        # 第一個粒子設為低 rank（鼓勵節省參數）
        avg_rank = (self.rank_bounds[0] + self.rank_bounds[1]) / 2
        for layer_name in self.layer_names:
            self.particles[0][layer_name] = avg_rank
    
    def _particle_to_config(self, particle: Dict) -> Dict[str, int]:
        """將粒子轉換為整數 rank 配置"""
        return {name: max(1, int(round(rank))) for name, rank in particle.items()}
    
    def _calculate_total_params(self, rank_config: Dict[str, int]) -> int:
        """計算總參數量"""
        total = 0
        # 簡化估算：每個 LoRA 層有 rank * (in + out) 個參數
        # BERT base: in=out=768 for query/value
        for rank in rank_config.values():
            total += rank * 768 * 2  # A: rank×768, B: 768×rank
        return total
    
    def evaluate_particle(self, particle: Dict) -> float:
        """評估一個粒子（rank 配置）的 fitness"""
        rank_config = self._particle_to_config(particle)
        total_params = self._calculate_total_params(rank_config)
        
        # 顯示配置摘要
        ranks = list(rank_config.values())
        budget_ratio = total_params / self.param_budget
        budget_status = "✅" if total_params <= self.param_budget else f"❌ 超{budget_ratio:.1%}"
        print(f"  Ranks: min={min(ranks)}, max={max(ranks)}, avg={np.mean(ranks):.1f}, params={total_params:,} {budget_status}", end="")
        
        # 如果嚴重超過預算，直接跳過評估
        if total_params > self.param_budget * 1.5:
            print(f" → Skip (超預算太多)")
            return 0.0
        
        try:
            # 載入基礎模型
            config = AutoConfig.from_pretrained(self.model_name, num_labels=2)
            base_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, config=config
            )
            
            # 創建 PSO-LoRA 模型
            model = PSOLoRAModel(
                base_model=base_model,
                target_modules=self.target_modules,
                rank_config=rank_config,
                lora_alpha=self.lora_alpha,
            )
            model.to(self.device)
            
            # 訓練
            training_args = TrainingArguments(
                output_dir="./pso_lora_temp",
                num_train_epochs=1,
                max_steps=self.eval_steps,
                per_device_train_batch_size=16,
                per_device_eval_batch_size=32,
                learning_rate=self.learning_rate,
                logging_steps=9999,
                save_strategy="no",
                report_to="none",
                no_cuda=(self.device.type == "cpu"),
                remove_unused_columns=False,
            )
            
            metric = evaluate.load("glue", self.task_name)
            
            def compute_metrics(p: EvalPrediction):
                preds = np.argmax(p.predictions, axis=1)
                return metric.compute(predictions=preds, references=p.label_ids)
            
            # 只訓練 LoRA 參數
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
            accuracy = eval_results.get('eval_accuracy', 0.0)
            
            # 計算 fitness（包含參數預算懲罰）
            rank_config = self._particle_to_config(particle)
            total_params = self._calculate_total_params(rank_config)
            
            if total_params > self.param_budget:
                # 超過預算時懲罰
                penalty = self.param_penalty * (total_params / self.param_budget - 1)
                fitness = max(0, accuracy - penalty)
                print(f" → Acc: {accuracy:.4f}, Fitness: {fitness:.4f} (懲罰: -{penalty:.4f})")
            else:
                # 未超預算，可以給獎勵（用更少參數）
                bonus = 0.01 * (1 - total_params / self.param_budget)  # 最多 +1%
                fitness = accuracy + bonus
                print(f" → Acc: {accuracy:.4f}, Fitness: {fitness:.4f} (獎勵: +{bonus:.4f})")
            
            # 清理
            del model, trainer, base_model
            torch.cuda.empty_cache()
            
            return fitness
            
        except Exception as e:
            print(f" → Error: {e}")
            import traceback
            traceback.print_exc()
            return 0.0
    
    def update_particles(self):
        """更新粒子位置和速度"""
        low, high = self.rank_bounds
        
        for i in range(self.num_particles):
            for layer_name in self.layer_names:
                r1, r2 = np.random.random(), np.random.random()
                
                # 速度更新
                cognitive = self.c1 * r1 * (self.pbest[i][layer_name] - self.particles[i][layer_name])
                social = self.c2 * r2 * (self.gbest[layer_name] - self.particles[i][layer_name])
                self.velocities[i][layer_name] = self.w * self.velocities[i][layer_name] + cognitive + social
                
                # 限制速度
                max_velocity = (high - low) * 0.3
                self.velocities[i][layer_name] = np.clip(
                    self.velocities[i][layer_name], -max_velocity, max_velocity
                )
                
                # 位置更新
                self.particles[i][layer_name] = np.clip(
                    self.particles[i][layer_name] + self.velocities[i][layer_name],
                    low, high
                )
    
    def search(self) -> Tuple[Dict[str, int], float]:
        """執行 PSO 搜索"""
        print("\n" + "="*70)
        print("🔍 PSO-LoRA: 搜索每層最佳 Rank")
        print("="*70)
        print(f"Particles: {self.num_particles}")
        print(f"Iterations: {self.num_iterations}")
        print(f"Layers to configure: {len(self.layer_names)}")
        print(f"Rank bounds: {self.rank_bounds}")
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
            best_config = self._particle_to_config(self.gbest)
            self.history.append({
                'iteration': iteration + 1,
                'gbest_score': self.gbest_score,
                'rank_stats': {
                    'min': min(best_config.values()),
                    'max': max(best_config.values()),
                    'avg': np.mean(list(best_config.values())),
                }
            })
            
            print(f"\n🏆 Best so far: {self.gbest_score:.4f}")
            
            if iteration < self.num_iterations - 1:
                self.update_particles()
        
        best_config = self._particle_to_config(self.gbest)
        
        print("\n" + "="*70)
        print("✅ Search Complete!")
        print("="*70)
        print(f"Best Accuracy: {self.gbest_score:.4f}")
        print(f"\n📊 Best Rank Configuration:")
        
        # 按層分組顯示
        layer_ranks = {}
        for name, rank in best_config.items():
            # 提取層號
            parts = name.split('.')
            for p in parts:
                if p.isdigit():
                    layer_num = int(p)
                    if layer_num not in layer_ranks:
                        layer_ranks[layer_num] = {}
                    module_type = 'query' if 'query' in name else 'value' if 'value' in name else 'other'
                    layer_ranks[layer_num][module_type] = rank
                    break
        
        for layer_num in sorted(layer_ranks.keys()):
            info = layer_ranks[layer_num]
            print(f"  Layer {layer_num}: query={info.get('query', '-')}, value={info.get('value', '-')}")
        
        return best_config, self.gbest_score


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--task_name", type=str, default="sst2")
    parser.add_argument("--num_particles", type=int, default=5)
    parser.add_argument("--num_iterations", type=int, default=8)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--use_gpu", action="store_true", default=False)
    parser.add_argument("--output_dir", type=str, default="./pso_lora_output")
    parser.add_argument("--full_train_epochs", type=int, default=3)
    parser.add_argument("--rank_min", type=int, default=2)
    parser.add_argument("--rank_max", type=int, default=8)  # 預設最大 8，鼓勵低 rank
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--param_budget", type=int, default=None, help="參數預算限制，預設為 LoRA 標準參數量")
    parser.add_argument("--param_penalty", type=float, default=0.5, help="超過預算的懲罰係數")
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
    
    # 用子集進行搜索
    train_subset = raw_datasets["train"].select(range(min(5000, len(raw_datasets["train"]))))
    eval_subset = raw_datasets["validation"].select(range(min(500, len(raw_datasets["validation"]))))
    
    print(f"Training subset: {len(train_subset)} samples")
    print(f"Eval subset: {len(eval_subset)} samples")
    
    # 目標模組
    target_modules = ["query", "value"]
    
    # PSO 搜索
    searcher = PSOLayerRankSearch(
        model_name=args.model_name,
        task_name=args.task_name,
        tokenizer=tokenizer,
        train_dataset=train_subset,
        eval_dataset=eval_subset,
        device=device,
        target_modules=target_modules,
        num_layers=12,  # BERT base
        num_particles=args.num_particles,
        num_iterations=args.num_iterations,
        eval_steps=args.eval_steps,
        rank_bounds=(args.rank_min, args.rank_max),
        lora_alpha=args.lora_alpha,
        learning_rate=args.learning_rate,
        param_budget=args.param_budget,
        param_penalty=args.param_penalty,
    )
    
    best_rank_config, best_score = searcher.search()
    
    # 儲存搜索結果
    search_results = {
        'best_rank_config': best_rank_config,
        'best_score': best_score,
        'history': searcher.history,
        'args': vars(args),
        'timestamp': datetime.now().isoformat()
    }
    
    with open(os.path.join(args.output_dir, "search_results.json"), "w") as f:
        json.dump(search_results, f, indent=2)
    
    # ===== 完整訓練 =====
    print("\n" + "="*70)
    print("🚀 Full Training with Best Rank Configuration")
    print("="*70)
    
    # 載入基礎模型
    is_regression = args.task_name == "stsb"
    num_labels = 1 if is_regression else 2
    
    config = AutoConfig.from_pretrained(args.model_name, num_labels=num_labels)
    base_model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=config)
    
    # 創建 PSO-LoRA 模型
    model = PSOLoRAModel(
        base_model=base_model,
        target_modules=target_modules,
        rank_config=best_rank_config,
        lora_alpha=args.lora_alpha,
    )
    model.to(device)
    model.print_trainable_parameters()
    
    # 完整訓練
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.full_train_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=args.learning_rate,
        logging_steps=500,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
        no_cuda=(device.type == "cpu"),
        remove_unused_columns=False,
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
        train_dataset=raw_datasets["train"],
        eval_dataset=raw_datasets["validation"],
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )
    
    trainer.train()
    
    # 最終評估
    eval_results = trainer.evaluate()
    print(f"\n🎯 Final Evaluation Results: {eval_results}")
    
    # 儲存最終結果
    final_results = {
        'best_rank_config': best_rank_config,
        'search_best_score': best_score,
        'final_eval_results': eval_results,
        'rank_stats': {
            'min': min(best_rank_config.values()),
            'max': max(best_rank_config.values()),
            'avg': np.mean(list(best_rank_config.values())),
            'total_lora_params': searcher._calculate_total_params(best_rank_config),
        }
    }
    
    with open(os.path.join(args.output_dir, "final_results.json"), "w") as f:
        json.dump(final_results, f, indent=2)
    
    # 儲存模型
    torch.save({
        'rank_config': best_rank_config,
        'lora_state_dict': {k: v for k, v in model.state_dict().items() if 'lora' in k},
        'lora_alpha': args.lora_alpha,
        'target_modules': target_modules,
    }, os.path.join(args.output_dir, "pso_lora_model.pt"))
    
    tokenizer.save_pretrained(args.output_dir)
    
    print(f"\n💾 Results saved to {args.output_dir}")
    print("\n📊 Summary:")
    print(f"  PSO Search Best: {best_score:.4f}")
    print(f"  Full Training:   {eval_results.get('eval_accuracy', 'N/A')}")
    print(f"  Rank Range: {min(best_rank_config.values())} ~ {max(best_rank_config.values())}")
    print(f"  Avg Rank: {np.mean(list(best_rank_config.values())):.2f}")


if __name__ == "__main__":
    main()
