#!/usr/bin/env python
"""
PSO 超參數搜索腳本 (Fixed for MNLI & All GLUE Tasks)
"""
import logging
import os
import sys
import json
import torch
import numpy as np
import evaluate
import gc
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime

from datasets import load_dataset
from torch.utils.data import DataLoader

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

from peft import (
    get_peft_model,
    LoraConfig,
    AdaLoraConfig,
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


class PSOHyperparamSearch:
    """
    PSO 超參數搜索器
    """
    
    def __init__(
        self,
        model_name: str,
        task_name: str,
        tokenizer,
        train_dataset,
        eval_dataset,
        device,
        use_adalora: bool = True,
        num_particles: int = 5,
        num_iterations: int = 10,
        eval_steps: int = 200, 
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
    ):
        self.model_name = model_name
        self.task_name = task_name
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.device = device
        self.use_adalora = use_adalora
        self.num_particles = num_particles
        self.num_iterations = num_iterations
        self.eval_steps = eval_steps
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # 預先載入 metric
        self.metric = evaluate.load("glue", self.task_name)

        # 超參數搜索範圍
        self.param_bounds = {
            'lora_r': (4, 16),          # rank: 4-16
            'lora_alpha': (8, 64),      # alpha: 8-64
            'learning_rate': (1e-5, 1e-3), 
        }
        if use_adalora:
            self.param_bounds['target_r'] = (2, 8)  
            self.param_bounds['tinit'] = (0, self.eval_steps // 4) 
            self.param_bounds['tfinal'] = (0, self.eval_steps // 4) 
        
        self.num_params = len(self.param_bounds)
        self.param_names = list(self.param_bounds.keys())
        
        # 初始化粒子
        self.particles = []
        self.velocities = []
        self.pbest = []
        self.pbest_scores = []
        self.gbest = None
        self.gbest_score = -float('inf') 
        self.history = []
        
        self._init_particles()
        
    def _init_particles(self):
        """初始化粒子群"""
        if self.use_adalora:
            paper_particle = {
                'lora_r': 12.0,
                'lora_alpha': 32.0,
                'learning_rate': 1e-4, 
                'target_r': 8.0,
                'tinit': 50.0,
                'tfinal': 50.0,
            }
        else:
            paper_particle = {
                'lora_r': 8.0,
                'lora_alpha': 16.0,
                'learning_rate': 5e-5,
            }
        
        self.particles.append(paper_particle)
        self.velocities.append({name: 0.0 for name in self.param_names})
        self.pbest.append(paper_particle.copy())
        self.pbest_scores.append(-float('inf'))
        
        # 其餘粒子隨機初始化
        for _ in range(self.num_particles - 1):
            particle = {}
            velocity = {}
            for name, (low, high) in self.param_bounds.items():
                if name == 'learning_rate':
                    particle[name] = np.exp(np.random.uniform(np.log(low), np.log(high)))
                else:
                    particle[name] = np.random.uniform(low, high)
                velocity[name] = 0.0
            
            self.particles.append(particle)
            self.velocities.append(velocity)
            self.pbest.append(particle.copy())
            self.pbest_scores.append(-float('inf'))
    
    def _particle_to_config(self, particle):
        """將粒子轉換為實際配置"""
        config = {
            'lora_r': int(round(particle['lora_r'])),
            'lora_alpha': int(round(particle['lora_alpha'])),
            'learning_rate': particle['learning_rate'],
        }
        if self.use_adalora:
            config['target_r'] = int(round(particle['target_r']))
            config['tinit'] = int(round(particle['tinit']))
            config['tfinal'] = int(round(particle['tfinal']))
            
            # 邏輯防呆
            config['lora_r'] = max(config['lora_r'], 4)
            config['target_r'] = min(config['target_r'], config['lora_r'])
            config['target_r'] = max(config['target_r'], 1)
            
        return config
    
    def evaluate_particle(self, particle):
        """評估一個粒子的 fitness"""
        config = self._particle_to_config(particle)
        
        print(f"  Testing: r={config['lora_r']}, α={config['lora_alpha']}, lr={config['learning_rate']:.2e}", end="")
        if self.use_adalora:
            print(f", target_r={config['target_r']}, tinit={config['tinit']}, tfinal={config['tfinal']}", end="")
        
        try:
            # 載入新模型
            is_regression = self.task_name == "stsb"
            num_labels = 1 if is_regression else 2
            # MNLI 有 3 個 label (entailment, neutral, contradiction)
            if self.task_name == "mnli":
                num_labels = 3

            model_config = AutoConfig.from_pretrained(
                self.model_name,
                num_labels=num_labels,
                finetuning_task=self.task_name
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                config=model_config
            )
            
            # 設定 PEFT
            if self.use_adalora:
                peft_config = AdaLoraConfig(
                    task_type=TaskType.SEQ_CLS,
                    lora_alpha=config['lora_alpha'],
                    lora_dropout=0.1,
                    target_modules=["query", "value"],
                    init_r=config['lora_r'],
                    target_r=config['target_r'],
                    total_step=self.eval_steps,
                    tinit=config['tinit'],
                    tfinal=config['tfinal'],
                    deltaT=max(1, self.eval_steps // 20),
                    orth_reg_weight=0.5,
                )
            else:
                peft_config = LoraConfig(
                    task_type=TaskType.SEQ_CLS,
                    r=config['lora_r'],
                    lora_alpha=config['lora_alpha'],
                    lora_dropout=0.1,
                    target_modules=["query", "value"],
                )
            
            model = get_peft_model(model, peft_config)
            model.to(self.device)
            
            # 訓練參數
            training_args = TrainingArguments(
                output_dir="./pso_temp",
                num_train_epochs=1, 
                max_steps=self.eval_steps,
                per_device_train_batch_size=32,
                per_device_eval_batch_size=32,
                learning_rate=config['learning_rate'],
                logging_steps=500,
                save_strategy="no",
                report_to="none",
                no_cuda=(self.device.type == "cpu"),
                disable_tqdm=True
            )
            
            def compute_metrics(p: EvalPrediction):
                if is_regression:
                    preds = np.squeeze(p.predictions)
                else:
                    preds = np.argmax(p.predictions, axis=1)
                return self.metric.compute(predictions=preds, references=p.label_ids)
            
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                tokenizer=self.tokenizer,
                data_collator=default_data_collator,
                compute_metrics=compute_metrics,
            )
            
            trainer.train()
            
            try:
                eval_results = trainer.evaluate()
                
                # 根據任務選擇主要指標
                if self.task_name == "stsb":
                    accuracy = eval_results.get('eval_pearson', 0.0)
                elif self.task_name == "cola":
                    accuracy = eval_results.get('eval_matthews_correlation', 0.0)
                else:
                    accuracy = eval_results.get('eval_accuracy', 0.0)
                    
            except Exception as e:
                print(f" -> Evaluation failed: {e}")
                accuracy = 0.0
            
            # 計算參數數量並加入 penalty
            num_params = model.get_nb_trainable_parameters()[0]
            penalty = num_params * 1e-7 
            fitness = accuracy - penalty
            
            print(f" -> Score: {accuracy:.4f}, Params: {num_params}, Fit: {fitness:.4f}")
            
            del model, trainer
            torch.cuda.empty_cache()
            gc.collect()
            
            return fitness
            
        except Exception as e:
            print(f" -> Error: {e}")
            return -1.0
    
    def update_particles(self):
        """更新粒子位置和速度"""
        for i in range(self.num_particles):
            for name in self.param_names:
                low, high = self.param_bounds[name]
                
                r1, r2 = np.random.random(), np.random.random()
                
                cognitive = self.c1 * r1 * (self.pbest[i][name] - self.particles[i][name])
                social = self.c2 * r2 * (self.gbest[name] - self.particles[i][name])
                self.velocities[i][name] = self.w * self.velocities[i][name] + cognitive + social
                
                if name == 'learning_rate':
                    log_val = np.log(self.particles[i][name]) + self.velocities[i][name] * 0.1
                    self.particles[i][name] = np.clip(np.exp(log_val), low, high)
                else:
                    self.particles[i][name] = np.clip(
                        self.particles[i][name] + self.velocities[i][name],
                        low, high
                    )
    
    def search(self):
        """執行 PSO 搜索"""
        print("\n" + "="*60)
        print("🔍 PSO Hyperparameter Search")
        print("="*60)
        print(f"Particles: {self.num_particles}")
        print(f"Iterations: {self.num_iterations}")
        print(f"Eval steps per particle: {self.eval_steps}")
        print(f"Method: {'AdaLoRA' if self.use_adalora else 'LoRA'}")
        print("="*60)
        
        for iteration in range(self.num_iterations):
            print(f"\n📍 Iteration {iteration + 1}/{self.num_iterations}")
            print("-"*40)
            
            for i in range(self.num_particles):
                print(f"Particle {i + 1}/{self.num_particles}:", end="")
                
                fitness = self.evaluate_particle(self.particles[i])
                
                if fitness > self.pbest_scores[i]:
                    self.pbest_scores[i] = fitness
                    self.pbest[i] = self.particles[i].copy()
                
                if fitness > self.gbest_score:
                    self.gbest_score = fitness
                    self.gbest = self.particles[i].copy()
            
            self.history.append({
                'iteration': iteration + 1,
                'gbest_score': self.gbest_score,
                'gbest_config': self._particle_to_config(self.gbest)
            })
            
            print(f"\n🏆 Best so far: {self.gbest_score:.4f}")
            print(f"   Config: {self._particle_to_config(self.gbest)}")
            
            if iteration < self.num_iterations - 1:
                self.update_particles()
        
        print("\n" + "="*60)
        print("✅ Search Complete!")
        print("="*60)
        return self._particle_to_config(self.gbest), self.gbest_score


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--task_name", type=str, default="sst2")
    parser.add_argument("--use_adalora", action="store_true", default=False)
    parser.add_argument("--use_lora", action="store_true", default=False)
    parser.add_argument("--num_particles", type=int, default=5)
    parser.add_argument("--num_iterations", type=int, default=8)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--use_gpu", action="store_true", default=False)
    parser.add_argument("--output_dir", type=str, default="./pso_search_results")
    parser.add_argument("--full_train_epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    if args.use_lora:
        args.use_adalora = False
    
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("💻 Using CPU")
    
    print("\n📂 Loading dataset...")
    # 使用官方 "glue" 路徑
    raw_datasets = load_dataset("glue", args.task_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    
    sentence1_key, sentence2_key = task_to_keys[args.task_name]
    
    def preprocess(examples):
        args_tuple = (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        return tokenizer(*args_tuple, truncation=True, padding="max_length", max_length=128)
    
    raw_datasets = raw_datasets.map(preprocess, batched=True)
    
    # 🔥🔥🔥 修正 MNLI 驗證集名稱問題 🔥🔥🔥
    if args.task_name == "mnli":
        val_key = "validation_matched"
        print("ℹ️ MNLI detected: Using 'validation_matched' for evaluation.")
    else:
        val_key = "validation"

    # 用較小的子集進行搜索
    subset_size = max(5000, args.eval_steps * 16 * 2) 
    train_subset = raw_datasets["train"].select(range(min(subset_size, len(raw_datasets["train"]))))
    # 使用正確的 key 獲取驗證集
    eval_subset = raw_datasets[val_key].select(range(min(500, len(raw_datasets[val_key]))))
    
    print(f"Training subset: {len(train_subset)} samples")
    print(f"Eval subset: {len(eval_subset)} samples")
    
    # PSO 搜索
    searcher = PSOHyperparamSearch(
        model_name=args.model_name,
        task_name=args.task_name,
        tokenizer=tokenizer,
        train_dataset=train_subset,
        eval_dataset=eval_subset,
        device=device,
        use_adalora=args.use_adalora,
        num_particles=args.num_particles,
        num_iterations=args.num_iterations,
        eval_steps=args.eval_steps,
    )
    
    best_config, best_score = searcher.search()
    
    # 儲存搜索結果
    search_results = {
        'best_config': best_config,
        'best_score': best_score,
        'history': searcher.history,
        'args': vars(args),
        'timestamp': datetime.now().isoformat()
    }
    
    with open(os.path.join(args.output_dir, "search_results.json"), "w") as f:
        json.dump(search_results, f, indent=2)
    
    # 用最佳參數進行完整訓練
    print("\n" + "="*60)
    print("🚀 Full Training with Best Config")
    print("="*60)
    
    is_regression = args.task_name == "stsb"
    num_labels = 1 if is_regression else 2
    if args.task_name == "mnli": num_labels = 3 # MNLI 有 3 個 label

    config = AutoConfig.from_pretrained(args.model_name, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=config)
    
    # 計算 total_step
    train_batch_size = 16
    steps_per_epoch = len(raw_datasets["train"]) // train_batch_size
    total_step = steps_per_epoch * args.full_train_epochs
    
    print(f"Full training total steps: {total_step}")
    
    if args.use_adalora:
        scale_factor = total_step / args.eval_steps
        tinit_full = int(best_config['tinit'] * scale_factor)
        tfinal_full = int(best_config['tfinal'] * scale_factor)
        
        peft_config = AdaLoraConfig(
            task_type=TaskType.SEQ_CLS,
            lora_alpha=best_config['lora_alpha'],
            lora_dropout=0.1,
            target_modules=["query", "value"],
            init_r=best_config['lora_r'],
            target_r=best_config['target_r'],
            total_step=total_step,
            tinit=tinit_full,
            tfinal=tfinal_full,
            deltaT=max(10, total_step // 20),
            orth_reg_weight=0.5,
        )
    else:
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=best_config['lora_r'],
            lora_alpha=best_config['lora_alpha'],
            lora_dropout=0.1,
            target_modules=["query", "value"],
        )
    
    model = get_peft_model(model, peft_config)
    model.to(device)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.full_train_epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=16,
        learning_rate=best_config['learning_rate'],
        logging_steps=500,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
        no_cuda=(device.type == "cpu"),
    )
    
    metric_full = evaluate.load("glue", args.task_name)
    def compute_metrics_full(p: EvalPrediction):
        if is_regression:
            preds = p.predictions.flatten()
        else:
            preds = np.argmax(p.predictions, axis=1)
        return metric_full.compute(predictions=preds, references=p.label_ids)
    
    # 使用正確的驗證集
    final_eval_dataset = raw_datasets[val_key]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=raw_datasets["train"],
        eval_dataset=final_eval_dataset, # 修正這裡
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics_full,
    )
    
    trainer.train()
    
    eval_results = trainer.evaluate()
    print(f"\n🎯 Final Evaluation Results: {eval_results}")
    
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    final_results = {
        'best_config': best_config,
        'search_best_score': best_score,
        'final_eval_results': eval_results,
    }
    
    with open(os.path.join(args.output_dir, "final_results.json"), "w") as f:
        json.dump(final_results, f, indent=2)
    
    print(f"\n💾 Results saved to {args.output_dir}")
    print("\n📊 Summary:")
    print(f"  PSO Search Best Score: {best_score:.4f}")
    
    metric_key = 'eval_accuracy'
    if args.task_name == 'stsb': metric_key = 'eval_pearson'
    if args.task_name == 'cola': metric_key = 'eval_matthews_correlation'
    
    print(f"  Full Training {metric_key}: {eval_results.get(metric_key, 'N/A')}")


if __name__ == "__main__":
    main()