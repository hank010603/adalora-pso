#!/usr/bin/env python
"""
PSO-AdaLoRA: 使用 PSO 自動搜索 AdaLoRA 最佳超參組合
=======================================================

AdaLoRA 有多個難調的超參數：
- init_r: 初始 rank
- target_r: 目標 rank（修剪後）
- tinit: 何時開始修剪（warmup 比例）
- tfinal: 何時結束修剪
- deltaT: 多久更新一次 rank
- beta1, beta2: importance score 的 EMA 參數

本腳本用 PSO 自動搜索這些超參的最佳組合。
"""
import os
import sys
import json
import torch
import numpy as np
import evaluate
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
    EvalPrediction,
)
from peft import (
    get_peft_model,
    AdaLoraConfig,
    TaskType,
)


# =========================
# AdaLoRA Callback for rank update
# =========================
class AdaLoraCallback(TrainerCallback):
    """
    Callback for AdaLoRA to update rank budget during training.
    Uses on_optimizer_step which is called after optimizer.step() 
    but BEFORE zero_grad() - gradients are still available.
    """
    def __init__(self, model):
        self.model = model
    
    def on_optimizer_step(self, args, state, control, **kwargs):
        if hasattr(self.model, "base_model"):
            base = self.model.base_model
            if hasattr(base, "update_and_allocate"):
                try:
                    base.update_and_allocate(state.global_step)
                except Exception as e:
                    # 當 tinit=0, tfinal=0 時可能會出錯，忽略即可
                    pass
        return control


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


@dataclass
class AdaLoRAHyperParams:
    """AdaLoRA 超參數"""
    init_r: int          # 初始 rank (4~16)
    target_r: int        # 目標 rank (1~8)
    tinit: int           # 開始修剪的 step
    tfinal: int          # 結束修剪的 step
    delta_t: int         # 更新間隔
    beta1: float         # EMA beta1 (0.8~0.99)
    beta2: float         # EMA beta2 (0.8~0.99)
    lora_alpha: int      # LoRA alpha
    lora_dropout: float  # dropout
    
    def to_dict(self) -> dict:
        return {
            'init_r': self.init_r,
            'target_r': self.target_r,
            'tinit': self.tinit,
            'tfinal': self.tfinal,
            'delta_t': self.delta_t,
            'beta1': self.beta1,
            'beta2': self.beta2,
            'lora_alpha': self.lora_alpha,
            'lora_dropout': self.lora_dropout,
        }


class AdaLoRAPSO:
    """
    PSO 用於搜索 AdaLoRA 超參數
    
    粒子維度（9維）：
    - dim 0: init_r (4~16)
    - dim 1: target_r (1~8)
    - dim 2: tinit_ratio (0.0~0.3) - 開始修剪的比例
    - dim 3: tfinal_ratio (0.5~0.9) - 結束修剪的比例
    - dim 4: delta_t (1~20)
    - dim 5: beta1 (0.8~0.99)
    - dim 6: beta2 (0.8~0.99)
    - dim 7: lora_alpha_ratio (1~4) - alpha = init_r * ratio
    - dim 8: lora_dropout (0.0~0.2)
    """
    
    def __init__(
        self,
        num_particles: int = 8,
        total_steps: int = 1000,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
    ):
        self.num_particles = num_particles
        self.total_steps = total_steps
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.num_dims = 9
        
        # 搜索範圍
        self.bounds = {
            'init_r': (4, 16),
            'target_r': (1, 8),
            'tinit_ratio': (0.0, 0.3),
            'tfinal_ratio': (0.5, 0.9),
            'delta_t': (1, 20),
            'beta1': (0.80, 0.99),
            'beta2': (0.80, 0.99),
            'alpha_ratio': (1.0, 4.0),
            'dropout': (0.0, 0.2),
        }
        
        # 初始化粒子
        self.particles = self._init_particles()
        self.velocities = np.zeros((num_particles, self.num_dims))
        
        self.pbest = self.particles.copy()
        self.pbest_scores = np.full(num_particles, -np.inf)
        self.gbest = self.particles[0].copy()
        self.gbest_score = -np.inf
        
        self.history = []
    
    def _init_particles(self) -> np.ndarray:
        """初始化粒子位置 - 包含多個已知好用的配置"""
        particles = np.zeros((self.num_particles, self.num_dims))
        
        # 預設好用的配置（基於經驗）
        # 格式: [init_r, target_r, tinit_ratio, tfinal_ratio, delta_t, beta1, beta2, alpha_ratio, dropout]
        good_configs = [
            # 🔥 不修剪模式 (tinit=0, tfinal=0) - 這是 run_glue_peft.py 的預設！
            np.array([8, 8, 0.0, 0.0, 50, 0.85, 0.85, 2.0, 0.1]),
            # 🔥 輕微修剪 (晚開始，早結束)
            np.array([12, 8, 0.0, 0.3, 10, 0.85, 0.85, 2.0, 0.1]),
            # AdaLoRA 論文預設值 (但收窄 tfinal)
            np.array([12, 6, 0.05, 0.5, 10, 0.85, 0.85, 2.0, 0.1]),
            # 較低 rank（參數效率）
            np.array([8, 4, 0.0, 0.4, 5, 0.90, 0.90, 2.0, 0.05]),
            # 較高 rank（更多容量）- 不修剪
            np.array([16, 16, 0.0, 0.0, 50, 0.85, 0.85, 1.5, 0.1]),
            # 保守修剪 (只在最後修剪一點)
            np.array([10, 8, 0.0, 0.4, 20, 0.95, 0.95, 2.0, 0.1]),
        ]
        
        # 使用好用的配置初始化前幾個粒子
        for i in range(min(len(good_configs), self.num_particles)):
            particles[i] = good_configs[i]
        
        # 其餘粒子隨機初始化
        for i in range(len(good_configs), self.num_particles):
            particles[i, 0] = np.random.uniform(6, 14)      # init_r (收窄範圍)
            particles[i, 1] = np.random.uniform(2, 6)       # target_r
            particles[i, 2] = np.random.uniform(0.05, 0.2)  # tinit_ratio
            particles[i, 3] = np.random.uniform(0.6, 0.85)  # tfinal_ratio
            particles[i, 4] = np.random.uniform(5, 15)      # delta_t
            particles[i, 5] = np.random.uniform(0.85, 0.95) # beta1
            particles[i, 6] = np.random.uniform(0.85, 0.95) # beta2
            particles[i, 7] = np.random.uniform(1.5, 3.0)   # alpha_ratio
            particles[i, 8] = np.random.uniform(0.02, 0.15) # dropout
        
        return particles
    
    def particle_to_hyperparams(self, particle: np.ndarray, total_steps: int = None) -> AdaLoRAHyperParams:
        """將粒子轉換為超參數"""
        if total_steps is None:
            total_steps = self.total_steps
            
        init_r = int(np.clip(particle[0], 4, 16))
        
        # 🔥 允許 target_r == init_r（表示不修剪）
        target_r = int(np.clip(particle[1], 1, init_r))
        
        tinit_ratio = np.clip(particle[2], 0.0, 0.5)
        tfinal_ratio = np.clip(particle[3], 0.0, 0.6)
        
        # 🔥 如果 tinit_ratio 和 tfinal_ratio 都接近 0，表示不修剪
        if tinit_ratio < 0.01 and tfinal_ratio < 0.01:
            # 不修剪模式
            tinit = 0
            tfinal = 0
            target_r = init_r  # 保持相同 rank
        else:
            # 修剪模式：確保 tfinal > tinit
            if tfinal_ratio <= tinit_ratio:
                tfinal_ratio = min(tinit_ratio + 0.2, 0.6)
            tinit = int(total_steps * tinit_ratio)
            tfinal = int(total_steps * tfinal_ratio)
        
        delta_t = int(np.clip(particle[4], 1, 50))
        beta1 = np.clip(particle[5], 0.80, 0.99)
        beta2 = np.clip(particle[6], 0.80, 0.99)
        alpha_ratio = np.clip(particle[7], 1.0, 4.0)
        dropout = np.clip(particle[8], 0.0, 0.2)
        
        lora_alpha = int(init_r * alpha_ratio)
        
        return AdaLoRAHyperParams(
            init_r=init_r,
            target_r=target_r,
            tinit=tinit,
            tfinal=tfinal,
            delta_t=delta_t,
            beta1=beta1,
            beta2=beta2,
            lora_alpha=lora_alpha,
            lora_dropout=dropout,
        )
        
        return AdaLoRAHyperParams(
            init_r=init_r,
            target_r=target_r,
            tinit=tinit,
            tfinal=tfinal,
            delta_t=delta_t,
            beta1=beta1,
            beta2=beta2,
            lora_alpha=lora_alpha,
            lora_dropout=dropout,
        )
    
    def update(self, particle_idx: int, fitness: float):
        """更新粒子狀態"""
        # 更新 pbest
        if fitness > self.pbest_scores[particle_idx]:
            self.pbest_scores[particle_idx] = fitness
            self.pbest[particle_idx] = self.particles[particle_idx].copy()
        
        # 更新 gbest
        if fitness > self.gbest_score:
            self.gbest_score = fitness
            self.gbest = self.particles[particle_idx].copy()
            print(f"    🎯 New global best! fitness={fitness:.4f}")
    
    def step(self):
        """更新所有粒子位置"""
        for i in range(self.num_particles):
            r1 = np.random.random(self.num_dims)
            r2 = np.random.random(self.num_dims)
            
            cognitive = self.c1 * r1 * (self.pbest[i] - self.particles[i])
            social = self.c2 * r2 * (self.gbest - self.particles[i])
            
            self.velocities[i] = self.w * self.velocities[i] + cognitive + social
            self.particles[i] = self.particles[i] + self.velocities[i]
            
            # 邊界處理
            self.particles[i, 0] = np.clip(self.particles[i, 0], 4, 16)
            self.particles[i, 1] = np.clip(self.particles[i, 1], 1, 8)
            self.particles[i, 2] = np.clip(self.particles[i, 2], 0.0, 0.3)
            self.particles[i, 3] = np.clip(self.particles[i, 3], 0.5, 0.9)
            self.particles[i, 4] = np.clip(self.particles[i, 4], 1, 20)
            self.particles[i, 5] = np.clip(self.particles[i, 5], 0.80, 0.99)
            self.particles[i, 6] = np.clip(self.particles[i, 6], 0.80, 0.99)
            self.particles[i, 7] = np.clip(self.particles[i, 7], 1.0, 4.0)
            self.particles[i, 8] = np.clip(self.particles[i, 8], 0.0, 0.2)


def train_and_evaluate(
    model_name: str,
    task_name: str,
    hyperparams: AdaLoRAHyperParams,
    train_dataset,
    eval_dataset,
    tokenizer,
    device,
    num_epochs: int = 3,
    learning_rate: float = 5e-4,  # 🔥 AdaLoRA 需要較高的 learning rate
    output_dir: str = "./temp_adalora",
    total_steps: int = 1000,
) -> Tuple[float, Dict]:
    """使用指定超參數訓練並評估 AdaLoRA"""
    
    is_regression = task_name == "stsb"
    num_labels = 1 if is_regression else 2
    
    # 載入新模型
    config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
    
    # AdaLoRA 配置 - 與 run_glue_peft.py 保持一致
    peft_config = AdaLoraConfig(
        r=hyperparams.init_r,
        lora_alpha=hyperparams.lora_alpha,
        target_modules=["query", "value"],
        init_r=hyperparams.init_r,
        target_r=hyperparams.target_r,
        tinit=hyperparams.tinit,
        tfinal=hyperparams.tfinal,
        deltaT=hyperparams.delta_t,
        beta1=hyperparams.beta1,
        beta2=hyperparams.beta2,
        orth_reg_weight=0.1,  # 🔥 關鍵：與 run_glue_peft.py 一致
        total_step=total_steps,
        modules_to_save=["classifier"],  # 🔥 關鍵：讓 classifier 頭可訓練！
    )
    
    model = get_peft_model(model, peft_config)
    model.to(device)
    
    # 計算可訓練參數
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 訓練設置
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=learning_rate,
        logging_steps=50,
        save_strategy="no",
        eval_strategy="epoch",
        report_to="none",
        no_cuda=(device.type == "cpu"),
        disable_tqdm=True,
    )
    
    metric = evaluate.load("glue", task_name)
    
    def compute_metrics(p: EvalPrediction):
        if is_regression:
            preds = p.predictions.flatten()
        else:
            preds = np.argmax(p.predictions, axis=1)
        return metric.compute(predictions=preds, references=p.label_ids)
    
    # 🔥 只在啟用 rank pruning 時使用 callback
    callbacks = []
    if hyperparams.tinit > 0 or hyperparams.tfinal > 0:
        callbacks.append(AdaLoraCallback(model))
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    
    # 訓練
    trainer.train()
    
    # 評估
    eval_results = trainer.evaluate()
    
    # 計算 fitness（組合指標 - 更穩定）
    if task_name == "mrpc" or task_name == "qqp":
        # 使用 accuracy + f1 的組合（避免只看 f1 而卡在 baseline）
        acc = eval_results.get('eval_accuracy', 0)
        f1 = eval_results.get('eval_f1', 0)
        # 如果 accuracy 低於 baseline (68%)，大幅懲罰
        if acc < 0.70:
            fitness = acc * 0.5  # 懲罰
        else:
            fitness = 0.4 * acc + 0.6 * f1  # 正常加權
    elif task_name == "stsb":
        fitness = eval_results.get('eval_pearson', 0)
    elif task_name == "cola":
        fitness = eval_results.get('eval_matthews_correlation', 0)
    else:
        fitness = eval_results.get('eval_accuracy', 0)
    
    # 清理 GPU
    del model
    del trainer
    torch.cuda.empty_cache()
    
    return fitness, {
        'eval_results': eval_results,
        'trainable_params': trainable_params,
        'hyperparams': hyperparams.to_dict(),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--task_name", type=str, default="mrpc")
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--num_particles", type=int, default=6)
    parser.add_argument("--num_iterations", type=int, default=5)
    parser.add_argument("--epochs_per_eval", type=int, default=5, help="每次評估訓練幾個 epoch（建議至少5）")
    parser.add_argument("--final_epochs", type=int, default=10, help="最終訓練幾個 epoch")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="AdaLoRA 需要較高的 learning rate")
    parser.add_argument("--output_dir", type=str, default="./pso_adalora_output")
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
    print(f"\n📂 Loading dataset: {args.task_name}")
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
    
    # 計算總步數（用於計算 tinit, tfinal）
    steps_per_epoch = len(train_dataset) // 16
    total_steps = steps_per_epoch * args.final_epochs
    
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total steps (for final training): {total_steps}")
    
    # 初始化 PSO
    pso = AdaLoRAPSO(
        num_particles=args.num_particles,
        total_steps=total_steps,
    )
    
    print("\n" + "="*70)
    print("🔬 PSO-AdaLoRA Hyperparameter Search")
    print("="*70)
    print(f"Particles: {args.num_particles}")
    print(f"Iterations: {args.num_iterations}")
    print(f"Epochs per evaluation: {args.epochs_per_eval}")
    print("="*70)
    
    all_results = []
    
    # PSO 迭代
    for iteration in range(args.num_iterations):
        print(f"\n{'='*70}")
        print(f"📊 Iteration {iteration + 1}/{args.num_iterations}")
        print("="*70)
        
        for p_idx in range(args.num_particles):
            # 計算這次訓練的 total_steps
            eval_total_steps = steps_per_epoch * args.epochs_per_eval
            
            hyperparams = pso.particle_to_hyperparams(pso.particles[p_idx], total_steps=eval_total_steps)
            
            print(f"\n  [Particle {p_idx + 1}/{args.num_particles}]")
            print(f"    init_r={hyperparams.init_r}, target_r={hyperparams.target_r}")
            print(f"    tinit={hyperparams.tinit}, tfinal={hyperparams.tfinal}, delta_t={hyperparams.delta_t}")
            print(f"    beta1={hyperparams.beta1:.3f}, beta2={hyperparams.beta2:.3f}")
            print(f"    alpha={hyperparams.lora_alpha}, dropout={hyperparams.lora_dropout:.3f}")
            
            try:
                fitness, details = train_and_evaluate(
                    model_name=args.model_name,
                    task_name=args.task_name,
                    hyperparams=hyperparams,
                    train_dataset=train_dataset,
                    eval_dataset=eval_dataset,
                    tokenizer=tokenizer,
                    device=device,
                    num_epochs=args.epochs_per_eval,
                    learning_rate=args.learning_rate,
                    output_dir=os.path.join(args.output_dir, "temp"),
                    total_steps=eval_total_steps,
                )
                
                print(f"    fitness={fitness:.4f}")
                
                pso.update(p_idx, fitness)
                
                all_results.append({
                    'iteration': iteration + 1,
                    'particle': p_idx + 1,
                    'fitness': fitness,
                    **details,
                })
                
            except Exception as e:
                print(f"    ❌ Error: {e}")
                pso.update(p_idx, 0.0)
        
        # 更新粒子位置
        pso.step()
        
        print(f"\n  Current gbest: fitness={pso.gbest_score:.4f}")
        gbest_params = pso.particle_to_hyperparams(pso.gbest, total_steps=eval_total_steps)
        print(f"  Best params: init_r={gbest_params.init_r}, target_r={gbest_params.target_r}")
    
    # 使用最佳超參數進行完整訓練
    print("\n" + "="*70)
    print("🏆 Final Training with Best Hyperparameters")
    print("="*70)
    
    best_hyperparams = pso.particle_to_hyperparams(pso.gbest, total_steps=total_steps)
    print(f"Best hyperparameters found:")
    print(f"  init_r: {best_hyperparams.init_r}")
    print(f"  target_r: {best_hyperparams.target_r}")
    print(f"  tinit: {best_hyperparams.tinit}")
    print(f"  tfinal: {best_hyperparams.tfinal}")
    print(f"  delta_t: {best_hyperparams.delta_t}")
    print(f"  beta1: {best_hyperparams.beta1:.4f}")
    print(f"  beta2: {best_hyperparams.beta2:.4f}")
    print(f"  lora_alpha: {best_hyperparams.lora_alpha}")
    print(f"  lora_dropout: {best_hyperparams.lora_dropout:.4f}")
    
    final_fitness, final_details = train_and_evaluate(
        model_name=args.model_name,
        task_name=args.task_name,
        hyperparams=best_hyperparams,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        device=device,
        num_epochs=args.final_epochs,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir,
        total_steps=total_steps,
    )
    
    # 儲存結果
    final_results = {
        'task': args.task_name,
        'best_hyperparams': best_hyperparams.to_dict(),
        'best_fitness': final_fitness,
        'final_eval': final_details['eval_results'],
        'trainable_params': final_details['trainable_params'],
        'pso_config': {
            'num_particles': args.num_particles,
            'num_iterations': args.num_iterations,
            'epochs_per_eval': args.epochs_per_eval,
            'final_epochs': args.final_epochs,
        },
        'search_history': all_results,
        'gbest_trajectory': pso.history,
    }
    
    with open(os.path.join(args.output_dir, "final_results.json"), "w") as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print("\n" + "="*70)
    print("📊 Final Results")
    print("="*70)
    print(f"Task: {args.task_name}")
    print(f"Final Fitness: {final_fitness:.4f}")
    print(f"Eval Results: {final_details['eval_results']}")
    print(f"Trainable Parameters: {final_details['trainable_params']:,}")
    print(f"Results saved to: {args.output_dir}")
    print("="*70)


if __name__ == "__main__":
    main()
