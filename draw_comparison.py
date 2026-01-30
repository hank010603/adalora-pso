"""
LoRA vs AdaLoRA vs PSO 方法比較圖
"""
import matplotlib.pyplot as plt
import numpy as np

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 數據
methods = [
    'LoRA\n(標準)',
    'PSO\n超參數搜索',
    'AdaLoRA\n(標準)',
    'AdaLoRA+PSO\n(rank分配)'
]
accuracies = [89.56, 88.65, 87.16, 76.72]
colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']

# 創建圖表
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ===== 圖1: 準確率長條圖 =====
ax1 = axes[0]
bars = ax1.bar(methods, accuracies, color=colors, edgecolor='black', linewidth=1.2)

# 添加數值標籤
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax1.annotate(f'{acc:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=12, fontweight='bold')

ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('SST-2 分類準確率比較', fontsize=14, fontweight='bold')
ax1.set_ylim(70, 95)
ax1.axhline(y=89.56, color='green', linestyle='--', alpha=0.3, label='LoRA baseline')
ax1.grid(axis='y', alpha=0.3)

# ===== 圖2: 參數配置比較 =====
ax2 = axes[1]

# 參數數據
param_data = {
    'Method': ['LoRA\n(標準)', 'PSO\n超參數搜索', 'AdaLoRA\n(標準)', 'AdaLoRA+PSO\n(rank分配)'],
    'Rank (r)': [8, 11, 12, 12],  # AdaLoRA init_r
    'Alpha (α)': [16, 17, 32, 32],
    'LR (×1e-5)': [2.0, 1.29, 2.0, 2.0],
}

x = np.arange(len(param_data['Method']))
width = 0.25

bars1 = ax2.bar(x - width, param_data['Rank (r)'], width, label='Rank (r)', color='#3F51B5')
bars2 = ax2.bar(x, [a/4 for a in param_data['Alpha (α)']], width, label='Alpha (α/4)', color='#009688')
bars3 = ax2.bar(x + width, [lr*5 for lr in param_data['LR (×1e-5)']], width, label='LR (×5e-5)', color='#E91E63')

ax2.set_ylabel('參數值 (標準化)', fontsize=12)
ax2.set_title('各方法參數配置比較', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(param_data['Method'])
ax2.legend(loc='upper right')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_results.png', dpi=150, bbox_inches='tight')
plt.savefig('comparison_results.pdf', bbox_inches='tight')
print("✅ 圖表已儲存: comparison_results.png, comparison_results.pdf")

# ===== 圖3: PSO 搜索 vs 最終訓練 =====
fig2, ax3 = plt.subplots(figsize=(10, 6))

# 數據
stages = ['PSO 搜索\n(200 steps)', '完整訓練\n(3 epochs)']
pso_search_acc = 53.20
full_train_acc = 88.65

bars = ax3.bar(stages, [pso_search_acc, full_train_acc], 
               color=['#FFC107', '#4CAF50'], edgecolor='black', linewidth=1.2, width=0.5)

for bar, acc in zip(bars, [pso_search_acc, full_train_acc]):
    height = bar.get_height()
    ax3.annotate(f'{acc:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=14, fontweight='bold')

ax3.set_ylabel('Accuracy (%)', fontsize=12)
ax3.set_title('PSO 超參數搜索 → 完整訓練 效果', fontsize=14, fontweight='bold')
ax3.set_ylim(0, 100)

# 添加箭頭說明
ax3.annotate('', xy=(1, full_train_acc-5), xytext=(0, pso_search_acc+5),
            arrowprops=dict(arrowstyle='->', color='red', lw=2))
ax3.text(0.5, 70, f'+{full_train_acc - pso_search_acc:.1f}%', 
         ha='center', fontsize=14, color='red', fontweight='bold')

ax3.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('pso_search_vs_full_train.png', dpi=150, bbox_inches='tight')
print("✅ 圖表已儲存: pso_search_vs_full_train.png")

# ===== 圖4: 方法效果總覽 (雷達圖風格的水平條形圖) =====
fig3, ax4 = plt.subplots(figsize=(10, 6))

# 評分標準 (主觀評估)
criteria = ['準確率', '訓練效率', '參數效率', '穩定性', '實用性']
lora_scores = [90, 85, 80, 95, 95]
pso_search_scores = [89, 60, 75, 85, 80]  # 搜索需要時間
adalora_scores = [87, 80, 90, 85, 85]
pso_rank_scores = [77, 70, 85, 50, 40]

y = np.arange(len(criteria))
height = 0.2

ax4.barh(y - 1.5*height, lora_scores, height, label='LoRA (標準)', color='#4CAF50')
ax4.barh(y - 0.5*height, pso_search_scores, height, label='PSO 超參數搜索', color='#2196F3')
ax4.barh(y + 0.5*height, adalora_scores, height, label='AdaLoRA (標準)', color='#FF9800')
ax4.barh(y + 1.5*height, pso_rank_scores, height, label='AdaLoRA+PSO (rank分配)', color='#F44336')

ax4.set_yticks(y)
ax4.set_yticklabels(criteria)
ax4.set_xlabel('評分 (0-100)', fontsize=12)
ax4.set_title('各方法綜合評估', fontsize=14, fontweight='bold')
ax4.legend(loc='lower right')
ax4.set_xlim(0, 100)
ax4.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('method_evaluation.png', dpi=150, bbox_inches='tight')
print("✅ 圖表已儲存: method_evaluation.png")

plt.show()
print("\n📊 所有圖表繪製完成！")
