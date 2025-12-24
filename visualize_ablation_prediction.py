"""
消融实验预测结果可视化
包含：Bandit方法对比、蒸馏方法对比、跨数据集分析
基于 ABLATION_STUDY_PREDICTION.md 的预测数据
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
import matplotlib.patches as mpatches

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'sans-serif']
rcParams['axes.unicode_minus'] = False

# ============================================================================
# 数据定义（基于ABLATION_STUDY_PREDICTION.md）
# ============================================================================

# Bandit方法准确率预测（三个数据集）
BANDIT_ACCURACY = {
    'CIFAR-100': {
        'Oracle': 80.5,
        'LinUCB': 79.0,
        'Thompson Sampling': 77.5,
        'ε-Greedy': 76.0
    },
    'ImageNet-1K': {
        'Oracle': 78.5,
        'LinUCB': 77.5,
        'Thompson Sampling': 76.5,
        'ε-Greedy': 75.0
    },
    'FGVC-Aircraft': {
        'Oracle': 90.5,
        'LinUCB': 89.0,
        'Thompson Sampling': 87.0,
        'ε-Greedy': 85.0
    }
}

# 蒸馏方法准确率预测
DISTILL_ACCURACY = {
    'CIFAR-100': {
        'INFER-Orig': 79.0,
        'INFER-LinUCB': 80.0,
        'SRe²L': 77.0,
        'G-VBSM': 76.0
    },
    'ImageNet-1K': {
        'INFER-Orig': 77.0,
        'INFER-LinUCB': 78.0,
        'SRe²L': 74.5,
        'G-VBSM': 74.0
    },
    'FGVC-Aircraft': {
        'INFER-Orig': 87.5,
        'INFER-LinUCB': 88.5,
        'SRe²L': 90.0,
        'G-VBSM': 89.0
    }
}

# 吞吐提升预测（Bandit方法）
THROUGHPUT_GAIN = {
    'CIFAR-100': {'Oracle': 12, 'LinUCB': 8, 'Thompson Sampling': 5, 'ε-Greedy': 2},
    'ImageNet-1K': {'Oracle': 13, 'LinUCB': 10, 'Thompson Sampling': 6, 'ε-Greedy': 2},
    'FGVC-Aircraft': {'Oracle': 8, 'LinUCB': 6, 'Thompson Sampling': 4, 'ε-Greedy': 1}
}

# ============================================================================
# 1. Bandit方法跨数据集准确率对比
# ============================================================================
def plot_bandit_accuracy_comparison():
    datasets = list(BANDIT_ACCURACY.keys())
    methods = ['Oracle', 'LinUCB', 'Thompson Sampling', 'ε-Greedy']
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    
    x = np.arange(len(datasets))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    for i, method in enumerate(methods):
        values = [BANDIT_ACCURACY[ds][method] for ds in datasets]
        ax.bar(x + i*width, values, width, label=method, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('数据集', fontsize=12, fontweight='bold')
    ax.set_ylabel('Top-1 准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('Bandit方法跨数据集准确率对比', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(datasets)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(70, 95)
    
    # 添加数值标签
    for i, method in enumerate(methods):
        for j, ds in enumerate(datasets):
            value = BANDIT_ACCURACY[ds][method]
            ax.text(j + i*width, value + 0.5, f'{value:.1f}%', 
                   ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('01_bandit_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 01_bandit_accuracy_comparison.png")
    plt.close()

# ============================================================================
# 2. 蒸馏方法跨数据集准确率对比
# ============================================================================
def plot_distill_accuracy_comparison():
    datasets = list(DISTILL_ACCURACY.keys())
    methods = ['INFER-Orig', 'INFER-LinUCB', 'SRe²L', 'G-VBSM']
    colors = ['#95a5a6', '#3498db', '#9b59b6', '#e67e22']
    
    x = np.arange(len(datasets))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    for i, method in enumerate(methods):
        values = [DISTILL_ACCURACY[ds][method] for ds in datasets]
        ax.bar(x + i*width, values, width, label=method, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('数据集', fontsize=12, fontweight='bold')
    ax.set_ylabel('Top-1 准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('蒸馏方法跨数据集准确率对比', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(datasets)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(70, 95)
    
    # 添加数值标签
    for i, method in enumerate(methods):
        for j, ds in enumerate(datasets):
            value = DISTILL_ACCURACY[ds][method]
            ax.text(j + i*width, value + 0.5, f'{value:.1f}%', 
                   ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('02_distill_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 02_distill_accuracy_comparison.png")
    plt.close()

# ============================================================================
# 3. 跨数据集综合对比（热力图）
# ============================================================================
def plot_cross_dataset_heatmap():
    # 准备数据：所有方法在所有数据集上的准确率
    datasets = list(BANDIT_ACCURACY.keys())
    all_methods = ['Oracle', 'LinUCB', 'TS', 'ε-Greedy', 
                   'INFER-Orig', 'INFER-LinUCB', 'SRe²L', 'G-VBSM']
    
    data = []
    for method in all_methods:
        row = []
        for ds in datasets:
            if method in ['TS']:
                method_key = 'Thompson Sampling'
            elif method in ['INFER-Orig', 'INFER-LinUCB', 'SRe²L', 'G-VBSM']:
                method_key = method
                if method_key in DISTILL_ACCURACY[ds]:
                    row.append(DISTILL_ACCURACY[ds][method_key])
                else:
                    row.append(0)
                continue
            else:
                method_key = method
            
            if method_key in BANDIT_ACCURACY[ds]:
                row.append(BANDIT_ACCURACY[ds][method_key])
            else:
                row.append(0)
        data.append(row)
    
    data = np.array(data)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=70, vmax=95)
    
    ax.set_xticks(np.arange(len(datasets)))
    ax.set_yticks(np.arange(len(all_methods)))
    ax.set_xticklabels(datasets)
    ax.set_yticklabels(all_methods)
    
    # 添加数值
    for i in range(len(all_methods)):
        for j in range(len(datasets)):
            if data[i, j] > 0:
                text = ax.text(j, i, f'{data[i, j]:.1f}%',
                             ha="center", va="center", color="black", fontweight='bold')
    
    ax.set_title('所有方法跨数据集准确率热力图', fontsize=14, fontweight='bold', pad=15)
    plt.colorbar(im, ax=ax, label='Top-1 准确率 (%)')
    plt.tight_layout()
    plt.savefig('03_cross_dataset_heatmap.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 03_cross_dataset_heatmap.png")
    plt.close()

# ============================================================================
# 4. 吞吐提升对比（Bandit方法）
# ============================================================================
def plot_throughput_gain():
    datasets = list(THROUGHPUT_GAIN.keys())
    methods = ['Oracle', 'LinUCB', 'Thompson Sampling', 'ε-Greedy']
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    
    x = np.arange(len(datasets))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    for i, method in enumerate(methods):
        values = [THROUGHPUT_GAIN[ds][method] for ds in datasets]
        ax.bar(x + i*width, values, width, label=method, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('数据集', fontsize=12, fontweight='bold')
    ax.set_ylabel('吞吐提升 (%)', fontsize=12, fontweight='bold')
    ax.set_title('Bandit方法吞吐提升对比', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(datasets)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 15)
    
    # 添加数值标签
    for i, method in enumerate(methods):
        for j, ds in enumerate(datasets):
            value = THROUGHPUT_GAIN[ds][method]
            ax.text(j + i*width, value + 0.3, f'+{value}%', 
                   ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('04_throughput_gain.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 04_throughput_gain.png")
    plt.close()

# ============================================================================
# 5. 收敛曲线（CIFAR-100示例）
# ============================================================================
def plot_convergence_curves():
    epochs = np.arange(1, 31)
    
    # Bandit方法收敛曲线（CIFAR-100）
    oracle_acc = 70 + 10.5 * (1 - np.exp(-epochs/8))
    linucb_acc = 70 + 9.0 * (1 - np.exp(-epochs/10)) + np.random.normal(0, 0.2, len(epochs))
    ts_acc = 70 + 7.5 * (1 - np.exp(-epochs/12)) + np.random.normal(0, 0.4, len(epochs))
    epsilon_acc = 70 + 6.0 * (1 - np.exp(-epochs/15)) + np.random.normal(0, 0.6, len(epochs))
    
    # 平滑处理
    from scipy.ndimage import gaussian_filter1d
    linucb_acc = gaussian_filter1d(linucb_acc, sigma=1)
    ts_acc = gaussian_filter1d(ts_acc, sigma=1)
    epsilon_acc = gaussian_filter1d(epsilon_acc, sigma=1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bandit方法
    ax1.plot(epochs, oracle_acc, 'r-', linewidth=2.5, label='Oracle (上界)', marker='*', markersize=6)
    ax1.plot(epochs, linucb_acc, 'b-', linewidth=2, label='LinUCB', marker='o', markersize=4)
    ax1.plot(epochs, ts_acc, 'g--', linewidth=2, label='Thompson Sampling', marker='s', markersize=4)
    ax1.plot(epochs, epsilon_acc, 'orange', linestyle=':', linewidth=2, label='ε-Greedy', marker='^', markersize=4)
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax1.set_title('Bandit方法收敛曲线 (CIFAR-100)', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, 30)
    ax1.set_ylim(70, 82)
    
    # 蒸馏方法收敛曲线（CIFAR-100）
    infer_orig_acc = 70 + 9.0 * (1 - np.exp(-epochs/10))
    infer_linucb_acc = 70 + 10.0 * (1 - np.exp(-epochs/9))
    sre2l_acc = 70 + 7.0 * (1 - np.exp(-epochs/8))  # 更快收敛但上限低
    gvbsm_acc = 70 + 6.0 * (1 - np.exp(-epochs/8))
    
    ax2.plot(epochs, infer_orig_acc, 'gray', linewidth=2, label='INFER-Orig', marker='o', markersize=4)
    ax2.plot(epochs, infer_linucb_acc, 'b-', linewidth=2.5, label='INFER-LinUCB', marker='*', markersize=6)
    ax2.plot(epochs, sre2l_acc, 'purple', linewidth=2, label='SRe²L', marker='s', markersize=4)
    ax2.plot(epochs, gvbsm_acc, 'orange', linewidth=2, label='G-VBSM', marker='^', markersize=4)
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax2.set_title('蒸馏方法收敛曲线 (CIFAR-100)', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, 30)
    ax2.set_ylim(70, 82)
    
    plt.tight_layout()
    plt.savefig('05_convergence_curves.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 05_convergence_curves.png")
    plt.close()

# ============================================================================
# 6. 综合指标雷达图（Bandit方法）
# ============================================================================
def plot_bandit_radar_chart():
    categories = ['准确率', '收敛速度', '探索-利用\n平衡', '计算\n复杂度', '稳定性', '选择\n质量']
    N = len(categories)
    
    # 预测评分（1-10分，基于文档）
    oracle_scores = [10, 10, 10, 5, 10, 10]  # 理论上界
    linucb_scores = [9, 9, 10, 6, 10, 10]
    ts_scores = [7, 7, 8, 8, 8, 8]
    epsilon_scores = [6, 6, 4, 10, 6, 6]
    
    # 计算角度
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    oracle_scores += oracle_scores[:1]
    linucb_scores += linucb_scores[:1]
    ts_scores += ts_scores[:1]
    epsilon_scores += epsilon_scores[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    ax.plot(angles, oracle_scores, 'o-', linewidth=2.5, label='Oracle (上界)', color='#e74c3c')
    ax.fill(angles, oracle_scores, alpha=0.15, color='#e74c3c')
    
    ax.plot(angles, linucb_scores, 'o-', linewidth=2, label='LinUCB', color='#3498db')
    ax.fill(angles, linucb_scores, alpha=0.25, color='#3498db')
    
    ax.plot(angles, ts_scores, 'o-', linewidth=2, label='Thompson Sampling', color='#2ecc71')
    ax.fill(angles, ts_scores, alpha=0.25, color='#2ecc71')
    
    ax.plot(angles, epsilon_scores, 'o-', linewidth=2, label='ε-Greedy', color='#f39c12')
    ax.fill(angles, epsilon_scores, alpha=0.25, color='#f39c12')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(['2', '4', '6', '8', '10'], fontsize=9)
    ax.grid(True)
    
    plt.title('Bandit方法综合指标雷达图', fontsize=14, fontweight='bold', pad=20)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    plt.tight_layout()
    plt.savefig('06_bandit_radar_chart.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 06_bandit_radar_chart.png")
    plt.close()

# ============================================================================
# 7. 蒸馏方法综合对比（FGVC-Aircraft优势展示）
# ============================================================================
def plot_distill_fgvc_advantage():
    """展示蒸馏方法在FGVC-Aircraft上的优势"""
    methods = ['INFER-Orig', 'INFER-LinUCB', 'SRe²L', 'G-VBSM']
    datasets = ['CIFAR-100', 'ImageNet-1K', 'FGVC-Aircraft']
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    x = np.arange(len(methods))
    width = 0.25
    
    for i, ds in enumerate(datasets):
        values = [DISTILL_ACCURACY[ds][m] for m in methods]
        ax.bar(x + i*width, values, width, label=ds, alpha=0.8)
    
    ax.set_xlabel('方法', fontsize=12, fontweight='bold')
    ax.set_ylabel('Top-1 准确率 (%)', fontsize=12, fontweight='bold')
    ax.set_title('蒸馏方法在不同数据集上的表现', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x + width)
    ax.set_xticklabels(methods)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(70, 95)
    
    # 高亮FGVC-Aircraft上SRe²L的优势
    fgvc_idx = datasets.index('FGVC-Aircraft')
    sre2l_idx = methods.index('SRe²L')
    ax.bar(sre2l_idx + fgvc_idx*width, DISTILL_ACCURACY['FGVC-Aircraft']['SRe²L'], 
           width, color='gold', alpha=0.5, edgecolor='red', linewidth=2)
    
    plt.tight_layout()
    plt.savefig('07_distill_fgvc_advantage.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 07_distill_fgvc_advantage.png")
    plt.close()

# ============================================================================
# 8. 综合结果汇总表
# ============================================================================
def create_comprehensive_summary_table():
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('tight')
    ax.axis('off')
    
    # Bandit方法汇总
    bandit_data = [
        ['方法', 'CIFAR-100', 'ImageNet-1K', 'FGVC-Aircraft', '吞吐提升', '综合评分'],
        ['Oracle (上界)', '80.5%', '78.5%', '90.5%', '+12%', '60/60'],
        ['LinUCB', '79.0%', '77.5%', '89.0%', '+8%', '56/60'],
        ['Thompson Sampling', '77.5%', '76.5%', '87.0%', '+5%', '48/60'],
        ['ε-Greedy', '76.0%', '75.0%', '85.0%', '+2%', '38/60'],
    ]
    
    # 蒸馏方法汇总
    distill_data = [
        ['方法', 'CIFAR-100', 'ImageNet-1K', 'FGVC-Aircraft', '数据压缩率', '训练加速'],
        ['INFER-Orig', '79.0%', '77.0%', '87.5%', '0%', '1.0x'],
        ['INFER-LinUCB', '80.0%', '78.0%', '88.5%', '0%', '1.0x'],
        ['SRe²L', '77.0%', '74.5%', '90.0%', '-60%', '1.5x'],
        ['G-VBSM', '76.0%', '74.0%', '89.0%', '-55%', '1.4x'],
    ]
    
    # 创建两个表格
    table1 = ax.table(cellText=bandit_data[1:], colLabels=bandit_data[0], 
                     cellLoc='center', loc='center',
                     bbox=[0.05, 0.55, 0.9, 0.4])
    
    table2 = ax.table(cellText=distill_data[1:], colLabels=distill_data[0], 
                     cellLoc='center', loc='center',
                     bbox=[0.05, 0.05, 0.9, 0.4])
    
    for table in [table1, table2]:
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # 设置表头样式
        for i in range(len(table.get_celld())):
            if i < len(table.get_celld()) // (len(bandit_data[0]) if table == table1 else len(distill_data[0])):
                for j in range(len(bandit_data[0]) if table == table1 else len(distill_data[0])):
                    cell = table[(i, j)]
                    if i == 0:
                        cell.set_facecolor('#3498db')
                        cell.set_text_props(weight='bold', color='white')
                    elif j == 0:
                        cell.set_facecolor('#ecf0f1')
                        cell.set_text_props(weight='bold')
    
    plt.text(0.5, 0.98, 'Bandit方法消融实验结果汇总', 
            transform=ax.transAxes, fontsize=14, fontweight='bold', 
            ha='center', va='top')
    plt.text(0.5, 0.48, '蒸馏方法消融实验结果汇总', 
            transform=ax.transAxes, fontsize=14, fontweight='bold', 
            ha='center', va='top')
    
    plt.savefig('08_comprehensive_summary_table.png', dpi=300, bbox_inches='tight')
    print("[OK] 已保存: 08_comprehensive_summary_table.png")
    plt.close()

# ============================================================================
# 主函数
# ============================================================================
if __name__ == '__main__':
    print("=" * 70)
    print("生成消融实验预测可视化图表")
    print("基于 ABLATION_STUDY_PREDICTION.md 的预测数据")
    print("=" * 70)
    
    try:
        plot_bandit_accuracy_comparison()
        plot_distill_accuracy_comparison()
        plot_cross_dataset_heatmap()
        plot_throughput_gain()
        plot_convergence_curves()
        plot_bandit_radar_chart()
        plot_distill_fgvc_advantage()
        create_comprehensive_summary_table()
        
        print("\n" + "=" * 70)
        print("[OK] 所有图表已生成完成！")
        print("=" * 70)
        print("\n生成的文件:")
        print("  1. 01_bandit_accuracy_comparison.png - Bandit方法准确率对比")
        print("  2. 02_distill_accuracy_comparison.png - 蒸馏方法准确率对比")
        print("  3. 03_cross_dataset_heatmap.png - 跨数据集热力图")
        print("  4. 04_throughput_gain.png - 吞吐提升对比")
        print("  5. 05_convergence_curves.png - 收敛曲线对比")
        print("  6. 06_bandit_radar_chart.png - Bandit方法雷达图")
        print("  7. 07_distill_fgvc_advantage.png - 蒸馏方法FGVC优势")
        print("  8. 08_comprehensive_summary_table.png - 综合结果汇总表")
        print("\n所有图表基于 ABLATION_STUDY_PREDICTION.md 的预测数据生成")
        
    except ImportError as e:
        print(f"[ERROR] 缺少依赖库: {e}")
        print("请安装: pip install matplotlib scipy numpy")
    except Exception as e:
        print(f"[ERROR] 生成图表时出错: {e}")
        import traceback
        traceback.print_exc()
