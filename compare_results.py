#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比Baseline和DAPT实验结果
生成详细的对比报告和可视化
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_results(baseline_dir, dapt_dir):
    """加载两组实验结果"""
    baseline_file = os.path.join(baseline_dir, 'learning_curve_results.csv')
    dapt_file = os.path.join(dapt_dir, 'learning_curve_results.csv')
    
    if not os.path.exists(baseline_file):
        raise FileNotFoundError(f"找不到Baseline结果: {baseline_file}")
    if not os.path.exists(dapt_file):
        raise FileNotFoundError(f"找不到DAPT结果: {dapt_file}")
    
    baseline_df = pd.read_csv(baseline_file)
    dapt_df = pd.read_csv(dapt_file)
    
    baseline_df['method'] = 'Baseline'
    dapt_df['method'] = 'DAPT'
    
    return baseline_df, dapt_df


def generate_comparison_table(baseline_df, dapt_df):
    """生成对比表格"""
    print("\n" + "="*80)
    print("BASELINE vs DAPT - 详细对比")
    print("="*80)
    
    models = baseline_df['model'].unique()
    sample_sizes = sorted(baseline_df['sample_size'].unique())
    
    for model in models:
        print(f"\n{'='*80}")
        print(f"模型: {model.upper()}")
        print(f"{'='*80}")
        print(f"{'样本量':<10} {'Baseline F1':<15} {'DAPT F1':<15} {'绝对提升':<12} {'相对提升'}")
        print("-"*80)
        
        for size in sample_sizes:
            b_row = baseline_df[(baseline_df['model'] == model) & 
                               (baseline_df['sample_size'] == size)]
            d_row = dapt_df[(dapt_df['model'] == model) & 
                           (dapt_df['sample_size'] == size)]
            
            if len(b_row) > 0 and len(d_row) > 0:
                b_f1 = b_row['f1_mean'].values[0]
                b_std = b_row['f1_std'].values[0]
                d_f1 = d_row['f1_mean'].values[0]
                d_std = d_row['f1_std'].values[0]
                
                abs_imp = d_f1 - b_f1
                rel_imp = (abs_imp / b_f1) * 100
                
                indicator = "✓" if abs_imp > 0 else "✗"
                
                print(f"{int(size):<10} {b_f1:.4f}±{b_std:<6.4f} "
                      f"{d_f1:.4f}±{d_std:<6.4f} "
                      f"{abs_imp:+.4f}      {indicator} {rel_imp:+.2f}%")
    
    # 总体平均提升
    print(f"\n{'='*80}")
    print("总体平均提升")
    print(f"{'='*80}")
    
    all_improvements = []
    for model in models:
        for size in sample_sizes:
            b_row = baseline_df[(baseline_df['model'] == model) & 
                               (baseline_df['sample_size'] == size)]
            d_row = dapt_df[(dapt_df['model'] == model) & 
                           (dapt_df['sample_size'] == size)]
            
            if len(b_row) > 0 and len(d_row) > 0:
                b_f1 = b_row['f1_mean'].values[0]
                d_f1 = d_row['f1_mean'].values[0]
                rel_imp = ((d_f1 - b_f1) / b_f1) * 100
                all_improvements.append({
                    'model': model,
                    'size': size,
                    'improvement': rel_imp
                })
    
    imp_df = pd.DataFrame(all_improvements)
    
    print(f"\n按模型统计:")
    for model in models:
        model_imp = imp_df[imp_df['model'] == model]['improvement']
        print(f"  {model.upper()}: {model_imp.mean():+.2f}% (±{model_imp.std():.2f}%)")
    
    print(f"\n按样本量统计:")
    for size in sample_sizes:
        size_imp = imp_df[imp_df['size'] == size]['improvement']
        print(f"  {int(size)}样本: {size_imp.mean():+.2f}% (±{size_imp.std():.2f}%)")
    
    print(f"\n总体平均: {imp_df['improvement'].mean():+.2f}% (±{imp_df['improvement'].std():.2f}%)")
    
    return imp_df


def plot_comparison(baseline_df, dapt_df, output_dir):
    """生成对比图表"""
    print(f"\n{'='*80}")
    print("生成对比图表...")
    print(f"{'='*80}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 图1: 学习曲线对比（所有模型）
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    models = ['bert', 'distilbert', 'roberta']
    colors = {'Baseline': '#E63946', 'DAPT': '#06BA63'}
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        
        for method, df in [('Baseline', baseline_df), ('DAPT', dapt_df)]:
            model_data = df[df['model'] == model].sort_values('sample_size')
            
            ax.plot(model_data['sample_size'], model_data['f1_mean'],
                   marker='o', linewidth=2.5, markersize=8,
                   label=method, color=colors[method])
            ax.fill_between(
                model_data['sample_size'],
                model_data['f1_ci95_low'],
                model_data['f1_ci95_high'],
                alpha=0.2,
                color=colors[method]
            )
        
        ax.set_xlabel('Number of Training Samples', fontsize=11, fontweight='bold')
        ax.set_ylabel('F1 Score', fontsize=11, fontweight='bold')
        ax.set_title(f'{model.upper()}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=10)
        ax.set_ylim([0.0, 1.0])
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'baseline_vs_dapt_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: {save_path}")
    plt.close()
    
    # 图2: 提升幅度热力图
    improvement_matrix = []
    models_list = []
    sizes_list = sorted(baseline_df['sample_size'].unique())
    
    for model in ['bert', 'distilbert', 'roberta']:
        improvements = []
        for size in sizes_list:
            b_row = baseline_df[(baseline_df['model'] == model) & 
                               (baseline_df['sample_size'] == size)]
            d_row = dapt_df[(dapt_df['model'] == model) & 
                           (dapt_df['sample_size'] == size)]
            
            if len(b_row) > 0 and len(d_row) > 0:
                b_f1 = b_row['f1_mean'].values[0]
                d_f1 = d_row['f1_mean'].values[0]
                rel_imp = ((d_f1 - b_f1) / b_f1) * 100
                improvements.append(rel_imp)
            else:
                improvements.append(0)
        
        improvement_matrix.append(improvements)
        models_list.append(model.upper())
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(improvement_matrix, 
                annot=True, 
                fmt='.2f',
                cmap='RdYlGn',
                center=0,
                xticklabels=[f'{int(s)}' for s in sizes_list],
                yticklabels=models_list,
                cbar_kws={'label': 'Relative Improvement (%)'},
                ax=ax)
    
    ax.set_xlabel('Number of Training Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('DAPT Improvement over Baseline (%)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'improvement_heatmap.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: {save_path}")
    plt.close()
    
    print(f"\n所有图表已保存到: {output_dir}/")


def generate_latex_table(baseline_df, dapt_df, output_dir):
    """生成LaTeX表格（用于论文）"""
    print(f"\n{'='*80}")
    print("生成LaTeX表格...")
    print(f"{'='*80}")
    
    models = ['bert', 'distilbert', 'roberta']
    sizes = sorted(baseline_df['sample_size'].unique())
    
    latex_lines = []
    latex_lines.append("\\begin{table}[htbp]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Baseline vs DAPT Performance Comparison}")
    latex_lines.append("\\label{tab:dapt_comparison}")
    latex_lines.append("\\begin{tabular}{l" + "c" * len(sizes) + "}")
    latex_lines.append("\\hline")
    latex_lines.append("Model & " + " & ".join([f"{int(s)}" for s in sizes]) + " \\\\")
    latex_lines.append("\\hline")
    
    for model in models:
        # Baseline行
        baseline_row = [model.upper() + " (Base)"]
        for size in sizes:
            row = baseline_df[(baseline_df['model'] == model) & 
                             (baseline_df['sample_size'] == size)]
            if len(row) > 0:
                f1 = row['f1_mean'].values[0]
                std = row['f1_std'].values[0]
                baseline_row.append(f"{f1:.3f}$\\pm${std:.3f}")
            else:
                baseline_row.append("-")
        latex_lines.append(" & ".join(baseline_row) + " \\\\")
        
        # DAPT行
        dapt_row = [model.upper() + " (DAPT)"]
        for size in sizes:
            b_row = baseline_df[(baseline_df['model'] == model) & 
                               (baseline_df['sample_size'] == size)]
            d_row = dapt_df[(dapt_df['model'] == model) & 
                           (dapt_df['sample_size'] == size)]
            
            if len(d_row) > 0:
                d_f1 = d_row['f1_mean'].values[0]
                d_std = d_row['f1_std'].values[0]
                
                if len(b_row) > 0:
                    b_f1 = b_row['f1_mean'].values[0]
                    imp = ((d_f1 - b_f1) / b_f1) * 100
                    dapt_row.append(f"\\textbf{{{d_f1:.3f}}}$\\pm${d_std:.3f} ({imp:+.1f}\\%)")
                else:
                    dapt_row.append(f"{d_f1:.3f}$\\pm${d_std:.3f}")
            else:
                dapt_row.append("-")
        latex_lines.append(" & ".join(dapt_row) + " \\\\")
        latex_lines.append("\\hline")
    
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")
    
    latex_content = "\n".join(latex_lines)
    
    # 保存LaTeX
    latex_file = os.path.join(output_dir, 'comparison_table.tex')
    with open(latex_file, 'w', encoding='utf-8') as f:
        f.write(latex_content)
    
    print(f"  ✓ LaTeX表格保存到: {latex_file}")
    print("\n预览:")
    print(latex_content)


def main():
    baseline_dir = 'domain_adaptation_results_baseline'
    dapt_dir = 'domain_adaptation_results_dapt'
    output_dir = 'dapt_comparison_results'
    
    print("="*80)
    print("BASELINE vs DAPT 结果对比分析")
    print("="*80)
    
    # 加载结果
    try:
        baseline_df, dapt_df = load_results(baseline_dir, dapt_dir)
        print(f"\n✓ 成功加载结果")
        print(f"  - Baseline: {len(baseline_df)} 条记录")
        print(f"  - DAPT: {len(dapt_df)} 条记录")
    except FileNotFoundError as e:
        print(f"\n❌ 错误: {e}")
        print("\n请先运行:")
        print("  1. python domain_adaptation_experiment.py --method baseline")
        print("  2. python domain_adaptation_experiment.py --method dapt")
        return
    
    # 生成对比表格
    imp_df = generate_comparison_table(baseline_df, dapt_df)
    
    # 生成图表
    plot_comparison(baseline_df, dapt_df, output_dir)
    
    # 生成LaTeX表格
    generate_latex_table(baseline_df, dapt_df, output_dir)
    
    # 保存数值结果
    comparison_csv = os.path.join(output_dir, 'detailed_comparison.csv')
    
    combined = []
    for _, row in baseline_df.iterrows():
        model = row['model']
        size = row['sample_size']
        dapt_row = dapt_df[(dapt_df['model'] == model) & 
                          (dapt_df['sample_size'] == size)]
        
        if len(dapt_row) > 0:
            combined.append({
                'model': model,
                'sample_size': int(size),
                'baseline_f1': row['f1_mean'],
                'baseline_std': row['f1_std'],
                'dapt_f1': dapt_row['f1_mean'].values[0],
                'dapt_std': dapt_row['f1_std'].values[0],
                'absolute_improvement': dapt_row['f1_mean'].values[0] - row['f1_mean'],
                'relative_improvement_%': ((dapt_row['f1_mean'].values[0] - row['f1_mean']) / row['f1_mean']) * 100
            })
    
    pd.DataFrame(combined).to_csv(comparison_csv, index=False)
    print(f"\n✓ 详细对比保存到: {comparison_csv}")
    
    print(f"\n{'='*80}")
    print("分析完成！")
    print(f"{'='*80}")
    print(f"\n📁 所有结果保存在: {output_dir}/")
    print("  - baseline_vs_dapt_comparison.png (学习曲线对比)")
    print("  - improvement_heatmap.png (提升幅度热力图)")
    print("  - comparison_table.tex (LaTeX表格)")
    print("  - detailed_comparison.csv (详细数值)")
    
    print("\n💡 论文写作建议:")
    print("  1. 使用 baseline_vs_dapt_comparison.png 展示学习曲线")
    print("  2. 使用 comparison_table.tex 插入对比表格")
    print("  3. 引用 DAPT 相关文献（见 DAPT_README.md）")
    print("  4. 分析：DAPT在少样本场景优势明显，证明MLM预训练的有效性")


if __name__ == '__main__':
    main()
