#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
领域适应实验：用不同数量的弹幕数据微调新闻模型
绘制学习曲线，回答"需要多少数据才能有效适应新领域"
"""

import os
import json
import random
import math
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification, 
    TrainingArguments, Trainer, DataCollatorForTokenClassification
)
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report
from torch.nn import CrossEntropyLoss
from sklearn.model_selection import train_test_split

# ========== 数据读取 ==========
def read_conll(filepath):
    """读取CoNLL格式文件"""
    sentences = []
    labels = []
    with open(filepath, 'r', encoding='utf-8') as f:
        tokens = []
        tags = []
        for line in f:
            line = line.strip()
            if line == '':
                if tokens:
                    sentences.append(tokens)
                    labels.append(tags)
                    tokens = []
                    tags = []
            else:
                parts = line.split('\t')
                if len(parts) != 2:
                    parts = line.rsplit(maxsplit=1)
                if len(parts) == 2:
                    token, tag = parts
                    tokens.append(token)
                    tags.append(tag)
        if tokens:
            sentences.append(tokens)
            labels.append(tags)
    return sentences, labels

def get_label_maps(train_tags):
    """从训练集标签生成映射"""
    unique_tags = set()
    for seq in train_tags:
        unique_tags.update(seq)
    tag_list = sorted(unique_tags)
    tag2id = {tag: i for i, tag in enumerate(tag_list)}
    id2tag = {i: tag for tag, i in tag2id.items()}
    return tag_list, tag2id, id2tag

# ========== 数据采样 ==========
def sample_data(sentences, labels, num_samples, random_seed=42):
    """从数据中随机采样指定数量的样本"""
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    if len(sentences) <= num_samples:
        print(f"⚠ Available data ({len(sentences)}) < samples requested ({num_samples}), using all data")
        return sentences, labels
    
    indices = random.sample(range(len(sentences)), num_samples)
    sampled_sents = [sentences[i] for i in indices]
    sampled_labels = [labels[i] for i in indices]
    return sampled_sents, sampled_labels


def summarize_scores(scores, z_value=1.96):
    arr = np.array(scores, dtype=np.float64)
    mean = float(np.mean(arr)) if len(arr) else 0.0
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    margin = z_value * std / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return {
        'mean': mean,
        'std': std,
        'ci95_low': mean - margin,
        'ci95_high': mean + margin,
    }


def sentence_stratify_key(tag_seq):
    ent_types = sorted({tag[2:] for tag in tag_seq if tag.startswith(('B-', 'I-'))})
    if not ent_types:
        return 'NO_ENT'
    return '+'.join(ent_types)


def make_clean_split(all_sents, all_tags, test_ratio=0.2, random_seed=42):
    stratify_labels = [sentence_stratify_key(tags) for tags in all_tags]
    unique, counts = np.unique(stratify_labels, return_counts=True)
    can_stratify = len(unique) > 1 and np.all(counts >= 2)

    indices = list(range(len(all_sents)))
    if can_stratify:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=random_seed,
            stratify=stratify_labels,
            shuffle=True,
        )
    else:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=random_seed,
            shuffle=True,
        )

    train_sents = [all_sents[i] for i in train_idx]
    train_tags = [all_tags[i] for i in train_idx]
    test_sents = [all_sents[i] for i in test_idx]
    test_tags = [all_tags[i] for i in test_idx]
    return train_sents, train_tags, test_sents, test_tags, can_stratify

# ========== 分词对齐 ==========
def tokenize_and_align_labels(examples, tokenizer, label2id):
    """对齐tokenizer后的标签"""
    tokenized_inputs = tokenizer(
        examples['tokens'], 
        truncation=True, 
        is_split_into_words=True,
        max_length=128
    )
    labels = []
    for i, label in enumerate(examples['ner_tags']):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label2id[label[word_idx]])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs['labels'] = labels
    return tokenized_inputs

# ========== 评估函数 ==========
def evaluate_on_test_set(model, test_dataset, tokenizer, tag_list, id2tag, tag2id):
    """在测试集上评估模型"""
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    training_args = TrainingArguments(
        output_dir="./tmp_eval",
        per_device_eval_batch_size=16,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
    )
    
    predictions, labels, _ = trainer.predict(test_dataset)
    preds = np.argmax(predictions, axis=2)
    
    # 整理为句子级别
    true_sentences = []
    pred_sentences = []
    for i, (label_ids, pred_ids) in enumerate(zip(test_dataset['labels'], preds)):
        true_seq = []
        pred_seq = []
        for l, p in zip(label_ids, pred_ids):
            if l != -100:
                if l in id2tag:
                    true_seq.append(id2tag[l])
                else:
                    true_seq.append('O')
                
                if p in id2tag:
                    pred_seq.append(id2tag[p])
                else:
                    pred_seq.append('O')
        true_sentences.append(true_seq)
        pred_sentences.append(pred_seq)
    
    # 计算指标
    f1 = f1_score(true_sentences, pred_sentences)
    
    # 计算每个entity的F1
    entity_f1 = {}
    try:
        report = classification_report(true_sentences, pred_sentences, output_dict=True)
        for key in report:
            if key not in ['micro avg', 'macro avg', 'weighted avg', 'accuracy']:
                entity_f1[key] = report[key]['f1']
    except:
        pass
    
    return {
        'f1': f1,
        'entity_f1': entity_f1,
        'true_sentences': true_sentences,
        'pred_sentences': pred_sentences
    }

# ========== 主程序 ==========
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Domain Adaptation Experiment')
    parser.add_argument('--method', choices=['baseline', 'dapt'], default='baseline',
                       help='使用baseline（新闻预训练）还是dapt（领域自适应预训练）')
    parser.add_argument('--pretrained_model_path', default='results/exp_新闻+新闻',
                       help='baseline方法的预训练模型路径')
    parser.add_argument('--dapt_models_dir', default='dapt_models',
                       help='DAPT方法的模型目录')
    cmd_args = parser.parse_args()
    
    print("\n" + "="*70)
    print(f"Domain Adaptation Experiment: {cmd_args.method.upper()} Method")
    print("="*70)
    
    # ========== 配置 ==========
    if cmd_args.method == 'baseline':
        pretrained_model_path = cmd_args.pretrained_model_path
        use_dapt = False
    else:  # dapt
        pretrained_model_path = cmd_args.dapt_models_dir
        use_dapt = True
    
    models = ['bert', 'distilbert', 'roberta']  # 三个模型
    data_file = 'test_chat.conll'  # 手动标注的弹幕数据（仅使用这一个文件）
    
    # 数据分割比例
    test_ratio = 0.2
    split_seed = 2026
    experiment_seeds = [42, 52, 62, 72, 82]
    min_test_size = 30
    
    # 采样的数据量
    sample_sizes = [50, 100, 150, 200, 250]
    num_train_epochs = 5
    learning_rate = 2e-5
    batch_size = 16
    
    # 输出目录
    method_suffix = 'dapt' if use_dapt else 'baseline'
    output_dir = f'domain_adaptation_results_{method_suffix}'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n[Configuration]")
    print(f"  Method: {method_suffix.upper()}")
    print(f"  Pretrained models dir: {pretrained_model_path}")
    print(f"  Models: {models}")
    print(f"  Data source: {data_file} (manually annotated)")
    print(f"  Fine-tuning / Test split: {int((1-test_ratio)*100)}% / {int(test_ratio*100)}%")
    print(f"  Split seed: {split_seed}")
    print(f"  Experiment seeds: {experiment_seeds}")
    print(f"  Sample sizes: {sample_sizes}")
    print(f"  Epochs: {num_train_epochs}")
    print(f"  Learning rate: {learning_rate}")
    
    # ========== 加载数据 ==========
    print(f"\n[1] Loading data...")
    
    # 加载全部数据
    if not os.path.exists(data_file):
        print(f"❌ Error: Data file not found: {data_file}")
        exit(1)
    all_sents, all_tags = read_conll(data_file)
    total_sents = len(all_sents)
    print(f"  ✓ Total data loaded: {total_sents} sentences")
    
    # clean split：随机 + 可复现，优先分层（按句子实体类型组合）
    finetune_sents, finetune_tags, test_sents, test_tags, used_stratify = make_clean_split(
        all_sents,
        all_tags,
        test_ratio=test_ratio,
        random_seed=split_seed,
    )

    if len(test_sents) < min_test_size:
        raise ValueError(
            f"测试集过小（{len(test_sents)} < {min_test_size}）。"
            f"请增加标注数据或调大 test_ratio。"
        )
    
    print(f"  ✓ Fine-tuning pool: {len(finetune_sents)} sentences (for sampling)")
    print(f"  ✓ Test set: {len(test_sents)} sentences (for evaluation)")
    print(f"  ✓ Clean split mode: {'stratified' if used_stratify else 'random'}")
    
    # 生成标签映射
    tag_list, tag2id, id2tag = get_label_maps(finetune_tags)
    print(f"  ✓ Tags: {list(id2tag.values())}")
    
    # 准备测试集（保持为字符串标签）
    test_dataset_dict = Dataset.from_dict({'tokens': test_sents, 'ner_tags': test_tags})
    
    # ========== 检查预训练模型目录 ==========
    print(f"\n[2] Checking pretrained model directory...")
    if not os.path.exists(pretrained_model_path):
        print(f"❌ Error: Pretrained model directory not found: {pretrained_model_path}")
        exit(1)
    print(f"  ✓ Pretrained model directory found")
    
    # ========== 运行实验 ==========
    results_list = []
    run_level_results = []
    
    for model_name in models:
        print(f"\n{'*'*70}")
        # 模型路径（DAPT vs Baseline）
        if use_dapt:
            # DAPT: 从dapt_models/模型名/final_model加载 encoder，从baseline的checkpoint加载NER头
            base_model_map = {
                'bert': 'bert-base-cased',
                'distilbert': 'distilbert-base-cased',
                'roberta': 'roberta-base'
            }
            base_name = base_model_map.get(model_name, model_name)
            encoder_path = os.path.join(pretrained_model_path, base_name, 'final_model')
            baseline_path = os.path.join('results', 'exp_新闻+新闻', model_name, 'checkpoint-365')
        else:
            # Baseline: 从新闻模型checkpoint加载
            encoder_path = os.path.join(pretrained_model_path, model_name, 'checkpoint-365')
            baseline_path = None
        
        if not os.path.exists(encoder_path):
            print(f"  ✗ Model checkpoint not found: {encoder_path}")
            print(f"     请确保已运行相应的预训练步骤")
            continue
        
        if use_dapt and not os.path.exists(baseline_path):
            print(f"  ⚠ Baseline checkpoint not found: {baseline_path}")
            print(f"     将只使用DAPT encoder（NER头随机初始化）")
            baseline_path = None
        
        model_path = encoder_path

        # 从当前模型checkpoint加载tokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                use_fast=True,
                trust_remote_code=True,
                local_files_only=True
            )
            print(f"  ✓ Tokenizer loaded from: {model_path}")
        except Exception as e_fast:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    use_fast=False,
                    trust_remote_code=True,
                    local_files_only=True
                )
                print(f"  ✓ Tokenizer loaded in slow mode from: {model_path}")
            except Exception as e_slow:
                print(f"  ✗ Failed to load tokenizer from checkpoint")
                print(f"    Fast mode error: {e_fast}")
                print(f"    Slow mode error: {e_slow}")
                continue
        
        for sample_size in sample_sizes:
            print(f"\n" + "-"*70)
            print(f"[Experiment] Fine-tuning with {sample_size} samples")
            print("-"*70)

            seed_rows = []
            for seed in experiment_seeds:
                print(f"  [Seed {seed}] Sampling + fine-tuning...")
                sampled_sents, sampled_tags = sample_data(
                    finetune_sents,
                    finetune_tags,
                    sample_size,
                    random_seed=seed,
                )
                print(f"    ✓ Sampled data: {len(sampled_sents)} sentences")

                train_dataset_dict = Dataset.from_dict({'tokens': sampled_sents, 'ner_tags': sampled_tags})

                train_tokenized = train_dataset_dict.map(
                    lambda ex: tokenize_and_align_labels(ex, tokenizer, tag2id),
                    batched=True
                )

                test_tokenized = test_dataset_dict.map(
                    lambda ex: tokenize_and_align_labels(ex, tokenizer, tag2id),
                    batched=True
                )

                # 加载模型（DAPT从MLM模型转换为NER，Baseline直接加载NER checkpoint）
                if use_dapt and baseline_path:
                    # DAPT with warm-start: 从Baseline加载完整模型，然后替换encoder
                    print(f"  [DAPT Warm-start] Loading base model from Baseline...")
                    model_baseline = AutoModelForTokenClassification.from_pretrained(
                        baseline_path,
                        num_labels=len(tag_list),
                        id2label=id2tag,
                        label2id=tag2id,
                    )
                    
                    # 加载DAPT的encoder权重
                    from transformers import AutoModel
                    encoder_dapt = AutoModel.from_pretrained(encoder_path)
                    
                    # 替换Baseline模型的encoder为DAPT的encoder
                    if hasattr(model_baseline, 'bert'):  # BERT
                        model_baseline.bert = encoder_dapt
                    elif hasattr(model_baseline, 'roberta'):  # RoBERTa
                        model_baseline.roberta = encoder_dapt
                    elif hasattr(model_baseline, 'distilbert'):  # DistilBERT
                        model_baseline.distilbert = encoder_dapt
                    
                    model = model_baseline
                    print(f"  ✓ DAPT model loaded with warm-started NER head from Baseline")
                    
                elif use_dapt:
                    # DAPT without warm-start: 从MLM模型初始化NER头
                    from transformers import AutoConfig
                    config = AutoConfig.from_pretrained(encoder_path)
                    config.num_labels = len(tag_list)
                    config.id2label = id2tag
                    config.label2id = tag2id
                    config.hidden_dropout_prob = 0.3
                    config.attention_probs_dropout_prob = 0.1
                    
                    model = AutoModelForTokenClassification.from_pretrained(
                        encoder_path,
                        config=config,
                        ignore_mismatched_sizes=True
                    )
                    print(f"  ⚠ DAPT model loaded with random NER head initialization")
                    
                    # 少样本场景使用更低的学习率
                    if sample_size <= 100:
                        learning_rate = 2e-4
                    
                else:
                    # Baseline: 直接加载已有的NER checkpoint
                    model = AutoModelForTokenClassification.from_pretrained(
                        model_path,
                        num_labels=len(tag_list),
                        id2label=id2tag,
                        label2id=tag2id,
                        ignore_mismatched_sizes=True
                    )

                output_subdir = os.path.join(output_dir, f'{model_name}_size_{sample_size}_seed_{seed}')
                data_collator = DataCollatorForTokenClassification(tokenizer)

                training_args = TrainingArguments(
                    output_dir=output_subdir,
                    eval_strategy="no",
                    save_strategy="no",
                    learning_rate=learning_rate,
                    per_device_train_batch_size=batch_size,
                    per_device_eval_batch_size=batch_size,
                    num_train_epochs=num_train_epochs,
                    weight_decay=0.01,
                    logging_steps=100,
                    log_level="warning",
                    seed=seed,
                    data_seed=seed,
                )

                trainer = Trainer(
                    model=model,
                    args=training_args,
                    train_dataset=train_tokenized,
                    data_collator=data_collator,
                )

                trainer.train()

                eval_result = evaluate_on_test_set(model, test_tokenized, tokenizer, tag_list, id2tag, tag2id)
                print(f"    ✓ Seed {seed} F1: {eval_result['f1']:.4f}")

                seed_row = {
                    'model': model_name,
                    'sample_size': sample_size,
                    'seed': seed,
                    'f1': eval_result['f1'],
                }
                for entity, f1_val in eval_result['entity_f1'].items():
                    seed_row[f'f1_{entity}'] = f1_val

                run_level_results.append(seed_row)
                seed_rows.append(seed_row)

            f1_summary = summarize_scores([row['f1'] for row in seed_rows])
            result_row = {
                'model': model_name,
                'sample_size': sample_size,
                'f1_mean': f1_summary['mean'],
                'f1_std': f1_summary['std'],
                'f1_ci95_low': f1_summary['ci95_low'],
                'f1_ci95_high': f1_summary['ci95_high'],
                'n_seeds': len(seed_rows),
            }

            entity_cols = [k for k in seed_rows[0].keys() if k.startswith('f1_')]
            for col in entity_cols:
                s = summarize_scores([row.get(col, np.nan) for row in seed_rows if not np.isnan(row.get(col, np.nan))])
                result_row[f'{col}_mean'] = s['mean']
                result_row[f'{col}_std'] = s['std']

            results_list.append(result_row)
            print(
                f"  ✓ Aggregated F1(mean±std): {f1_summary['mean']:.4f} ± {f1_summary['std']:.4f} "
                f"(95%CI [{f1_summary['ci95_low']:.4f}, {f1_summary['ci95_high']:.4f}])"
            )
    
    # ========== 绘制学习曲线 ==========
    print(f"\n" + "="*70)
    print("Plotting Results")
    print("="*70)
    
    results_df = pd.DataFrame(results_list)
    print("\n")
    print(results_df.round(4))
    
    # 保存结果
    results_df.to_csv(os.path.join(output_dir, 'learning_curve_results.csv'), index=False)
    pd.DataFrame(run_level_results).to_csv(os.path.join(output_dir, 'learning_curve_seed_runs.csv'), index=False)
    print(f"\n✓ Results saved to: {os.path.join(output_dir, 'learning_curve_results.csv')}")
    
    # 绘制三个模型对比 - 总F1
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = {'bert': '#2E86AB', 'distilbert': '#A23B72', 'roberta': '#F18F01'}
    markers = {'bert': 'o', 'distilbert': 's', 'roberta': '^'}
    
    for model_name in models:
        model_data = results_df[results_df['model'] == model_name].sort_values('sample_size')
        if len(model_data) > 0:
            ax.plot(model_data['sample_size'], model_data['f1_mean'], 
                   marker=markers[model_name], linewidth=2.5, markersize=10, 
                   label=model_name.upper(), color=colors[model_name])
            ax.fill_between(
                model_data['sample_size'],
                model_data['f1_ci95_low'],
                model_data['f1_ci95_high'],
                color=colors[model_name],
                alpha=0.15,
            )
    
    ax.set_xlabel('Number of Fine-tuning Samples', fontsize=13, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=13, fontweight='bold')
    ax.set_title('Domain Adaptation: Model Comparison (Overall F1)\nNews Domain → Gaming Domain', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_xticks(sample_sizes)
    ax.set_ylim([0.0, 1.0])
    
    combined_model_file = os.path.join(output_dir, 'f1_model_comparison.png')
    plt.savefig(combined_model_file, dpi=300, bbox_inches='tight')
    print(f"✓ Model comparison saved to: {combined_model_file}")
    plt.close()
    
    # 绘制BERT模型的entity-level F1
    bert_data = results_df[results_df['model'] == 'bert'].sort_values('sample_size')
    if len(bert_data) > 0:
        entity_cols = [col for col in bert_data.columns if col.startswith('f1_') and col.endswith('_mean') and col not in ['f1_mean']]
        if entity_cols:
            fig, ax = plt.subplots(figsize=(12, 7))
            
            ax.plot(bert_data['sample_size'], bert_data['f1_mean'], 
                   marker='o', linewidth=2.5, markersize=10, label='Overall F1', color='#2E86AB')
            
            entity_colors = ['#E63946', '#457B9D', '#1D3557']
            entity_markers = ['s', '^', 'd']
            
            for idx, col in enumerate(entity_cols):
                if col in bert_data.columns:
                    color = entity_colors[idx % len(entity_colors)]
                    marker = entity_markers[idx % len(entity_markers)]
                    ax.plot(bert_data['sample_size'], bert_data[col], 
                           marker=marker, linewidth=2.5, markersize=8, 
                           label=col.replace('f1_', '').replace('_mean', '').capitalize() + ' F1', 
                           color=color, alpha=0.7)
            
            ax.set_xlabel('Number of Fine-tuning Samples', fontsize=13, fontweight='bold')
            ax.set_ylabel('F1 Score', fontsize=13, fontweight='bold')
            ax.set_title('BERT Model: Entity-Level F1 Analysis', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(fontsize=11, loc='lower right')
            ax.set_xticks(sample_sizes)
            ax.set_ylim([0.5, 1.0])
            
            entity_f1_file = os.path.join(output_dir, 'f1_entity_level.png')
            plt.savefig(entity_f1_file, dpi=300, bbox_inches='tight')
            print(f"✓ Entity-level analysis saved to: {entity_f1_file}")
            plt.close()
    
    print(f"\n{'='*70}")
    print("Experiment Completed!")
    print(f"{'='*70}")
    print(f"\n📊 Summary:")
    
    for model_name in models:
        model_results = results_df[results_df['model'] == model_name]
        if len(model_results) > 0:
            best_idx = model_results['f1_mean'].idxmax()
            best_f1 = results_df.loc[best_idx, 'f1_mean']
            best_std = results_df.loc[best_idx, 'f1_std']
            best_size = results_df.loc[best_idx, 'sample_size']
            print(f"\n  {model_name.upper()}:")
            print(f"    - Best F1(mean±std): {best_f1:.4f} ± {best_std:.4f} (with {int(best_size)} samples)")
    
    print(f"\n📁 Output directory: {output_dir}")
    print(f"   - learning_curve_results.csv (numeric results)")
    print(f"   - learning_curve_seed_runs.csv (all seeds)")
    print(f"   - f1_model_comparison.png (model comparison)")
    print(f"   - f1_entity_level.png (BERT entity-level analysis)")
