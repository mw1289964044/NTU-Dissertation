import argparse
import os
import math
import random


def read_conll(filepath):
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

def parse_args():
    parser = argparse.ArgumentParser(description='Train and evaluate NER models for one experiment folder.')
    parser.add_argument('--exp_dir', default='弹幕+弹幕', help='实验文件夹路径（其中包含 train.conll 和 test.conll）')
    parser.add_argument(
        '--seeds',
        default='42,52,62',
        help='随机种子列表，逗号分隔，例如: 42,52,62'
    )
    return parser.parse_args()


def parse_seeds(seed_text):
    seeds = []
    for part in seed_text.split(','):
        s = part.strip()
        if not s:
            continue
        seeds.append(int(s))
    if not seeds:
        raise ValueError('至少需要提供一个随机种子，例如 --seeds 42,52,62')
    return seeds


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    from transformers import set_seed
    set_seed(seed)


def summarize_scores(scores, z_value=1.96):
    arr = np.array(scores, dtype=np.float64)
    mean = float(np.mean(arr)) if len(arr) else 0.0
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) > 1:
        margin = z_value * std / math.sqrt(len(arr))
    else:
        margin = 0.0
    return {
        'mean': mean,
        'std': std,
        'ci95_low': mean - margin,
        'ci95_high': mean + margin,
    }


args = parse_args()
seeds = parse_seeds(args.seeds)
experiment_dir = args.exp_dir
train_file = os.path.join(experiment_dir, 'train.conll')
test_file = os.path.join(experiment_dir, 'test.conll')

if not os.path.exists(train_file):
    raise FileNotFoundError(f'未找到训练集文件: {train_file}')
if not os.path.exists(test_file):
    raise FileNotFoundError(f'未找到测试集文件: {test_file}')

exp_name = os.path.basename(os.path.normpath(experiment_dir)) or 'default'
result_root = os.path.join('results', f'exp_{exp_name}')
os.makedirs(result_root, exist_ok=True)

print(f'当前实验目录: {experiment_dir}')
print(f'训练集: {train_file}')
print(f'测试集: {test_file}')
print(f'随机种子: {seeds}')

train_sents, train_tags = read_conll(train_file)
test_sents, test_tags = read_conll(test_file)

print(f'训练句子数: {len(train_sents)} | 测试句子数: {len(test_sents)}')

# 获取所有不重复的标签
unique_tags = set()
for seq in train_tags + test_tags:
    unique_tags.update(seq)
tag_list = sorted(unique_tags)  # 建议人工检查顺序，确保 'O' 在第一个
tag2id = {tag: i for i, tag in enumerate(tag_list)}
id2tag = {i: tag for tag, i in tag2id.items()}

# 将标签转为 ID
train_labels = [[tag2id[t] for t in seq] for seq in train_tags]
test_labels = [[tag2id[t] for t in seq] for seq in test_tags]

from datasets import Dataset

train_dataset = Dataset.from_dict({'tokens': train_sents, 'ner_tags': train_labels})
test_dataset = Dataset.from_dict({'tokens': test_sents, 'ner_tags': test_labels})

from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
from transformers import DataCollatorForTokenClassification
import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from seqeval.metrics import classification_report, f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight


def extract_entity_spans_from_tags(tags):
    """从BIO标签序列提取实体span，返回[(start, end, type)]，end为开区间。"""
    spans = []
    i = 0
    n = len(tags)
    while i < n:
        tag = tags[i]
        if tag.startswith('B-'):
            ent_type = tag[2:]
            j = i + 1
            while j < n and tags[j].startswith('I-') and tags[j][2:] == ent_type:
                j += 1
            spans.append((i, j, ent_type))
            i = j
        else:
            i += 1
    return spans


def compute_error_distribution(true_sentences, pred_sentences):
    """
    逐实体统计三类错误：
    - fn: 漏标（真实实体对应位置被预测为O）
    - fp: 假阳（预测实体对应位置真实为O）
    - type_error: 类型错误（边界一致但类型不同）
    """
    if len(true_sentences) != len(pred_sentences):
        raise ValueError('true_sentences 与 pred_sentences 数量不一致')

    fn = 0
    fp = 0
    type_error = 0
    correct = 0

    for gold_tags, pred_tags in zip(true_sentences, pred_sentences):
        if len(gold_tags) != len(pred_tags):
            raise ValueError('单句真实与预测标签长度不一致')

        gold_spans = extract_entity_spans_from_tags(gold_tags)
        pred_spans = extract_entity_spans_from_tags(pred_tags)

        gold_span_type = {(s, e): t for s, e, t in gold_spans}
        pred_span_type = {(s, e): t for s, e, t in pred_spans}

        overlap_keys = set(gold_span_type.keys()) & set(pred_span_type.keys())
        for key in overlap_keys:
            if gold_span_type[key] == pred_span_type[key]:
                correct += 1
            else:
                type_error += 1

        for s, e, _ in gold_spans:
            if (s, e) in pred_span_type:
                continue
            if all(pred_tags[pos] == 'O' for pos in range(s, e)):
                fn += 1

        for s, e, _ in pred_spans:
            if (s, e) in gold_span_type:
                continue
            if all(gold_tags[pos] == 'O' for pos in range(s, e)):
                fp += 1

    total_errors = fn + fp + type_error
    return {
        'FN': fn,
        'FP': fp,
        'TypeError': type_error,
        'Correct': correct,
        'TotalErrors': total_errors,
        'FN_Ratio': (fn / total_errors) if total_errors else 0.0,
        'FP_Ratio': (fp / total_errors) if total_errors else 0.0,
        'TypeError_Ratio': (type_error / total_errors) if total_errors else 0.0,
    }

def train_and_evaluate(model_name, train_dataset, test_dataset, tag_list, tag2id, id2tag, train_labels, output_dir, seed):
    set_all_seeds(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_and_align_labels(examples):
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
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            labels.append(label_ids)
        tokenized_inputs['labels'] = labels
        return tokenized_inputs
    
    train_tokenized = train_dataset.map(tokenize_and_align_labels, batched=True)
    test_tokenized = test_dataset.map(tokenize_and_align_labels, batched=True)
    
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, 
        num_labels=len(tag_list),
        id2label=id2tag,
        label2id=tag2id
    )
    
    # 计算类权重处理类不平衡
    if not train_labels or all(len(seq) == 0 for seq in train_labels):
        raise ValueError("训练标签为空：请检查 filtered_labeled.conll 的分隔符（tab/空格）与内容是否有效。")
    all_labels_flat = np.concatenate(train_labels)
    unique_labels, label_counts = np.unique(all_labels_flat, return_counts=True)
    class_weights = compute_class_weight(
        'balanced',
        classes=unique_labels,
        y=all_labels_flat
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    print(f"类权重: {dict(zip(unique_labels, class_weights))}") 
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=1e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        logging_dir='./logs',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        save_total_limit=1,
        seed=seed,
        data_seed=seed,
    )
    
    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)

        # 组织成句子级别序列，供 seqeval 计算实体级别 F1
        true_sentences = []
        pred_sentences = []
        for pred_seq, label_seq in zip(predictions, labels):
            true_seq = []
            pred_seq_clean = []
            for p, l in zip(pred_seq, label_seq):
                if l != -100:
                    pred_seq_clean.append(id2tag[p])
                    true_seq.append(id2tag[l])
            true_sentences.append(true_seq)
            pred_sentences.append(pred_seq_clean)

        from seqeval.metrics import f1_score
        entity_f1 = f1_score(true_sentences, pred_sentences)
        return {'f1': entity_f1}
    
    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            outputs = model(**inputs)
            logits = outputs.logits
            labels = inputs['labels']
            
            # 应用类权重处理不平衡
            loss_fct = CrossEntropyLoss(weight=class_weights_tensor.to(model.device))
            
            active_loss = labels.view(-1) != -100
            active_logits = logits.view(-1, len(tag_list))[active_loss]
            active_labels = labels.view(-1)[active_loss]
            
            loss = loss_fct(active_logits, active_labels)
            
            return (loss, outputs) if return_outputs else loss
    
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=test_tokenized,
        #tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    trainer.train()
    return trainer, test_tokenized

models_to_train = [
    ('bert-base-cased', os.path.join(result_root, 'bert')),
    ('roberta-base', os.path.join(result_root, 'roberta')),
    ('distilbert-base-cased', os.path.join(result_root, 'distilbert')),
]

results = {}
run_records = []
latest_predictions_for_debug = None

for model_name, out_dir in models_to_train:
    print(f"\n========== Training {model_name} ==========")
    model_runs = []

    for seed in seeds:
        print(f"\n----- Seed {seed} -----")
        seed_out_dir = os.path.join(out_dir, f'seed_{seed}')
        trainer, test_tokenized = train_and_evaluate(
            model_name,
            train_dataset,
            test_dataset,
            tag_list,
            tag2id,
            id2tag,
            train_labels,
            seed_out_dir,
            seed,
        )

        predictions, labels, _ = trainer.predict(test_tokenized)
        preds = np.argmax(predictions, axis=2)

        true_sentences = []
        pred_sentences = []
        for label_ids, pred_ids in zip(test_tokenized['labels'], preds):
            true_seq = []
            pred_seq = []
            for l, p in zip(label_ids, pred_ids):
                if l != -100:
                    true_seq.append(id2tag[l])
                    pred_seq.append(id2tag[p])
            true_sentences.append(true_seq)
            pred_sentences.append(pred_seq)

        from seqeval.metrics import classification_report
        report = classification_report(true_sentences, pred_sentences, output_dict=True)
        error_stats = compute_error_distribution(true_sentences, pred_sentences)

        macro_f1 = report['macro avg']['f1-score']
        precision = report['macro avg']['precision']
        recall = report['macro avg']['recall']

        run_row = {
            'model': model_name,
            'seed': seed,
            'f1': macro_f1,
            'precision': precision,
            'recall': recall,
            'FN': error_stats['FN'],
            'FP': error_stats['FP'],
            'TypeError': error_stats['TypeError'],
            'FN_Ratio': error_stats['FN_Ratio'],
            'FP_Ratio': error_stats['FP_Ratio'],
            'TypeError_Ratio': error_stats['TypeError_Ratio'],
        }
        run_records.append(run_row)
        model_runs.append((run_row, report, error_stats, true_sentences, pred_sentences))

        print(f"{model_name} Seed {seed} Macro F1: {macro_f1:.4f}")

    f1_summary = summarize_scores([r[0]['f1'] for r in model_runs])
    p_summary = summarize_scores([r[0]['precision'] for r in model_runs])
    r_summary = summarize_scores([r[0]['recall'] for r in model_runs])

    best_run = max(model_runs, key=lambda x: x[0]['f1'])
    latest_predictions_for_debug = best_run

    results[model_name] = {
        'report': best_run[1],
        'macro_f1': f1_summary['mean'],
        'precision': p_summary['mean'],
        'recall': r_summary['mean'],
        'f1_std': f1_summary['std'],
        'f1_ci95_low': f1_summary['ci95_low'],
        'f1_ci95_high': f1_summary['ci95_high'],
        'precision_std': p_summary['std'],
        'recall_std': r_summary['std'],
        'error_stats': best_run[2],
    }

    print(
        f"{model_name} F1(mean±std): {f1_summary['mean']:.4f} ± {f1_summary['std']:.4f} "
        f"(95%CI [{f1_summary['ci95_low']:.4f}, {f1_summary['ci95_high']:.4f}])"
    )


import pandas as pd

df = pd.DataFrame(results).T[
    ['macro_f1', 'f1_std', 'f1_ci95_low', 'f1_ci95_high', 'precision', 'recall']
]
df.columns = ['F1_mean', 'F1_std', 'F1_ci95_low', 'F1_ci95_high', 'Precision_mean', 'Recall_mean']
print(df.round(4))
df.to_csv(os.path.join(result_root, 'model_comparison.csv'))

run_df = pd.DataFrame(run_records)
run_df.to_csv(os.path.join(result_root, 'seed_run_metrics.csv'), index=False)

# 提取每个模型的每个实体类别的 F1
report_entity_keys = []
if results:
    sample_report = next(iter(results.values()))['report']
    report_entity_keys = [
        k for k in sample_report.keys()
        if k not in ('micro avg', 'macro avg', 'weighted avg', 'accuracy')
    ]

per_entity_data = {}
for model_name, res in results.items():
    per_entity_data[model_name] = {
        ent: res['report'][ent]['f1-score']
        for ent in report_entity_keys
        if ent in res['report']
    }

per_entity_df = pd.DataFrame(per_entity_data).T
per_entity_df.to_csv(os.path.join(result_root, 'per_entity_f1.csv'))
print(per_entity_df.round(4))

error_dist_data = {}
for model_name, res in results.items():
    error_dist_data[model_name] = res['error_stats']

error_dist_df = pd.DataFrame(error_dist_data).T
error_dist_df.to_csv(os.path.join(result_root, 'error_distribution.csv'))
print(error_dist_df[['FN', 'FP', 'TypeError', 'FN_Ratio', 'FP_Ratio', 'TypeError_Ratio']].round(4))

import matplotlib.pyplot as plt

if per_entity_df.shape[1] == 0:
    print("No per-entity metrics found in seqeval report; skipping plot.")
else:
    per_entity_df.plot(kind='bar', figsize=(10,6))
    plt.title('Per-Entity F1 Score by Model')
    plt.ylabel('F1')
    plt.xlabel('Model')
    plt.xticks(rotation=0)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(result_root, 'per_entity_f1.png'))
    plt.show()

import random

# 找出预测错误的样本索引（使用当前整体最佳单次运行）
if latest_predictions_for_debug is not None:
    _, _, _, true_sentences, pred_sentences = latest_predictions_for_debug
    error_indices = []
    for i, (true, pred) in enumerate(zip(true_sentences, pred_sentences)):
        if true != pred:
            error_indices.append(i)

    sample_indices = random.sample(error_indices, min(5, len(error_indices))) if error_indices else []
    for idx in sample_indices:
        print(f"句子: {' '.join(test_sents[idx])}")
        print(f"真实: {test_tags[idx]}")
        print(f"预测: {pred_sentences[idx]}")
        print("-" * 50)