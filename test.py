import os
import sys
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments
from datasets import Dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
import argparse

# ---------- 复用之前的数据读取函数 ----------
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
                if len(parts) == 2:
                    token, tag = parts
                    tokens.append(token)
                    tags.append(tag)
    return sentences, labels

def tokenize_and_align_labels(examples, tokenizer, label2id):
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
                # 将字符串标签转为ID
                label_ids.append(label2id[label[word_idx]])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs['labels'] = labels
    return tokenized_inputs

# ---------- 评估函数 ----------
def compute_metrics(p, id2label):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    
    # 去掉 -100 的标签
    true_labels = []
    true_predictions = []
    for pred_seq, label_seq in zip(predictions, labels):
        pred_tags = []
        true_tags = []
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                pred_tags.append(id2label[p])
                true_tags.append(id2label[l])
        true_labels.append(true_tags)
        true_predictions.append(pred_tags)
    
    # 计算实体级别指标
    f1 = f1_score(true_labels, true_predictions)
    precision = precision_score(true_labels, true_predictions)
    recall = recall_score(true_labels, true_predictions)
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'report': classification_report(true_labels, true_predictions, output_dict=True)
    }

def main():
    parser = argparse.ArgumentParser(description='Evaluate a trained NER model on a test set.')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the trained model folder (e.g., results/exp_新闻+新闻/bert)')
    parser.add_argument('--test_file', type=str, required=True,
                        help='Path to the test CoNLL file (e.g., test_chat.conll)')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Evaluation batch size')
    args = parser.parse_args()

    # 1. 加载模型和 tokenizer
    print(f"Loading model from {args.model_path}")
    model = AutoModelForTokenClassification.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    
    # 从模型配置中获取 id2label 和 label2id
    id2label = model.config.id2label
    label2id = model.config.label2id
    print(f"Labels: {label2id}")

    # 2. 读取测试集
    print(f"Reading test file: {args.test_file}")
    test_sents, test_tags = read_conll(args.test_file)
    
    # 将标签转为 ID（注意测试集的标签字符串应与训练集一致）
    test_labels_ids = []
    for tags in test_tags:
        ids = [label2id[tag] for tag in tags]
        test_labels_ids.append(ids)
    
    # 创建 Hugging Face Dataset
    test_dataset = Dataset.from_dict({
        'tokens': test_sents,
        'ner_tags': test_labels_ids
    })
    
    # 3. Tokenize 并对齐标签
    def tokenize_fn(examples):
        return tokenize_and_align_labels(examples, tokenizer, label2id)
    
    test_tokenized = test_dataset.map(tokenize_fn, batched=True)
    
    # 4. 使用 Trainer 进行预测
    training_args = TrainingArguments(
        output_dir='./tmp_eval',
        per_device_eval_batch_size=args.batch_size,
        report_to='none',  # 禁用 wandb/tensorboard
        do_train=False,
        do_eval=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=test_tokenized,
        tokenizer=tokenizer,
    )
    
    print("Running prediction...")
    predictions, labels, _ = trainer.predict(test_tokenized)
    
    # 5. 计算指标
    metrics = compute_metrics((predictions, labels), id2label)
    
    print("\n=== Evaluation Results ===")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    print("\nPer-entity report:")
    # 打印每个类别的结果
    report = metrics['report']
    for entity, scores in report.items():
        if isinstance(scores, dict) and 'precision' in scores:
            print(f"{entity:15} P={scores['precision']:.4f} R={scores['recall']:.4f} F1={scores['f1-score']:.4f}")

if __name__ == '__main__':
    main()