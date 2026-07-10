#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Domain-Adaptive Pretraining (DAPT)
先在未标注的弹幕数据上继续预训练（MLM），再用于NER微调
"""

import os
import json
import torch
import numpy as np
import random
from transformers import (
    AutoTokenizer, 
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)
from datasets import Dataset
import argparse


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_chat_text(json_file):
    """从live_chat.json提取聊天文本"""
    texts = []
    print(f"正在从 {json_file} 提取聊天文本...")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # 从不同结构中提取消息
                if 'replayChatItemAction' in data:
                    actions = data['replayChatItemAction'].get('actions', [])
                    for action in actions:
                        if 'addChatItemAction' in action:
                            item = action['addChatItemAction'].get('item', {})
                            
                            # 提取文本消息
                            if 'liveChatTextMessageRenderer' in item:
                                renderer = item['liveChatTextMessageRenderer']
                                message = renderer.get('message', {})
                                runs = message.get('runs', [])
                                
                                text_parts = []
                                for run in runs:
                                    if 'text' in run:
                                        text_parts.append(run['text'])
                                
                                if text_parts:
                                    full_text = ''.join(text_parts).strip()
                                    if full_text and len(full_text) > 1:  # 过滤空消息和单字符
                                        texts.append(full_text)
                            
            except json.JSONDecodeError:
                print(f"  警告: 第 {line_num} 行JSON解析失败，跳过")
                continue
            except Exception as e:
                print(f"  警告: 第 {line_num} 行处理失败 ({e})，跳过")
                continue
    
    print(f"  ✓ 提取到 {len(texts)} 条聊天消息")
    return texts


def prepare_mlm_dataset(texts, tokenizer, max_length=128):
    """准备MLM训练数据集"""
    print("正在准备MLM数据集...")
    
    # 分词
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,  # DataCollator会处理padding
        return_special_tokens_mask=True
    )
    
    # 转换为Dataset格式
    dataset = Dataset.from_dict(tokenized)
    print(f"  ✓ 数据集准备完成：{len(dataset)} 个样本")
    
    return dataset


def domain_adaptive_pretrain(
    base_model_name,
    chat_texts,
    output_dir,
    num_epochs=3,
    batch_size=16,
    learning_rate=5e-5,
    mlm_probability=0.15,
    seed=42,
    max_length=128
):
    """执行领域自适应预训练"""
    
    set_seed(seed)
    
    print(f"\n{'='*70}")
    print(f"开始DAPT: {base_model_name}")
    print(f"{'='*70}")
    print(f"  基座模型: {base_model_name}")
    print(f"  训练样本数: {len(chat_texts)}")
    print(f"  训练轮数: {num_epochs}")
    print(f"  批次大小: {batch_size}")
    print(f"  学习率: {learning_rate}")
    print(f"  MLM概率: {mlm_probability}")
    print(f"  输出目录: {output_dir}")
    
    # 加载tokenizer和模型
    print("\n加载tokenizer和模型...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForMaskedLM.from_pretrained(base_model_name)
    print("  ✓ 模型加载完成")
    
    # 准备数据集
    mlm_dataset = prepare_mlm_dataset(chat_texts, tokenizer, max_length)
    
    # Data collator（自动mask tokens）
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability
    )
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=learning_rate,
        weight_decay=0.05,
        logging_steps=50,
        logging_dir=os.path.join(output_dir, 'logs'),
        seed=seed,
        data_seed=seed,
        report_to="none",  # 不使用wandb等
        disable_tqdm=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=mlm_dataset,
        data_collator=data_collator,
    )
    
    # 开始训练
    print("\n开始MLM预训练...")
    trainer.train()
    
    # 保存最终模型
    final_model_path = os.path.join(output_dir, 'final_model')
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    print(f"\n✓ DAPT完成！模型已保存到: {final_model_path}")
    
    return final_model_path


def main():
    parser = argparse.ArgumentParser(description='Domain-Adaptive Pretraining (DAPT)')
    parser.add_argument('--chat_file', default='live_chat.json', help='聊天数据JSON文件')
    parser.add_argument('--models', default='bert-base-cased,roberta-base,distilbert-base-cased', 
                       help='要预训练的模型（逗号分隔）')
    parser.add_argument('--output_dir', default='dapt_models', help='输出目录')
    parser.add_argument('--epochs', type=int, default=3, help='预训练轮数')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='学习率')
    parser.add_argument('--mlm_probability', type=float, default=0.15, help='MLM遮蔽概率')
    parser.add_argument('--max_length', type=int, default=128, help='最大序列长度')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.chat_file):
        print(f"❌ 错误: 找不到文件 {args.chat_file}")
        return
    
    # 提取聊天文本
    chat_texts = extract_chat_text(args.chat_file)
    
    if len(chat_texts) == 0:
        print("❌ 错误: 没有提取到任何聊天文本")
        return
    
    print(f"\n提取到的前5条样本:")
    for i, text in enumerate(chat_texts[:5], 1):
        print(f"  {i}. {text}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 解析模型列表
    model_list = [m.strip() for m in args.models.split(',')]
    
    # 对每个模型执行DAPT
    dapt_results = {}
    for model_name in model_list:
        model_output_dir = os.path.join(args.output_dir, model_name.replace('/', '_'))
        
        try:
            final_path = domain_adaptive_pretrain(
                base_model_name=model_name,
                chat_texts=chat_texts,
                output_dir=model_output_dir,
                num_epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                mlm_probability=args.mlm_probability,
                seed=args.seed,
                max_length=args.max_length
            )
            dapt_results[model_name] = final_path
            
        except Exception as e:
            print(f"\n❌ {model_name} DAPT失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 总结
    print(f"\n{'='*70}")
    print("DAPT完成总结")
    print(f"{'='*70}")
    
    for model_name, path in dapt_results.items():
        print(f"\n✓ {model_name}")
        print(f"  保存路径: {path}")
    
    print(f"\n下一步: 使用这些DAPT模型进行NER微调实验")
    print(f"  可在 domain_adaptation_experiment.py 中指定 --dapt_models_dir {args.output_dir}")


if __name__ == '__main__':
    main()
