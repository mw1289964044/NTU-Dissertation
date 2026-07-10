#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import re
from collections import defaultdict

# 读取三个字典
def load_dictionary(filepath):
    """读取字典文件，返回集合"""
    entities = set()
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                entity = line.strip()
                if entity:
                    entities.add(entity)
    except Exception as e:
        print(f"读取 {filepath} 失败: {e}")
    return entities

# 加载字典
print("正在加载字典...")
champions = load_dictionary('champions.txt')
players = load_dictionary('lck_players.txt')
teams = load_dictionary('lck_teams.txt')

print(f"加载完成: {len(champions)} 个英雄, {len(players)} 个选手, {len(teams)} 个战队")

# 从JSON聊天记录中提取文本消息
def extract_chat_messages(json_file):
    """从JSON文件中提取聊天消息"""
    messages = []
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line)
                    # 查找文本消息
                    if 'replayChatItemAction' in data:
                        actions = data['replayChatItemAction'].get('actions', [])
                        for action in actions:
                            if 'addChatItemAction' in action:
                                item = action['addChatItemAction'].get('item', {})
                                # 提取文本消息
                                if 'liveChatTextMessageRenderer' in item:
                                    msg_data = item['liveChatTextMessageRenderer']
                                    if 'message' in msg_data and 'runs' in msg_data['message']:
                                        text_parts = []
                                        for run in msg_data['message']['runs']:
                                            if 'text' in run:
                                                text_parts.append(run['text'])
                                        if text_parts:
                                            messages.append(''.join(text_parts))
                except json.JSONDecodeError:
                    continue
                except Exception as e:
                    continue
    except Exception as e:
        print(f"读取JSON文件失败: {e}")
    
    return messages

# 简单分词
def simple_tokenize(text):
    """简单分词：保留字母数字序列和标点符号"""
    # 使用正则表达式分词
    tokens = re.findall(r"[A-Za-z0-9']+|[^\w\s]", text)
    return [t for t in tokens if t.strip()]

# 检查句子是否含有实体
def has_entity(text, entities_list):
    """检查文本是否包含实体（大小写无关）"""
    text_lower = text.lower()
    for entity in entities_list:
        if entity.lower() in text_lower:
            return True
    return False

# 标注聊天消息为CoNLL格式
def annotate_chat_to_conll(messages, champions, players, teams):
    """将聊天消息标注为CoNLL格式"""
    conll_lines = []
    sentence_count = 0
    entity_count = defaultdict(int)
    
    # 创建字典映射（大小写无关）
    entity_maps = {
        'champion': {e.lower(): ('champion', e) for e in champions},
        'player': {e.lower(): ('player', e) for e in players},
        'team': {e.lower(): ('team', e) for e in teams}
    }
    
    for msg in messages:
        if not msg or len(msg) < 2:
            continue
        
        # 检查是否包含任何实体
        has_champ = has_entity(msg, champions)
        has_player = has_entity(msg, players)
        has_team = has_entity(msg, teams)
        
        if not (has_champ or has_player or has_team):
            continue
        
        # 分词
        tokens = simple_tokenize(msg)
        if not tokens:
            continue
        
        # 逐个为token标注标签（支持多词实体）
        labeled_tokens = []
        i = 0
        while i < len(tokens):
            found = False
            
            # 尝试匹配多词实体（从长到短）
            for length in range(min(3, len(tokens) - i), 0, -1):
                potential_entity = ' '.join(tokens[i:i+length]).lower()
                
                # 检查英雄
                if potential_entity in entity_maps['champion']:
                    entity_type, orig_entity = entity_maps['champion'][potential_entity]
                    for j in range(length):
                        if j == 0:
                            labeled_tokens.append((tokens[i+j], f'B-{entity_type}'))
                        else:
                            labeled_tokens.append((tokens[i+j], f'I-{entity_type}'))
                    entity_count['champion'] += 1
                    i += length
                    found = True
                    break
                
                # 检查选手
                if potential_entity in entity_maps['player']:
                    entity_type, orig_entity = entity_maps['player'][potential_entity]
                    for j in range(length):
                        if j == 0:
                            labeled_tokens.append((tokens[i+j], f'B-{entity_type}'))
                        else:
                            labeled_tokens.append((tokens[i+j], f'I-{entity_type}'))
                    entity_count['player'] += 1
                    i += length
                    found = True
                    break
                
                # 检查战队
                if potential_entity in entity_maps['team']:
                    entity_type, orig_entity = entity_maps['team'][potential_entity]
                    for j in range(length):
                        if j == 0:
                            labeled_tokens.append((tokens[i+j], f'B-{entity_type}'))
                        else:
                            labeled_tokens.append((tokens[i+j], f'I-{entity_type}'))
                    entity_count['team'] += 1
                    i += length
                    found = True
                    break
            
            if not found:
                labeled_tokens.append((tokens[i], 'O'))
                i += 1
        
        # 添加到CoNLL格式
        if labeled_tokens:
            for token, label in labeled_tokens:
                conll_lines.append(f"{token}\t{label}")
            conll_lines.append("")  # 空行表示句子结束
            sentence_count += 1
    
    return conll_lines, sentence_count, entity_count

# 主程序
print("读取聊天记录...")
messages = extract_chat_messages('live_chat.json')
print(f"提取了 {len(messages)} 条聊天消息")

if messages:
    print("标注实体...")
    conll_lines, sentence_count, entity_count = annotate_chat_to_conll(messages, champions, players, teams)
    
    print(f"包含实体的句子数: {sentence_count}")
    print(f"实体统计: {dict(entity_count)}")
    
    # 保存为CoNLL文件
    if conll_lines:
        output_file = 'live_chat_annotated.conll'
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(conll_lines))
        
        print(f"\n✓ 已保存到 {output_file}")
        print(f"共 {len(conll_lines)} 行")
        
        # 显示样本
        print("\n========== 样本输出 ==========")
        sample_lines = conll_lines[:30]
        for line in sample_lines:
            print(line)
    else:
        print("没有标注出任何包含实体的句子")
else:
    print("没有提取到任何消息")
