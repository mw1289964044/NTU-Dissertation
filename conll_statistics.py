import sys
from collections import Counter

def read_conll_sentences(filepath):
    """读取CoNLL文件，返回句子列表，每个句子是 (token, label) 的列表"""
    sentences = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current = []
    for line in lines:
        line = line.rstrip()
        if not line:
            if current:
                sentences.append(current)
                current = []
        else:
            parts = line.split()
            if len(parts) >= 2:
                current.append((parts[0], parts[1]))
    if current:
        sentences.append(current)
    return sentences

def count_entity_mentions(sentences):
    """
    统计每个句子的实体mention数（按类别）。
    返回 entity_mention_counter (按类别统计) 和 total_mentions。
    """
    counter = Counter()
    total = 0
    for sent in sentences:
        i = 0
        n = len(sent)
        while i < n:
            token, label = sent[i]
            if label.startswith('B-'):
                ent_type = label[2:]
                # 寻找后续的 I-xx
                j = i + 1
                while j < n and sent[j][1].startswith('I-') and sent[j][1][2:] == ent_type:
                    j += 1
                # 一个实体结束
                counter[ent_type] += 1
                total += 1
                i = j
            else:
                i += 1
    return counter, total

def print_stats(filepath):
    sentences = read_conll_sentences(filepath)
    num_sentences = len(sentences)
    num_tokens = sum(len(sent) for sent in sentences)
    entity_counter, total_entities = count_entity_mentions(sentences)

    print(f"文件: {filepath}")
    print(f"句子数: {num_sentences}")
    print(f"总token数: {num_tokens}")
    print("各实体类型mention数:")
    if entity_counter:
        for ent_type, count in sorted(entity_counter.items()):
            print(f"  {ent_type}: {count}")
    else:
        print("  无实体")
    print(f"总实体mention数: {total_entities}")
    print("-" * 50)

if __name__ == "__main__":
    files = ["train.conll", "en.conll"]
    for f in files:
        try:
            print_stats(f)
        except FileNotFoundError:
            print(f"文件 {f} 不存在，请检查路径。")
        print()