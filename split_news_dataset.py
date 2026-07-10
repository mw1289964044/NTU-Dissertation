import os
import random

def read_conll(filepath):
    """读取CoNLL文件，返回句子列表（每个句子是一个字符串列表）"""
    sentences = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current = []
    for line in lines:
        line = line.rstrip()
        if line == '':
            if current:
                sentences.append(current)
                current = []
        else:
            current.append(line)
    if current:
        sentences.append(current)
    return sentences

def write_conll(sentences, outpath):
    """将句子列表写入CoNLL文件（句子间空行）"""
    with open(outpath, 'w', encoding='utf-8') as f:
        for sent in sentences:
            for line in sent:
                f.write(line + '\n')
            f.write('\n')

def split_news_data(input_file='filtered_labeled.conll', 
                    output_dir='新闻', 
                    train_ratio=0.8, 
                    seed=42):
    # 读取数据
    sentences = read_conll(input_file)
    total = len(sentences)
    print(f'总句子数：{total}')
    
    # 随机打乱
    random.seed(seed)
    random.shuffle(sentences)
    
    # 划分
    split = int(total * train_ratio)
    train_sents = sentences[:split]
    test_sents = sentences[split:]
    print(f'训练集句子数：{len(train_sents)}')
    print(f'测试集句子数：{len(test_sents)}')
    
    # 创建输出文件夹
    os.makedirs(output_dir, exist_ok=True)
    
    # 写入文件
    train_path = os.path.join(output_dir, 'train.conll')
    test_path = os.path.join(output_dir, 'test.conll')
    write_conll(train_sents, train_path)
    write_conll(test_sents, test_path)
    
    print(f'已保存至：{train_path} 和 {test_path}')

if __name__ == '__main__':
    split_news_data()