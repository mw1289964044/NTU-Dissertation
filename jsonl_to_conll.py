import json
import re
import sys

def tokenize_with_positions(text):
    """将文本分词为单词或标点，并记录每个 token 的起止位置"""
    tokens = []
    # 匹配单词（包括数字和下划线）或单个非空白标点
    for m in re.finditer(r'\w+|[^\w\s]', text):
        token = m.group()
        start = m.start()
        end = m.end()
        tokens.append((token, start, end))
    return tokens

def convert_doccano_jsonl_to_conll(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            text = data['text']
            entities = data.get('entities', [])

            # 分词
            tokens_with_pos = tokenize_with_positions(text)
            if not tokens_with_pos:
                continue

            # 初始化标签
            labels = ['O'] * len(tokens_with_pos)

            # 为每个实体分配 BIO 标签
            for ent in entities:
                label = ent['label']
                start = ent['start_offset']
                end = ent['end_offset']
                # 找出被实体覆盖的 token 索引
                token_indices = []
                for i, (_, t_start, t_end) in enumerate(tokens_with_pos):
                    if t_start >= start and t_end <= end:
                        token_indices.append(i)
                if token_indices:
                    # 第一个 token 用 B-，其余用 I-
                    labels[token_indices[0]] = f'B-{label}'
                    for i in token_indices[1:]:
                        labels[i] = f'I-{label}'
                else:
                    # 可能分词边界与实体不一致，给出警告（但通常不会）
                    print(f"警告：行 {line_num} 实体 '{text[start:end]}' 未匹配到任何 token")

            # 写入 CoNLL 格式
            for (token, _, _), label in zip(tokens_with_pos, labels):
                fout.write(f"{token}\t{label}\n")
            fout.write("\n")

    print(f"转换完成，已保存到 {output_file}")

if __name__ == '__main__':
    input_file = 'admin.jsonl'       # 默认输入文件名
    output_file = 'test_chat.conll'  # 默认输出文件名
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    convert_doccano_jsonl_to_conll(input_file, output_file)