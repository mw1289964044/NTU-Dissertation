import re
import os
import glob

# ---------- 1. 加载实体词典 ----------
def load_dict(filepath, entity_type):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [(line.strip(), entity_type) for line in f if line.strip()]

champions = load_dict('champions.txt', 'champion')
players = load_dict('lck_players.txt', 'player')
teams = load_dict('lck_teams.txt', 'team')

# 合并并按长度降序排序（优先匹配长实体）
all_entities = sorted(champions + players + teams, key=lambda x: len(x[0]), reverse=True)

# ---------- 2. 解析 VTT 文件 ----------
def parse_vtt(filepath):
    """
    从 VTT 文件中提取纯文本字幕行。
    返回一个字符串列表，每个元素是一条字幕文本。
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 移除可能出现的 WEBVTT 头部和空行
    lines = content.strip().split('\n')
    
    # 跳过前两行（WEBVTT 和可能的空行），但更健壮的方式是按空行分割块
    blocks = content.strip().split('\n\n')
    
    subtitles = []
    for block in blocks:
        # 每个块的第一行可能是时间戳，之后的行是文本
        lines = block.split('\n')
        # 跳过空块
        if not lines:
            continue
        # 如果第一行包含 '-->'，则是时间行，文本从第二行开始
        if '-->' in lines[0]:
            text_lines = lines[1:]
        else:
            # 如果没有时间行，可能是纯文本块（不太可能，但做备用）
            text_lines = lines
        
        # 合并文本行，并清理可能的 HTML 标签（如 <i>、<c> 等）
        text = ' '.join(text_lines)
        # 移除所有 <...> 标签
        text = re.sub(r'<[^>]+>', '', text)
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text).strip()
        if text:
            subtitles.append(text)
    
    return subtitles

# ---------- 3. 简单分词函数 ----------
def tokenize_sentence(sentence):
    """将句子分割为 token 列表（按空格和标点分割）"""
    # 标点符号前加空格以便分割
    sentence = re.sub(r'([.,!?;:"\'()])', r' \1 ', sentence)
    tokens = sentence.split()
    return tokens

# ---------- 4. 实体匹配（支持多词实体） ----------
def match_entities_in_sentence(tokens):
    """
    对 tokens 列表进行实体匹配，返回 BIO 标签列表。
    使用最长匹配策略（按实体长度降序），确保多词实体正确标注。
    """
    # 先将所有 token 拼接为字符串（带空格）以便查找
    text = ' '.join(tokens)
    labels = ['O'] * len(tokens)
    
    # 构建一个 token 索引到位置的映射（便于将字符串位置映射回 token 索引）
    token_positions = []
    current_pos = 0
    for token in tokens:
        token_positions.append((current_pos, current_pos + len(token)))
        current_pos += len(token) + 1  # +1 空格
    
    # 对每个实体进行查找
    for entity, etype in all_entities:
        # 使用单词边界匹配，忽略大小写
        pattern = r'\b' + re.escape(entity) + r'\b'
        for match in re.finditer(pattern, text, re.IGNORECASE):
            start, end = match.span()
            # 找到覆盖的 token 索引
            token_indices = []
            for i, (t_start, t_end) in enumerate(token_positions):
                if t_start >= start and t_end <= end:
                    token_indices.append(i)
            if token_indices:
                # 第一个 token 标 B-，其余标 I-
                labels[token_indices[0]] = f'B-{etype}'
                for idx in token_indices[1:]:
                    labels[idx] = f'I-{etype}'
    return labels

# ---------- 5. 处理单个 VTT 文件 ----------
def process_vtt_file(vtt_path, output_conll):
    """处理一个 VTT 文件，生成 CoNLL 标注文件"""
    subtitles = parse_vtt(vtt_path)
    with open(output_conll, 'w', encoding='utf-8') as fout:
        for sent in subtitles:
            tokens = tokenize_sentence(sent)
            if len(tokens) < 2:  # 过滤过短句子
                continue
            labels = match_entities_in_sentence(tokens)
            for token, label in zip(tokens, labels):
                fout.write(f"{token}\t{label}\n")
            fout.write("\n")
    print(f"已生成 {output_conll}，包含 {len(subtitles)} 条字幕")

# ---------- 6. 批量处理文件夹内所有 VTT 文件 ----------
def batch_process_vtt(vtt_folder, output_folder):
    """处理 vtt_folder 下所有 .vtt 文件，每个生成一个对应的 .conll 文件保存到 output_folder"""
    os.makedirs(output_folder, exist_ok=True)
    vtt_files = glob.glob(os.path.join(vtt_folder, '*.vtt'))
    for vtt_file in vtt_files:
        base = os.path.basename(vtt_file)
        name = os.path.splitext(base)[0]
        out_file = os.path.join(output_folder, f"{name}.conll")
        print(f"处理 {vtt_file} ...")
        process_vtt_file(vtt_file, out_file)
    print("批量处理完成！")

if __name__ == "__main__":
    # 使用示例：
    # 1. 处理单个 VTT 文件
    # process_vtt_file("input.vtt", "output.conll")
    
    # 2. 批量处理文件夹下所有 VTT 文件
    batch_process_vtt("vtt_files", "vtt_conll_output")