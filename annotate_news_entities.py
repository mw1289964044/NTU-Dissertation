import os
import re
from bs4 import BeautifulSoup
from collections import defaultdict

# ---------- 1. 加载词典 ----------
def load_entities(filepath, entity_type):
    """
    加载词典文件，每行一个实体名。
    返回：
        entity_map: {小写实体名: 类型}
        grouped_by_len: {单词数: [实体名列表]} （按字符串长度降序排列，用于最长匹配）
    """
    entity_map = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            name = line.strip()
            if name:
                lower_name = name.lower()
                entity_map[lower_name] = entity_type

    # 按单词数分组，每组内按字符串长度降序排列（保证最长匹配优先）
    grouped = defaultdict(list)
    for name in entity_map:
        words = name.split()
        grouped[len(words)].append(name)
    for k in grouped:
        grouped[k].sort(key=lambda x: -len(x))  # 长度长的在前
    return entity_map, grouped

# ---------- 2. 从HTML提取纯文本 ----------
def extract_text_from_html(html_path):
    """使用BeautifulSoup提取HTML中的纯文本，并压缩空白"""
    with open(html_path, 'r', encoding='utf-8') as f:
        soup = BeautifulSoup(f, 'html.parser')
        # 移除脚本和样式
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator=' ', strip=True)
        # 将连续的空白替换为单个空格
        text = re.sub(r'\s+', ' ', text)
        return text

# ---------- 3. 分句 ----------
def split_sentences(text):
    """简单按 .!? 后跟空格分割（适用于英文新闻）"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

# ---------- 4. 判断句子是否包含实体 ----------
def contains_entity(sentence, entity_map):
    """忽略大小写，子串匹配，只要包含任一实体即返回True"""
    lower_sent = sentence.lower()
    for ent in entity_map:
        if ent in lower_sent:
            return True
    return False

# ---------- 5. 分词 ----------
def tokenize(sentence):
    """
    英文分词，保留单词（包括缩写如 don't）和标点符号。
    正则解释：
        \w+(?:'\w+)?  匹配单词，可带 't 等
        |[^\w\s]      匹配单个非单词非空格字符（标点）
    """
    return re.findall(r"\w+(?:'\w+)?|[^\w\s]", sentence)

# ---------- 6. BIO标注（最长匹配）----------
def annotate_sentence(tokens, entity_map, grouped_by_len):
    """
    对单个句子的token列表进行BIO标注。
    返回标签列表，与tokens一一对应。
    """
    labels = ['O'] * len(tokens)
    i = 0
    while i < len(tokens):
        matched = False
        # 从长到短尝试匹配
        for length in sorted(grouped_by_len.keys(), reverse=True):
            if i + length > len(tokens):
                continue
            # 将连续token拼接成字符串（小写）
            candidate = ' '.join(tokens[i:i+length]).lower()
            if candidate in entity_map:
                entity_type = entity_map[candidate]
                labels[i] = f'B-{entity_type}'
                for j in range(i+1, i+length):
                    labels[j] = f'I-{entity_type}'
                i += length
                matched = True
                break
        if not matched:
            i += 1
    return labels

# ---------- 7. 主流程 ----------
def main(news_dir, entity_files, output_file):
    # 加载所有实体
    all_entity_map = {}
    all_grouped = defaultdict(list)

    for fpath, etype in entity_files:
        emap, egroups = load_entities(fpath, etype)
        all_entity_map.update(emap)
        for length, names in egroups.items():
            all_grouped[length].extend(names)

    # 对每个分组的实体列表按长度降序排序
    for length in all_grouped:
        all_grouped[length].sort(key=lambda x: -len(x))

    print(f"加载实体总数: {len(all_entity_map)}")

    # 遍历所有html文件
    all_filtered_sentences = []  # 存放过滤后的句子（纯文本）
    for i in range(1, 51):
        filename = f"{i}.htm"
        filepath = os.path.join(news_dir, filename)
        if not os.path.exists(filepath):
            print(f"警告: {filepath} 不存在，跳过")
            continue

        # 提取文本
        try:
            text = extract_text_from_html(filepath)
        except Exception as e:
            print(f"解析 {filepath} 出错: {e}")
            continue

        # 分句
        sentences = split_sentences(text)
        print(f"{filename}: {len(sentences)} 个句子")

        # 过滤并保存
        for sent in sentences:
            if contains_entity(sent, all_entity_map):
                all_filtered_sentences.append(sent)

    print(f"过滤后共 {len(all_filtered_sentences)} 个包含实体的句子")

    # 对每个句子进行标注，写入CoNLL文件
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for sent in all_filtered_sentences:
            tokens = tokenize(sent)
            if not tokens:
                continue
            labels = annotate_sentence(tokens, all_entity_map, all_grouped)
            for token, label in zip(tokens, labels):
                f_out.write(f"{token} {label}\n")
            f_out.write("\n")  # 句子间空行

    print(f"标注完成，结果已保存至 {output_file}")

# ---------- 8. 运行参数 ----------
if __name__ == "__main__":
    news_dir = "news"  # 存放 1.htm ~ 20.htm 的文件夹
    entity_files = [
        ("champions.txt", "champion"),
        ("lck_players.txt", "player"),
        ("lck_teams.txt", "team")
    ]
    output_file = "filtered_labeled.conll"
    main(news_dir, entity_files, output_file)