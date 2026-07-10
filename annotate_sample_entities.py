import re

# 读取词典文件
def load_dict(filepath, entity_type):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [(line.strip(), entity_type) for line in f if line.strip()]

# 加载三个词典
champions = load_dict('champions.txt', 'champion')
players = load_dict('lck_players.txt', 'player')
teams = load_dict('lck_teams.txt', 'team')

# 合并并按实体长度降序排序（优先匹配长实体，如 "Lee Sin" 优先于 "Lee"）
all_entities = sorted(champions + players + teams, key=lambda x: len(x[0]), reverse=True)

# 处理样本文件
input_file = 'live_chat_sample.txt'
output_file = 'live_chat_sample_annotated.txt'

with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
    for line_num, line in enumerate(fin, 1):
        line = line.rstrip('\n')
        if not line:
            fout.write('\n')
            continue
        
        # 用于存储该行匹配到的实体（去重）
        matches = set()
        text = line
        
        # 遍历所有实体（已按长度降序）
        for entity, etype in all_entities:
            # 使用单词边界匹配，忽略大小写
            pattern = r'\b' + re.escape(entity) + r'\b'
            if re.search(pattern, text, re.IGNORECASE):
                matches.add(f"{etype}-{entity}")  # 自动去重
        
        # 如果有匹配，追加注释
        if matches:
            annotation = ' | ' + ', '.join(sorted(matches))
        else:
            annotation = ''
        
        fout.write(line + annotation + '\n')
        
        # 可选：每处理100行打印进度
        if line_num % 100 == 0:
            print(f"已处理 {line_num} 行")

print(f"处理完成，结果已保存至 {output_file}")