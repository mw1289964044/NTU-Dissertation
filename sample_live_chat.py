import random

# 读取所有弹幕
with open('live_chat_english.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 如果不足300行则全部使用，否则随机抽取300行
sample_size = min(300, len(lines))
sample = random.sample(lines, sample_size)

# 保存样本
with open('live_chat_sample.txt', 'w', encoding='utf-8') as f:
    f.writelines(sample)

print(f"已从 {len(lines)} 条弹幕中随机抽取 {sample_size} 条，保存到 live_chat_sample.txt")