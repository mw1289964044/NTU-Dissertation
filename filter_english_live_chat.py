import json
import re

def is_english(text):
    """判断文本是否为英文（不含韩文、中文、日文）"""
    # 韩文范围
    korean_pattern = re.compile(r'[\uac00-\ud7af\u3130-\u318f]')
    # 中日韩统一表意文字及日文假名
    cjk_pattern = re.compile(r'[\u4e00-\u9fff\u3040-\u30ff]')
    if korean_pattern.search(text) or cjk_pattern.search(text):
        return False
    return True

def extract_text_from_item(item):
    """从单个聊天项（item）中提取消息文本"""
    # 普通文本消息
    if 'liveChatTextMessageRenderer' in item:
        renderer = item['liveChatTextMessageRenderer']
        if 'message' in renderer:
            msg = renderer['message']
            # 文本可能以 runs 数组或 simpleText 形式存在
            if 'runs' in msg:
                return ''.join([run.get('text', '') for run in msg['runs']]).strip()
            elif 'simpleText' in msg:
                return msg['simpleText'].strip()
    # 可扩展其他消息类型，例如付费消息
    # if 'liveChatPaidMessageRenderer' in item:
    #     ...
    return None

def process_chat_file(input_file, output_file):
    """逐行处理聊天文件，提取英文弹幕并保存"""
    messages = []
    line_count = 0
    extracted_count = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            line_count += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue  # 跳过无法解析的行

            # 提取弹幕文本
            if 'replayChatItemAction' in obj:
                actions = obj['replayChatItemAction'].get('actions', [])
                for act in actions:
                    add_action = act.get('addChatItemAction')
                    if add_action and 'item' in add_action:
                        text = extract_text_from_item(add_action['item'])
                        if text and is_english(text):
                            messages.append(text)
                            extracted_count += 1
                            break  # 一条消息只取一次

            # 可选：每1000行打印进度
            if line_num % 1000 == 0:
                print(f"已处理 {line_num} 行，提取 {extracted_count} 条英文弹幕")

    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        for msg in messages:
            f.write(msg + '\n')

    print(f"处理完成。总行数: {line_count}, 提取英文弹幕: {len(messages)} 条")
    print(f"结果已保存到 {output_file}")

if __name__ == '__main__':
    # 请根据实际文件名修改
    input_file = "T1 vs DK ｜ 2026 LCK CUP Playoffs [mjUEh3hI9IE].live_chat.json"
    output_file = "live_chat_english.txt"
    process_chat_file(input_file, output_file)