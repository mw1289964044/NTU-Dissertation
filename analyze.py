import argparse
from collections import Counter, defaultdict


def normalize_entity(text):
    """统一大小写与空白，便于和词典做鲁棒匹配。"""
    return ' '.join(text.strip().lower().split())


def load_lexicon(filepath):
    """读取词典文件，每行一个词条。"""
    lexicon = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            term = line.strip()
            if term:
                lexicon.add(normalize_entity(term))
    return lexicon


def extract_entities_from_conll(filepath):
    """
    从CoNLL文件提取实体 mention。
    返回列表: [(entity_text, entity_type), ...]
    """
    mentions = []

    with open(filepath, 'r', encoding='utf-8') as f:
        tokens, tags = [], []

        def flush_sentence():
            if not tokens:
                return
            i = 0
            while i < len(tags):
                tag = tags[i]
                if tag.startswith('B-'):
                    etype = tag[2:].lower()
                    entity_tokens = [tokens[i]]
                    j = i + 1
                    while j < len(tags) and tags[j].startswith('I-') and tags[j][2:].lower() == etype:
                        entity_tokens.append(tokens[j])
                        j += 1
                    entity_text = ' '.join(entity_tokens)
                    mentions.append((entity_text, etype))
                    i = j
                else:
                    i += 1

        for raw_line in f:
            line = raw_line.strip()
            if not line:
                flush_sentence()
                tokens, tags = [], []
                continue

            parts = line.split('\t')
            if len(parts) != 2:
                parts = line.rsplit(maxsplit=1)
            if len(parts) == 2:
                token, tag = parts
                tokens.append(token)
                tags.append(tag)

        flush_sentence()

    return mentions


def read_conll_sentences(filepath):
    """
    读取CoNLL文件，返回句子列表。
    每个句子为 [(token, tag), ...]。
    """
    sentences = []
    with open(filepath, 'r', encoding='utf-8') as f:
        current = []
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if current:
                    sentences.append(current)
                    current = []
                continue

            parts = line.split('\t')
            if len(parts) != 2:
                parts = line.rsplit(maxsplit=1)
            if len(parts) == 2:
                token, tag = parts
                current.append((token, tag))

        if current:
            sentences.append(current)

    return sentences


def extract_entity_spans(tags):
    """
    从BIO标签序列中提取实体span。
    返回列表: [(start, end, ent_type)]，其中end为开区间。
    """
    spans = []
    i = 0
    n = len(tags)
    while i < n:
        tag = tags[i]
        if tag.startswith('B-'):
            ent_type = tag[2:]
            j = i + 1
            while j < n and tags[j].startswith('I-') and tags[j][2:] == ent_type:
                j += 1
            spans.append((i, j, ent_type))
            i = j
        else:
            i += 1
    return spans


def analyze_error_distribution(gold_conll, pred_conll):
    """
    逐实体对比预测与真实标签，将错误分为三类：
    1) 漏标：真实实体对应位置全部被预测为O
    2) 假阳：预测实体对应位置真实标签全部为O
    3) 类型错误：实体边界(start,end)一致但实体类型不同
    """
    gold_sentences = read_conll_sentences(gold_conll)
    pred_sentences = read_conll_sentences(pred_conll)

    if len(gold_sentences) != len(pred_sentences):
        raise ValueError(
            f"句子数量不一致: gold={len(gold_sentences)}, pred={len(pred_sentences)}"
        )

    missing_count = 0
    false_positive_count = 0
    type_error_count = 0
    correct_count = 0

    for sent_idx, (gold_sent, pred_sent) in enumerate(zip(gold_sentences, pred_sentences)):
        if len(gold_sent) != len(pred_sent):
            raise ValueError(
                f"第{sent_idx + 1}句长度不一致: gold={len(gold_sent)}, pred={len(pred_sent)}"
            )

        gold_tokens = [t for t, _ in gold_sent]
        pred_tokens = [t for t, _ in pred_sent]
        if gold_tokens != pred_tokens:
            raise ValueError(f"第{sent_idx + 1}句token序列不一致，无法逐实体对齐比较")

        gold_tags = [tag for _, tag in gold_sent]
        pred_tags = [tag for _, tag in pred_sent]

        gold_spans = extract_entity_spans(gold_tags)
        pred_spans = extract_entity_spans(pred_tags)

        gold_span_type = {(start, end): ent_type for start, end, ent_type in gold_spans}
        pred_span_type = {(start, end): ent_type for start, end, ent_type in pred_spans}

        common_keys = set(gold_span_type.keys()) & set(pred_span_type.keys())
        for key in common_keys:
            if gold_span_type[key] == pred_span_type[key]:
                correct_count += 1
            else:
                type_error_count += 1

        for start, end, _ in gold_spans:
            if (start, end) in pred_span_type:
                continue
            if all(pred_tags[pos] == 'O' for pos in range(start, end)):
                missing_count += 1

        for start, end, _ in pred_spans:
            if (start, end) in gold_span_type:
                continue
            if all(gold_tags[pos] == 'O' for pos in range(start, end)):
                false_positive_count += 1

    total_errors = missing_count + false_positive_count + type_error_count

    print("=== 错误类型分布（逐实体对比）===")
    print(f"真实标签文件: {gold_conll}")
    print(f"预测标签文件: {pred_conll}")
    print()
    print(f"正确实体数（边界+类型均正确）: {correct_count}")
    print(f"漏标数（真实实体 -> 预测O）: {missing_count}")
    print(f"假阳数（预测实体 -> 真实O）: {false_positive_count}")
    print(f"类型错误数（边界正确, 类型错误）: {type_error_count}")
    print(f"三类错误总数: {total_errors}")

    if total_errors:
        print(f"漏标占比: {missing_count / total_errors:.2%}")
        print(f"假阳占比: {false_positive_count / total_errors:.2%}")
        print(f"类型错误占比: {type_error_count / total_errors:.2%}")
    else:
        print("漏标占比: 0.00%")
        print("假阳占比: 0.00%")
        print("类型错误占比: 0.00%")
    print()


def iter_conll_tokens(filepath):
    """
    逐行读取CoNLL，返回 (token, tag) 序列。
    跳过空行与异常行。
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                parts = line.rsplit(maxsplit=1)
            if len(parts) == 2:
                token, tag = parts
                yield token, tag


def get_token_vocab_from_conll(filepath, lowercase=False):
    """从CoNLL文件中构建token词表（按token而非实体）。"""
    vocab = set()
    for token, _ in iter_conll_tokens(filepath):
        vocab.add(token.lower() if lowercase else token)
    return vocab


def analyze_oov_ratio_train_test(train_conll, test_conll, lowercase=False):
    """
    统计test相对train的未登录词（OOV）比例。
    输出两类指标：
    1) token出现次数级别 OOV率：test中有多少token出现属于OOV
    2) token类型级别 OOV率：test中有多少不同token类型属于OOV
    """
    train_vocab = get_token_vocab_from_conll(train_conll, lowercase=lowercase)

    test_total_token_count = 0
    test_oov_token_count = 0

    test_vocab = set()
    test_entity_vocab = set()
    test_entity_total_token_count = 0
    test_entity_oov_token_count = 0

    for token, tag in iter_conll_tokens(test_conll):
        processed_token = token.lower() if lowercase else token
        test_total_token_count += 1
        test_vocab.add(processed_token)

        is_oov = processed_token not in train_vocab
        if is_oov:
            test_oov_token_count += 1

        if tag != 'O':
            test_entity_total_token_count += 1
            test_entity_vocab.add(processed_token)
            if is_oov:
                test_entity_oov_token_count += 1

    oov_types = test_vocab - train_vocab
    entity_oov_types = test_entity_vocab - train_vocab

    token_oov_rate = (test_oov_token_count / test_total_token_count) if test_total_token_count else 0
    type_oov_rate = (len(oov_types) / len(test_vocab)) if test_vocab else 0

    entity_token_oov_rate = (
        (test_entity_oov_token_count / test_entity_total_token_count)
        if test_entity_total_token_count else 0
    )
    entity_type_oov_rate = (
        (len(entity_oov_types) / len(test_entity_vocab))
        if test_entity_vocab else 0
    )

    print("=== 训练-测试未登录词比例统计（train -> test）===")
    print(f"训练集文件: {train_conll}")
    print(f"测试集文件: {test_conll}")
    print(f"是否小写归一化: {lowercase}")
    print()

    print("[全体token]")
    print(f"训练词表大小: {len(train_vocab)}")
    print(f"测试token总出现次数: {test_total_token_count}")
    print(f"测试token类型数: {len(test_vocab)}")
    print(f"OOV token出现次数: {test_oov_token_count}")
    print(f"OOV token类型数: {len(oov_types)}")
    print(f"token出现次数级 OOV率: {token_oov_rate:.2%}")
    print(f"token类型级 OOV率: {type_oov_rate:.2%}")
    print()

    print("[实体token（tag != O）]")
    print(f"实体token总出现次数: {test_entity_total_token_count}")
    print(f"实体token类型数: {len(test_entity_vocab)}")
    print(f"实体OOV token出现次数: {test_entity_oov_token_count}")
    print(f"实体OOV token类型数: {len(entity_oov_types)}")
    print(f"实体token出现次数级 OOV率: {entity_token_oov_rate:.2%}")
    print(f"实体token类型级 OOV率: {entity_type_oov_rate:.2%}")
    print()


def analyze_oov_mentions(conll_file, champions_file, players_file, teams_file, top_k=30):
    """按实体类型统计未登录实体出现次数。"""
    lexicons = {
        'champion': load_lexicon(champions_file),
        'player': load_lexicon(players_file),
        'team': load_lexicon(teams_file),
    }

    mentions = extract_entities_from_conll(conll_file)

    per_type_total = Counter()
    per_type_oov = Counter()
    oov_term_counter = defaultdict(Counter)

    for entity_text, entity_type in mentions:
        if entity_type not in lexicons:
            continue

        per_type_total[entity_type] += 1
        norm = normalize_entity(entity_text)
        if norm not in lexicons[entity_type]:
            per_type_oov[entity_type] += 1
            oov_term_counter[entity_type][entity_text] += 1

    total_mentions = sum(per_type_total.values())
    total_oov_mentions = sum(per_type_oov.values())

    print("=== 未登录实体词出现次数统计（按词典）===")
    print(f"数据文件: {conll_file}")
    print(f"实体总出现次数(champion/player/team): {total_mentions}")
    print(f"未登录实体总出现次数: {total_oov_mentions}")
    print(f"总体未登录比例: {total_oov_mentions / total_mentions:.2%}" if total_mentions else "总体未登录比例: 0.00%")
    print()

    for etype in ['champion', 'player', 'team']:
        total = per_type_total[etype]
        oov = per_type_oov[etype]
        rate = (oov / total) if total else 0
        print(f"[{etype}] 总出现: {total}, 未登录出现: {oov}, 未登录比例: {rate:.2%}")

        if oov_term_counter[etype]:
            print(f"  Top {top_k} 未登录词:")
            for term, cnt in oov_term_counter[etype].most_common(top_k):
                print(f"    - {term}: {cnt}")
        else:
            print("  Top 未登录词: 无")
        print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='错误分析：未登录词比例、词典外实体、错误类型分布')
    parser.add_argument('--mode', choices=['train_test_oov', 'lexicon_oov', 'error_dist', 'all'], default='all',
                        help='分析模式：train_test_oov / lexicon_oov / error_dist / all(全跑)')
    parser.add_argument('--train_conll', default='train.conll', help='训练集CoNLL文件（用于构建词表）')
    parser.add_argument('--test_conll', default='live_chat.conll', help='测试集CoNLL文件（用于OOV统计）')
    parser.add_argument('--lowercase', action='store_true', help='统计train-test OOV时是否将token统一为小写')
    parser.add_argument('--conll', default='test_chat.conll', help='待分析的CoNLL文件（用于词典外实体统计）')
    parser.add_argument('--gold_conll', default='test.conll', help='真实标签CoNLL文件（用于错误类型分布）')
    parser.add_argument('--pred_conll', default='test_chat.conll', help='预测标签CoNLL文件（用于错误类型分布）')
    parser.add_argument('--champions', default='champions.txt', help='英雄词典文件')
    parser.add_argument('--players', default='lck_players.txt', help='选手词典文件')
    parser.add_argument('--teams', default='lck_teams.txt', help='战队词典文件')
    parser.add_argument('--top_k', type=int, default=30, help='每类展示未登录词Top K')
    args = parser.parse_args()

    if args.mode in ('train_test_oov', 'all'):
        analyze_oov_ratio_train_test(
            train_conll=args.train_conll,
            test_conll=args.test_conll,
            lowercase=args.lowercase,
        )

    if args.mode in ('lexicon_oov', 'all'):
        analyze_oov_mentions(
            conll_file=args.conll,
            champions_file=args.champions,
            players_file=args.players,
            teams_file=args.teams,
            top_k=args.top_k,
        )

    if args.mode in ('error_dist', 'all'):
        analyze_error_distribution(
            gold_conll=args.gold_conll,
            pred_conll=args.pred_conll,
        )