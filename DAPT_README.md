# Domain-Adaptive Pretraining (DAPT) 使用指南

## 概述

本实验实现了论文审稿人建议的Domain-Adaptive Pretraining (DAPT)方法作为更强的baseline。

**方法对比：**
- **Baseline**: 新闻数据预训练 → 少量弹幕数据微调NER
- **DAPT**: 新闻数据预训练 → **大量未标注弹幕数据MLM继续预训练** → 少量标注弹幕数据微调NER

**理论依据：** DAPT通过在目标领域的未标注数据上继续预训练，使模型语言表示更贴近弹幕风格（俚语、缩写、非正式表达等），从而在少样本NER微调时取得更好效果。

---

## 实验流程

### 第一步：领域自适应预训练（MLM）

在大量未标注弹幕数据上进行Masked Language Modeling预训练：

```bash
python dapt_pretraining.py \
    --chat_file live_chat.json \
    --models bert-base-cased,roberta-base,distilbert-base-cased \
    --output_dir dapt_models \
    --epochs 3 \
    --batch_size 16 \
    --learning_rate 5e-5 \
    --mlm_probability 0.15 \
    --seed 42
```

**参数说明：**
- `--chat_file`: 未标注的聊天/弹幕JSON文件（自动提取text）
- `--models`: 要预训练的基座模型（逗号分隔）
- `--output_dir`: DAPT模型保存目录
- `--epochs`: MLM预训练轮数（通常3-5轮）
- `--mlm_probability`: 遮蔽概率（标准为0.15）

**输出：**
- `dapt_models/bert-base-cased/final_model/`
- `dapt_models/roberta-base/final_model/`
- `dapt_models/distilbert-base-cased/final_model/`

### 第二步：Baseline实验（对照组）

使用**新闻预训练模型**微调NER：

```bash
python domain_adaptation_experiment.py \
    --method baseline \
    --pretrained_model_path results/exp_新闻+新闻
```

**输出目录：** `domain_adaptation_results_baseline/`

### 第三步：DAPT实验（实验组）

使用**DAPT模型**微调NER：

```bash
python domain_adaptation_experiment.py \
    --method dapt \
    --dapt_models_dir dapt_models
```

**输出目录：** `domain_adaptation_results_dapt/`

### 第四步：结果对比

对比两个输出目录中的 `learning_curve_results.csv` 和 `f1_model_comparison.png`：

- **Baseline**: 新闻领域 → 弹幕领域（跨域迁移）
- **DAPT**: 新闻领域 → 弹幕领域MLM → 弹幕领域NER（两阶段适应）

---

## 核心原理

### 1. DAPT优势

| 方面 | Baseline | DAPT |
|------|----------|------|
| 词汇适应 | 新闻词汇（正式） | 游戏/弹幕词汇（非正式） |
| 语言风格 | 完整句子 | 短句、缩写、表情符号 |
| 领域知识 | 新闻事件 | 游戏术语、选手昵称 |
| 数据利用 | 仅标注数据 | 标注+大量未标注数据 |

### 2. 实验设置

- **训练数据量级**: 50, 100, 150, 200, 250条标注样本
- **模型**: BERT, RoBERTa, DistilBERT
- **随机种子**: 42, 52, 62, 72, 82（计算均值±标准差）
- **评估指标**: 实体级F1（seqeval）

### 3. 预期结果

如果DAPT有效，应观察到：
1. **相同样本量下F1更高**（特别是在50-100样本时）
2. **收敛更快**（达到相同F1所需样本更少）
3. **低频实体识别更好**（受益于领域词表适应）

---

## 论文写作建议

### 方法章节

**3.X Domain-Adaptive Pretraining (DAPT)**

为缓解源域（新闻）与目标域（游戏直播弹幕）的分布差异，本文采用两阶段领域适应策略。第一阶段在大量未标注弹幕数据（N=25,897条）上进行Masked Language Modeling (MLM) 继续预训练，从通用预训练模型（BERT/RoBERTa/DistilBERT）初始化，通过掩码语言建模任务学习弹幕领域的词汇分布与语法结构。损失函数定义为：

$$\mathcal{L}_{\text{MLM}} = -\mathbb{E}_{x\sim D_{\text{chat}}} \sum_{i\in\mathcal{M}} \log P(x_i \mid x_{\setminus\mathcal{M}})$$

其中 $\mathcal{M}$ 为遮蔽概率 $p=0.15$ 的随机遮蔽位置集合。预训练参数为：批大小 16、学习率 $5\times10^{-5}$、训练 3 轮、最大序列长度 128。第二阶段在少量标注弹幕数据上微调NER任务，采用warm-start策略以提升少样本性能：从新闻域Baseline NER模型加载完整权重，仅将其encoder替换为DAPT预训练后的encoder，保留已学到的NER分类头，实现领域适应与任务先验知识的结合；微调参数为：训练 5 轮、学习率 $2\times10^{-5}$、批大小 16。该两阶段策略使模型在NER微调前已充分适应目标领域词汇与语法，在少样本场景中可显著提升性能。

### 实验章节

**4.X 领域适应方法对比实验**

为评估DAPT的有效性，我们对比Baseline和DAPT两种方法。使用手工标注的弹幕NER数据集（test_chat.conll），按 80/20 比例划分微调池和测试集（划分种子 2026）。从微调池中采样 5 个规模（50/100/150/200/250 条句子），每个规模重复 5 个随机种子（42/52/62/72/82），报告均值±95%置信区间。Baseline使用新闻预训练NER检查点（results/exp_新闻+新闻），直接在弹幕微调池上微调后于测试集评估；DAPT先在 25,897 条未标注弹幕上执行 MLM 预训练（参数同第 3.X 章），再采用 warm-start 策略加载Baseline NER头，替换encoder后进行相同的NER微调。两方法统一的微调配置为：5 轮训练、学习率 $2\times10^{-5}$、批大小 16、weight decay 0.01、最大序列长度 128。所有实验使用BERT-base、RoBERTa-base、DistilBERT-base 三个模型架构，报告实体级 F1 分数（通过 seqeval 计算）。预期DAPT在极少样本场景（50-100 条）中相比Baseline显示显著F1提升，证明MLM预训练有效缓解了源域-目标域分布差异。随着标注数据增加，两者差距逐步缩小（边际收益递减），于充足数据（250条）时趋于一致。

---

## 常见问题

### Q1: live_chat.json格式不对怎么办？
修改 `dapt_pretraining.py` 中的 `extract_chat_text()` 函数，适配你的数据格式。

### Q2: DAPT训练很慢？
- 减少 `--epochs`（3→2）
- 增加 `--batch_size`（如GPU允许）
- 只训练一个模型测试

### Q3: 想对比更多baseline？
可添加：
- **无预训练**: 从头训练（from scratch）
- **标准预训练**: 直接用 `bert-base-cased` 不经过新闻训练
- **全量微调**: 用全部标注数据（而非50-250采样）

### Q4: DAPT效果不明显？
可能原因：
1. 未标注数据量不够（<10k条）
2. 源域与目标域差异不大
3. MLM轮数太少（试试5-10轮）
4. 标注数据质量已经很好

---

## 引用相关工作

论文中应引用：

1. **Gururangan et al. (2020)** - "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks"  
   提出DAPT概念的原始论文

2. **Devlin et al. (2019)** - BERT原论文（MLM方法）

3. **Lee et al. (2020)** - BioBERT（领域适应在生物医学的应用案例）

---

## 代码结构

```
├── dapt_pretraining.py              # DAPT预训练脚本
├── domain_adaptation_experiment.py   # 改进后的实验脚本（支持baseline/dapt）
├── live_chat.json                    # 未标注弹幕数据
├── test_chat.conll                   # 标注弹幕数据（用于NER微调）
├── results/exp_新闻+新闻/             # Baseline起点（新闻预训练模型）
├── dapt_models/                      # DAPT输出（MLM继续预训练后的模型）
│   ├── bert-base-cased/final_model/
│   ├── roberta-base/final_model/
│   └── distilbert-base-cased/final_model/
├── domain_adaptation_results_baseline/  # Baseline实验结果
└── domain_adaptation_results_dapt/      # DAPT实验结果
```

---

## 作者
实现用于满足论文审稿人关于"添加更强适应baseline"的要求。
