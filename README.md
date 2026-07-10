# Dissertation Workspace

This repository contains the code, intermediate data, and thesis materials used for a dissertation on esports live-chat named entity recognition.

The project focuses on building and evaluating NER pipelines for news, live chat, and subtitle-style text, and on comparing a standard baseline with domain-adaptive pretraining (DAPT).

## Project Scope

- Data collection and preprocessing for news and live-chat sources
- CoNLL conversion and annotation utilities
- NER training, evaluation, and error analysis scripts
- Domain-adaptive pretraining experiments for unlabeled chat data
- Result comparison, appendix generation, and thesis support material

## Repository Layout

- [train.py](train.py): train and evaluate a single experiment folder
- [test.py](test.py): evaluate a trained model on a test CoNLL file
- [dapt_pretraining.py](dapt_pretraining.py): MLM-based DAPT pretraining
- [domain_adaptation_experiment.py](domain_adaptation_experiment.py): baseline versus DAPT learning-curve experiments
- [compare_results.py](compare_results.py): compare and summarize baseline and DAPT results
- [analyze.py](analyze.py): error analysis, OOV analysis, and entity-level diagnostics
- [generate_appendix_hparams.py](generate_appendix_hparams.py): generate appendix tables for LaTeX
- [scrape_lol_lexicons.py](scrape_lol_lexicons.py): scrape champion, player, and team name lists
- [parse_local_lexicons.py](parse_local_lexicons.py): extract local team and player lists from saved HTML pages
- [conll_statistics.py](conll_statistics.py): summarize token and entity statistics for CoNLL files
- [jsonl_to_conll.py](jsonl_to_conll.py): convert Doccano-style JSONL annotations to CoNLL
- [sample_live_chat.py](sample_live_chat.py): sample live-chat text for manual annotation
- [filter_english_live_chat.py](filter_english_live_chat.py): extract English live-chat messages from JSON
- [annotate_sample_entities.py](annotate_sample_entities.py): lexicon-based annotation for sample chat text
- [annotate_news_entities.py](annotate_news_entities.py): annotate news HTML content with entity labels
- [annotate_subtitle_entities.py](annotate_subtitle_entities.py): annotate VTT subtitle files with entity labels
- [annotate_live_chat_entities.py](annotate_live_chat_entities.py): annotate live-chat JSON data with entity labels
- [split_live_chat_dataset.py](split_live_chat_dataset.py): split chat CoNLL data into train and test sets
- [split_news_dataset.py](split_news_dataset.py): split news CoNLL data into train and test sets
- [DAPT_README.md](DAPT_README.md): detailed DAPT workflow notes
- [DAPT_Paper_Section.md](DAPT_Paper_Section.md): draft dissertation section text
- [appendixB.txt](appendixB.txt): appendix material

## Environment

Recommended setup:

- Python 3.10 or newer
- A GPU is helpful for training and DAPT, but not strictly required for inspection or data preparation

Suggested packages:

- `torch`
- `transformers`
- `datasets`
- `seqeval`
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `beautifulsoup4`
- `lxml`
- `requests`

Install example:

```bash
pip install torch transformers datasets seqeval numpy pandas scikit-learn matplotlib seaborn beautifulsoup4 lxml requests
```

## Reproducing the Main Workflow

### 1. Prepare or convert data

```bash
python scrape_lol_lexicons.py
python filter_english_live_chat.py
python jsonl_to_conll.py admin.jsonl test_chat.conll
python split_news_dataset.py
python split_live_chat_dataset.py
```

### 2. Prepare DAPT models

```bash
python dapt_pretraining.py --chat_file live_chat.json --models bert-base-cased,roberta-base,distilbert-base-cased --output_dir dapt_models
```

### 3. Run the baseline experiment

```bash
python domain_adaptation_experiment.py --method baseline --pretrained_model_path results/exp_新闻+新闻
```

### 4. Run the DAPT experiment

```bash
python domain_adaptation_experiment.py --method dapt --dapt_models_dir dapt_models
```

### 5. Compare the results

```bash
python compare_results.py
```

## Data and Outputs

The repository includes both source scripts and some intermediate artifacts created during experimentation. Large generated outputs are excluded through `.gitignore`.

Typical source or reference files include:

- Dictionary files such as [champions.txt](champions.txt), [lck_players.txt](lck_players.txt), and [lck_teams.txt](lck_teams.txt)
- Example and training data in CoNLL or JSON format
- Thesis figures, tables, and appendix drafts

Typical generated outputs that should not be committed are experiment result folders, model checkpoints, archive files, and local editor settings.

## Notes

- Keep the repository encoded in UTF-8 because several filenames are in Chinese.
- If you want a cleaner public release later, consider keeping only the source scripts, small dictionary files, representative samples, and documentation.
- The detailed DAPT rationale and background are documented in [DAPT_README.md](DAPT_README.md).
