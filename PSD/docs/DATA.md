# Data preparation

This document describes how to obtain every input artefact required to
reproduce the PSD experiments. There are two independent pipelines:

1. **LaMP user data** -- needed by the LoRA training scripts
   (`train_task_lora.py`, `train_oppu_lora.py`) and inference
   (`run_inference.py`).
2. **MLP-router training data** -- needed by `train_mlp_classifier.py`.

## 1. LaMP user data (LoRA pipeline)

We use the same processed LaMP split as the OPPU paper
(*Tan et al., EMNLP 2024*), so reproducibility is bit-for-bit identical
to that work.

### Download

The OPPU authors provide the pre-processed bundle on Google Drive:
<https://drive.google.com/file/d/1bJ3Rh_sqrw3suwwweFbra5CTV7GVjgxF/view?usp=sharing>.

```bash
# In the repo root:
mkdir -p data
# Download the zip via the link above (UI download or `gdown`).
unzip oppu_data.zip -d data/
```

### Expected layout

After unpacking, the `data/` directory should contain one folder per
task with the following four JSON files:

```
data/
├── citation/
│   ├── user_top_100_history.json   # 100 test users (history + held-out queries)
│   ├── user_others.json            # remaining users for task-LoRA training
│   ├── profile_user_100.json       # (optional) summarised profiles for test users
│   └── profile_user_others.json    # (optional) summarised profiles for train users
├── movie_tagging/
│   └── ...
├── news_categorize/
├── news_headline/
├── product_rating/
├── scholarly_title/
└── tweet_paraphrase/
```

`profile_*` files are only required when running with `--add_profile`.
They can be generated from scratch with `gen_profile.py` from the OPPU
repository if you want to refresh them.

The official LaMP benchmark (Salemi et al., 2023,
<https://github.com/LaMP-Benchmark/LaMP>) is the upstream source if you
prefer to start from raw data and build the splits yourself.

### Prompt templates

Place the OPPU-provided `prompt.json` under `prompt/prompt.json`. It
encodes the per-task prompt formats (input prompt, full prompt, OPPU
input / full prompts, retrieval-history templates).

## 2. MLP-router training data

The MLP router predicts the per-token relaxation coefficient
`lambda(k)` from the target model's hidden states. Training it
requires:

* a corpus of natural-language passages,
* a per-token binary score (0 = factual, 1 = personalised), and
* the corresponding hidden states from the target model.

### Step 1 -- prepare the source text

Concatenate one passage per line into a plain-text file:

```text
data/
├── fact_texts.txt        # one factual dialogue / passage per line
└── persona_texts.txt     # one personalised dialogue / passage per line
```

How these passages are constructed is task-dependent. We follow the
OPPU recipe: factual passages are sampled from generic-knowledge QA
corpora, personalised passages from the LaMP per-user histories.

### Step 2 -- extract hidden states

For each text file, run `extract_token_ht.py`:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/extract_token_ht.py \
    --input_file fact_texts.txt \
    --model_path /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --output_jsonl data/dialogs_fact.jsonl \
    --ht_dir data/hts_fact

CUDA_VISIBLE_DEVICES=0 python scripts/extract_token_ht.py \
    --input_file persona_texts.txt \
    --model_path /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --output_jsonl data/dialogs_persona.jsonl \
    --ht_dir data/hts_persona
```

This writes one `(seq_len, hidden_dim)` `.npy` file per passage and a
JSONL index. The model used here must be the same target model used at
PSD inference, otherwise the MLP will see a distribution mismatch.

### Step 3 -- attach per-token scores

Merge the two JSONL indices into a single training file by adding a
`score` field that is `0` for every position of factual examples and
`1` for every position of personalised examples. Move the `.npy` files
into a single directory (e.g. `data/hts/`) so a single `--ht_dir` covers
both:

```bash
mkdir -p data/hts
mv data/hts_fact/*.npy data/hts/
mv data/hts_persona/*.npy data/hts/

python - <<'PY'
import json
out = open("data/dialogs_with_scores_total_01_filtered.jsonl", "w")
for path, label in [("data/dialogs_fact.jsonl", 0),
                    ("data/dialogs_persona.jsonl", 1)]:
    for line in open(path):
        rec = json.loads(line)
        rec["score"] = [label] * len(rec["tokens"])
        out.write(json.dumps(rec) + "\n")
out.close()
PY
```

If you instead have token-level annotations (e.g. a span-level labelling
of which tokens inside a single passage are personalised), substitute
`[label] * len(rec["tokens"])` with the actual per-token vector. The
filename ``dialogs_with_scores_total_01_filtered.jsonl`` matches the
default expected by ``train_mlp_classifier.py``; rename or pass
``--jsonl_file`` accordingly.

### Step 4 -- train the router

```bash
python scripts/train_mlp_classifier.py \
    --jsonl_file data/dialogs_with_scores_total_01_filtered.jsonl \
    --ht_dir data/hts \
    --epochs 10 \
    --output_path mlp_classifier_fact_persona.pth
```

The script does an 80 / 20 stratification-free split with `seed=42`
(matching the original recipe), prints train / val loss and val F1
each epoch, and saves the best-F1 weights.

## Sanity checks

After data preparation, the following invariants should hold:

| File                                               | Expected count           |
|----------------------------------------------------|--------------------------|
| `data/<task>/user_top_100_history.json`            | 100 user records         |
| `data/<task>/user_others.json`                     | task-dependent (~hundreds) |
| `data/hts/ht_*.npy`                                | == `wc -l` of the JSONL  |
| `prompt/prompt.json` keys                          | 7 task names             |

A quick check from Python:

```python
import json
data = json.load(open("data/news_headline/user_top_100_history.json"))
assert len(data) == 100
assert "query" in data[0] and "profile" in data[0]
```
