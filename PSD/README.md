# Personalised Speculative Decoding (PSD)

This repository contains the training and inference code for
*"Personalised Speculative Decoding via Dual-Gated Relaxed
Verification"*. PSD accelerates personalised LLM inference by drafting
tokens with a small per-user LoRA model and verifying them against a
much larger target model through two complementary gates: a
distributional gate (relaxed acceptance with a per-token coefficient
`lambda(k)`) and an entropy-spike logic gate (a hard veto on tokens
whose target-model entropy deviates sharply from a running mean).

## Repository layout

```
.
├── psd/                              # importable package
│   ├── classifier.py                 # MLPClassifier (factual vs personalised router)
│   ├── generator.py                  # RelaxedSpeculativeGenerator (PSD core)
│   ├── decoders.py                   # OPPU and CoPE baseline decoders
│   ├── prompting.py                  # extractors, build_prompt, BM25 helper
│   ├── sft_examples.py               # SFT-pair builders (task / OPPU)
│   ├── models.py                     # tokenizer / model / LoRA / MLP loaders
│   ├── data.py                       # JSON data and profile loaders
│   ├── logging_utils.py              # token-level logs, latency, FLOPs accounting
│   ├── cli.py                        # argparse + deprecated-alias resolver
│   └── training/
│       ├── peft_setup.py             # shared LoRA + TrainingArguments factories
│       ├── tokenization.py           # SFT prompt-token label-masking helpers
│       └── mlp_data.py               # HtScoreDataset and collate_fn
├── scripts/
│   ├── run_inference.py              # PSD / CoPE / OPPU inference
│   ├── train_task_lora.py            # task-level LoRA training (user_others)
│   ├── train_oppu_lora.py            # per-user OPPU LoRA training
│   ├── extract_token_ht.py           # extract target-model hidden states
│   ├── train_mlp_classifier.py       # train the factual / personalised router
│   ├── evaluate.py                   # LaMP-style metrics
│   └── run_full_pipeline.sh          # end-to-end convenience wrapper
├── docs/
│   └── DATA.md                       # detailed data preparation guide
├── utils.py                          # task-specific extractors + name2taskid
├── requirements.txt
├── setup.py
└── README.md
```

## Installation

```bash
git clone <this-repo> psd && cd psd
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This installs the `psd` package in editable mode and pulls all
dependencies from `requirements.txt`.

## Hardware requirements

PSD has been tested with the following models:

| Role           | Model                                | Precision | Memory |
|----------------|--------------------------------------|-----------|--------|
| Draft model    | Qwen3-4B-Instruct-2507 + LoRA        | bf16      | ~10 GB |
| Target model   | Qwen3-30B-A3B-Instruct-2507          | bf16      | ~60 GB |
| MLP router     | 2-layer MLP over hidden states       | bf16      | <1 MB  |

A single 80 GB A100 / H100 is sufficient for inference; LoRA training
fits comfortably on a 24 GB card. The `bitsandbytes` dependency is
optional and only used for low-bit quantisation.

## Data

PSD reuses the LaMP user splits processed by the OPPU paper
(EMNLP 2024). Download the bundle, unpack it under `./data`, and place
`prompt.json` under `./prompt`.  The MLP-router training data is built
from the target model's hidden states using
`scripts/extract_token_ht.py`. **See [`docs/DATA.md`](docs/DATA.md) for
the full step-by-step recipe**, including:

* exact OPPU Google Drive link for the LaMP processed bundle,
* expected layout under `data/<task>/`,
* the four-step pipeline that turns raw passages into MLP training data
  (`fact_texts.txt` -> hidden states -> scored JSONL -> `.pth` checkpoint).

## End-to-end pipeline

A full reproduction proceeds in five stages.

### 1. Train the task-level LoRA

Fits a single LoRA adapter on the `user_others` split, capturing
generic task ability:

```bash
python scripts/train_task_lora.py \
    --task_name product_rating \
    --k 0 --batch_size 16 --max_epoch 3 --cut_off 2048
```

Output: `./ckpt/<task>/k<k>-<task>-Qwen3-4B-Instruct-2507-task_LoRA_ckpt/`

### 2. Train one personal LoRA per user

Merges the task LoRA into the base model, then for every test user
fits a fresh personal adapter on their history:

```bash
python scripts/train_oppu_lora.py \
    --task_name movie_tagging \
    --k 1 --batch_size 16 --max_epoch 2 \
    --task_lora ./ckpt/movie_tagging/k1-movie_tagging-Qwen3-4B-Instruct-2507-task_LoRA_ckpt
```

Output (per user `i`): `./ckpt/<task>/k<k>-<task>-Qwen3-4B-Instruct-2507-OPPU_LoRA-<i>/`

### 3. Extract target-model hidden states

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/extract_token_ht.py \
    --input_file fact_texts.txt \
    --model_path /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --output_jsonl data/dialogs_fact.jsonl \
    --ht_dir data/hts_fact
```

Repeat for `persona_texts.txt`. See [`docs/DATA.md`](docs/DATA.md) for
how to merge the two passes and attach per-token scores.

### 4. Train the factual / personalised MLP router

```bash
python scripts/train_mlp_classifier.py \
    --jsonl_file data/dialogs_with_scores_total_01_filtered.jsonl \
    --ht_dir data/hts \
    --epochs 10 \
    --output_path mlp_classifier_fact_persona.pth
```

### 5. Run PSD inference

```bash
python scripts/run_inference.py \
    --task_name news_headline \
    --use_speculative --lookahead_k 4 \
    --lambda_max 10.0 --lambda_min 2.0 \
    --entropy_gate_gamma 2.0 \
    --target_model_path /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --mlp_classifier_path mlp_classifier_fact_persona.pth \
    --measure_latency --estimate_flops
```

A one-shot wrapper for stages 1, 2 and 5 (assuming the MLP is already
trained) is provided as `scripts/run_full_pipeline.sh`.

### Compute LaMP metrics

```bash
python scripts/evaluate.py \
    --golds_json ./data/news_headline/gold.json \
    --preds_json ./output/OPPU/output-Speculative-...json \
    --task_name LaMP_4 \
    --output_file ./output/OPPU/metrics_news_headline.json
```

`--task_name` takes a LaMP task id, **not** the friendly task name. Both
the gold and prediction JSON must carry a top-level `"task"` field that
matches `--task_name`; the evaluator's first action is a strict equality
check on those fields and it will refuse to score on a mismatch. This
mirrors the contract used by the OPPU evaluator.

| LaMP id   | Friendly name      | Metrics              |
|-----------|--------------------|----------------------|
| `LaMP_1`  | `citation`         | Accuracy + macro F1 over `{[1], [2]}` |
| `LaMP_2M` | `movie_tagging`    | Accuracy + macro F1 over 15 movie tags |
| `LaMP_2N` | `news_categorize`  | Accuracy + macro F1 over 15 HuffPost categories |
| `LaMP_3`  | `product_rating`   | MAE + RMSE on 1-5 ratings |
| `LaMP_4`  | `news_headline`    | ROUGE-1 + ROUGE-L (whitespace tokenisation) |
| `LaMP_5`  | `scholarly_title`  | ROUGE-1 + ROUGE-L (whitespace tokenisation) |
| `LaMP_7`  | `tweet_paraphrase` | ROUGE-1 + ROUGE-L (whitespace tokenisation) |

Classification predictions are post-processed before scoring (e.g.
`"Option 2"`, `"2"` and `"[2]"` all collapse to `[2]` for LaMP_1; tag
synonyms like `"scifi"` collapse to `"sci-fi"` for LaMP_2M).
Unparseable LaMP_3 ratings fall back to the rating endpoint (1 or 5)
closer to the gold value, matching the upstream behaviour.

## Decoding modes

| Mode                 | Flag                  | Description                          |
|----------------------|-----------------------|--------------------------------------|
| PSD (this paper)     | `--use_speculative`   | Dual-gated relaxed speculative decoding |
| OPPU baseline        | `--use_baseline_only` | Plain top-p / top-k sampling         |
| CoPE contrastive     | (default)             | Contrastive decoding base vs user LM |

## Algorithm overview

PSD verifies tokens drafted by a small personalised LM with a larger
target LM through two complementary gates:

1. **Distributional gate (paper Eq. 6 / 14).** Each token has its own
   relaxation coefficient `lambda(k)` produced by the MLP. The
   acceptance probability is

   ```
   alpha = min(1, lambda(k) * p_target(t_k) / q_draft(t_k)).
   ```

2. **Logic-preserving entropy gate (paper Eq. 8-10).** A token that
   has passed the distributional gate is still vetoed when the
   target-model entropy spikes:

   ```
   1_logic(k) = 1[ H_k > H_bar_{k-1} + gamma * sigma_H ].
   ```

A token is finally emitted only if Gate (1) accepts it AND Gate (2)
does not fire. See `psd/generator.py` for the implementation, with
inline references back to the paper equations.

## Default hyperparameters

The defaults below match the values used to produce the main-table
results in the paper. Override any of them on the command line.

| Parameter                | Default | CLI flag                  |
|--------------------------|---------|---------------------------|
| Lookahead horizon `K`    | 4       | `--lookahead_k`           |
| `lambda_max` (personalised) | 10.0    | `--lambda_max`            |
| `lambda_min` (factual)   | 2.0     | `--lambda_min`            |
| Confidence fast-path     | 1.0 (off) | `--confidence_threshold` |
| Entropy-gate gamma       | 2.0     | `--entropy_gate_gamma`    |
| Entropy-gate beta        | 0.9     | `--entropy_gate_beta`     |
| Entropy-gate warmup      | 4       | `--entropy_gate_warmup`   |
| MLP layer index          | -1 (last) | `--mlp_layer_idx`        |
| Decoding temperature     | 0.1     | `--temperature`           |
| top-p / top-k            | 0.9 / 10 | (fixed in `generator.py`) |

LoRA training defaults (`psd/training/peft_setup.py`):

| Parameter        | Default |
|------------------|---------|
| LoRA rank        | 8       |
| LoRA alpha       | 8       |
| LoRA dropout     | 0.05    |
| Target modules   | `q_proj, k_proj, v_proj, o_proj` |
| Learning rate    | 1e-4    |
| Weight decay     | 1e-2    |
| Warmup ratio     | 0.1    |

MLP-router training defaults (`scripts/train_mlp_classifier.py`):

| Parameter        | Default |
|------------------|---------|
| Hidden dim       | 128     |
| Optimiser        | Adam, lr 5e-4 |
| Epochs           | 10      |
| Train / val split | 80 / 20, seed=42 |
| Class weighting  | inverse class-frequency |

## Ablation switches

| Flag                       | Effect                                                          |
|----------------------------|-----------------------------------------------------------------|
| `--static_lambda`          | Disable the MLP, use a single static lambda                     |
| `--no_logic_gate`          | Disable the confidence-threshold fast-path                      |
| `--no_entropy_gate`        | Disable the entropy-spike logic gate                            |
| `--no_user_lora`           | Use base + task LoRA as draft (no per-user personalisation)     |
| `--mlp_layer_idx INT`      | Pick a specific target hidden layer for MLP input (-1 = last)   |

## Logging and analysis

* `--save_lambda_log path/to/log.json` -- dumps a per-token JSON trace
  for every user, including draft / target probabilities, the chosen
  `lambda`, MLP class, the running `H_bar`, and whether the entropy
  gate fired.
* `--measure_latency` -- per-query wall-clock and ms/token.
* `--estimate_flops` -- coarse FLOPs accounting for PSD vs target-only.

The latency and FLOPs summaries are also embedded in the prediction
JSON for downstream analysis.

## Backwards compatibility

Argument names were refactored to match the paper notation
(`gamma_personal` -> `lambda_max`, etc.). The old flags still work and
emit a `DeprecationWarning`; see `psd/cli.py` for the full mapping.

## Citation

If you use this code, please cite both PSD and the underlying OPPU
paper, whose data splits we reuse:

```bibtex
@inproceedings{psd2025,
  title  = {Personalised Speculative Decoding via Dual-Gated Relaxed Verification},
  author = {Anonymous},
  year   = {2025},
  note   = {Placeholder; replace with the final venue and author list.}
}

@article{tan2024democratizing,
  title   = {Democratizing Large Language Models via Personalized Parameter-Efficient Fine-tuning},
  author  = {Tan, Zhaoxuan and Zeng, Qingkai and Tian, Yijun and Liu, Zheyuan and Yin, Bing and Jiang, Meng},
  journal = {arXiv preprint arXiv:2402.04401},
  year    = {2024}
}

@article{salemi2024lamp,
  title   = {LaMP: When Large Language Models Meet Personalization},
  author  = {Salemi, Alireza and Mysore, Sheshera and Bendersky, Michael and Zamani, Hamed},
  journal = {arXiv preprint arXiv:2304.11406},
  year    = {2023}
}
```

## License

Apache-2.0.
