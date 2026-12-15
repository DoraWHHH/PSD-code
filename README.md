# Personalized Speculative Decoding (PSD)

This repository contains the training and inference code for
*"Personalized Speculative Decoding for User-Adaptive Generation"*. PSD accelerates personalised LLM inference by drafting
tokens with a small per-user LoRA model and verifying them against a
much larger target model through two complementary gates: a
distributional gate (relaxed acceptance with a per-token coefficient
`lambda(k)`) and an entropy-spike logic gate (a hard veto on tokens
whose target-model entropy deviates sharply from a running mean).

## Repository layout

```
.
├── psd/                              # importable package
│   ├── classifier.py                 # frozen projection and relevance MLP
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
│   ├── prepare_pairs.py              # draft and target responses
│   ├── extract_token_ht.py           # extract target-model hidden states
│   ├── train_mlp_classifier.py       # train the personalisation relevance MLP
│   ├── composite.py                  # composite scores across methods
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
# Run from the repository root.
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This installs the `psd` package in editable mode and pulls all
dependencies from `requirements.txt`.

## Hardware requirements

Example Qwen3 configuration with approximate weight sizes:

| Role           | Model                                | Precision | Memory |
|----------------|--------------------------------------|-----------|--------|
| Draft model    | Qwen3-4B-Instruct-2507 + LoRA        | bf16      | ~10 GB |
| Target model   | Qwen3-30B-A3B-Instruct-2507          | bf16      | ~60 GB |
| MLP router     | 2048 → 128 → 1, excluding projection | fp32      | ~1 MB  |

Allow additional memory for the draft copy, frozen projection, activations and KV caches.

## Data

PSD uses the LaMP user splits processed by OPPU (EMNLP 2024).
See [docs/DATA.md](docs/DATA.md) for the download link and directory layout.
Prompt templates are included under `./prompt`.

## End-to-end pipeline

The pipeline proceeds in five stages.

### 1. Train the task-level LoRA

Fits a single LoRA adapter on the `user_others` split, capturing
generic task ability:

```bash
python scripts/train_task_lora.py \
    --task_name news_headline \
    --k 0 --batch_size 4 --max_epoch 3 --cut_off 2048 --skip_eval
```

Output: `./ckpt/<task>/k<k>-<task>-Qwen3-4B-Instruct-2507-task_LoRA_ckpt/`

### 2. Train one personal LoRA per user

Merges the task LoRA into the base model, then for every test user
fits a fresh personal adapter on their history:

```bash
python scripts/train_oppu_lora.py \
    --task_name news_headline \
    --k 0 --batch_size 4 --max_epoch 3 --skip_eval \
    --task_lora ./ckpt/news_headline/k0-news_headline-Qwen3-4B-Instruct-2507-task_LoRA_ckpt
```

Output (per user `i`): `./ckpt/<task>/k<k>-<task>-Qwen3-4B-Instruct-2507-OPPU_LoRA-<i>/`

### 3. Extract target-model hidden states

Use held-out users from LaMP-4, LaMP-5 and LaMP-7 for router training.
Each line of `data/queries.jsonl` contains `profile`, `query`, the user's
`adapter` path and optionally the exact input `prompt`. Run per task with
the corresponding task adapter and distinct output filenames.

```bash
python scripts/prepare_pairs.py \
    --draft ./models/Qwen/Qwen3-4B-Instruct-2507 \
    --target /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --task_lora ./ckpt/news_headline/k0-news_headline-Qwen3-4B-Instruct-2507-task_LoRA_ckpt \
    --input_jsonl data/queries.jsonl --output_jsonl data/pairs4.jsonl
```

For offline annotation, add a `score` array to each pair, with one soft
relevance score in [0, 1] per token in `draft_ids`, in order.
Alternatively, install `openai`, set `OPENAI_API_KEY` and add `--annotate`
below to send unlabelled examples, including profiles, to GPT-4 at
temperature 0. Use only authorised data. API charges may apply.

```bash
python scripts/extract_token_ht.py \
    --input_jsonl data/pairs4.jsonl \
    --model_name /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --output_jsonl data/projected4.jsonl --ht_dir data/hts
```

A frozen Gaussian projection maps each prefix's final hidden state to
2048 dimensions. Use the same projection seed at inference.

### 4. Train the personalisation relevance MLP

```bash
cat data/projected4.jsonl data/projected5.jsonl data/projected7.jsonl > data/projected.jsonl
python scripts/train_mlp_classifier.py \
    --jsonl_file data/projected.jsonl --ht_dir data/hts \
    --epochs 5 --batch_size 256 --output_path router.pt
```

### 5. Run PSD inference

```bash
python scripts/run_inference.py \
    --task_name news_headline \
    --use_speculative --lookahead_k 3 \
    --lambda_max 1.0 --lambda_min 0.2 \
    --entropy_gate_gamma 2.0 \
    --target_model_path /path/to/Qwen3-30B-A3B-Instruct-2507 \
    --mlp_classifier_path router.pt \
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

For F, pass `--f_references` with unpersonalised target outputs. Add
`--f_predictions` if the F queries differ from the P queries.
For composite scores, run `python scripts/composite.py manifest.json`
with a mapping from each method to its paired metric files, e.g.
`{"PSD":["psd4.json"],"OPPU":["oppu4.json"]}`.

Classification predictions are post-processed before scoring (e.g.
`"Option 2"`, `"2"` and `"[2]"` all collapse to `[2]` for LaMP_1; tag
synonyms like `"scifi"` collapse to `"sci-fi"` for LaMP_2M).
Unparseable LaMP_3 ratings raise an error.

## Decoding modes

| Mode                 | Flag                  | Description                          |
|----------------------|-----------------------|--------------------------------------|
| PSD (this paper)     | `--use_speculative`   | Dual-gated relaxed speculative decoding |
| OPPU baseline        | `--use_baseline_only` | Plain top-p / top-k sampling         |
| CoPE contrastive     | (default)             | Contrastive decoding base vs user LM |

## Algorithm overview

PSD verifies tokens drafted by a small personalised LM with a larger
target LM through two complementary gates:

1. **Distributional gate (paper Eqs. 3 and 7).** Each token has its own
   relaxation coefficient `lambda(k)` produced by the MLP. The
   acceptance probability is

   ```
   lambda(k) = lambda_min + (lambda_max - lambda_min) * s_k
   alpha = min(1, lambda(k) + (1 - lambda(k)) * p_target(t_k) / q_draft(t_k)).
   ```

2. **Logic-preserving entropy gate (Algorithm S1).** A token that
   has passed the distributional gate is still vetoed when the
   target entropy for the position after the candidate spikes after warm-up:

   ```
   1_logic(k) = 1[ H_k > H_bar_{k-1} + gamma * sigma_H ].
   ```

Only accepted proposals enter the running entropy statistics. On rejection,
sample from the normalised positive part of `p_target - q_draft` (Eq. 4).
If its mass is below `1e-9`, sample from the target distribution.
See `psd/generator.py`.

## Default hyperparameters

| Parameter                | Default | CLI flag                  |
|--------------------------|---------|---------------------------|
| Lookahead horizon `K`    | 3       | `--lookahead_k`           |
| `lambda_max` (personalised) | 1.0     | `--lambda_max`            |
| `lambda_min` (factual)   | 0.2     | `--lambda_min`            |
| Entropy-gate gamma       | 2.0     | `--entropy_gate_gamma`    |
| Entropy-gate beta        | 0.9     | `--entropy_gate_beta`     |
| Entropy-gate warmup      | 16 accepted proposals       | `--entropy_gate_warmup`   |
| MLP layer index          | -1 (last) | `--mlp_layer_idx`        |
| Draft temperature | 0.3 | `--temperature` |
| Target temperature | 0.7 | `--target_temperature` |
| Target top-p | 0.95 | `--target_top_p` |

LoRA training defaults (`psd/training/peft_setup.py`):

| Parameter        | Default |
|------------------|---------|
| LoRA rank        | 16      |
| LoRA alpha       | 32      |
| LoRA dropout     | 0.05    |
| Target modules   | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Learning rate    | 2e-4    |
| Schedule | Cosine |
| Batch size / epochs | 4 / 3 |
| Gradient clipping | 1.0 |
| Weight decay     | 1e-2    |
| Warmup ratio     | 0.1    |

MLP-router training defaults (`scripts/train_mlp_classifier.py`):

| Parameter        | Default |
|------------------|---------|
| Hidden dim       | 128     |
| Optimiser        | AdamW, lr 1e-3, weight decay 0 |
| Epochs           | 5 |
| Batch size       | 256 tokens |
| Train / val split | 90 / 10 by response, seed=0 |
| Loss             | Binary cross-entropy with soft labels |

## Ablation switches

| Flag                       | Effect                                                          |
|----------------------------|-----------------------------------------------------------------|
| `--static_lambda`          | Use 0.6 by default or set `--lambda_value`                     |
| `--no_logic_gate`          | Alias for `--no_entropy_gate`                      |
| `--no_entropy_gate`        | Disable the entropy-spike logic gate                            |
| `--no_user_lora`           | Use the base draft without task or user LoRA     |
| `--mlp_layer_idx INT`      | Pick a specific target hidden layer for MLP input (-1 = last)   |

## Logging and analysis

* `--save_lambda_log path/to/log.json` -- dumps a per-token JSON trace
  for each query, including the proposal's `lambda`, acceptance probability,
  running entropy mean and veto decision.
* `--benchmark` -- one warm-up and five timed PSD runs per query (seeds 0–4).
* `--measure_latency` -- per-query wall-clock and ms/token.
* `--estimate_flops` -- coarse FLOPs accounting for PSD vs target-only.

The latency and FLOPs summaries are also embedded in the prediction
JSON for downstream analysis.

## Backwards compatibility

Legacy aliases such as `--gamma_personal` for `--lambda_max` emit a `DeprecationWarning`; see `psd/cli.py` for the full mapping.

