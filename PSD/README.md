# Personalized Speculative Decoding

Research implementation of PSD for compatible draft and target vocabularies.
Run commands from the repository root. The archive contains source code and tests.
Model weights, personal adapters, user data, GPT annotations and experiment outputs are external inputs.

## Installation and tests

Use Python 3.10–3.12 and a PyTorch build for your hardware.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The CPU tests use a randomly initialized miniature Qwen3. The reference test environment uses PyTorch 2.7.1, Transformers 4.53.3 and PEFT 0.16.0.
For the LaMP directory layout see [data preparation](docs/DATA.md).

## Perception training

Prepare disjoint held-out users from LaMP-4, 5 and 7. Each JSONL record contains
`profile`, `query`, an optional exact model input `prompt`, and `adapter` pointing to that user's draft adapter.
Use the same task adapter for pair generation and the corresponding user training.
Run separately per task when task adapters differ. Use unique feature filenames across tasks.

```bash
python scripts/prepare_pairs.py --draft "$DRAFT" --target "$TARGET" --task_lora "$TASK_ADAPTER" --input_jsonl queries.jsonl --output_jsonl pairs.jsonl
python scripts/extract_token_ht.py --model_name "$TARGET" --input_jsonl labeled.jsonl --ht_dir features --output_jsonl projected.jsonl
python scripts/train_mlp_classifier.py --jsonl_file projected.jsonl --ht_dir features --output_path router.pt
```

For offline labels, add a numeric `score` array to each pair and save as labeled.jsonl.
The order follows `draft_ids` with one value in [0,1] per token. Keep the original token IDs.
For API annotation, install the optional `openai` package, set OPENAI_API_KEY, pass pairs.jsonl as input and add `--annotate`.
This sends the profile, query, both responses and token list to the configured API and can incur charges.
Only use authorized data. The annotation template implements the task in Appendix C.4.
The default annotator is gpt-4 at temperature zero. Availability depends on the account.
Feature extraction uses exclusive output files. Choose unused paths for each run.
Concatenate the projected JSONL files for the three tasks before training the shared head.

The prefix before each token supplies its final-layer feature. A CPU generator seeded from
the model type, hidden width and projection seed draws a Gaussian matrix with variance 1/2048.
Use the same projection seed and PyTorch version throughout. The default seed is 0.
Only the shared 2048 → 128 → 1 ReLU/sigmoid head is saved. Its checkpoint requires this exact architecture.
Training uses BCE, AdamW, learning rate 0.001, zero weight decay, batches of 256 tokens and five epochs.
The 90/10 split is by response. The lowest validation BCE selects the checkpoint.

## User training and decoding

Set DRAFT and TARGET to model directories or Hugging Face identifiers. The default device is CUDA.
Use DEVICE=cpu for small local checks.

```bash
bash scripts/run_full_pipeline.sh scholarly_title "$DRAFT" "$TARGET" router.pt
```

The pipeline trains a task adapter on user_others, merges it into the draft,
trains independent user adapters on profile histories and performs PSD inference.
Table S6 settings are rank 16, alpha 32, dropout 0.05, Q/K/V/O and gate/up/down,
three epochs, batch size 4, AdamW at 0.0002, cosine decay, 10% warmup, weight decay 0.01 and gradient clipping 1.
The default adapter paths use the model directory basename. Use separate checkpoint directories for distinct experiments.

```bash
python scripts/run_inference.py --task_name scholarly_title --model_name "$DRAFT" --target_model_path "$TARGET" --use_speculative --mlp_classifier_path router.pt
```

Inference discovers the task adapter under ckpt or accepts an explicit `--task_lora`.
The draft samples with T=0.3 and the target uses T=0.7 with top-p=0.95.
The verifier computes K=3 prefix scores in one batch.
For each score s, lambda = 0.2 + 0.8s. Acceptance is min(1, lambda + (1-lambda)p/q).
Rejection samples normalized positive p-q, with target fallback below 1e-9.
The entropy test uses the next distribution after the proposal. Only accepted proposals enter the EMA.
Warm-up is 16 accepted proposals, beta is 0.9 and gamma is 2.

| Option | Purpose |
|---|---|
| --static_lambda | Figure 4 fixed coefficient 0.6 |
| --static_lambda --lambda_value 0.1 | One point of the Figure 5 sweep |
| --no_user_lora | Unadapted draft with no task or user adapter |
| --no_entropy_gate | Distributional gate only |
| --save_lambda_log traces/run.json | Per-user and per-query token traces |
| --benchmark | One warm-up and five measured runs per prompt with seeds 0 through 4 |
| --no_cache | Recompute full prefixes |

The benchmark uses batch size one and a 128-token budget. Read the benchmark field separately from
ordinary prediction latency. The backend is Transformers, with KV rollback for compatible caches.
Sliding-window configurations use full prefixes. This package does not implement vLLM paged attention.
FLOPs reporting is a coarse forward-count estimate. Hardware timing and published scores require independent measurement.

## Evaluation

Use LaMP JSON files with task and golds fields. Each record has id and output.
P uses task golds. F uses unpersonalized target references and the predictions for those IDs.
Omit --f_predictions only when both lenses share the same predictions.
LaMP-3 requires parseable numeric predictions. Text overlap uses the included offline tokenizer.

```bash
python scripts/evaluate.py --task_name LaMP_5 --golds_json gold.json --preds_json predictions.json --f_references references.json --f_predictions f_predictions.json --output_file psd5.json
python scripts/composite.py manifest.json
```

Example manifest: `{"PSD":["psd5.json"],"OPPU":["oppu5.json"]}`.
List the same tasks per method. Include all methods and seven tasks for the full benchmark.
Normalization uses separate per-metric extrema, epsilon 1e-12, descending preference for MAE/RMSE,
and equal P/F weights. The comparison set determines the composite values.
