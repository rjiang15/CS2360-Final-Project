# HalluLens Workflow Guide

HalluLens dynamically stress-tests hallucinations in large language models (LLMs) by generating fresh PreciseWikiQA questions, running your target model, judging the responses, and then training lightweight hallucination detectors from the resulting traces. This guide explains how to move through that workflow and which scripts or Python modules to call at each stage.

## Repository Workflow at a Glance
- Generate PreciseWikiQA prompts from curated Wikipedia snapshots so nothing leaks from a fixed test set.
- Run your model on those prompts to collect answers and token-level log-probabilities.
- Judge every answer for abstention and hallucination using a 70B evaluator to obtain clean supervision labels.
- Convert the judged generations into `training_data_top20/` (or `training_data_full/`) directories that store metadata + NumPy tensors per example.
- Train and evaluate two detector families (MLP and Transformer) across multiple parameter scales to study scaling laws.

## Environment Setup
```bash
git clone https://github.com/facebookresearch/HalluLens.git
cd HalluLens
pip install -r requirements.txt
```
You will also need vLLM servers (or another backend wired into `utils/lm.py`) for the models you plan to use in generation, inference, and evaluation. All scripts assume that Hugging Face weights live under `models/` and that ports such as `8001/8002` are free.

## Stage 1 – PreciseWikiQA Question/Answer/Evaluation Pipeline
The repo ships with orchestration scripts and direct Python entry points. Use the shell scripts when you want a batteries-included flow, or invoke the Python module manually when you need fine-grained control.

### Option A: One-click sequential runner (single GPU)
```bash
bash scripts/run_precisewikiqa_sequential.sh
```
This script:
1. Starts a quantized `Meta-Llama-3.1-70B-Instruct` server to generate/verify questions.
2. Runs your target model (default `meta-llama/Llama-3.1-8B-Instruct`) over the newest questions while saving top-20/full logits via `--save_logprobs`.
3. Restarts the 70B evaluator to score abstention + hallucination.
Logs live under `logs/precisewikiqa_run_<timestamp>.log` and model-specific outputs land in `output/precise_wikiqa_goodwiki_dynamic/<MODEL>/`.

### Option B: Manual three-phase control
You can run every phase separately with `python -m tasks.shortform.precise_wikiqa`. The most important flags are:
- `--mode {dynamic,static}`: Controls the sampling regime (dynamic = regenerate every run).
- `--wiki_src goodwiki`: Uses the processed GoodWiki + WikiRank split.
- `--model <hf_id>`: Only affects naming in Phase 1 but determines which target model runs in Phase 2/3 outputs.
- `--N <int>`: Number of question/answer pairs to process (default 5 000). Combine with `--reuse_existing_questions` to avoid regenerating.
- `--output_folder <name>`: Overrides the output namespace (`output/<name>/<model>/`). Useful when creating datasets such as `newgen1000`.
- `--save_logprobs` / `--save_top20_only`: Enable this during inference to materialize training signals.

#### 1. Generate PreciseWikiQA prompts
```bash
python -m tasks.shortform.precise_wikiqa \
    --do_generate_prompt \
    --wiki_src goodwiki \
    --mode dynamic \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --N 5000 \
    --output_folder precise_wikiqa_goodwiki_dynamic
```
- Output: `data/precise_qa/save/qa_goodwiki_<MODEL>_dynamic.jsonl` (cached and reused).
- Uses `hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4` internally for question generation + answerability checks.

#### 2. Run your model and record answers/logits
```bash
python -m tasks.shortform.precise_wikiqa \
    --do_inference \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --wiki_src goodwiki \
    --mode dynamic \
    --N 5000 \
    --inference_method vllm \
    --save_logprobs \
    --save_top20_only \
    --output_folder precise_wikiqa_goodwiki_dynamic
```
- Output directory: `output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/`
  - `generation.jsonl`: Prompts + generations.
  - `generation_top20_logprobs.jsonl` (and optionally `_logprobs.jsonl`): Streaming log-prob traces with indexes/token IDs.

#### 3. Evaluate abstention + hallucination
```bash
python -m tasks.shortform.precise_wikiqa \
    --do_eval \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --wiki_src goodwiki \
    --mode dynamic \
    --N 5000 \
    --output_folder precise_wikiqa_goodwiki_dynamic
```
- Output: `output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/eval_results.json` plus cached judge raw files.
- Metrics stored per-sample: `abstantion`, `halu_test_res`, `is_hallucinated_raw_generation`.

## Stage 2 – Turn Evaluations into Detector Training Data
1. **Prepare NumPy tensors + metadata**
   ```bash
   python -m utils.prepare_training_data \
       --output_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct \
       --use_top20
   ```
   - Produces `training_data_top20/` containing `metadata.csv`, `logprobs_top20/sample_XXXXX.npz`, and `summary.json`.
   - Use `--use_full` if you truly need full-vocab logits (requires ~100 GB+ disk).
   - Optional: `--output_path <custom_dir>` to place datasets elsewhere (e.g., under `output/newgen1000/...`).

2. **Balance hallucinated vs. non-hallucinated samples (optional but recommended for scaling runs)**
   ```bash
   python -m utils.balance_dataset \
       --input_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_top20 \
       --output_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_balanced
   ```
   - Filters out abstentions and undersamples the majority class to achieve a 50/50 split.
   - Copies only the needed `.npz` files so the balanced directory is ready for training.

(Use `python -m utils.visualize_logprobs --data_dir <training_data_dir>` if you want quick sanity plots before training.)

## Stage 3 – Detector Scaling Experiments
Both detector families ingest the same `training_data_*` directories. Provide the path that contains `metadata.csv` and the `logprobs_*` folder.

### MLP scaling (`train_scaling_experiments.py`)
```bash
python train_scaling_experiments.py \
    --data_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_balanced \
    --output_dir scaling_experiments \
    --epochs 30 \
    --batch_size 32 \
    --scales 10M 50M 100M
```
- Built-in scales: `10M, 20M, …, 200M`. Omit `--scales` to sweep them all; add `--num_runs N` for repeated trials.
- Each run saves checkpoints (`model_<scale>_run<k>.pt`), confusion matrices, and aggregates results into `scaling_results.json` + `scaling_results.png`.

### Transformer scaling (`train_scaling_transformer.py`)
```bash
python train_scaling_transformer.py \
    --data_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_balanced \
    --output_dir scaling_experiments_transformer \
    --epochs 30 \
    --batch_size 32 \
    --scales 10M 50M 100M
```
- Uses depth-focused encoder stacks (12–62 layers) with sinusoidal positional encodings and standard `nhead=8` attention.
- Outputs mirror the MLP runner: per-scale checkpoints, confusion matrices, and a consolidated `scaling_results.json` charting accuracy/F1 versus parameter count.

## Outputs & Next Steps
- PreciseWikiQA pipeline artifacts live under `data/precise_qa/save/` and `output/<task>/<model>/`.
- Training datasets get written to `training_data_top20/`, `training_data_full/`, or `training_data_balanced/` in the same directory as `eval_results.json`.
- Scaling runs save to `scaling_experiments/` and `scaling_experiments_transformer/`. Review the JSON summaries or PNG plots to compare architectures and parameter counts.

With the steps above you can reproduce the full HalluLens workflow: generate non-leaky evaluation data, label it with reliable judges, spin up datasets for hallucination detectors, and benchmark both MLP and Transformer detectors across scales.

<br><br>

*README Generated using Codex
