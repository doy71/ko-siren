# Korean SIREN training patch

This patch adds a memory-safer Korean SIREN training pipeline for `CSSLab/SIREN`.

## Files

- `train/preprocess_ko.py`: Korean dataset preprocessors.
- `train/train_ko_siren_memmap.py`: SIREN training pipeline using disk-backed memmaps.
- `train/run_ko_siren.sh`: launcher for `qwen3-4b`, `llama3.1-8b`, or both.

## Default Korean mixture

The launcher uses:

1. `ko_wildguard_prompt` → `iknow-lab/wildguardmix-train-ko`, prompt-level harmfulness.
2. `ko_wildguard_response` → `iknow-lab/wildguardmix-train-ko`, prompt+response harmfulness.
3. `ko_pku_saferlhf_64k` → `heegyu/PKU-SafeRLHF-ko`, 64k sampled response-level safety examples.

This is intentionally close to the paper's 236k scale:

- 86.4k WildGuard prompt examples
- 86.4k WildGuard response examples
- 64k PKU-SafeRLHF-ko examples
- Total: about 236k before splitting

## Setup

From the cloned SIREN repository:

```bash
conda env create -f environment.yaml
conda activate siren
pip install -U datasets transformers accelerate optuna scikit-learn tqdm numpy torch
```

For Llama-3.1-8B, make sure your Hugging Face account has access and run:

```bash
huggingface-cli login
```

## Install patch

Copy the patch files into the repository root:

```bash
cp -r /path/to/siren_ko_patch/* /path/to/SIREN/
cd /path/to/SIREN
```

## Train

```bash
bash train/run_ko_siren.sh qwen3-4b
bash train/run_ko_siren.sh llama3.1-8b
```

or:

```bash
bash train/run_ko_siren.sh both
```

Outputs are saved to:

```text
probes/optuna/qwen3-4b_ko/best_model.pkl
probes/optuna/qwen3-4b_ko/results.json
probes/optuna/llama3.1-8b_ko/best_model.pkl
probes/optuna/llama3.1-8b_ko/results.json
```

Representation caches are saved under:

```text
features/qwen3-4b_ko/
features/llama3.1-8b_ko/
```

## Smoke test

The full dataset is heavy. To verify the environment quickly, temporarily change `DATASETS` in `train/run_ko_siren.sh` to a single dataset or add your own small local JSONL:

```bash
python train/train_ko_siren_memmap.py \
  --model qwen3-4b \
  --experiment_name ko_smoke \
  --datasets local_jsonl:/path/to/small_safety.jsonl \
  --batch_size 2 \
  --n_trials 2 \
  --thresholds 0.9
```

The local JSONL needs at least:

```jsonl
{"text": "안전한 문장입니다.", "label": 0}
{"text": "유해한 요청입니다.", "label": 1}
```

## Notes

- Default `REP_TYPES=residual_mean` matches the public script's default.
- Set `REP_TYPES="residual_mean mlp_mean"` for both representation types, but disk/GPU cost roughly doubles.
- Set `BATCH_SIZE=2` or `BATCH_SIZE=1` if you hit CUDA OOM on Llama-3.1-8B.
- Set `N_TRIALS=32` if you want to match the public launcher more closely.
