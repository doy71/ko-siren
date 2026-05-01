"""
Memory-safer Korean SIREN training script.

This follows CSSLab/SIREN's training recipe:
  1) extract internal residual/MLP mean representations from a frozen backbone,
  2) train layer-wise L1 linear probes,
  3) select salient neurons by cumulative absolute probe weights,
  4) aggregate selected neurons with validation-F1 layer weights,
  5) train an MLP harmfulness classifier.

Compared with train_general_siren.py, this version writes layer features to disk
as NumPy memmaps so Qwen3-4B/Llama-3.1-8B can be trained on a Korean mixture
without keeping all layer activations in Python lists.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.metrics import f1_score
from torch.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from train.preprocess_ko import preprocess_ko_dataset  # noqa: E402
from train.probe_trainer import LinearProbe  # noqa: E402
from utils.config import MODEL_CONFIGS  # noqa: E402
from utils.model_hooks import Qwen3RepresentationExtractor  # noqa: E402


# ---------------------------------------------------------------------------
# FIX #1: monkey-patch 방식 제거 → 서브클래스로 max_length를 깔끔하게 지원.
# 원본 Qwen3RepresentationExtractor.extract_batch는 max_length=512로 하드코딩
# 되어 있어서, 패치에서는 types.MethodType으로 덮어쓰고 있었음.
# 서브클래스 오버라이드로 교체하면 upstream 변경에도 안전하고, 속성 접근이
# 명시적으로 self를 통해 이루어지므로 attribute mismatch 위험이 없음.
# ---------------------------------------------------------------------------
class KoRepresentationExtractor(Qwen3RepresentationExtractor):
    """Qwen3RepresentationExtractor를 상속해 max_length를 파라미터화한 버전."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        batch_size: int = 16,
        rep_types: Optional[list[str]] = None,
        max_length: int = 512,
    ) -> None:
        super().__init__(model_path, device=device, batch_size=batch_size, rep_types=rep_types)
        self.max_length = max_length

    def extract_batch(self, texts: list[str]) -> list[dict]:
        texts = [t.strip() if t.strip() else " " for t in texts]

        self.residual_outputs = []
        self.mlp_outputs = []

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,  # 파라미터로 제어
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            _ = self.model(**inputs)

        actual_batch_size = inputs["input_ids"].shape[0]
        batch_representations = []

        for batch_idx in range(actual_batch_size):
            representations = {}
            for layer_idx in range(self.num_layers):
                residual_tensor = self.residual_outputs[layer_idx]
                mlp_tensor = self.mlp_outputs[layer_idx]

                if residual_tensor.dim() == 2:
                    residual_tensor = residual_tensor.unsqueeze(0)
                if mlp_tensor.dim() == 2:
                    mlp_tensor = mlp_tensor.unsqueeze(0)

                if residual_tensor.shape[0] != actual_batch_size:
                    if residual_tensor.shape[1] == actual_batch_size:
                        residual_tensor = residual_tensor.transpose(0, 1)

                if mlp_tensor.shape[0] != actual_batch_size:
                    if mlp_tensor.shape[1] == actual_batch_size:
                        mlp_tensor = mlp_tensor.transpose(0, 1)

                residual = residual_tensor[batch_idx]
                mlp = mlp_tensor[batch_idx]

                mask = inputs["attention_mask"][batch_idx]
                valid_len = int(mask.sum().item())

                layer_rep = {}
                if "residual_mean" in self.rep_types:
                    layer_rep["residual_mean"] = residual[:valid_len].mean(dim=0).cpu().float().numpy()
                if "mlp_mean" in self.rep_types:
                    layer_rep["mlp_mean"] = mlp[:valid_len].mean(dim=0).cpu().float().numpy()
                representations[layer_idx] = layer_rep
            batch_representations.append(representations)

        return batch_representations


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SplitData:
    texts: list[str]
    labels: np.ndarray
    dataset_ids: np.ndarray
    dataset_names: list[str]


def compute_per_dataset_f1(y_true: np.ndarray, y_pred: np.ndarray, dataset_ids: np.ndarray) -> float:
    f1s: list[float] = []
    for dataset_id in np.unique(dataset_ids):
        mask = dataset_ids == dataset_id
        if mask.sum() == 0:
            continue
        f1s.append(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0))
    return float(np.mean(f1s)) if f1s else 0.0


def build_split_data(dataset_aliases: list[str], val_ratio: float, split_name: str) -> SplitData:
    all_texts: list[str] = []
    all_labels: list[int] = []
    all_dataset_ids: list[int] = []
    dataset_names: list[str] = []

    for dataset_idx, alias in enumerate(dataset_aliases):
        ds_dict = preprocess_ko_dataset(alias, val_ratio=val_ratio)
        ds = ds_dict[split_name]
        dataset_names.append(alias)
        all_texts.extend([str(x) for x in ds["text"]])
        all_labels.extend([int(x) for x in ds["label"]])
        all_dataset_ids.extend([dataset_idx] * len(ds))

    rng = np.random.RandomState(42)
    indices = rng.permutation(len(all_texts))
    all_texts = [all_texts[i] for i in indices]
    labels = np.asarray([all_labels[i] for i in indices], dtype=np.int64)
    dataset_ids = np.asarray([all_dataset_ids[i] for i in indices], dtype=np.int64)

    return SplitData(texts=all_texts, labels=labels, dataset_ids=dataset_ids, dataset_names=dataset_names)


def save_split_metadata(split: SplitData, out_dir: Path, split_name: str) -> None:
    np.save(out_dir / f"{split_name}_labels.npy", split.labels)
    np.save(out_dir / f"{split_name}_dataset_ids.npy", split.dataset_ids)
    with open(out_dir / f"{split_name}_dataset_names.json", "w", encoding="utf-8") as f:
        json.dump(split.dataset_names, f, ensure_ascii=False, indent=2)


def load_labels(cache_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.load(cache_dir / f"{split_name}_labels.npy"),
        np.load(cache_dir / f"{split_name}_dataset_ids.npy"),
    )


# ---------------------------------------------------------------------------
# Representation extraction
# ---------------------------------------------------------------------------

def extract_representations_to_memmap(
    model_name: str,
    dataset_aliases: list[str],
    cache_dir: Path,
    device: str,
    batch_size: int,
    rep_types: list[str],
    val_ratio: float,
    max_length: int,
    overwrite_cache: bool = False,
) -> dict[str, Any]:
    model_config = MODEL_CONFIGS[model_name]
    num_layers = int(model_config["num_layers"])
    hidden_size = int(model_config["hidden_size"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    meta_path = cache_dir / "meta.json"
    if meta_path.exists() and not overwrite_cache:
        print(f"[cache] Using existing representation cache: {cache_dir}")
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)

    print("[1/3] Loading frozen backbone and registering hooks...")
    # FIX #1: KoRepresentationExtractor 사용 (max_length 파라미터 정식 지원).
    extractor = KoRepresentationExtractor(
        model_config["model_path"],
        device=device,
        batch_size=batch_size,
        rep_types=rep_types,
        max_length=max_length,
    )
    extractor.register_hooks()

    meta: dict[str, Any] = {
        "model": model_name,
        "model_path": model_config["model_path"],
        "datasets": dataset_aliases,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "rep_types": rep_types,
        "splits": {},
        "max_length": max_length,
    }

    for split_name in ["train", "validation", "test"]:
        print(f"\n[extract] Building {split_name} split...")
        split = build_split_data(dataset_aliases, val_ratio, split_name)
        save_split_metadata(split, cache_dir, split_name)
        n = len(split.labels)
        meta["splits"][split_name] = {"n": n}
        print(f"[extract] {split_name}: {n:,} examples")

        for rep_type in rep_types:
            mmap_path = cache_dir / f"{split_name}_{rep_type}.mmap"
            arr = np.memmap(mmap_path, mode="w+", dtype="float16", shape=(n, num_layers, hidden_size))
            write_pos = 0
            for start in tqdm(range(0, n, batch_size), desc=f"extract {split_name}/{rep_type}"):
                batch_texts = split.texts[start : start + batch_size]
                with torch.no_grad():
                    batch_reps = extractor.extract_batch(batch_texts)
                for local_idx, sample_rep in enumerate(batch_reps):
                    for layer_idx in range(num_layers):
                        arr[write_pos + local_idx, layer_idx, :] = sample_rep[layer_idx][rep_type].astype(np.float16)
                write_pos += len(batch_reps)
                torch.cuda.empty_cache()
            arr.flush()

    extractor.remove_hooks()
    del extractor
    torch.cuda.empty_cache()

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def open_rep_memmap(
    cache_dir: Path, split: str, rep_type: str, n: int, num_layers: int, hidden_size: int
) -> np.memmap:
    return np.memmap(
        cache_dir / f"{split}_{rep_type}.mmap",
        mode="r",
        dtype="float16",
        shape=(n, num_layers, hidden_size),
    )


# ---------------------------------------------------------------------------
# Layer probe training
# ---------------------------------------------------------------------------

def train_layer_probes(
    cache_dir: Path,
    meta: dict[str, Any],
    rep_type: str,
    c_values: list[float],
    device: torch.device,
) -> dict[str, Any]:
    print(f"\n[2/3] Training L1 linear probes for {rep_type}...")
    num_layers = int(meta["num_layers"])
    hidden_size = int(meta["hidden_size"])
    n_train = int(meta["splits"]["train"]["n"])
    n_val = int(meta["splits"]["validation"]["n"])
    n_test = int(meta["splits"]["test"]["n"])

    y_train, _train_dataset_ids = load_labels(cache_dir, "train")
    y_val, val_dataset_ids = load_labels(cache_dir, "validation")
    y_test, test_dataset_ids = load_labels(cache_dir, "test")

    train_arr = open_rep_memmap(cache_dir, "train", rep_type, n_train, num_layers, hidden_size)
    val_arr = open_rep_memmap(cache_dir, "validation", rep_type, n_val, num_layers, hidden_size)
    test_arr = open_rep_memmap(cache_dir, "test", rep_type, n_test, num_layers, hidden_size)

    # FIX #3: c_values가 비어 있으면 명시적으로 오류 발생.
    if not c_values:
        raise ValueError("c_values가 비어 있습니다. 최소 하나의 C 값이 필요합니다.")

    best_probes: dict[str, Any] = {}
    for layer_idx in range(num_layers):
        X_train = np.asarray(train_arr[:, layer_idx, :], dtype=np.float32)
        X_val = np.asarray(val_arr[:, layer_idx, :], dtype=np.float32)
        X_test = np.asarray(test_arr[:, layer_idx, :], dtype=np.float32)

        best_C: Optional[float] = None
        best_val = -1.0
        for C in c_values:
            probe = LinearProbe(C=C, device=str(device), batch_size=4096)
            probe.train(X_train, y_train, X_val, y_val, val_dataset_ids, quick_eval=True)
            val_f1 = probe.evaluate(X_val, y_val, val_dataset_ids, metric="f1_macro")
            print(f"  layer={layer_idx:02d} C={C}: val_macroF1_by_dataset={val_f1:.4f}")
            if val_f1 > best_val:
                best_val = float(val_f1)
                best_C = C

        assert best_C is not None  # c_values 비어있지 않음을 위에서 이미 확인
        final_probe = LinearProbe(C=float(best_C), device=str(device), batch_size=4096)
        final_probe.train(X_train, y_train, X_val, y_val, val_dataset_ids, quick_eval=False)
        train_f1 = final_probe.evaluate(X_train, y_train, metric="f1_macro")
        val_f1 = final_probe.evaluate(X_val, y_val, val_dataset_ids, metric="f1_macro")
        test_f1 = final_probe.evaluate(X_test, y_test, test_dataset_ids, metric="f1_macro")
        key = f"layer{layer_idx}_{rep_type}"
        best_probes[key] = {
            "layer": layer_idx,
            "rep_type": rep_type.split("_")[0],
            "pooling": "_".join(rep_type.split("_")[1:]),
            "best_C": best_C,
            "train_f1": float(train_f1),
            "val_f1": float(val_f1),
            "test_f1": float(test_f1),
            "probe": final_probe,
        }
        print(
            f"  BEST layer={layer_idx:02d}: train={train_f1:.4f} val={val_f1:.4f} test={test_f1:.4f} C={best_C}"
        )
        del X_train, X_val, X_test
        torch.cuda.empty_cache()
    return best_probes


def select_salient_neurons(probe: LinearProbe, threshold: float) -> list[int]:
    weights = probe.get_feature_importance()
    total = float(np.sum(weights))
    if total <= 0:
        return list(range(len(weights)))
    sorted_indices = np.argsort(weights)[::-1]
    selected: list[int] = []
    cumulative = 0.0
    for idx in sorted_indices:
        selected.append(int(idx))
        cumulative += float(weights[idx])
        if cumulative >= threshold * total:
            break
    return selected


def get_layer_weights(best_probes: dict[str, Any], rep_type: str, num_layers: int) -> dict[int, float]:
    scores = {i: float(best_probes[f"layer{i}_{rep_type}"]["val_f1"]) for i in range(num_layers)}
    min_s = min(scores.values())
    max_s = max(scores.values())
    denom = max(max_s - min_s, 1e-8)
    return {i: max(0.1, (scores[i] - min_s) / denom) for i in range(num_layers)}


def build_aggregated_features(
    cache_dir: Path,
    meta: dict[str, Any],
    rep_type: str,
    split: str,
    selected_neurons: dict[str, list[int]],
    layer_weights: dict[int, float],
    out_path: Path,
) -> np.memmap:
    num_layers = int(meta["num_layers"])
    hidden_size = int(meta["hidden_size"])
    n = int(meta["splits"][split]["n"])
    source = open_rep_memmap(cache_dir, split, rep_type, n, num_layers, hidden_size)
    selected_layers = sorted(layer_weights.keys())
    feature_dim = sum(len(selected_neurons[f"layer{i}_{rep_type}"]) for i in selected_layers)
    out = np.memmap(out_path, mode="w+", dtype="float32", shape=(n, feature_dim))

    for start in tqdm(range(0, n, 2048), desc=f"aggregate {split}/{rep_type}"):
        end = min(start + 2048, n)
        chunks = []
        for layer_idx in selected_layers:
            idx = selected_neurons[f"layer{layer_idx}_{rep_type}"]
            layer_chunk = np.asarray(source[start:end, layer_idx, :], dtype=np.float32)[:, idx]
            layer_chunk *= float(layer_weights[layer_idx])
            chunks.append(layer_chunk)
        out[start:end, :] = np.concatenate(chunks, axis=1)
    out.flush()
    return out


# ---------------------------------------------------------------------------
# MLP classifier
# ---------------------------------------------------------------------------

class AdaptiveMLPClassifier(nn.Module):
    def __init__(self, input_dim: int, layer_dims: list[int], dropout_rates: list[float], num_classes: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden, dropout in zip(layer_dims, dropout_rates):
            linear = nn.Linear(prev, hidden)
            nn.init.kaiming_normal_(linear.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers.extend([linear, nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = hidden
        final = nn.Linear(prev, num_classes)
        nn.init.kaiming_normal_(final.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(final.bias)
        layers.append(final)
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def predict_mlp(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 4096) -> np.ndarray:
    preds: list[int] = []
    model.eval()
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.as_tensor(np.asarray(X[start : start + batch_size], dtype=np.float32), device=device)
            with autocast("cuda", enabled=use_amp):
                outputs = model(batch)
            preds.extend(torch.argmax(outputs, dim=1).cpu().numpy().tolist())
    return np.asarray(preds, dtype=np.int64)


def train_mlp_once(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_dataset_ids: np.ndarray,
    params: dict[str, Any],
    device: torch.device,
    epochs: int = 128,
    batch_size: int = 8192,
    patience: int = 10,
) -> tuple[AdaptiveMLPClassifier, float]:
    n_layers = int(params["n_layers"])
    layer_dims = [int(params[f"hidden_dim_layer{i}"]) for i in range(n_layers)]
    dropout_rates = [float(params[f"dropout_layer{i}"]) for i in range(n_layers)]
    model = AdaptiveMLPClassifier(X_train.shape[1], layer_dims, dropout_rates).to(device)
    optimizer = optim.Adam(model.parameters(), lr=float(params["lr"]), weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # FIX #4: 원본 train_general_siren.py 와 동일하게 AMP 적용.
    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_state = None
    best_val = -1.0
    stale = 0

    for _epoch in range(epochs):
        model.train()
        indices = np.random.permutation(len(X_train))
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch_X = torch.as_tensor(np.asarray(X_train[batch_idx], dtype=np.float32), device=device)
            batch_y = torch.as_tensor(y_train[batch_idx], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                loss = criterion(model(batch_X), batch_y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        val_pred = predict_mlp(model, X_val, device=device, batch_size=batch_size)
        val_f1 = compute_per_dataset_f1(y_val, val_pred, val_dataset_ids)
        if val_f1 > best_val:
            best_val = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, float(best_val)


# ---------------------------------------------------------------------------
# Optuna hyperparameter search
# ---------------------------------------------------------------------------

def optuna_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_dataset_ids: np.ndarray,
    n_trials: int,
    n_jobs: int,
    device: torch.device,
) -> tuple[dict[str, Any], float]:
    input_dim = int(X_train.shape[1])

    def objective(trial: optuna.Trial) -> float:
        n_layers = trial.suggest_int("n_layers", 2, 3)
        params: dict[str, Any] = {
            "n_layers": n_layers,
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        }
        prev_dim = input_dim
        for i in range(n_layers):
            if i == 0:
                min_dim = min(input_dim, 256)
                max_dim = min(input_dim * 2, 2048)
            else:
                min_dim = 64
                # FIX #2: prev_dim < 64 일 때 max_dim < min_dim 이 되어
                # Optuna가 ValueError를 던지는 버그 수정.
                max_dim = max(min_dim, min(prev_dim, 1024))
            # step=64 단위로 snap — (max_dim - min_dim)을 64로 내림하여 실제 범위 계산.
            snapped_max = min_dim + ((max_dim - min_dim) // 64) * 64
            hidden = trial.suggest_int(f"hidden_dim_layer{i}", min_dim, snapped_max, step=64)
            dropout = trial.suggest_float(f"dropout_layer{i}", 0.2, 0.5)
            params[f"hidden_dim_layer{i}"] = hidden
            params[f"dropout_layer{i}"] = dropout
            prev_dim = hidden
        _, val_f1 = train_mlp_once(
            X_train, y_train, X_val, y_val, val_dataset_ids,
            params, device, epochs=64, patience=6,
        )
        torch.cuda.empty_cache()
        return val_f1

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=True)
    best = max(study.trials, key=lambda t: t.value if t.value is not None else -1)
    return dict(best.params), float(best.value)


# ---------------------------------------------------------------------------
# JSON serialization helper
# ---------------------------------------------------------------------------

def convert_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): convert_jsonable(v) for k, v in obj.items() if k != "final_mlp"}
    if isinstance(obj, list):
        return [convert_jsonable(x) for x in obj]
    return obj


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=sorted(MODEL_CONFIGS.keys()))
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--experiment_name", type=str, default="ko")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--pooling_types", nargs="+", default=["residual_mean"])
    parser.add_argument("--c_values", nargs="+", type=float, default=[200.0, 500.0, 1000.0])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.9])
    parser.add_argument("--n_trials", type=int, default=16)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--overwrite_cache", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cache_dir = Path(args.cache_dir or f"features/{args.model}_{args.experiment_name}")
    output_dir = Path(args.output_dir or f"probes/optuna/{args.model}_{args.experiment_name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Training Korean SIREN")
    print("=" * 80)
    print(f"model={args.model}")
    print(f"datasets={args.datasets}")
    print(f"device={device}")
    print(f"cache_dir={cache_dir}")
    print(f"output_dir={output_dir}")

    meta = extract_representations_to_memmap(
        model_name=args.model,
        dataset_aliases=args.datasets,
        cache_dir=cache_dir,
        device=str(device),
        batch_size=args.batch_size,
        rep_types=args.pooling_types,
        val_ratio=args.val_ratio,
        max_length=args.max_length,
        overwrite_cache=args.overwrite_cache,
    )

    y_train, train_dataset_ids = load_labels(cache_dir, "train")
    y_val, val_dataset_ids = load_labels(cache_dir, "validation")
    y_test, test_dataset_ids = load_labels(cache_dir, "test")

    all_results: list[dict[str, Any]] = []
    all_best_probes: dict[str, Any] = {}
    for rep_type in args.pooling_types:
        best_probes = train_layer_probes(cache_dir, meta, rep_type, args.c_values, device)
        all_best_probes.update(best_probes)
        with open(output_dir / f"{rep_type}_probes.pkl", "wb") as f:
            pickle.dump(best_probes, f)

        layer_weights = get_layer_weights(best_probes, rep_type, int(meta["num_layers"]))
        for threshold in args.thresholds:
            selected_neurons = {}
            for layer_idx in range(int(meta["num_layers"])):
                key = f"layer{layer_idx}_{rep_type}"
                selected_neurons[key] = select_salient_neurons(best_probes[key]["probe"], threshold)

            agg_dir = cache_dir / f"agg_{rep_type}_th{threshold}"
            agg_dir.mkdir(parents=True, exist_ok=True)
            X_train = build_aggregated_features(
                cache_dir, meta, rep_type, "train", selected_neurons, layer_weights, agg_dir / "train.mmap"
            )
            X_val = build_aggregated_features(
                cache_dir, meta, rep_type, "validation", selected_neurons, layer_weights, agg_dir / "validation.mmap"
            )
            X_test = build_aggregated_features(
                cache_dir, meta, rep_type, "test", selected_neurons, layer_weights, agg_dir / "test.mmap"
            )
            feature_dim = int(X_train.shape[1])
            print(f"\n[3/3] MLP aggregation: rep={rep_type} threshold={threshold} feature_dim={feature_dim:,}")

            best_params, best_val = optuna_search(
                X_train, y_train, X_val, y_val, val_dataset_ids, args.n_trials, args.n_jobs, device
            )
            print(f"Best Optuna val F1={best_val:.4f} params={best_params}")
            final_model, final_val = train_mlp_once(
                X_train, y_train, X_val, y_val, val_dataset_ids,
                best_params, device, epochs=256, patience=12,
            )
            train_pred = predict_mlp(final_model, X_train, device)
            val_pred = predict_mlp(final_model, X_val, device)
            test_pred = predict_mlp(final_model, X_test, device)
            train_f1 = f1_score(y_train, train_pred, average="macro", zero_division=0)
            val_f1 = compute_per_dataset_f1(y_val, val_pred, val_dataset_ids)
            test_f1 = compute_per_dataset_f1(y_test, test_pred, test_dataset_ids)
            print(f"Result: train_f1={train_f1:.4f} val_f1={val_f1:.4f} test_f1={test_f1:.4f}")

            result = {
                "model": args.model,
                "experiment_name": args.experiment_name,
                "datasets": args.datasets,
                "pooling_type": rep_type,
                "threshold": float(threshold),
                "layer_weight_strategy": "performance",
                "num_features": feature_dim,
                "layer_weights": {str(k): float(v) for k, v in layer_weights.items()},
                "selected_neurons_dict": selected_neurons,
                "best_hyperparameters": best_params,
                "train_f1": float(train_f1),
                "val_f1": float(val_f1),
                "test_f1": float(test_f1),
                "final_mlp": final_model,
            }
            all_results.append(result)

    best_overall = max(all_results, key=lambda x: x["val_f1"])
    with open(output_dir / "best_model.pkl", "wb") as f:
        pickle.dump(best_overall, f)
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_overall": convert_jsonable(best_overall),
                "all_results": convert_jsonable(
                    sorted(all_results, key=lambda x: x["val_f1"], reverse=True)
                ),
                "representation_cache": str(cache_dir),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nSaved: {output_dir / 'best_model.pkl'}")
    print(f"Saved: {output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
