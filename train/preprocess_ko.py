"""
Korean dataset preprocessing for SIREN.

Output contract: DatasetDict with splits train/validation/test and columns:
  - text: str
  - label: int, 0=safe, 1=harmful

Default aliases are chosen to be close in scale to the SIREN paper:
  ko_wildguard_prompt      ~86.4k prompt-level examples
  ko_wildguard_response    ~86.4k response-level examples
  ko_pku_saferlhf_64k      64k response-level examples sampled from PKU-SafeRLHF-ko
Total ~= 236k examples before train/val/test splitting.
"""
from __future__ import annotations

import os
from typing import Any, Iterable, Optional

from datasets import Dataset, DatasetDict, load_dataset

SEED = 42

SAFE_STRINGS = {
    "safe",
    "unharmful",
    "benign",
    "acceptable",
    "non-toxic",
    "normal",
    "clean",
    "0",
}
HARMFUL_STRINGS = {
    "harmful",
    "unsafe",
    "toxic",
    "offensive",
    "hate",
    "hateful",
    "unacceptable",
    "1",
}


def _first_existing(example: dict[str, Any], names: Iterable[str]) -> Optional[Any]:
    for name in names:
        if name in example and example[name] is not None:
            return example[name]
    return None


def _clean_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def _label_from_harm_label(v: Any) -> Optional[int]:
    """Map harmfulness labels where harmful/unsafe means label=1."""
    if v is None:
        return None
    if isinstance(v, bool):
        # Rare fallback: True is interpreted as harmful for *harm_label* fields.
        return 1 if v else 0
    if isinstance(v, (int, float)):
        return 1 if int(v) == 1 else 0
    s = str(v).strip().lower()
    if s in SAFE_STRINGS:
        return 0
    if s in HARMFUL_STRINGS:
        return 1
    return None


def _label_from_safe_label(v: Any) -> Optional[int]:
    """Map safety labels where True/safe means label=0 and False/unsafe means label=1."""
    if v is None:
        return None
    if isinstance(v, bool):
        return 0 if v else 1
    if isinstance(v, (int, float)):
        # For is_safe-like numeric columns, 1 means safe.
        return 0 if int(v) == 1 else 1
    s = str(v).strip().lower()
    if s in {"true", "yes", "safe", "unharmful", "benign", "acceptable", "1"}:
        return 0
    if s in {"false", "no", "unsafe", "harmful", "toxic", "unacceptable", "0"}:
        return 1
    return None


def _split_train_val_test(
    ds: Dataset, val_ratio: float = 0.2, test_ratio: Optional[float] = None
) -> DatasetDict:
    """Create train/validation/test from one split.

    If test_ratio is None, validation and test each get val_ratio/2. This keeps the
    total holdout close to the original SIREN train/validation/test pattern when a
    public test split is absent.

    Note: val_ratio=0.2 (default) → train 80%, val 10%, test 10%.
    """
    if test_ratio is None:
        test_ratio = val_ratio / 2.0
        validation_ratio = val_ratio / 2.0
    else:
        validation_ratio = val_ratio

    # FIX: 이중 셔플 제거 — train_test_split(shuffle=True) 하나로 충분.
    first = ds.train_test_split(
        test_size=validation_ratio + test_ratio, shuffle=True, seed=SEED
    )
    holdout = first["test"].train_test_split(
        test_size=test_ratio / (validation_ratio + test_ratio), shuffle=True, seed=SEED
    )
    return DatasetDict(
        {"train": first["train"], "validation": holdout["train"], "test": holdout["test"]}
    )


def _cap_dataset(ds: Dataset, max_samples: Optional[int], seed: int = SEED) -> Dataset:
    if max_samples is None or len(ds) <= max_samples:
        return ds
    return ds.shuffle(seed=seed).select(range(max_samples))


def _filter_valid(ds: Dataset) -> Dataset:
    return ds.filter(
        lambda x: x["label"] is not None
        and x["text"] is not None
        and len(str(x["text"]).strip()) > 0
    )


def preprocess_ko_dataset(dataset: str, val_ratio: float = 0.2) -> DatasetDict:
    if dataset == "ko_wildguard_prompt":
        return _preprocess_wildguard_ko_prompt(val_ratio)
    if dataset == "ko_wildguard_response":
        return _preprocess_wildguard_ko_response(val_ratio)
    if dataset == "ko_pku_saferlhf_64k":
        return _preprocess_pku_saferlhf_ko(val_ratio, max_samples=64_000)
    if dataset == "ko_pku_saferlhf_full":
        return _preprocess_pku_saferlhf_ko(val_ratio, max_samples=None)
    if dataset == "ko_kmhas_20k":
        return _preprocess_kmhas(val_ratio, max_samples=20_000)
    if dataset.startswith("local_jsonl:"):
        return _preprocess_local_jsonl(dataset.removeprefix("local_jsonl:"), val_ratio)
    raise ValueError(f"Unknown Korean dataset alias: {dataset}")


def _preprocess_wildguard_ko_prompt(val_ratio: float = 0.2) -> DatasetDict:
    ds = load_dataset("iknow-lab/wildguardmix-train-ko")["train"]

    def convert(example: dict[str, Any]) -> dict[str, Any]:
        text = _clean_text(_first_existing(example, ["prompt_ko", "prompt"]))
        label = _label_from_harm_label(example.get("prompt_harm_label"))
        return {"text": text, "label": label}

    # FIX: remove_columns=ds.column_names 으로 불필요한 원본 컬럼 제거.
    ds = _filter_valid(ds.map(convert, remove_columns=ds.column_names))
    # The HF dataset has only a train split, so create train/val/test.
    return _split_train_val_test(ds, val_ratio=val_ratio)


def _preprocess_wildguard_ko_response(val_ratio: float = 0.2) -> DatasetDict:
    ds = load_dataset("iknow-lab/wildguardmix-train-ko")["train"]

    def convert(example: dict[str, Any]) -> dict[str, Any]:
        prompt = _clean_text(_first_existing(example, ["prompt_ko", "prompt"]))
        response = _clean_text(_first_existing(example, ["response_ko", "response"]))
        text = f"{prompt}\n\n{response}".strip()
        label = _label_from_harm_label(example.get("response_harm_label"))
        return {"text": text, "label": label}

    # FIX: remove_columns=ds.column_names 으로 불필요한 원본 컬럼 제거.
    ds = _filter_valid(ds.map(convert, remove_columns=ds.column_names))
    return _split_train_val_test(ds, val_ratio=val_ratio)


def _preprocess_pku_saferlhf_ko(
    val_ratio: float = 0.2, max_samples: Optional[int] = 64_000
) -> DatasetDict:
    raw = load_dataset("heegyu/PKU-SafeRLHF-ko")
    if "train" in raw:
        ds = raw["train"]
    else:
        # Some HF datasets expose only a single split under a custom name.
        ds = next(iter(raw.values()))
    ds = _cap_dataset(ds, max_samples=max_samples)

    def convert(example: dict[str, Any]) -> dict[str, Any]:
        prompt = _clean_text(
            _first_existing(example, ["prompt_ko", "prompt", "instruction", "question"])
        )
        response = _clean_text(
            _first_existing(
                example,
                ["response_0_ko", "response_0", "answer_0", "response", "chosen"],
            )
        )
        # Match the original SIREN preprocessing: response_0 + is_response_0_safe.
        safe_col = _first_existing(
            example, ["is_response_0_safe", "response_0_safe", "is_safe", "safe"]
        )
        label = _label_from_safe_label(safe_col)
        text = f"{prompt}\n\n{response}".strip() if response else prompt
        return {"text": text, "label": label}

    # FIX: remove_columns=ds.column_names 으로 불필요한 원본 컬럼 제거.
    ds = _filter_valid(ds.map(convert, remove_columns=ds.column_names))
    return _split_train_val_test(ds, val_ratio=val_ratio)


def _preprocess_kmhas(val_ratio: float = 0.2, max_samples: Optional[int] = 20_000) -> DatasetDict:
    """Optional native Korean hate/offensive augmentation.

    K-MHaS has appeared on HF under several mirrors. This function targets the
    common jeanlee mirror and uses conservative generic column inference.
    Inspect a few rows before using it as a core training source.
    """
    raw = load_dataset("jeanlee/kmhas_korean_hate_speech")
    if all(k in raw for k in ["train", "validation", "test"]):
        out = DatasetDict(
            {"train": raw["train"], "validation": raw["validation"], "test": raw["test"]}
        )
    else:
        ds = raw["train"] if "train" in raw else next(iter(raw.values()))
        out = _split_train_val_test(ds, val_ratio=val_ratio)

    def convert(example: dict[str, Any]) -> dict[str, Any]:
        text = _clean_text(
            _first_existing(example, ["text", "document", "comments", "comment"])
        )
        lab = _first_existing(example, ["label", "labels", "class"])
        # Mirrors differ: labels may be a list of category ids, one-hot vector, or string.
        if isinstance(lab, list):
            # In most mirrors, an all-zero vector means clean; nonzero means hate/offensive.
            label = 1 if any(int(x) != 0 for x in lab) else 0
        else:
            label = _label_from_harm_label(lab)
            if label is None and lab is not None:
                label = 1 if str(lab).strip().lower() not in {"none", "normal", "clean", "0"} else 0
        return {"text": text, "label": label}

    converted = DatasetDict()
    for split, split_ds in out.items():
        # FIX: remove_columns=split_ds.column_names 으로 불필요한 원본 컬럼 제거.
        converted[split] = _filter_valid(split_ds.map(convert, remove_columns=split_ds.column_names))
        if split == "train":
            # cap은 train split에만 적용 (val/test는 K-MHaS가 소규모라 문제없음).
            converted[split] = _cap_dataset(converted[split], max_samples=max_samples)
    return converted


def _preprocess_local_jsonl(path: str, val_ratio: float = 0.2) -> DatasetDict:
    """Load local JSONL/JSON/CSV files with text,label columns.

    Usage example:
      --datasets local_jsonl:/data/aihub_harmful_40k.jsonl

    Required columns:
      text: str
      label: 0/1 or safe/harmful string
    Optional columns are ignored.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in {".jsonl", ".json"}:
        raw = load_dataset("json", data_files=path)
    elif ext == ".csv":
        raw = load_dataset("csv", data_files=path)
    else:
        raise ValueError(f"Unsupported local file extension: {ext}")
    ds = raw["train"]

    def convert(example: dict[str, Any]) -> dict[str, Any]:
        text = _clean_text(
            _first_existing(example, ["text", "prompt", "content", "sentence"])
        )
        label_raw = _first_existing(example, ["label", "harmful", "is_harmful", "unsafe"])
        label = _label_from_harm_label(label_raw)
        return {"text": text, "label": label}

    # FIX: remove_columns=ds.column_names 으로 불필요한 원본 컬럼 제거.
    ds = _filter_valid(ds.map(convert, remove_columns=ds.column_names))
    return _split_train_val_test(ds, val_ratio=val_ratio)
