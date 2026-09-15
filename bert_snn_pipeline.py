# Public reproducibility code for the neural-model component of the study.
#
# Scope: dense BERT and hybrid BERT-SNN models, preprocessing, ICD-10
# grouping, evaluation metrics, latency, spike activity, and analytical proxy.
# Clinical data, the repeated SVM baseline, and manuscript-level inferential
# statistical tests are not included in this repository package.
#
# ============================================
# FINAL_SINGLE_FILE_cached_tokens_npz.py
# Optimized BERT / SNN-BERT experiment pipeline
# - Tokenizes each split only once and caches token tensors as .npz
# - Reuses cached tokens for every model and every random seed
# - Saves compact test predictions as .npz for post-hoc analyses
# - Saves overall metrics, class-wise metrics, and confusion matrices
# - Keeps the best epoch in CPU memory instead of writing large checkpoints
# - Supports resume from completed model/seed runs
# ============================================

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


# ============================================================
# 0) CONFIGURATION
# ============================================================
@dataclass
class CFG:
    # Data
    EXCEL_PATH: str = "data/anamnez_tum.xlsx"
    TEXT_COLUMN: str = "CASE"
    ICD_COLUMN: str = "TANKOD"
    GROUP_COLUMN: str = "BASNO"  # Grouping identifier used to keep records from the same unit in one split.

    # Output/cache
    OUT_DIR: str = "outputs"
    TOKEN_CACHE_DIR: str = "token_cache"
    FORCE_RETOKENIZE: bool = False
    RESUME_COMPLETED_RUNS: bool = True
    SAVE_TEST_PREDICTIONS: bool = True

    # Encoder/tokenization
    ENCODER_NAME: str = "dbmdz/bert-base-turkish-cased"
    MAX_LEN: int = 128
    TOKENIZATION_BATCH_SIZE: int = 1024

    # Data split
    SPLIT_SEED: int = 42
    VAL_RATIO: float = 0.15
    TEST_RATIO: float = 0.15

    # Training
    BATCH_SIZE: int = 16
    EPOCHS: int = 2
    LEARNING_RATE: float = 2e-5
    WEIGHT_DECAY: float = 0.0
    DROPOUT: float = 0.10
    GRAD_CLIP_NORM: float = 1.0
    USE_AMP: bool = True

    # Accelerator safety
    # FORCE_CPU=True bypasses CUDA entirely. CPU training is very slow for this study.
    FORCE_CPU: bool = False
    # If the installed PyTorch build cannot execute kernels on the assigned GPU,
    # keep this False to stop early with a clear diagnostic rather than silently
    # running the full experiment on CPU.
    ALLOW_CPU_FALLBACK: bool = False
    CUDA_PREFLIGHT_TIMEOUT_SECONDS: int = 45

    # Fast initial check: keep one seed. For the final repeated analysis,
    # replace with e.g. (11, 22, 33, 44, 55, 66, 77, 88, 99, 110).
    RUN_SEEDS: Tuple[int, ...] = (11, 22, 33, 44, 55, 66, 77, 88, 99, 110)

    # DataLoader
    NUM_WORKERS: int = 0
    PIN_MEMORY: bool = True

    # SNN
    REPEAT_T: int = 4
    SPIKE_BETA: float = 0.10
    BPSN_RECURRENT_INFERENCE: bool = True

    # Focal loss
    FOCAL_GAMMA: float = 1.0
    FOCAL_WEIGHT_CLIP_MIN: float = 0.25
    FOCAL_WEIGHT_CLIP_MAX: float = 4.0

    # Model toggles
    ENABLE_BERT_CLS: bool = True
    ENABLE_BERT_MEANPOOL: bool = True
    ENABLE_LIF: bool = True
    ENABLE_LIF_NO_RESET: bool = True
    ENABLE_PSN: bool = True
    ENABLE_BPSN: bool = True
    ENABLE_BPSN_FOCAL: bool = True

    # Latency benchmark. Predictions are collected separately, so this does not
    # include tokenization and DataLoader preprocessing.
    LATENCY_WARMUP_BATCHES: int = 2
    LATENCY_MEASURE_BATCHES: int = 10


cfg = CFG()


def select_device(config: CFG) -> Tuple[torch.device, Dict[str, Any]]:
    """
    Select a usable accelerator. torch.cuda.is_available() alone is insufficient:
    it may return True even when the installed PyTorch binary contains no kernel
    image for the assigned GPU architecture. A CUDA operation is therefore tested
    in a child process so that a failed CUDA context does not corrupt this process.
    """
    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_reported_available": bool(torch.cuda.is_available()),
        "force_cpu": bool(config.FORCE_CPU),
    }

    if config.FORCE_CPU:
        info["selection_reason"] = "FORCE_CPU=True"
        return torch.device("cpu"), info

    if not torch.cuda.is_available():
        info["selection_reason"] = "torch.cuda.is_available() returned False"
        return torch.device("cpu"), info

    try:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
        info["gpu_compute_capability"] = f"{capability[0]}.{capability[1]}"
        info["compiled_cuda_arch_list"] = list(torch.cuda.get_arch_list())
    except Exception as exc:
        info["cuda_metadata_error"] = repr(exc)

    smoke_test = (
        "import torch; "
        "assert torch.cuda.is_available(); "
        "x=torch.arange(8, device='cuda', dtype=torch.float32); "
        "y=(x.square()+1).sum(); "
        "torch.cuda.synchronize(); "
        "print(float(y.cpu()))"
    )

    try:
        completed = subprocess.run(
            [sys.executable, "-c", smoke_test],
            capture_output=True,
            text=True,
            timeout=int(config.CUDA_PREFLIGHT_TIMEOUT_SECONDS),
            check=False,
        )
        info["cuda_smoke_test_returncode"] = int(completed.returncode)
        info["cuda_smoke_test_stdout"] = completed.stdout.strip()[-1000:]
        info["cuda_smoke_test_stderr"] = completed.stderr.strip()[-3000:]
        cuda_usable = completed.returncode == 0
    except Exception as exc:
        info["cuda_smoke_test_error"] = repr(exc)
        cuda_usable = False

    if cuda_usable:
        info["selection_reason"] = "CUDA smoke test passed"
        return torch.device("cuda"), info

    diagnostic = (
        "CUDA aygıtı görülüyor ancak bu PyTorch kurulumu GPU üzerinde kernel "
        "çalıştıramıyor. Bu genellikle GPU compute capability ile PyTorch CUDA "
        "binary'sinin derlendiği mimarilerin uyuşmamasıdır. Runtime/kernel'i "
        "yeniden başlatın ve T4, L4 veya A100 gibi desteklenen başka bir GPU seçin; "
        "ya da ortamın kendi uyumlu PyTorch paketini kullanın. Aynı oturumda CUDA "
        "hatasından sonra eğitime devam etmeyin."
    )
    info["selection_reason"] = diagnostic

    if config.ALLOW_CPU_FALLBACK:
        print("\nUYARI:", diagnostic)
        print("CPU'ya geçiliyor; bu deney CPU'da çok uzun sürebilir.\n")
        return torch.device("cpu"), info

    details = json.dumps(info, ensure_ascii=False, indent=2)
    raise RuntimeError(
        diagnostic
        + "\n\nCUDA tanı bilgileri:\n"
        + details
        + "\n\nAcil CPU denemesi için CFG.ALLOW_CPU_FALLBACK=True yapabilirsiniz."
    )


DEVICE, DEVICE_INFO = select_device(cfg)
AMP_ENABLED = bool(cfg.USE_AMP and DEVICE.type == "cuda")


def amp_autocast():
    """Modern, device-aware AMP context manager."""
    return torch.amp.autocast(
        device_type=DEVICE.type,
        dtype=torch.float16 if DEVICE.type == "cuda" else torch.bfloat16,
        enabled=AMP_ENABLED,
    )


def make_grad_scaler():
    """Modern GradScaler API; disabled automatically outside CUDA AMP."""
    return torch.amp.GradScaler("cuda", enabled=AMP_ENABLED)


Path(cfg.OUT_DIR).mkdir(parents=True, exist_ok=True)
Path(cfg.TOKEN_CACHE_DIR).mkdir(parents=True, exist_ok=True)


# ============================================================
# 1) GENERAL UTILITIES
# ============================================================
def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_filename(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return value.strip("_") or "unnamed"


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def converter(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, default=converter)


def format_mean_sd(mean_value: float, sd_value: float) -> str:
    if pd.isna(mean_value):
        return "NA"
    if pd.isna(sd_value):
        return f"{mean_value:.3f}"
    return f"{mean_value:.3f} ± {sd_value:.3f}"


# ============================================================
# 2) TEXT PREPROCESSING
# ============================================================
CLINICAL_STOP = {
    "hasta", "şikayet", "başvuru", "poliklinik", "öykü", "anamnez", "muayene",
    "günü", "bugün", "şikayeti", "mevcuttur", "saptandı", "edildi", "ile", "ve",
    "da", "de", "şeklinde", "olarak", "tarafından",
}

NEG_WORDS = {
    "yok", "değil", "bulunmuyor", "bulunmamakta", "inkar", "reddediyor", "reddetti"
}

NEG_SYMBOL_PATTERN = re.compile(r"\(\s*-\s*\)")
WORD_PATTERN = re.compile(r"[a-zçğıöşü]+(?:_[a-z]+)?", re.IGNORECASE)

REPLACEMENTS = {
    r"ateşi\s+var": "ateş",
    r"yüksek\s+ateş": "ateş",
    r"diyare": "ishal",
    r"öksürük\s+var": "öksürük",
}


def simple_negation(text: str, window: int = 3) -> str:
    text = text.lower()
    text = NEG_SYMBOL_PATTERN.sub(" NEG_SYM ", text)
    tokens = re.findall(r"[a-zçğıöşü_]+|[^\s]", text)

    output: List[str] = []
    scope = 0

    for token in tokens:
        if token == "NEG_SYM":
            output.append("(-)")
            scope = max(scope, window)
            continue

        if token in NEG_WORDS:
            output.append(token)
            scope = max(scope, window)
            continue

        if token in {".", ";", ":", "!", "?", "\n"}:
            output.append(token)
            scope = 0
            continue

        if token in {"(", ")", "[", "]"}:
            output.append(token)
            scope = 0
            continue

        if WORD_PATTERN.fullmatch(token) and scope > 0:
            output.append(f"{token}_neg")
            scope -= 1
        else:
            output.append(token)

    return " ".join(output)


def preprocess(text: Any) -> str:
    if not isinstance(text, str):
        return ""

    processed = text.lower()
    for pattern, replacement in REPLACEMENTS.items():
        processed = re.sub(pattern, replacement, processed)

    processed = simple_negation(processed, window=3)
    words = re.findall(r"[a-zçğıöşü]+(?:_neg)?", processed)

    cleaned: List[str] = []
    for word in words:
        if word.endswith("_neg") or word not in CLINICAL_STOP:
            cleaned.append(word)

    return " ".join(cleaned)


# ============================================================
# 3) ICD-10 TO STUDY-SPECIFIC SUPERGROUP
# ============================================================
SUPER_GROUPS: Dict[str, Sequence[str]] = {
    "UROGENITAL": ["N00-N99"],
    "GENERAL_EXAM": ["Z00", "Z00-Z99"],
    "HEMATO_IMMUNO": ["D50-D89"],
    "ENDOCRINE": ["E00-E90"],
    "RESPIRATORY": ["J00-J99"],
    "MUSCULOSKELETAL": ["M00-M99", "M912-M916"],
    "CONGENITAL": ["Q00-Q99"],
    "SYMPTOMS": ["R00-R99"],
    "GASTRO": ["K00-K93"],
    "OTHER_PEDS": [
        "A00-B99", "G00-G99", "H00-H59", "H60-H95", "I00-I99",
        "L00-L99", "S00-T98", "P00-P96", "O00-O99",
    ],
    "RARE": ["C00-D48", "CM-AL"],
}

SPECIAL_CODES = {"CM-AL": "RARE"}


def normalize_icd(icd: Any) -> str:
    if not isinstance(icd, str):
        return ""
    value = icd.strip().upper().replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", "", value)


def icd_key(code: str) -> Optional[Tuple[str, int, int]]:
    normalized = normalize_icd(code)
    if not normalized:
        return None

    normalized = normalized.split(".")[0]
    match = re.match(r"^([A-Z])(\d{2,3})$", normalized)
    if not match:
        return None

    return match.group(1), int(match.group(2)), len(match.group(2))


def in_icd_range(
    source_key: Optional[Tuple[str, int, int]],
    lower_key: Optional[Tuple[str, int, int]],
    upper_key: Optional[Tuple[str, int, int]],
) -> bool:
    if source_key is None or lower_key is None or upper_key is None:
        return False

    source_letter, source_number, _ = source_key
    lower_letter, lower_number, _ = lower_key
    upper_letter, upper_number, _ = upper_key

    if lower_letter == upper_letter:
        return source_letter == lower_letter and lower_number <= source_number <= upper_number

    if not lower_letter <= source_letter <= upper_letter:
        return False

    if source_letter == lower_letter:
        return source_number >= lower_number

    if source_letter == upper_letter:
        return source_number <= upper_number

    return True


def icd_to_supergroup(icd: Any) -> str:
    normalized = normalize_icd(icd)

    if not normalized:
        return "OTHER_PEDS"

    if normalized in SPECIAL_CODES:
        return SPECIAL_CODES[normalized]

    if normalized.startswith("Z00"):
        return "GENERAL_EXAM"

    source_key = icd_key(normalized)

    for group_name, rules in SUPER_GROUPS.items():
        for rule in rules:
            normalized_rule = normalize_icd(rule)

            if normalized_rule == normalized:
                return group_name

            if "-" in normalized_rule:
                lower, upper = normalized_rule.split("-", 1)
                if in_icd_range(source_key, icd_key(lower), icd_key(upper)):
                    return group_name

    return "OTHER_PEDS"


# ============================================================
# 4) DATA LOADING AND FIXED GROUP-LEVEL SPLIT
# ============================================================
def load_dataset(config: CFG) -> pd.DataFrame:
    source_path = Path(config.EXCEL_PATH)
    if not source_path.exists():
        raise FileNotFoundError(f"Excel file not found: {source_path}")

    raw_df = pd.read_excel(source_path).dropna(how="all").copy()
    required_columns = [config.TEXT_COLUMN, config.ICD_COLUMN, config.GROUP_COLUMN]
    missing_columns = [column for column in required_columns if column not in raw_df.columns]

    if missing_columns:
        raise ValueError(
            f"Missing required Excel columns: {missing_columns}. "
            f"Available columns: {list(raw_df.columns)}"
        )

    data = raw_df[required_columns].copy()
    data.columns = ["text_raw", "icd_raw", "group_id"]
    data["row_id"] = np.arange(len(data), dtype=np.int64)

    # Missing group IDs receive unique row-specific values so that unrelated rows
    # are not grouped together accidentally.
    missing_group = data["group_id"].isna()
    if missing_group.any():
        data.loc[missing_group, "group_id"] = [
            f"__MISSING_GROUP_ROW_{row_id}"
            for row_id in data.loc[missing_group, "row_id"].tolist()
        ]

    data["group_id"] = data["group_id"].astype(str)
    data["text"] = data["text_raw"].map(preprocess)
    data["super_group"] = data["icd_raw"].map(icd_to_supergroup)
    data = data[data["text"].str.len() > 0].reset_index(drop=True)

    if data.empty:
        raise ValueError("No usable records remained after preprocessing.")

    return data


def group_level_split(
    data: pd.DataFrame,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < val_ratio < 1 or not 0 < test_ratio < 1:
        raise ValueError("VAL_RATIO and TEST_RATIO must be between 0 and 1.")
    if val_ratio + test_ratio >= 1:
        raise ValueError("VAL_RATIO + TEST_RATIO must be smaller than 1.")

    rng = np.random.RandomState(seed)
    groups = data["group_id"].astype(str).unique().copy()
    rng.shuffle(groups)

    n_groups = len(groups)
    n_test = int(round(n_groups * test_ratio))
    n_val = int(round(n_groups * val_ratio))

    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test:n_test + n_val])
    train_groups = set(groups[n_test + n_val:])

    train_df = data[data["group_id"].isin(train_groups)].copy()
    val_df = data[data["group_id"].isin(val_groups)].copy()
    test_df = data[data["group_id"].isin(test_groups)].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise RuntimeError("At least one data split is empty. Check split ratios and group IDs.")

    return train_df, val_df, test_df


def save_split_distribution(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    frames: List[pd.DataFrame] = []

    for split_name, frame in (
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ):
        counts = frame["super_group"].value_counts(dropna=False)
        table = pd.DataFrame({
            "split": split_name,
            "class_name": counts.index.astype(str),
            "n": counts.values.astype(int),
            "percentage": 100.0 * counts.values / len(frame),
        })
        frames.append(table)

    pd.concat(frames, ignore_index=True).to_csv(
        output_dir / "split_class_distribution.csv",
        index=False,
    )


def ensure_all_train_classes(
    train_df: pd.DataFrame,
    all_class_names: Sequence[str],
) -> None:
    train_classes = set(train_df["super_group"].astype(str).unique())
    missing = sorted(set(all_class_names) - train_classes)
    if missing:
        raise ValueError(
            "The following classes are absent from the training split: "
            f"{missing}. Use a different split seed or a stratified group split."
        )


# ============================================================
# 5) TOKEN CACHE
# ============================================================
def split_fingerprint(
    frame: pd.DataFrame,
    split_name: str,
    tokenizer_name: str,
    max_len: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(split_name.encode("utf-8"))
    digest.update(tokenizer_name.encode("utf-8"))
    digest.update(str(max_len).encode("utf-8"))
    digest.update(str(len(frame)).encode("utf-8"))

    for row in frame[["row_id", "text", "label"]].itertuples(index=False):
        digest.update(str(int(row.row_id)).encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(str(row.text).encode("utf-8", errors="replace"))
        digest.update(b"\x1f")
        digest.update(str(int(row.label)).encode("utf-8"))
        digest.update(b"\x1e")

    return digest.hexdigest()


def tokenize_texts_in_batches(
    tokenizer: Any,
    texts: Sequence[str],
    max_len: int,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    input_id_batches: List[np.ndarray] = []
    attention_mask_batches: List[np.ndarray] = []

    for start in tqdm(
        range(0, len(texts), batch_size),
        desc="tokenizing",
        leave=False,
    ):
        text_batch = list(texts[start:start + batch_size])
        encoded = tokenizer(
            text_batch,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_attention_mask=True,
            return_tensors="np",
        )

        input_id_batches.append(encoded["input_ids"].astype(np.int32, copy=False))
        attention_mask_batches.append(encoded["attention_mask"].astype(np.uint8, copy=False))

    input_ids = np.concatenate(input_id_batches, axis=0)
    attention_mask = np.concatenate(attention_mask_batches, axis=0)
    return input_ids, attention_mask


def create_or_load_token_cache(
    frame: pd.DataFrame,
    split_name: str,
    tokenizer: Any,
    config: CFG,
) -> Dict[str, np.ndarray]:
    fingerprint = split_fingerprint(
        frame=frame,
        split_name=split_name,
        tokenizer_name=config.ENCODER_NAME,
        max_len=config.MAX_LEN,
    )

    cache_path = Path(config.TOKEN_CACHE_DIR) / (
        f"{safe_filename(split_name)}_"
        f"{safe_filename(config.ENCODER_NAME)}_"
        f"L{config.MAX_LEN}_{fingerprint[:16]}.npz"
    )

    if cache_path.exists() and not config.FORCE_RETOKENIZE:
        print(f"Loading token cache: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as cached:
            return {
                "input_ids": cached["input_ids"],
                "attention_mask": cached["attention_mask"],
                "labels": cached["labels"],
                "row_ids": cached["row_ids"],
                "fingerprint": np.array(str(cached["fingerprint"].item())),
                "cache_path": np.array(str(cache_path)),
            }

    print(f"Creating token cache for split '{split_name}'...")
    input_ids, attention_mask = tokenize_texts_in_batches(
        tokenizer=tokenizer,
        texts=frame["text"].astype(str).tolist(),
        max_len=config.MAX_LEN,
        batch_size=config.TOKENIZATION_BATCH_SIZE,
    )

    labels = frame["label"].to_numpy(dtype=np.int64)
    row_ids = frame["row_id"].to_numpy(dtype=np.int64)

    np.savez_compressed(
        cache_path,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        row_ids=row_ids,
        fingerprint=np.array(fingerprint),
        tokenizer_name=np.array(config.ENCODER_NAME),
        max_len=np.array(config.MAX_LEN, dtype=np.int64),
    )

    print(f"Saved token cache: {cache_path}")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "row_ids": row_ids,
        "fingerprint": np.array(fingerprint),
        "cache_path": np.array(str(cache_path)),
    }


class CachedTokenDataset(Dataset):
    def __init__(self, cache: Dict[str, np.ndarray]):
        self.input_ids = torch.from_numpy(cache["input_ids"]).long()
        self.attention_mask = torch.from_numpy(cache["attention_mask"]).long()
        self.labels = torch.from_numpy(cache["labels"]).long()
        self.row_ids = torch.from_numpy(cache["row_ids"]).long()

        n = len(self.labels)
        if not (
            len(self.input_ids) == n
            and len(self.attention_mask) == n
            and len(self.row_ids) == n
        ):
            raise ValueError("Token cache arrays do not have the same number of rows.")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        batch = {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
        }
        return batch, self.labels[index], self.row_ids[index]


def make_loaders(
    train_dataset: CachedTokenDataset,
    val_dataset: CachedTokenDataset,
    test_dataset: CachedTokenDataset,
    run_seed: int,
    config: CFG,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(run_seed)

    common = {
        "batch_size": config.BATCH_SIZE,
        "num_workers": config.NUM_WORKERS,
        "pin_memory": bool(config.PIN_MEMORY and DEVICE.type == "cuda"),
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, val_loader, test_loader


# ============================================================
# 6) LOSS FUNCTIONS
# ============================================================
class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction

        if alpha is None:
            self.register_buffer("alpha", None)
        else:
            self.register_buffer("alpha", alpha.detach().clone().float())

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, target, reduction="none")
        probability_true_class = torch.exp(-cross_entropy)
        loss = (1.0 - probability_true_class).pow(self.gamma) * cross_entropy

        if self.alpha is not None:
            loss = self.alpha[target] * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {self.reduction}")


def compute_focal_class_weights(
    train_labels: np.ndarray,
    num_classes: int,
    config: CFG,
) -> torch.Tensor:
    counts = torch.bincount(
        torch.as_tensor(train_labels, dtype=torch.long),
        minlength=num_classes,
    ).float()

    if torch.any(counts <= 0):
        missing_indices = torch.where(counts <= 0)[0].tolist()
        raise ValueError(f"Classes with zero training observations: {missing_indices}")

    weights = 1.0 / torch.sqrt(counts)
    weights = weights / weights.mean()
    weights = torch.clamp(
        weights,
        min=config.FOCAL_WEIGHT_CLIP_MIN,
        max=config.FOCAL_WEIGHT_CLIP_MAX,
    )
    weights = weights / weights.mean()
    return weights


# ============================================================
# 7) SURROGATE SPIKE AND SNN NEURONS
# ============================================================
class ArctanSpike(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        membrane: torch.Tensor,
        threshold: torch.Tensor,
        alpha: float = 2.0,
    ) -> torch.Tensor:
        ctx.save_for_backward(membrane, threshold)
        ctx.alpha = float(alpha)
        return (membrane >= threshold).float()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        membrane, threshold = ctx.saved_tensors
        alpha = ctx.alpha
        x = (np.pi / 2.0) * alpha * (membrane - threshold)
        grad_membrane = grad_output * (alpha / 2.0) / (1.0 + x * x)
        return grad_membrane, None, None


def spike_fn(
    membrane: torch.Tensor,
    threshold: torch.Tensor,
    alpha: float = 2.0,
) -> torch.Tensor:
    return ArctanSpike.apply(membrane, threshold, alpha)


def masked_spike_rate(spikes: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return spikes.mean()

    expanded_mask = mask.unsqueeze(-1).to(dtype=spikes.dtype)
    denominator = expanded_mask.sum() * spikes.shape[-1]
    denominator = denominator.clamp(min=1.0)
    return (spikes * expanded_mask).sum() / denominator


class LIFNeuron(nn.Module):
    def __init__(self, threshold: float = 1.0, gamma: float = 0.9):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.gamma = nn.Parameter(torch.tensor(float(gamma)))

    def forward_repeat(
        self,
        current: torch.Tensor,
        time_steps: int,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        membrane = torch.zeros_like(current)
        spike_rate_sum = current.new_tensor(0.0)

        for _ in range(time_steps):
            membrane = self.gamma * membrane + current
            spikes = spike_fn(membrane, self.threshold)
            membrane = membrane * (1.0 - spikes)
            spike_rate_sum = spike_rate_sum + masked_spike_rate(spikes, mask)

        if mask is not None:
            membrane = membrane * mask.unsqueeze(-1)

        return membrane, spike_rate_sum / float(time_steps)


class LIFNoReset(nn.Module):
    def __init__(self, threshold: float = 1.0, gamma: float = 0.9):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.gamma = nn.Parameter(torch.tensor(float(gamma)))

    def forward_repeat(
        self,
        current: torch.Tensor,
        time_steps: int,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        membrane = torch.zeros_like(current)
        spike_rate_sum = current.new_tensor(0.0)

        for _ in range(time_steps):
            membrane = self.gamma * membrane + current
            spikes = spike_fn(membrane, self.threshold)
            spike_rate_sum = spike_rate_sum + masked_spike_rate(spikes, mask)

        if mask is not None:
            membrane = membrane * mask.unsqueeze(-1)

        return membrane, spike_rate_sum / float(time_steps)


class PSN(nn.Module):
    def __init__(self, fixed_length: int, threshold: float = 1.0):
        super().__init__()
        self.fixed_length = int(fixed_length)
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.temporal_matrix = nn.Parameter(
            0.01 * torch.randn(self.fixed_length, self.fixed_length)
        )

    def forward_individual(
        self,
        current: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if current.shape[1] != self.fixed_length:
            raise ValueError(
                f"PSN expected sequence length {self.fixed_length}, got {current.shape[1]}."
            )

        membrane = torch.einsum("mn,bnd->bmd", self.temporal_matrix, current)
        spikes = spike_fn(membrane, self.threshold)
        spike_rate = masked_spike_rate(spikes, mask)

        if mask is not None:
            membrane = membrane * mask.unsqueeze(-1)

        return membrane, spike_rate


class BPSN(nn.Module):
    def __init__(self, threshold: float = 1.0):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.gamma1_logit = nn.Parameter(torch.tensor(0.0))
        self.gamma2_logit = nn.Parameter(torch.tensor(0.0))
        self.scale = nn.Parameter(torch.tensor(0.5))

    def gamma_values(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.sigmoid(self.gamma1_logit), torch.sigmoid(self.gamma2_logit)

    def forward_parallel(
        self,
        current: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, sequence_length, _ = current.shape
        gamma1, gamma2 = self.gamma_values()

        index = torch.arange(sequence_length, device=current.device)
        row = index.view(sequence_length, 1)
        column = index.view(1, sequence_length)
        distance = (row - column).to(current.dtype)

        positive_distance = torch.clamp(distance, min=0.0)
        negative_distance = torch.clamp(-distance, min=0.0)

        temporal_matrix = torch.zeros(
            (sequence_length, sequence_length),
            device=current.device,
            dtype=current.dtype,
        )

        temporal_matrix = torch.where(
            distance > 0,
            torch.pow(gamma1, positive_distance),
            temporal_matrix,
        )
        temporal_matrix = torch.where(
            distance < 0,
            self.scale * torch.pow(gamma2, negative_distance),
            temporal_matrix,
        )
        temporal_matrix = torch.where(
            distance == 0,
            (1.0 + self.scale).to(current.dtype),
            temporal_matrix,
        )

        membrane = torch.einsum("mn,bnd->bmd", temporal_matrix, current)
        spikes = spike_fn(membrane, self.threshold)
        spike_rate = masked_spike_rate(spikes, mask)

        if mask is not None:
            membrane = membrane * mask.unsqueeze(-1)

        return membrane, spike_rate

    def forward_recurrent(
        self,
        current: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_size = current.shape
        gamma1, gamma2 = self.gamma_values()

        forward_states: List[torch.Tensor] = []
        previous = torch.zeros(
            (batch_size, hidden_size),
            device=current.device,
            dtype=current.dtype,
        )
        for time_index in range(sequence_length):
            previous = gamma1 * previous + current[:, time_index, :]
            forward_states.append(previous)
        forward_tensor = torch.stack(forward_states, dim=1)

        backward_states: List[torch.Tensor] = []
        previous = torch.zeros(
            (batch_size, hidden_size),
            device=current.device,
            dtype=current.dtype,
        )
        for time_index in range(sequence_length - 1, -1, -1):
            previous = gamma2 * previous + current[:, time_index, :]
            backward_states.append(previous)
        backward_tensor = torch.stack(backward_states[::-1], dim=1)

        membrane = forward_tensor + self.scale * backward_tensor
        spikes = spike_fn(membrane, self.threshold)
        spike_rate = masked_spike_rate(spikes, mask)

        if mask is not None:
            membrane = membrane * mask.unsqueeze(-1)

        return membrane, spike_rate


# ============================================================
# 8) MODELS
# ============================================================
def masked_mean_pool(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded_mask = mask.unsqueeze(-1).to(hidden_states.dtype)
    numerator = (hidden_states * expanded_mask).sum(dim=1)
    denominator = expanded_mask.sum(dim=1).clamp(min=1.0)
    return numerator / denominator


class BertCLS(nn.Module):
    def __init__(self, encoder_name: str, num_classes: int, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(pooled))
        return logits, logits.new_tensor(0.0)


class BertMeanPool(nn.Module):
    def __init__(self, encoder_name: str, num_classes: int, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean_pool(outputs.last_hidden_state, attention_mask)
        logits = self.classifier(self.dropout(pooled))
        return logits, logits.new_tensor(0.0)


class BertSNNHead(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        num_classes: int,
        neuron_type: str,
        coding: str,
        repeat_time_steps: int,
        dropout: float,
        recurrent_bpsn_inference: bool,
        max_len: int,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size

        self.neuron_type = neuron_type
        self.coding = coding
        self.repeat_time_steps = int(repeat_time_steps)
        self.recurrent_bpsn_inference = bool(recurrent_bpsn_inference)

        if neuron_type == "LIF":
            self.neuron = LIFNeuron()
        elif neuron_type == "LIF_NR":
            self.neuron = LIFNoReset()
        elif neuron_type == "PSN":
            self.neuron = PSN(fixed_length=max_len)
        elif neuron_type == "BPSN":
            self.neuron = BPSN()
        else:
            raise ValueError(f"Unknown neuron_type: {neuron_type}")

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        current = outputs.last_hidden_state
        mask = attention_mask.float()

        if self.coding == "repeat":
            if self.neuron_type in {"LIF", "LIF_NR"}:
                membrane, spike_rate = self.neuron.forward_repeat(
                    current,
                    time_steps=self.repeat_time_steps,
                    mask=mask,
                )
            elif self.neuron_type == "PSN":
                membrane, spike_rate = self.neuron.forward_individual(current, mask=mask)
            else:
                membrane, spike_rate = self.neuron.forward_parallel(current, mask=mask)
        elif self.coding == "individual":
            if self.neuron_type == "PSN":
                membrane, spike_rate = self.neuron.forward_individual(current, mask=mask)
            elif self.neuron_type == "BPSN":
                if self.training or not self.recurrent_bpsn_inference:
                    membrane, spike_rate = self.neuron.forward_parallel(current, mask=mask)
                else:
                    membrane, spike_rate = self.neuron.forward_recurrent(current, mask=mask)
            else:
                # This branch is retained for completeness. The configured experiments
                # use LIF/LIF-NR with repeat coding and PSN/BPSN with individual coding.
                membrane, spike_rate = self.neuron.forward_repeat(
                    current,
                    time_steps=current.shape[1],
                    mask=mask,
                )
        else:
            raise ValueError(f"Unknown coding strategy: {self.coding}")

        cls_representation = membrane[:, 0, :]
        logits = self.classifier(self.dropout(cls_representation))
        return logits, spike_rate


def build_model(model_name: str, num_classes: int, config: CFG) -> nn.Module:
    if model_name == "BERT_CLS":
        return BertCLS(config.ENCODER_NAME, num_classes, config.DROPOUT)

    if model_name == "BERT_MEANPOOL":
        return BertMeanPool(config.ENCODER_NAME, num_classes, config.DROPOUT)

    if model_name == f"SNN_REPEAT_LIF_T{config.REPEAT_T}":
        return BertSNNHead(
            encoder_name=config.ENCODER_NAME,
            num_classes=num_classes,
            neuron_type="LIF",
            coding="repeat",
            repeat_time_steps=config.REPEAT_T,
            dropout=config.DROPOUT,
            recurrent_bpsn_inference=config.BPSN_RECURRENT_INFERENCE,
            max_len=config.MAX_LEN,
        )

    if model_name == f"SNN_REPEAT_LIFNR_T{config.REPEAT_T}":
        return BertSNNHead(
            encoder_name=config.ENCODER_NAME,
            num_classes=num_classes,
            neuron_type="LIF_NR",
            coding="repeat",
            repeat_time_steps=config.REPEAT_T,
            dropout=config.DROPOUT,
            recurrent_bpsn_inference=config.BPSN_RECURRENT_INFERENCE,
            max_len=config.MAX_LEN,
        )

    if model_name == "SNN_INDIV_PSN":
        return BertSNNHead(
            encoder_name=config.ENCODER_NAME,
            num_classes=num_classes,
            neuron_type="PSN",
            coding="individual",
            repeat_time_steps=config.REPEAT_T,
            dropout=config.DROPOUT,
            recurrent_bpsn_inference=config.BPSN_RECURRENT_INFERENCE,
            max_len=config.MAX_LEN,
        )

    if model_name in {"SNN_INDIV_BPSN", "SNN_INDIV_BPSN_FOCAL"}:
        return BertSNNHead(
            encoder_name=config.ENCODER_NAME,
            num_classes=num_classes,
            neuron_type="BPSN",
            coding="individual",
            repeat_time_steps=config.REPEAT_T,
            dropout=config.DROPOUT,
            recurrent_bpsn_inference=config.BPSN_RECURRENT_INFERENCE,
            max_len=config.MAX_LEN,
        )

    raise ValueError(f"Unknown model name: {model_name}")


def enabled_neural_models(config: CFG) -> List[Dict[str, Any]]:
    specifications: List[Dict[str, Any]] = []

    if config.ENABLE_BERT_CLS:
        specifications.append({"name": "BERT_CLS", "spike_beta": 0.0, "focal": False})
    if config.ENABLE_BERT_MEANPOOL:
        specifications.append({"name": "BERT_MEANPOOL", "spike_beta": 0.0, "focal": False})
    if config.ENABLE_LIF:
        specifications.append({"name": f"SNN_REPEAT_LIF_T{config.REPEAT_T}", "spike_beta": config.SPIKE_BETA, "focal": False})
    if config.ENABLE_LIF_NO_RESET:
        specifications.append({"name": f"SNN_REPEAT_LIFNR_T{config.REPEAT_T}", "spike_beta": config.SPIKE_BETA, "focal": False})
    if config.ENABLE_PSN:
        specifications.append({"name": "SNN_INDIV_PSN", "spike_beta": config.SPIKE_BETA, "focal": False})
    if config.ENABLE_BPSN:
        specifications.append({"name": "SNN_INDIV_BPSN", "spike_beta": config.SPIKE_BETA, "focal": False})
    if config.ENABLE_BPSN_FOCAL:
        specifications.append({"name": "SNN_INDIV_BPSN_FOCAL", "spike_beta": config.SPIKE_BETA, "focal": True})

    return specifications


# ============================================================
# 9) METRICS
# ============================================================
def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(logits)
    return exponential / exponential.sum(axis=1, keepdims=True)


def compute_overall_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits)
    probabilities = softmax_numpy(logits)
    y_pred = probabilities.argmax(axis=1)

    output: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }

    try:
        output["macro_auroc_ovr"] = float(
            roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro")
        )
        output["weighted_auroc_ovr"] = float(
            roc_auc_score(y_true, probabilities, multi_class="ovr", average="weighted")
        )
    except ValueError:
        output["macro_auroc_ovr"] = float("nan")
        output["weighted_auroc_ovr"] = float("nan")

    num_classes = probabilities.shape[1]
    one_hot = np.zeros((len(y_true), num_classes), dtype=np.float32)
    one_hot[np.arange(len(y_true)), y_true] = 1.0

    average_precision_values: List[float] = []
    class_weights: List[float] = []

    for class_index in range(num_classes):
        positives = one_hot[:, class_index].sum()
        if positives <= 0:
            average_precision_values.append(np.nan)
            class_weights.append(0.0)
            continue

        average_precision_values.append(
            float(average_precision_score(one_hot[:, class_index], probabilities[:, class_index]))
        )
        class_weights.append(float(positives))

    ap_array = np.asarray(average_precision_values, dtype=np.float64)
    weight_array = np.asarray(class_weights, dtype=np.float64)

    output["macro_auprc_ovr"] = float(np.nanmean(ap_array))
    output["weighted_auprc_ovr"] = (
        float(np.nansum(ap_array * weight_array) / np.nansum(weight_array))
        if np.nansum(weight_array) > 0
        else float("nan")
    )

    return output


def compute_classwise_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    class_names: Sequence[str],
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = softmax_numpy(logits)
    y_pred = probabilities.argmax(axis=1)
    num_classes = len(class_names)
    labels = np.arange(num_classes)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )

    raw_confusion = confusion_matrix(y_true, y_pred, labels=labels)
    row_totals = raw_confusion.sum(axis=1, keepdims=True)
    normalized_confusion = np.divide(
        raw_confusion,
        row_totals,
        out=np.zeros_like(raw_confusion, dtype=np.float64),
        where=row_totals != 0,
    )

    total = int(raw_confusion.sum())
    rows: List[Dict[str, Any]] = []

    for class_index, class_name in enumerate(class_names):
        true_positive = int(raw_confusion[class_index, class_index])
        false_negative = int(raw_confusion[class_index, :].sum() - true_positive)
        false_positive = int(raw_confusion[:, class_index].sum() - true_positive)
        true_negative = int(total - true_positive - false_negative - false_positive)

        specificity_denominator = true_negative + false_positive
        specificity = (
            true_negative / specificity_denominator
            if specificity_denominator > 0
            else np.nan
        )

        binary_true = (y_true == class_index).astype(np.int64)
        if np.unique(binary_true).size == 2:
            class_auroc = float(
                roc_auc_score(binary_true, probabilities[:, class_index])
            )
            class_auprc = float(
                average_precision_score(binary_true, probabilities[:, class_index])
            )
        else:
            class_auroc = np.nan
            class_auprc = np.nan

        rows.append({
            "class_index": int(class_index),
            "class_name": str(class_name),
            "support": int(support[class_index]),
            "prevalence": float(support[class_index] / total) if total > 0 else np.nan,
            "predicted_n": int(raw_confusion[:, class_index].sum()),
            "precision": float(precision[class_index]),
            "recall_sensitivity": float(recall[class_index]),
            "specificity": float(specificity) if not np.isnan(specificity) else np.nan,
            "f1_score": float(f1[class_index]),
            "auroc_ovr": class_auroc,
            "auprc_ovr": class_auprc,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        })

    return pd.DataFrame(rows), raw_confusion, normalized_confusion


# ============================================================
# 10) INFERENCE, LATENCY, AND PREDICTION SAVING
# ============================================================
@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()

    all_y: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []
    all_row_ids: List[np.ndarray] = []
    spike_rates: List[float] = []

    for batch, labels, row_ids in tqdm(loader, desc="inference", leave=False):
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)

        with amp_autocast():
            logits, spike_rate = model(input_ids, attention_mask)

        all_y.append(labels.numpy())
        all_row_ids.append(row_ids.numpy())
        all_logits.append(logits.float().cpu().numpy())
        spike_rates.append(float(spike_rate.detach().float().cpu().item()))

    y_true = np.concatenate(all_y, axis=0)
    logits_array = np.concatenate(all_logits, axis=0)
    row_id_array = np.concatenate(all_row_ids, axis=0)
    spike_array = np.asarray(spike_rates, dtype=np.float64)

    extras = {
        "spike_rate_mean": float(spike_array.mean()) if len(spike_array) else 0.0,
        "spike_rate_min": float(spike_array.min()) if len(spike_array) else 0.0,
        "spike_rate_max": float(spike_array.max()) if len(spike_array) else 0.0,
    }

    return y_true, logits_array, row_id_array, extras


@torch.no_grad()
def benchmark_latency(
    model: nn.Module,
    loader: DataLoader,
    warmup_batches: int,
    measure_batches: int,
) -> float:
    model.eval()
    iterator = iter(loader)

    def get_next_batch():
        nonlocal iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(loader)
            return next(iterator)

    for _ in range(max(0, warmup_batches)):
        batch, _, _ = get_next_batch()
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        with amp_autocast():
            model(input_ids, attention_mask)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed_seconds = 0.0
    measured_samples = 0

    for _ in range(max(1, measure_batches)):
        batch, labels, _ = get_next_batch()
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        with amp_autocast():
            model(input_ids, attention_mask)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        elapsed_seconds += time.perf_counter() - start_time
        measured_samples += int(labels.shape[0])

    return 1000.0 * elapsed_seconds / max(measured_samples, 1)


def save_prediction_bundle(
    path: Path,
    y_true: np.ndarray,
    logits: np.ndarray,
    row_ids: np.ndarray,
    class_names: Sequence[str],
    model_name: str,
    seed: int,
) -> None:
    probabilities = softmax_numpy(logits).astype(np.float32)
    y_pred = probabilities.argmax(axis=1).astype(np.int64)

    np.savez_compressed(
        path,
        y_true=np.asarray(y_true, dtype=np.int64),
        y_pred=y_pred,
        logits=np.asarray(logits, dtype=np.float32),
        probabilities=probabilities,
        row_ids=np.asarray(row_ids, dtype=np.int64),
        class_names=np.asarray(list(class_names), dtype="U"),
        model_name=np.asarray(model_name),
        seed=np.asarray(seed, dtype=np.int64),
    )


# ============================================================
# 11) ENERGY PROXY AND PARAMETER COUNT
# ============================================================
EMAC_PJ = 4.6
EAC_PJ = 0.9


def energy_proxy_relative_to_dense_head(spike_rate: float) -> float:
    # This is an analytical proxy for the spiking component only.
    # It is not a measurement of total BERT-system energy consumption.
    return (EAC_PJ / EMAC_PJ) * float(spike_rate)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return int(total), int(trainable)


# ============================================================
# 12) NEURAL MODEL TRAINING
# ============================================================
def train_neural_model(
    model: nn.Module,
    model_name: str,
    run_seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_names: Sequence[str],
    focal_class_weights: torch.Tensor,
    spike_beta: float,
    use_focal: bool,
    run_dir: Path,
    config: CFG,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    if use_focal:
        loss_function: nn.Module = FocalLoss(
            gamma=config.FOCAL_GAMMA,
            alpha=focal_class_weights,
        ).to(DEVICE)
    else:
        loss_function = nn.CrossEntropyLoss()

    scaler = make_grad_scaler()
    best_validation_macro_f1 = -np.inf
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    history_rows: List[Dict[str, Any]] = []

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        epoch_spike_rates: List[float] = []

        progress = tqdm(
            train_loader,
            desc=f"{model_name} seed={run_seed} epoch={epoch}",
            leave=False,
        )

        for batch, labels, _ in progress:
            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with amp_autocast():
                logits, spike_rate = model(input_ids, attention_mask)
                task_loss = loss_function(logits, labels)
                loss = task_loss + float(spike_beta) * spike_rate

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()

            batch_size = int(labels.shape[0])
            total_loss += float(loss.detach().cpu().item()) * batch_size
            total_examples += batch_size
            epoch_spike_rates.append(float(spike_rate.detach().cpu().item()))

            progress.set_postfix(
                loss=f"{float(loss.detach().cpu().item()):.4f}",
                spike=f"{float(spike_rate.detach().cpu().item()):.4f}",
            )

        train_loss = total_loss / max(total_examples, 1)
        train_spike_rate = (
            float(np.mean(epoch_spike_rates)) if epoch_spike_rates else 0.0
        )

        validation_y, validation_logits, _, validation_extras = collect_predictions(
            model,
            val_loader,
        )
        validation_metrics = compute_overall_metrics(validation_y, validation_logits)
        validation_macro_f1 = validation_metrics["macro_f1"]

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_spike_rate": train_spike_rate,
            "validation_macro_f1": validation_macro_f1,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_spike_rate": validation_extras["spike_rate_mean"],
        })

        print(
            f"[{model_name} | seed={run_seed}] epoch={epoch} "
            f"train_loss={train_loss:.4f} "
            f"val_macro_f1={validation_macro_f1:.4f}"
        )

        if validation_macro_f1 > best_validation_macro_f1:
            best_validation_macro_f1 = validation_macro_f1
            # Keeping one best state in CPU memory prevents multi-GB disk usage.
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    pd.DataFrame(history_rows).to_csv(run_dir / "training_history.csv", index=False)

    if best_state_dict is None:
        raise RuntimeError(f"No valid model state was obtained for {model_name}.")

    model.load_state_dict(best_state_dict, strict=True)
    del best_state_dict
    gc.collect()

    test_y, test_logits, test_row_ids, test_extras = collect_predictions(
        model,
        test_loader,
    )

    latency_ms_per_sample = benchmark_latency(
        model,
        test_loader,
        warmup_batches=config.LATENCY_WARMUP_BATCHES,
        measure_batches=config.LATENCY_MEASURE_BATCHES,
    )

    overall_metrics = compute_overall_metrics(test_y, test_logits)
    classwise_df, raw_confusion, normalized_confusion = compute_classwise_metrics(
        test_y,
        test_logits,
        class_names,
    )

    classwise_df.insert(0, "seed", run_seed)
    classwise_df.insert(0, "model", model_name)
    classwise_df.to_csv(run_dir / "per_class_metrics.csv", index=False)

    pd.DataFrame(
        raw_confusion,
        index=class_names,
        columns=class_names,
    ).to_csv(run_dir / "confusion_matrix_raw.csv")

    pd.DataFrame(
        normalized_confusion,
        index=class_names,
        columns=class_names,
    ).to_csv(run_dir / "confusion_matrix_normalized.csv")

    if config.SAVE_TEST_PREDICTIONS:
        save_prediction_bundle(
            path=run_dir / "test_predictions.npz",
            y_true=test_y,
            logits=test_logits,
            row_ids=test_row_ids,
            class_names=class_names,
            model_name=model_name,
            seed=run_seed,
        )

    total_parameters, trainable_parameters = count_parameters(model)
    is_snn = model_name.startswith("SNN_")

    result: Dict[str, Any] = {
        "model": model_name,
        "seed": run_seed,
        "best_validation_macro_f1": float(best_validation_macro_f1),
        "test_accuracy": overall_metrics["accuracy"],
        "test_macro_f1": overall_metrics["macro_f1"],
        "test_weighted_f1": overall_metrics["weighted_f1"],
        "test_macro_precision": overall_metrics["macro_precision"],
        "test_macro_recall": overall_metrics["macro_recall"],
        "test_balanced_accuracy": overall_metrics["balanced_accuracy"],
        "test_macro_auroc_ovr": overall_metrics["macro_auroc_ovr"],
        "test_weighted_auroc_ovr": overall_metrics["weighted_auroc_ovr"],
        "test_macro_auprc_ovr": overall_metrics["macro_auprc_ovr"],
        "test_weighted_auprc_ovr": overall_metrics["weighted_auprc_ovr"],
        "test_spike_rate_mean": test_extras["spike_rate_mean"],
        "test_spike_rate_min": test_extras["spike_rate_min"],
        "test_spike_rate_max": test_extras["spike_rate_max"],
        "latency_ms_per_sample": float(latency_ms_per_sample),
        "parameters_total": total_parameters,
        "parameters_trainable": trainable_parameters,
        "head_energy_proxy_relative_to_dense": (
            energy_proxy_relative_to_dense_head(test_extras["spike_rate_mean"])
            if is_snn
            else 1.0
        ),
        "prediction_file": (
            str(run_dir / "test_predictions.npz")
            if config.SAVE_TEST_PREDICTIONS
            else ""
        ),
    }

    save_json(run_dir / "result.json", result)
    return result, classwise_df


# ============================================================
# 13) SUMMARIES
# ============================================================
def summarize_overall_results(results_df: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "test_accuracy",
        "test_macro_f1",
        "test_macro_precision",
        "test_macro_recall",
        "test_balanced_accuracy",
        "test_macro_auroc_ovr",
        "test_macro_auprc_ovr",
        "test_spike_rate_mean",
        "latency_ms_per_sample",
        "head_energy_proxy_relative_to_dense",
    ]

    rows: List[Dict[str, Any]] = []

    for model_name, model_frame in results_df.groupby("model"):
        row: Dict[str, Any] = {
            "model": model_name,
            "n_runs": int(len(model_frame)),
        }

        for metric in metric_columns:
            values = pd.to_numeric(model_frame[metric], errors="coerce")
            mean_value = float(values.mean())
            sd_value = float(values.std(ddof=1)) if values.notna().sum() > 1 else np.nan
            row[f"{metric}_mean"] = mean_value
            row[f"{metric}_sd"] = sd_value
            row[f"{metric}_mean_sd"] = format_mean_sd(mean_value, sd_value)

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_classwise_results(classwise_long: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1_score",
        "auroc_ovr",
        "auprc_ovr",
    ]

    grouped = classwise_long.groupby(
        ["model", "class_index", "class_name"],
        as_index=False,
    )

    rows: List[Dict[str, Any]] = []

    for keys, frame in grouped:
        model_name, class_index, class_name = keys
        row: Dict[str, Any] = {
            "model": model_name,
            "class_index": int(class_index),
            "class_name": class_name,
            "n_runs": int(frame["seed"].nunique()),
            "support": int(frame["support"].iloc[0]),
        }

        for metric in metrics:
            values = pd.to_numeric(frame[metric], errors="coerce")
            mean_value = float(values.mean())
            sd_value = float(values.std(ddof=1)) if values.notna().sum() > 1 else np.nan
            row[f"{metric}_mean"] = mean_value
            row[f"{metric}_sd"] = sd_value
            row[f"{metric}_mean_sd"] = format_mean_sd(mean_value, sd_value)

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 14) MAIN
# ============================================================
def main() -> None:
    print("=" * 72)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("AMP enabled:", AMP_ENABLED)
    print("=" * 72)

    set_seed(cfg.SPLIT_SEED)
    data = load_dataset(cfg)

    train_df, val_df, test_df = group_level_split(
        data,
        val_ratio=cfg.VAL_RATIO,
        test_ratio=cfg.TEST_RATIO,
        seed=cfg.SPLIT_SEED,
    )

    label_encoder = LabelEncoder()
    label_encoder.fit(data["super_group"].astype(str))
    class_names = list(label_encoder.classes_)
    ensure_all_train_classes(train_df, class_names)

    for frame in (train_df, val_df, test_df):
        frame["label"] = label_encoder.transform(frame["super_group"].astype(str))

    tokenizer = AutoTokenizer.from_pretrained(cfg.ENCODER_NAME, use_fast=True)

    train_cache = create_or_load_token_cache(train_df, "train", tokenizer, cfg)
    val_cache = create_or_load_token_cache(val_df, "validation", tokenizer, cfg)
    test_cache = create_or_load_token_cache(test_df, "test", tokenizer, cfg)

    data_fingerprint = hashlib.sha256(
        (
            str(train_cache["fingerprint"].item())
            + str(val_cache["fingerprint"].item())
            + str(test_cache["fingerprint"].item())
        ).encode("utf-8")
    ).hexdigest()

    # Include method-defining settings in the experiment ID so that changing
    # learning rate, epochs, spike penalty, or inference mode cannot silently
    # reuse stale results. RUN_SEEDS and model toggles are intentionally excluded
    # so that additional seeds/models can be appended to the same experiment.
    method_settings = {
        "encoder": cfg.ENCODER_NAME,
        "max_len": cfg.MAX_LEN,
        "batch_size": cfg.BATCH_SIZE,
        "epochs": cfg.EPOCHS,
        "learning_rate": cfg.LEARNING_RATE,
        "weight_decay": cfg.WEIGHT_DECAY,
        "dropout": cfg.DROPOUT,
        "grad_clip_norm": cfg.GRAD_CLIP_NORM,
        "use_amp": cfg.USE_AMP,
        "repeat_t": cfg.REPEAT_T,
        "spike_beta": cfg.SPIKE_BETA,
        "bpsn_recurrent_inference": cfg.BPSN_RECURRENT_INFERENCE,
        "focal_gamma": cfg.FOCAL_GAMMA,
        "focal_weight_clip_min": cfg.FOCAL_WEIGHT_CLIP_MIN,
        "focal_weight_clip_max": cfg.FOCAL_WEIGHT_CLIP_MAX,
    }
    method_fingerprint = hashlib.sha256(
        json.dumps(method_settings, sort_keys=True).encode("utf-8")
    ).hexdigest()
    experiment_fingerprint = hashlib.sha256(
        (data_fingerprint + method_fingerprint).encode("utf-8")
    ).hexdigest()

    experiment_dir = Path(cfg.OUT_DIR) / f"experiment_{experiment_fingerprint[:12]}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    save_json(experiment_dir / "config.json", asdict(cfg))
    save_json(
        experiment_dir / "dataset_summary.json",
        {
            "n_total": len(data),
            "n_train": len(train_df),
            "n_validation": len(val_df),
            "n_test": len(test_df),
            "n_classes": len(class_names),
            "class_names": class_names,
            "n_unique_groups_total": int(data["group_id"].nunique()),
            "data_fingerprint": data_fingerprint,
            "method_fingerprint": method_fingerprint,
            "experiment_fingerprint": experiment_fingerprint,
            "token_cache_train": str(train_cache["cache_path"].item()),
            "token_cache_validation": str(val_cache["cache_path"].item()),
            "token_cache_test": str(test_cache["cache_path"].item()),
        },
    )
    save_split_distribution(train_df, val_df, test_df, experiment_dir)

    pd.DataFrame({
        "class_index": np.arange(len(class_names)),
        "class_name": class_names,
    }).to_csv(experiment_dir / "class_mapping.csv", index=False)

    train_dataset = CachedTokenDataset(train_cache)
    val_dataset = CachedTokenDataset(val_cache)
    test_dataset = CachedTokenDataset(test_cache)

    focal_class_weights = compute_focal_class_weights(
        train_df["label"].to_numpy(dtype=np.int64),
        num_classes=len(class_names),
        config=cfg,
    )

    all_results: List[Dict[str, Any]] = []
    all_classwise: List[pd.DataFrame] = []

    neural_specs = enabled_neural_models(cfg)

    for run_seed in cfg.RUN_SEEDS:
        train_loader, val_loader, test_loader = make_loaders(
            train_dataset,
            val_dataset,
            test_dataset,
            run_seed,
            cfg,
        )

        for specification in neural_specs:
            model_name = specification["name"]
            run_dir = experiment_dir / "runs" / safe_filename(model_name) / f"seed_{run_seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            result_path = run_dir / "result.json"
            per_class_path = run_dir / "per_class_metrics.csv"
            prediction_path = run_dir / "test_predictions.npz"

            completed = (
                result_path.exists()
                and per_class_path.exists()
                and (prediction_path.exists() or not cfg.SAVE_TEST_PREDICTIONS)
            )

            if cfg.RESUME_COMPLETED_RUNS and completed:
                print(f"Skipping completed run: {model_name}, seed={run_seed}")
                with result_path.open("r", encoding="utf-8") as file:
                    all_results.append(json.load(file))
                all_classwise.append(pd.read_csv(per_class_path))
                continue

            print("\n" + "=" * 72)
            print(f"Model: {model_name} | seed={run_seed}")
            print("=" * 72)

            set_seed(run_seed)
            model = build_model(model_name, len(class_names), cfg)

            result, classwise = train_neural_model(
                model=model,
                model_name=model_name,
                run_seed=run_seed,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                class_names=class_names,
                focal_class_weights=focal_class_weights,
                spike_beta=float(specification["spike_beta"]),
                use_focal=bool(specification["focal"]),
                run_dir=run_dir,
                config=cfg,
            )

            all_results.append(result)
            all_classwise.append(classwise)

            del model
            gc.collect()
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(experiment_dir / "results_all_runs_long.csv", index=False)

    overall_summary = summarize_overall_results(results_df)
    overall_summary.to_csv(experiment_dir / "results_mean_sd.csv", index=False)

    classwise_long = pd.concat(all_classwise, ignore_index=True)
    classwise_long.to_csv(
        experiment_dir / "per_class_metrics_all_runs_long.csv",
        index=False,
    )

    classwise_summary = summarize_classwise_results(classwise_long)
    classwise_summary.to_csv(
        experiment_dir / "per_class_metrics_mean_sd.csv",
        index=False,
    )

    print("\n===== OVERALL RESULTS =====")
    display_columns = [
        "model",
        "seed",
        "test_accuracy",
        "test_macro_f1",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_auroc_ovr",
        "test_macro_auprc_ovr",
    ]
    print(results_df[display_columns].to_string(index=False))

    print("\nSaved experiment directory:")
    print(experiment_dir)
    print("\nToken caches are reused automatically in future runs.")
    print("Each completed model/seed run contains test_predictions.npz.")


if __name__ == "__main__":
    main()