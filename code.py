#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import gc
import glob
import contextlib
import copy
import csv
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import random
import re
import signal
import shutil
import shlex
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict, deque, OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import beta as beta_distribution
from scipy.stats import binomtest, norm, t as student_t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Sampler

PIPELINE_VERSION = "11.1.0"
LOGGER = logging.getLogger("esmc_solr_v11")
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA_ORDER)
NEGATIVE_AA = set("DE")
GLOBAL_FEATURE_NAMES = ["vu_length_component", "vu_negative_charge_component"]
VU_LENGTH_MEDIAN = 236.0
VU_LENGTH_IQR = 231.0
VU_NEGATIVE_MEDIAN = 0.126531
VU_NEGATIVE_IQR = 0.039934
VU_LENGTH_EFFECT = -0.215
VU_NEGATIVE_EFFECT = 0.150
VU_FEATURE_CLIP = 0.0
VU_SOURCE_DOI = "10.1371/journal.pone.0344883"
VU_FORMULA = "S=-0.215*(L-236)/231+0.150*(f_DE-0.126531)/0.039934"



@dataclass
class ModelConfig:
    backbone: str = "esmc"
    model_name: str = "biohub/ESMC-600M"
    model_revision: Optional[str] = None
    hf_cache_dir: Optional[str] = None
    offline: bool = False
    trust_remote_code: bool = False
    attention_backend: str = "sdpa"
    precision: str = "bf16"
    max_residues: int = 1000
    window_overlap: int = 128
    mix_last_n: int = 6
    layer_topk: int = 3
    latent_dim: int = 256
    dictionary_dim: int = 768
    topk_features: int = 48
    segment_kernel: int = 31
    segment_stride: int = 8
    upper_tail_fraction: float = 0.15
    prototypes_soluble: int = 3
    prototypes_insoluble: int = 8
    dropout: float = 0.12
    embedding_noise_std: float = 0.005
    use_layer_mixer: bool = True
    use_sparse_bottleneck: bool = True
    use_segment_tokenizer: bool = True
    use_film: bool = True
    use_prototypes: bool = True
    use_conditional_router: bool = True
    router_dim: int = 96
    router_entropy_floor: float = 0.35
    router_min_weight: float = 0.0
    router_balance_weight: float = 0.0
    use_residual_bottleneck: bool = True
    sparse_gate_target: float = 0.75
    segment_scales: Tuple[int, ...] = (15, 31, 63)
    scale_topk: int = 2
    scale_router_dim: int = 96
    uncertainty_temperature: float = 2.0
    minimum_segment_confidence: float = 0.10
    use_lora: bool = True
    lora_scope: str = "all"
    lora_last_n: int = 12
    lora_rank_min: int = 2
    lora_rank_max: int = 24
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_depth_power: float = 1.5
    lora_target: str = "attention_mlp"
    use_rslora: bool = True
    train_layer_norms: bool = True
    gradient_checkpointing: bool = False
    max_backbone_trainable_fraction: float = 0.05
    use_adaptive_loss_weighting: bool = False
    auxiliary_loss_budget: float = 0.10
    loss_weight_temperature: float = 1.0
    loss_scale_momentum: float = 0.98
    gce_mix_init: float = 0.08
    minimum_segment_valid_fraction: float = 0.50
    global_feature_clip: float = VU_FEATURE_CLIP
    global_feature_mode: str = "vu_prior"
    token_cache_size: int = 8192
    local_evidence_topk: int = 8
    tiny_hidden: int = 80
    tiny_layers: int = 4
    tiny_kernel: int = 9


@dataclass
class TrainConfig:
    seed: int = 42
    data_seed: int = 2026
    epochs: int = 12
    batch_size: int = 1
    eval_batch_size: int = 2
    grad_accum: int = 32
    adapter_lr: float = 8e-5
    head_lr: float = 2.5e-4
    lora_plus_ratio: float = 1.0
    norm_lr_multiplier: float = 1.0
    lora_weight_decay: float = 0.01
    norm_weight_decay: float = 0.01
    head_weight_decay: float = 0.01
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    warmup_start_factor: float = 0.0
    max_grad_norm: float = 1.0
    optimizer_eps: float = 1e-8
    patience: int = 4
    min_delta: float = 1e-4
    num_workers: int = 0
    deterministic: bool = True
    residue_mask_probability: float = 0.025
    label_smoothing: float = 0.01
    robust_gce_mix: float = 0.20
    gce_q: float = 0.7
    focal_mix: float = 0.0
    focal_gamma: float = 1.5
    class_balance_beta: float = 0.9999
    ranking_weight: float = 0.06
    reconstruction_weight: float = 0.012
    prototype_diversity_weight: float = 0.006
    prototype_utilization_weight: float = 0.004
    bottleneck_gate_weight: float = 0.004
    scale_balance_weight: float = 0.004
    router_entropy_weight: float = 0.002
    rdrop_weight: float = 0.10
    auxiliary_ramp_epochs: int = 3
    ema_decay: float = 0.999
    use_robust_objective: bool = True
    monitor_train_size: int = 1024
    label_quality_mode: str = "original"
    label_quality_min_weight: float = 0.20
    label_quality_power: float = 1.0
    label_exclude_fraction: float = 0.0
    resume: bool = True
    require_cuda_for_esmc: bool = True
    overfit_gap_tolerance: float = 0.06
    overfit_penalty: float = 0.0
    selection_mcc_weight: float = 0.50
    selection_auroc_weight: float = 0.50
    selection_f1_weight: float = 0.0
    selection_balanced_accuracy_weight: float = 0.0
    ema_on_device: bool = True
    checkpoint_every_steps: int = 100
    checkpoint_on_signal: bool = True
    strict_resume_config: bool = True
    nonfinite_policy: str = "skip"
    max_nonfinite_batches: int = 64
    max_nonfinite_fraction: float = 0.002
    max_consecutive_nonfinite: int = 8
    nonfinite_lr_backoff: float = 0.50
    nonfinite_backoff_patience: int = 2
    evaluation_max_nonfinite_batches: int = 16
    minimum_free_gpu_gib: float = 30.0


@dataclass
class EvalConfig:
    selection_fraction: float = 0.35
    probability_calibration_fraction: float = 0.25
    conformal_fraction: float = 0.20
    risk_control_fraction: float = 0.20
    mc_samples: int = 20
    retrieval_k: int = 15
    use_retrieval: bool = True
    conformal_alpha: float = 0.10
    conformal_mode: str = "mondrian"
    calibration_folds: int = 5
    risk_target: float = 0.10
    risk_confidence: float = 0.95
    risk_policy_selection_fraction: float = 0.50
    bootstrap_samples: int = 2000
    calibration_bins: int = 15
    threshold_objective: str = "mcc"
    calibrator_min_improvement: float = 5e-4
    risk_metric_fraction: float = 0.34
    risk_tuning_fraction: float = 0.33
    risk_targets: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
    generate_plots: bool = False
    plot_dpi: int = 160


@dataclass(frozen=True)
class ProteinRecord:
    identifier: str
    header: str
    sequence: str
    label: Optional[int]


@dataclass
class RunPaths:
    root: Path
    checkpoints: Path
    artifacts: Path
    tables: Path
    plots: Path
    predictions: Path
    logs: Path


class GracefulStopper:


    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self.requested = False
        self.signal_name: Optional[str] = None
        self._previous: Dict[int, Any] = {}
        self._count = 0

    def _handler(self, signum: int, _frame: Any) -> None:
        self._count += 1
        if self._count > 1:
            raise KeyboardInterrupt
        self.requested = True
        try:
            self.signal_name = signal.Signals(signum).name
        except Exception:
            self.signal_name = str(signum)
        LOGGER.warning("Received %s; checkpointing after the current optimizer step", self.signal_name)

    def install(self) -> None:
        if not self.enabled:
            return
        for candidate in (signal.SIGINT, signal.SIGTERM):
            try:
                self._previous[int(candidate)] = signal.getsignal(candidate)
                signal.signal(candidate, self._handler)
            except (ValueError, OSError, RuntimeError):
                continue

    def restore(self) -> None:
        for signum, previous in self._previous.items():
            try:
                signal.signal(signum, previous)
            except (ValueError, OSError, RuntimeError):
                pass
        self._previous.clear()




def configure_logging(log_file: Optional[Path] = None, verbose: bool = False) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def make_run_paths(output_dir: str | Path) -> RunPaths:
    root = Path(output_dir).resolve()
    paths = RunPaths(
        root=root,
        checkpoints=root / "checkpoints",
        artifacts=root / "artifacts",
        tables=root / "tables",
        plots=root / "plots",
        predictions=root / "predictions",
        logs=root / "logs",
    )
    for value in asdict(paths).values():
        Path(value).mkdir(parents=True, exist_ok=True)
    return paths


def set_seed(seed: int, deterministic: bool) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")



def seed_dataloader_worker(worker_id: int) -> None:
    """Deterministically seed Python/NumPy in each DataLoader worker."""
    worker_seed = int(torch.initial_seed() % (2 ** 32))
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def runtime_memory_cleanup() -> None:
    """Release reclaimable host/CUDA memory between expensive pipeline stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def atomic_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    if precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cuda", dtype=torch.float16)


def cosine_schedule(
    step: int,
    total_steps: int,
    warmup_steps: int,
    warmup_start_factor: float = 0.0,
) -> float:
    start = float(np.clip(warmup_start_factor, 0.0, 1.0))
    if warmup_steps > 0 and step < warmup_steps:
        progress = float(step + 1) / float(max(1, warmup_steps))
        return start + (1.0 - start) * progress
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def installed_package_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for name in ("torch", "transformers", "huggingface_hub", "esm", "numpy", "scipy", "scikit-learn", "matplotlib", "biopython", "faiss-cpu"):
        try:
            import importlib.metadata
            versions[name] = importlib.metadata.version(name)
        except Exception:
            versions[name] = None
    return versions


def write_environment_lock(paths: RunPaths) -> Dict[str, Any]:
    versions = installed_package_versions()
    exact = [f"{name}=={version}" for name, version in sorted(versions.items()) if version]
    (paths.root / "requirements_exact.txt").write_text("\n".join(exact) + "\n", encoding="utf-8")
    try:
        import importlib.metadata
        frozen = sorted(
            {
                f"{distribution.metadata.get('Name', distribution.name)}=={distribution.version}"
                for distribution in importlib.metadata.distributions()
                if distribution.version
            },
            key=str.lower,
        )
        freeze_text = "\n".join(frozen) + "\n"
    except Exception:
        freeze_text = ""
    (paths.root / "pip_freeze.txt").write_text(freeze_text, encoding="utf-8")
    report = {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": versions,
    }
    atomic_json_dump(report, paths.root / "environment_lock.json")
    return report


def runtime_manifest(paths: RunPaths, model_cfg: ModelConfig, train_cfg: TrainConfig, eval_cfg: EvalConfig) -> Dict[str, Any]:
    environment = write_environment_lock(paths)
    script_path = Path(__file__).resolve()
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "script_path": str(script_path),
        "script_sha256": sha256_file(script_path),
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "environment": environment,
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "evaluation_config": asdict(eval_cfg),
    }
    atomic_json_dump(manifest, paths.root / "run_manifest.json")
    return manifest




def normalize_sequence(raw: str) -> str:
    sequence = re.sub(r"\s+", "", raw).upper()
    valid = set(AA_ORDER + "BXZJUO")
    return "".join(character if character in valid else "X" for character in sequence)


def parse_binary_label(header: str) -> Optional[int]:
    match = re.search(r"(?:^|\s)A[-_]?([01])(?:\s|$)", header)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:[-_\s])([01])$", header.strip())
    return int(match.group(1)) if match else None


def read_fasta(path: str | Path, require_labels: bool = True) -> List[ProteinRecord]:
    fasta_path = Path(path)
    if not fasta_path.exists():
        raise FileNotFoundError(fasta_path)
    records: List[ProteinRecord] = []
    header: Optional[str] = None
    sequence_parts: List[str] = []

    def flush() -> None:
        nonlocal header, sequence_parts
        if header is None:
            return
        sequence = normalize_sequence("".join(sequence_parts))
        if not sequence:
            raise ValueError(f"Empty sequence: {header}")
        label = parse_binary_label(header)
        if require_labels and label is None:
            raise ValueError(f"Cannot parse label from FASTA header: {header}")
        records.append(ProteinRecord(header.split()[0], header, sequence, label))

    with fasta_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                header = line[1:].strip()
                sequence_parts = []
            else:
                if header is None:
                    raise ValueError(f"Sequence appears before first header in {fasta_path}")
                sequence_parts.append(line)
        flush()
    if not records:
        raise ValueError(f"No FASTA records in {fasta_path}")
    return records


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii", errors="ignore")).hexdigest()


def remove_train_overlaps(train_records: Sequence[ProteinRecord], references: Mapping[str, Sequence[ProteinRecord]]) -> Tuple[List[ProteinRecord], List[Dict[str, Any]]]:
    reference_hashes: Dict[str, List[str]] = defaultdict(list)
    for split_name, records in references.items():
        for record in records:
            reference_hashes[sequence_hash(record.sequence)].append(f"{split_name}:{record.identifier}")
    kept: List[ProteinRecord] = []
    removed: List[Dict[str, Any]] = []
    for record in train_records:
        digest = sequence_hash(record.sequence)
        if digest in reference_hashes:
            removed.append({"train_id": record.identifier, "label": record.label, "matched": reference_hashes[digest]})
        else:
            kept.append(record)
    return kept, removed

def splitmix64(value: int) -> int:
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return (value ^ (value >> 31)) & mask

def sequence_bottom_k_sketch(sequence: str, kmer_size: int, sketch_size: int) -> np.ndarray:
    alphabet = {character: index + 1 for index, character in enumerate(AA_ORDER + "BXZJUO")}
    values = [alphabet.get(character, 0) for character in sequence]
    sentinel = np.uint64((1 << 64) - 1)
    if len(values) < kmer_size:
        result = np.full(sketch_size, sentinel, dtype=np.uint64)
        result[0] = np.uint64(splitmix64(sum((index + 1) * value for index, value in enumerate(values))))
        return result
    base = 32
    base_power = base ** (kmer_size - 1)
    code = 0
    for value in values[:kmer_size]:
        code = code * base + value
    hashes = {splitmix64(code)}
    for index in range(kmer_size, len(values)):
        code = (code - values[index - kmer_size] * base_power) * base + values[index]
        hashes.add(splitmix64(code))
    array = np.fromiter(hashes, dtype=np.uint64)
    if len(array) > sketch_size:
        array = np.partition(array, sketch_size - 1)[:sketch_size]
    array.sort()
    if len(array) < sketch_size:
        array = np.concatenate((array, np.full(sketch_size - len(array), sentinel, dtype=np.uint64)))
    return array

def create_local_aligner() -> Any:
    try:
        from Bio.Align import PairwiseAligner
    except Exception as error:
        raise RuntimeError("Internal homology audit requires Biopython") from error
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    return aligner

def local_alignment_statistics(query: str, target: str, aligner: Any) -> Dict[str, float]:
    alignments = aligner.align(query, target)
    if len(alignments) == 0:
        return {"identity": 0.0, "query_coverage": 0.0, "target_coverage": 0.0, "aligned_residues": 0}
    alignment = alignments[0]
    matches = 0
    aligned_residues = 0
    for query_block, target_block in zip(alignment.aligned[0], alignment.aligned[1]):
        query_fragment = query[int(query_block[0]):int(query_block[1])]
        target_fragment = target[int(target_block[0]):int(target_block[1])]
        block_length = min(len(query_fragment), len(target_fragment))
        matches += sum(left == right for left, right in zip(query_fragment[:block_length], target_fragment[:block_length]))
        aligned_residues += block_length
    return {
        "identity": float(matches / max(1, aligned_residues)),
        "query_coverage": float(aligned_residues / max(1, len(query))),
        "target_coverage": float(aligned_residues / max(1, len(target))),
        "aligned_residues": int(aligned_residues),
    }

def internal_homology_audit(
    train_records: Sequence[ProteinRecord],
    references: Mapping[str, Sequence[ProteinRecord]],
    output_tsv: Path,
    min_identity: float,
    min_coverage: float,
    kmer_size: int,
    sketch_size: int,
    max_candidates: int,
) -> Tuple[Dict[str, Any], set[int]]:
    if sketch_size < 8 or sketch_size % 4 != 0:
        raise ValueError("homology_sketch_size must be at least 8 and divisible by 4")
    train_sketches = np.stack([sequence_bottom_k_sketch(record.sequence, kmer_size, sketch_size) for record in train_records])
    sentinel = np.uint64((1 << 64) - 1)
    index: Dict[int, List[int]] = defaultdict(list)
    maximum_bucket = 1024
    for train_index, sketch in enumerate(train_sketches):
        for value in sketch:
            if value == sentinel:
                continue
            bucket = index[int(value)]
            if len(bucket) < maximum_bucket:
                bucket.append(train_index)
    aligner = create_local_aligner()
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    matched_train: set[int] = set()
    examples: List[Dict[str, Any]] = []
    split_summary: Dict[str, Any] = {}
    with output_tsv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("split", "query_id", "train_id", "identity", "query_coverage", "train_coverage", "aligned_residues", "sketch_overlap"))
        for split_name, records in references.items():
            matched_queries = 0
            match_count = 0
            for query_record in records:
                query_sketch = sequence_bottom_k_sketch(query_record.sequence, kmer_size, sketch_size)
                candidate_counts: Counter[int] = Counter()
                query_values = query_sketch[query_sketch != sentinel]
                for value in query_values:
                    candidate_counts.update(index.get(int(value), ()))
                if not candidate_counts:
                    continue
                scored: List[Tuple[float, int]] = []
                for train_index, shared_count in candidate_counts.items():
                    train_values = train_sketches[train_index]
                    train_values = train_values[train_values != sentinel]
                    overlap = shared_count / max(1, min(len(query_values), len(train_values)))
                    scored.append((float(overlap), train_index))
                scored.sort(reverse=True)
                query_matched = False
                for sketch_overlap, train_index in scored[:max_candidates]:
                    statistics = local_alignment_statistics(query_record.sequence, train_records[train_index].sequence, aligner)
                    if (
                        statistics["identity"] >= min_identity
                        and statistics["query_coverage"] >= min_coverage
                        and statistics["target_coverage"] >= min_coverage
                    ):
                        query_matched = True
                        match_count += 1
                        matched_train.add(train_index)
                        row = {
                            "split": split_name,
                            "query_id": query_record.identifier,
                            "train_id": train_records[train_index].identifier,
                            "identity": statistics["identity"],
                            "query_coverage": statistics["query_coverage"],
                            "train_coverage": statistics["target_coverage"],
                            "aligned_residues": statistics["aligned_residues"],
                            "sketch_overlap": sketch_overlap,
                        }
                        writer.writerow((
                            split_name,
                            query_record.identifier,
                            train_records[train_index].identifier,
                            statistics["identity"],
                            statistics["query_coverage"],
                            statistics["target_coverage"],
                            statistics["aligned_residues"],
                            sketch_overlap,
                        ))
                        if len(examples) < 25:
                            examples.append(row)
                if query_matched:
                    matched_queries += 1
            split_summary[split_name] = {
                "queries": len(records),
                "matched_queries": matched_queries,
                "matched_query_fraction": float(matched_queries / max(1, len(records))),
                "qualifying_pairs": match_count,
            }
    report = {
        "method": "internal_bottom_k_lsh_plus_local_alignment",
        "min_identity": min_identity,
        "min_query_and_train_coverage": min_coverage,
        "kmer_size": kmer_size,
        "sketch_size": sketch_size,
        "max_alignment_candidates_per_query": max_candidates,
        "matched_train_sequences": len(matched_train),
        "splits": split_summary,
        "examples": examples,
        "pairs_tsv": str(output_tsv),
        "interpretation": "High-identity near-homology audit; use MMseqs2 for sensitive remote-homology analysis.",
    }
    return report, matched_train

def mmseqs_homology_audit(
    executable: str,
    train_records: Sequence[ProteinRecord],
    references: Mapping[str, Sequence[ProteinRecord]],
    work_dir: Path,
    output_tsv: Path,
    min_identity: float,
    min_coverage: float,
    threads: int,
) -> Tuple[Dict[str, Any], set[int]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    train_fasta = work_dir / "train_indexed.fasta"
    write_indexed_fasta(train_records, train_fasta, "train")
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    matched_train: set[int] = set()
    examples: List[Dict[str, Any]] = []
    split_summary: Dict[str, Any] = {}
    with output_tsv.open("w", newline="", encoding="utf-8") as merged_handle:
        merged_writer = csv.writer(merged_handle, delimiter="\t")
        merged_writer.writerow(("split", "query_id", "train_id", "identity", "query_coverage", "train_coverage", "evalue", "bits"))
        for split_name, records in references.items():
            query_fasta = work_dir / f"{split_name}_indexed.fasta"
            result_tsv = work_dir / f"{split_name}_vs_train.tsv"
            temporary = work_dir / f"tmp_{split_name}"
            write_indexed_fasta(records, query_fasta, split_name)
            command = [
                executable,
                "easy-search",
                str(query_fasta),
                str(train_fasta),
                str(result_tsv),
                str(temporary),
                "--min-seq-id",
                str(min_identity),
                "-c",
                str(min_coverage),
                "--cov-mode",
                "0",
                "--threads",
                str(max(1, threads)),
                "--format-output",
                "query,target,pident,qcov,tcov,evalue,bits",
            ]
            log_path = work_dir / f"{split_name}_mmseqs.log"
            with log_path.open("w", encoding="utf-8") as log_handle:
                completed = subprocess.run(command, stdout=log_handle, stderr=subprocess.STDOUT, check=False)
            if completed.returncode != 0:
                raise RuntimeError(f"MMseqs2 homology audit failed for {split_name}; see {log_path}")
            matched_queries: set[int] = set()
            match_count = 0
            if result_tsv.exists():
                with result_tsv.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        fields = line.rstrip("\n").split("\t")
                        if len(fields) != 7:
                            continue
                        query_name, target_name, pident, qcov, tcov, evalue, bits = fields
                        query_index = int(query_name.rsplit("_", 1)[1])
                        train_index = int(target_name.rsplit("_", 1)[1])
                        identity = float(pident) / 100.0 if float(pident) > 1.0 else float(pident)
                        query_coverage = float(qcov)
                        train_coverage = float(tcov)
                        if query_coverage > 1.0:
                            query_coverage /= 100.0
                        if train_coverage > 1.0:
                            train_coverage /= 100.0
                        if identity < min_identity or query_coverage < min_coverage or train_coverage < min_coverage:
                            continue
                        matched_queries.add(query_index)
                        matched_train.add(train_index)
                        match_count += 1
                        merged_writer.writerow((
                            split_name,
                            records[query_index].identifier,
                            train_records[train_index].identifier,
                            identity,
                            query_coverage,
                            train_coverage,
                            evalue,
                            bits,
                        ))
                        if len(examples) < 25:
                            examples.append({
                                "split": split_name,
                                "query_id": records[query_index].identifier,
                                "train_id": train_records[train_index].identifier,
                                "identity": identity,
                                "query_coverage": query_coverage,
                                "train_coverage": train_coverage,
                                "evalue": float(evalue),
                                "bits": float(bits),
                            })
            split_summary[split_name] = {
                "queries": len(records),
                "matched_queries": len(matched_queries),
                "matched_query_fraction": float(len(matched_queries) / max(1, len(records))),
                "qualifying_pairs": match_count,
            }
    version_process = subprocess.run([executable, "version"], capture_output=True, text=True, check=False)
    report = {
        "method": "mmseqs2_easy_search",
        "executable": executable,
        "version": (version_process.stdout or version_process.stderr).strip(),
        "min_identity": min_identity,
        "min_query_and_train_coverage": min_coverage,
        "matched_train_sequences": len(matched_train),
        "splits": split_summary,
        "examples": examples,
        "pairs_tsv": str(output_tsv),
    }
    return report, matched_train

def audit_train_holdout_homology(
    mode: str,
    train_records: Sequence[ProteinRecord],
    references: Mapping[str, Sequence[ProteinRecord]],
    paths: RunPaths,
    min_identity: float,
    min_coverage: float,
    kmer_size: int,
    sketch_size: int,
    max_candidates: int,
) -> Tuple[Dict[str, Any], set[int]]:
    if mode == "none":
        return {"method": "disabled", "matched_train_sequences": 0}, set()
    executable = shutil.which("mmseqs")
    selected_mode = "mmseqs" if mode == "auto" and executable else ("internal" if mode == "auto" else mode)
    output_tsv = paths.tables / "train_holdout_homology_pairs.tsv"
    if selected_mode == "mmseqs":
        if not executable:
            raise RuntimeError("homology_audit_mode=mmseqs but the mmseqs executable is unavailable")
        return mmseqs_homology_audit(
            executable,
            train_records,
            references,
            paths.artifacts / "mmseqs_homology_audit",
            output_tsv,
            min_identity,
            min_coverage,
            int(os.environ.get("ESMC_SOLR_CPU_THREADS", min(8, os.cpu_count() or 1))),
        )
    if selected_mode == "internal":
        return internal_homology_audit(
            train_records,
            references,
            output_tsv,
            min_identity,
            min_coverage,
            kmer_size,
            sketch_size,
            max_candidates,
        )
    raise ValueError("homology_audit_mode must be none, auto, mmseqs, or internal")

def remove_train_indices(records: Sequence[ProteinRecord], removed_indices: set[int]) -> Tuple[List[ProteinRecord], List[Dict[str, Any]]]:
    kept: List[ProteinRecord] = []
    removed: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        if index in removed_indices:
            removed.append({"train_index": index, "train_id": record.identifier, "label": record.label})
        else:
            kept.append(record)
    return kept, removed

def dataset_statistics(records: Sequence[ProteinRecord]) -> Dict[str, Any]:
    lengths = np.asarray([len(record.sequence) for record in records], dtype=np.int64)
    labels = [record.label for record in records if record.label is not None]
    hashes = [sequence_hash(record.sequence) for record in records]
    identifiers = [record.identifier for record in records]
    identifier_counts = Counter(identifiers)
    duplicate_identifiers = sorted(identifier for identifier, count in identifier_counts.items() if count > 1)
    return {
        "n": len(records),
        "class_counts": dict(Counter(labels)),
        "unique_sequences": len(set(hashes)),
        "duplicate_entries": len(records) - len(set(hashes)),
        "unique_identifiers": len(identifier_counts),
        "duplicate_identifier_count": len(duplicate_identifiers),
        "duplicate_identifier_examples": duplicate_identifiers[:20],
        "length_min": int(lengths.min()),
        "length_q25": float(np.quantile(lengths, 0.25)),
        "length_median": float(np.median(lengths)),
        "length_mean": float(lengths.mean()),
        "length_q75": float(np.quantile(lengths, 0.75)),
        "length_max": int(lengths.max()),
        "ambiguous_sequences": int(sum(any(aa not in AA_SET for aa in record.sequence) for record in records)),
    }


def audit_splits(splits: Mapping[str, Sequence[ProteinRecord]]) -> Dict[str, Any]:
    report: Dict[str, Any] = {"splits": {}, "exact_overlap": {}, "label_conflicts": []}
    split_maps: Dict[str, Dict[str, List[Tuple[str, Optional[int]]]]] = {}
    for name, records in splits.items():
        mapping: Dict[str, List[Tuple[str, Optional[int]]]] = defaultdict(list)
        for record in records:
            mapping[sequence_hash(record.sequence)].append((record.identifier, record.label))
        split_maps[name] = mapping
        report["splits"][name] = dataset_statistics(records)
        for digest, entries in mapping.items():
            if len({entry[1] for entry in entries}) > 1:
                report["label_conflicts"].append({"split": name, "hash": digest, "entries": entries})
    names = list(splits)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = sorted(set(split_maps[left]).intersection(split_maps[right]))
            conflicting = []
            for digest in overlap:
                if {x[1] for x in split_maps[left][digest]} != {x[1] for x in split_maps[right][digest]}:
                    conflicting.append(digest)
            report["exact_overlap"][f"{left}__{right}"] = {
                "count": len(overlap),
                "label_conflict_count": len(conflicting),
                "example_hashes": overlap[:20],
            }
    return report


def write_indexed_fasta(records: Sequence[ProteinRecord], path: Path, prefix: str) -> None:
    lines: List[str] = []
    for index, record in enumerate(records):
        lines.append(f">{prefix}_{index}")
        sequence = record.sequence
        for start in range(0, len(sequence), 80):
            lines.append(sequence[start:start + 80])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stratified_limit(records: Sequence[ProteinRecord], limit: int, seed: int) -> List[ProteinRecord]:
    if limit <= 0 or limit >= len(records):
        return list(records)
    labels = np.asarray([int(record.label) for record in records], dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected: List[int] = []
    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        target = min(len(indices), int(round(limit * len(indices) / len(records))))
        selected.extend(rng.choice(indices, target, replace=False).tolist())
    if len(selected) < limit:
        remaining = sorted(set(range(len(records))).difference(selected))
        selected.extend(rng.choice(remaining, min(limit - len(selected), len(remaining)), replace=False).tolist())
    rng.shuffle(selected)
    return [records[index] for index in selected[:limit]]


def stratified_multi_split(records: Sequence[ProteinRecord], fractions: Sequence[float], seed: int) -> List[List[ProteinRecord]]:
    if len(fractions) < 2 or not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Split fractions must contain at least two values and sum to 1.0")
    rng = np.random.default_rng(seed)
    outputs: List[List[ProteinRecord]] = [[] for _ in fractions]
    by_class: Dict[int, List[ProteinRecord]] = defaultdict(list)
    for record in records:
        if record.label is None:
            raise ValueError("Labeled validation data are required")
        by_class[int(record.label)].append(record)
    for label, label_records in by_class.items():
        if len(label_records) < len(fractions):
            raise ValueError(f"Class {label} has too few validation examples for {len(fractions)} independent splits")
        indices = np.arange(len(label_records))
        rng.shuffle(indices)
        raw = np.asarray(fractions, dtype=np.float64) * len(indices)
        counts = np.floor(raw).astype(int)
        counts = np.maximum(counts, 1)
        while counts.sum() > len(indices):
            reducible = np.flatnonzero(counts > 1)
            if len(reducible) == 0:
                raise ValueError("Validation data are too small for the requested independent splits")
            target = reducible[np.argmax(counts[reducible] - raw[reducible])]
            counts[target] -= 1
        while counts.sum() < len(indices):
            target = int(np.argmax(raw - counts))
            counts[target] += 1
        offset = 0
        for output, count in zip(outputs, counts):
            selected = indices[offset:offset + count]
            output.extend(label_records[index] for index in selected)
            offset += count
    for output in outputs:
        rng.shuffle(output)
    if any(len(output) == 0 for output in outputs):
        raise ValueError("Independent validation splits contain an empty partition")
    return outputs


def compute_global_features(sequence: str, mode: str = "vu_prior") -> np.ndarray:
    canonical = [aa for aa in sequence if aa in AA_SET]
    if not canonical:
        canonical = ["A"]
    counts = Counter(canonical)
    length = float(len(sequence))
    negative_fraction = float((counts["D"] + counts["E"]) / len(canonical))
    if mode == "v5_train_standardized":
        return np.asarray([math.log1p(length), negative_fraction], dtype=np.float32)
    if mode != "vu_prior":
        raise ValueError(f"Unknown global_feature_mode: {mode}")
    length_z = float((length - VU_LENGTH_MEDIAN) / VU_LENGTH_IQR)
    negative_z = float((negative_fraction - VU_NEGATIVE_MEDIAN) / VU_NEGATIVE_IQR)
    if VU_FEATURE_CLIP > 0:
        length_z = float(np.clip(length_z, -VU_FEATURE_CLIP, VU_FEATURE_CLIP))
        negative_z = float(np.clip(negative_z, -VU_FEATURE_CLIP, VU_FEATURE_CLIP))
    return np.asarray([VU_LENGTH_EFFECT * length_z, VU_NEGATIVE_EFFECT * negative_z], dtype=np.float32)


def vu_composite_score(sequence: str) -> float:
    return float(compute_global_features(sequence, "vu_prior").sum())


def compute_feature_normalization(records: Sequence[ProteinRecord], mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if mode == "vu_prior":
        return np.zeros(len(GLOBAL_FEATURE_NAMES), dtype=np.float32), np.ones(len(GLOBAL_FEATURE_NAMES), dtype=np.float32)
    matrix = np.stack([compute_global_features(record.sequence, mode) for record in records])
    return matrix.mean(axis=0).astype(np.float32), matrix.std(axis=0).clip(1e-6).astype(np.float32)


def record_key(record: ProteinRecord) -> str:
    return sequence_hash(record.sequence)


def validate_binary_records(records: Sequence[ProteinRecord], name: str) -> None:
    labels = [record.label for record in records]
    if any(label not in (0, 1) for label in labels):
        raise ValueError(f"{name} contains missing or invalid labels")
    if len(set(labels)) != 2:
        raise ValueError(f"{name} must contain both classes")


def deduplicate_merged_records(
    split_records: Mapping[str, Sequence[ProteinRecord]],
    conflict_policy: str = "drop",
) -> Tuple[List[ProteinRecord], Dict[str, Any]]:
    if conflict_policy not in {"drop", "majority"}:
        raise ValueError("conflict_policy must be drop or majority")
    grouped: Dict[str, List[Tuple[str, ProteinRecord]]] = defaultdict(list)
    for source_name, records in split_records.items():
        for record in records:
            grouped[record_key(record)].append((source_name, record))
    retained: List[ProteinRecord] = []
    duplicate_groups = 0
    conflict_groups = 0
    dropped_conflicts: List[Dict[str, Any]] = []
    duplicate_examples: List[Dict[str, Any]] = []
    for key, entries in grouped.items():
        labels = [int(record.label) for _, record in entries if record.label is not None]
        sources = sorted({source for source, _ in entries})
        if len(entries) > 1:
            duplicate_groups += 1
            if len(duplicate_examples) < 50:
                duplicate_examples.append({
                    "sequence_hash": key,
                    "copies": len(entries),
                    "labels": sorted(set(labels)),
                    "sources": sources,
                    "identifiers": [record.identifier for _, record in entries[:10]],
                })
        unique_labels = sorted(set(labels))
        if len(unique_labels) > 1:
            conflict_groups += 1
            if conflict_policy == "drop":
                if len(dropped_conflicts) < 100:
                    dropped_conflicts.append({"sequence_hash": key, "labels": unique_labels, "sources": sources})
                continue
            counts = Counter(labels)
            if len(counts) < 2 or counts.most_common(2)[0][1] == counts.most_common(2)[1][1]:
                if len(dropped_conflicts) < 100:
                    dropped_conflicts.append({"sequence_hash": key, "labels": unique_labels, "sources": sources, "reason": "tie"})
                continue
            majority_label = int(counts.most_common(1)[0][0])
            selected = next(record for _, record in entries if int(record.label) == majority_label)
        else:
            selected = entries[0][1]
        retained.append(selected)
    retained.sort(key=lambda record: (int(record.label), record_key(record)))
    report = {
        "input_records": int(sum(len(records) for records in split_records.values())),
        "input_records_by_source": {name: len(records) for name, records in split_records.items()},
        "unique_sequence_groups": len(grouped),
        "retained_records": len(retained),
        "duplicate_sequence_groups": duplicate_groups,
        "conflicting_sequence_groups": conflict_groups,
        "duplicate_examples": duplicate_examples,
        "dropped_conflicting_groups_count": conflict_groups if conflict_policy == "drop" else len(dropped_conflicts),
        "dropped_conflicting_group_examples": dropped_conflicts,
        "conflict_policy": conflict_policy,
    }
    return retained, report


def _quantile_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    if n_bins <= 1 or len(np.unique(values)) <= 1:
        return np.zeros(len(values), dtype=np.int64)
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) <= 2:
        return np.zeros(len(values), dtype=np.int64)
    return np.digitize(values, edges[1:-1], right=True).astype(np.int64)


def joint_stratification_labels(records: Sequence[ProteinRecord], n_bins: int) -> np.ndarray:
    labels = np.asarray([int(record.label) for record in records], dtype=np.int64)
    lengths = np.asarray([len(record.sequence) for record in records], dtype=np.float64)
    negative = np.asarray([
        sum(character in NEGATIVE_AA for character in record.sequence if character in AA_SET)
        / max(1, sum(character in AA_SET for character in record.sequence))
        for record in records
    ], dtype=np.float64)
    length_bins = _quantile_bins(lengths, n_bins)
    negative_bins = _quantile_bins(negative, n_bins)
    strata = np.asarray([f"{y}:{lb}:{nb}" for y, lb, nb in zip(labels, length_bins, negative_bins)], dtype=object)
    counts = Counter(strata.tolist())
    minimum = 4
    return np.asarray([value if counts[value] >= minimum else f"{label}:pooled" for value, label in zip(strata, labels)], dtype=object)


def build_resplit_homology_groups(
    records: Sequence[ProteinRecord],
    paths: RunPaths,
    executable_path: Optional[str],
    minimum_identity: float,
    minimum_coverage: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    executable = executable_path or shutil.which("mmseqs")
    if not executable:
        raise RuntimeError("MMseqs2 is required for the homolog-aware repartition. Install mmseqs or pass --mmseqs_executable.")
    executable = str(Path(executable).resolve()) if Path(executable).exists() else str(executable)
    work = paths.artifacts / "harmonized_resplit" / "mmseqs_clustering"
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "merged_indexed.fasta"
    write_indexed_fasta(records, fasta, "merged")
    prefix = work / "clusters"
    temporary = work / "tmp"
    command = [
        executable, "easy-cluster", str(fasta), str(prefix), str(temporary),
        "--min-seq-id", str(float(minimum_identity)),
        "-c", str(float(minimum_coverage)),
        "--cov-mode", "0",
        "--cluster-mode", "2",
        "--threads", str(max(1, int(os.environ.get("ESMC_SOLR_CPU_THREADS", min(8, os.cpu_count() or 1))))),
    ]
    log_path = work / "mmseqs_cluster.log"
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"MMseqs2 clustering failed; see {log_path}")
    cluster_tsv = Path(str(prefix) + "_cluster.tsv")
    if not cluster_tsv.exists():
        raise RuntimeError(f"MMseqs2 cluster mapping was not created: {cluster_tsv}")
    member_to_representative: Dict[int, int] = {}
    with cluster_tsv.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                continue
            representative_name, member_name = fields[:2]
            representative_index = int(representative_name.rsplit("_", 1)[1])
            member_index = int(member_name.rsplit("_", 1)[1])
            member_to_representative[member_index] = representative_index
    groups = np.asarray([member_to_representative.get(index, index) for index in range(len(records))], dtype=np.int64)
    counts = Counter(groups.tolist())
    version_process = subprocess.run([executable, "version"], capture_output=True, text=True, check=False)
    report = {
        "method": "mmseqs2_easy_cluster",
        "group_control_applied": True,
        "executable": executable,
        "version": (version_process.stdout or version_process.stderr).strip(),
        "minimum_identity": float(minimum_identity),
        "minimum_coverage": float(minimum_coverage),
        "n_clusters": len(counts),
        "largest_cluster": max(counts.values()) if counts else 0,
        "singleton_clusters": int(sum(value == 1 for value in counts.values())),
        "cluster_mapping": str(cluster_tsv),
        "command": command,
        "log": str(log_path),
    }
    return groups, report


def _single_harmonized_split_indices(
    labels: np.ndarray,
    strata: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    groups: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fractions = np.asarray([train_fraction, validation_fraction, test_fraction], dtype=np.float64)
    indices = np.arange(len(labels), dtype=np.int64)
    if groups is None:
        holdout_fraction = validation_fraction + test_fraction
        relative_test = test_fraction / holdout_fraction
        outer = StratifiedShuffleSplit(n_splits=1, test_size=holdout_fraction, random_state=seed)
        try:
            train_indices, holdout_indices = next(outer.split(indices, strata))
        except ValueError:
            train_indices, holdout_indices = next(outer.split(indices, labels))
        inner = StratifiedShuffleSplit(n_splits=1, test_size=relative_test, random_state=seed + 1)
        try:
            validation_local, test_local = next(inner.split(holdout_indices, strata[holdout_indices]))
        except ValueError:
            validation_local, test_local = next(inner.split(holdout_indices, labels[holdout_indices]))
        return train_indices, holdout_indices[validation_local], holdout_indices[test_local]
    rng = np.random.default_rng(seed)
    unique_strata = sorted(set(strata.tolist()))
    stratum_index = {value: index for index, value in enumerate(unique_strata)}
    group_members: Dict[int, List[int]] = defaultdict(list)
    for index, group in enumerate(np.asarray(groups, dtype=np.int64).tolist()):
        group_members[int(group)].append(index)
    group_vectors: Dict[int, np.ndarray] = {}
    for group, members in group_members.items():
        vector = np.zeros(len(unique_strata), dtype=np.float64)
        for index in members:
            vector[stratum_index[strata[index]]] += 1.0
        group_vectors[group] = vector
    total_vector = np.sum(np.stack(list(group_vectors.values())), axis=0)
    target_vectors = fractions[:, None] * total_vector[None, :]
    target_sizes = fractions * len(labels)
    assigned_vectors = np.zeros_like(target_vectors)
    assigned_sizes = np.zeros(3, dtype=np.float64)
    assignments: Dict[int, int] = {}
    ordered_groups = list(group_members)
    jitter = {group: float(rng.random()) for group in ordered_groups}
    ordered_groups.sort(key=lambda group: (-len(group_members[group]), jitter[group]))
    for group in ordered_groups:
        vector = group_vectors[group]
        size = float(len(group_members[group]))
        scores = []
        for split_index in range(3):
            projected_vectors = assigned_vectors.copy()
            projected_sizes = assigned_sizes.copy()
            projected_vectors[split_index] += vector
            projected_sizes[split_index] += size
            normalized_error = (projected_vectors - target_vectors) / np.sqrt(target_vectors + 1.0)
            size_error = (projected_sizes - target_sizes) / np.sqrt(target_sizes + 1.0)
            overflow = np.maximum(projected_vectors - target_vectors, 0.0) / np.sqrt(target_vectors + 1.0)
            score = float(np.mean(normalized_error ** 2) + 0.5 * np.mean(size_error ** 2) + 2.0 * np.mean(overflow ** 2))
            score += float(rng.random()) * 1e-10
            scores.append(score)
        selected = int(np.argmin(scores))
        assignments[group] = selected
        assigned_vectors[selected] += vector
        assigned_sizes[selected] += size
    outputs = [[], [], []]
    for group, members in group_members.items():
        outputs[assignments[group]].extend(members)
    for split_index in range(3):
        rng.shuffle(outputs[split_index])
    class_counts = np.asarray([[np.sum(labels[np.asarray(output, dtype=np.int64)] == label) for label in (0, 1)] for output in outputs])
    for split_index in range(3):
        for label in (0, 1):
            if class_counts[split_index, label] > 0:
                continue
            donors = [index for index in range(3) if class_counts[index, label] > 1]
            if not donors:
                raise RuntimeError("Homology groups prevent all splits from containing both classes")
            donor = max(donors, key=lambda index: class_counts[index, label])
            candidate_groups = [group for group, target in assignments.items() if target == donor and any(labels[index] == label for index in group_members[group])]
            candidate_groups.sort(key=lambda group: len(group_members[group]))
            moved = candidate_groups[0]
            assignments[moved] = split_index
            outputs[donor] = [index for index in outputs[donor] if index not in set(group_members[moved])]
            outputs[split_index].extend(group_members[moved])
            class_counts[donor] = [np.sum(labels[np.asarray(outputs[donor], dtype=np.int64)] == current) for current in (0, 1)]
            class_counts[split_index] = [np.sum(labels[np.asarray(outputs[split_index], dtype=np.int64)] == current) for current in (0, 1)]
    return tuple(np.asarray(output, dtype=np.int64) for output in outputs)


def _split_balance_score(
    records: Sequence[ProteinRecord],
    selected_indices: Sequence[np.ndarray],
    target_fractions: Sequence[float],
    strata: np.ndarray,
) -> float:
    labels = np.asarray([int(record.label) for record in records], dtype=np.float64)
    lengths = np.asarray([len(record.sequence) for record in records], dtype=np.float64)
    negative = np.asarray([
        sum(character in NEGATIVE_AA for character in record.sequence if character in AA_SET)
        / max(1, sum(character in AA_SET for character in record.sequence))
        for record in records
    ], dtype=np.float64)
    vu_scores = np.asarray([vu_composite_score(record.sequence) for record in records], dtype=np.float64)
    arrays = (labels, lengths, negative, vu_scores)
    means = [float(values.mean()) for values in arrays]
    scales = [float(values.std()) + 1e-8 for values in arrays]
    unique_strata = sorted(set(strata.tolist()))
    overall_strata = np.asarray([np.mean(strata == value) for value in unique_strata], dtype=np.float64)
    total = 0.0
    n = len(records)
    for indices, target_fraction in zip(selected_indices, target_fractions):
        size_fraction = len(indices) / max(1, n)
        total += 20.0 * (size_fraction - target_fraction) ** 2
        for values, global_mean, scale in zip(arrays, means, scales):
            total += ((float(values[indices].mean()) - global_mean) / scale) ** 2
        split_strata = np.asarray([np.mean(strata[indices] == value) for value in unique_strata], dtype=np.float64)
        total += 2.0 * float(np.mean(np.abs(split_strata - overall_strata)))
    return float(total)


def harmonized_resplit(
    records: Sequence[ProteinRecord],
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    stratification_bins: int,
    groups: Optional[np.ndarray] = None,
) -> Tuple[List[ProteinRecord], List[ProteinRecord], List[ProteinRecord], Dict[str, Any]]:
    fractions = np.asarray([train_fraction, validation_fraction, test_fraction], dtype=np.float64)
    if np.any(fractions <= 0) or not math.isclose(float(fractions.sum()), 1.0, abs_tol=1e-8):
        raise ValueError("Resplit fractions must be positive and sum to 1")
    labels = np.asarray([int(record.label) for record in records], dtype=np.int64)
    strata = joint_stratification_labels(records, stratification_bins)
    selected_indices = _single_harmonized_split_indices(
        labels, strata, train_fraction, validation_fraction, test_fraction, int(seed), groups
    )
    if any(len(indices) == 0 or len(np.unique(labels[indices])) != 2 for indices in selected_indices):
        raise RuntimeError("The fixed-seed repartition did not produce three non-empty binary splits")
    output = [[records[int(index)] for index in selected] for selected in selected_indices]
    rng = np.random.default_rng(seed)
    for current in output:
        rng.shuffle(current)
    balance_score = _split_balance_score(records, selected_indices, fractions, strata)
    names = ("train", "validation", "test")
    report = {
        "method": "fixed-seed randomized homolog-group-aware stratification by label, length and negative-charge quantiles",
        "seed": int(seed),
        "distribution_balance_score": float(balance_score),
        "fractions": dict(zip(names, fractions.tolist())),
        "stratification_bins": int(stratification_bins),
        "sizes": {name: len(current) for name, current in zip(names, output)},
        "class_counts": {name: dict(Counter(int(record.label) for record in current)) for name, current in zip(names, output)},
        "length_summary": {name: dataset_statistics(current) for name, current in zip(names, output)},
        "negative_fraction_means": {
            name: float(np.mean([
                sum(character in NEGATIVE_AA for character in record.sequence if character in AA_SET)
                / max(1, sum(character in AA_SET for character in record.sequence))
                for record in current
            ])) for name, current in zip(names, output)
        },
        "vu_score_means": {name: float(np.mean([vu_composite_score(record.sequence) for record in current])) for name, current in zip(names, output)},
        "homology_group_control_applied": groups is not None,
        "selection_rule": "one prespecified random seed; no candidate split search and no model or test metric is used",
    }
    return output[0], output[1], output[2], report


def prepare_merged_resplit(args: argparse.Namespace, paths: RunPaths) -> Tuple[List[ProteinRecord], List[ProteinRecord], List[ProteinRecord], Dict[str, Any]]:
    original = {
        "original_train": read_fasta(args.train_fasta, True),
        "original_validation": read_fasta(args.val_fasta, True),
        "original_test": read_fasta(args.test_fasta, True),
    }
    merged, deduplication = deduplicate_merged_records(original, args.resplit_conflict_policy)
    groups, homology_grouping = build_resplit_homology_groups(
        merged,
        paths,
        args.mmseqs_executable,
        args.resplit_cluster_identity,
        args.resplit_cluster_coverage,
    )
    train_records, validation_records, test_records, split_report = harmonized_resplit(
        merged,
        args.resplit_train_fraction,
        args.resplit_val_fraction,
        args.resplit_test_fraction,
        args.data_seed,
        args.resplit_stratification_bins,
        groups,
    )
    data_dir = paths.artifacts / "harmonized_resplit"
    write_records_fasta(train_records, data_dir / "train_resplit.fasta")
    write_records_fasta(validation_records, data_dir / "validation_resplit.fasta")
    write_records_fasta(test_records, data_dir / "test_resplit.fasta")
    report = {
        "protocol": "merge_all_exact_deduplicate_mmseqs_group_random_repartition",
        "published_global_feature_prior": {"doi": VU_SOURCE_DOI, "formula": VU_FORMULA},
        "deduplication": deduplication,
        "homology_grouping": homology_grouping,
        "resplit": split_report,
        "files": {
            "train": str(data_dir / "train_resplit.fasta"),
            "validation": str(data_dir / "validation_resplit.fasta"),
            "test": str(data_dir / "test_resplit.fasta"),
        },
    }
    atomic_json_dump(report, paths.tables / "harmonized_resplit_report.json")
    return train_records, validation_records, test_records, report

def inject_label_noise(
    records: Sequence[ProteinRecord],
    rate: float,
    mode: str,
    seed: int,
) -> Tuple[List[ProteinRecord], List[Dict[str, Any]]]:
    if rate <= 0:
        return list(records), []
    if not 0.0 <= rate < 1.0:
        raise ValueError("label_noise_rate must be in [0, 1)")
    if mode not in {"symmetric", "zero_to_one", "one_to_zero"}:
        raise ValueError("label_noise_mode must be symmetric, zero_to_one, or one_to_zero")
    eligible = [
        index for index, record in enumerate(records)
        if record.label is not None and (
            mode == "symmetric" or
            (mode == "zero_to_one" and int(record.label) == 0) or
            (mode == "one_to_zero" and int(record.label) == 1)
        )
    ]
    rng = np.random.default_rng(seed)
    count = min(len(eligible), int(round(rate * len(records))))
    selected = set(rng.choice(eligible, size=count, replace=False).tolist()) if count > 0 else set()
    output = []
    changes = []
    for index, record in enumerate(records):
        if index in selected:
            new_label = 1 - int(record.label)
            output.append(ProteinRecord(record.identifier, record.header, record.sequence, new_label))
            changes.append({"identifier": record.identifier, "original_label": int(record.label), "noisy_label": new_label})
        else:
            output.append(record)
    return output, changes

def read_label_quality_file(path: Optional[str | Path]) -> Dict[str, Dict[str, float]]:
    if not path:
        return {}
    result: Dict[str, Dict[str, float]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        if "quality_score" not in fields or not ({"sequence_hash", "identifier"} & fields):
            raise ValueError("Label-quality CSV must contain quality_score and sequence_hash or identifier")
        for row in reader:
            key = str(row.get("sequence_hash") or row.get("identifier") or "").strip()
            if not key:
                continue
            if key in result:
                raise ValueError(f"Duplicate key in label-quality CSV: {key}")
            quality = float(np.clip(float(row["quality_score"]), 0.0, 1.0))
            p1_value = row.get("soft_probability_1", row.get("mean_probability", ""))
            p1 = float(p1_value) if p1_value not in (None, "") else float("nan")
            result[key] = {
                "quality_score": quality,
                "soft_probability_1": float(np.clip(p1, 0.0, 1.0)) if np.isfinite(p1) else float("nan"),
                "suspected_label_issue": float(row.get("suspected_label_issue", 0) or 0),
            }
    return result

def apply_label_quality_filter(
    records: Sequence[ProteinRecord],
    quality: Mapping[str, Mapping[str, float]],
    exclude_fraction: float,
) -> Tuple[List[ProteinRecord], List[Dict[str, Any]]]:
    if exclude_fraction <= 0 or not quality:
        return list(records), []
    if not 0.0 <= exclude_fraction < 1.0:
        raise ValueError("label_exclude_fraction must be in [0, 1)")
    scored = []
    for index, record in enumerate(records):
        score = float(quality.get(record_key(record), quality.get(record.identifier, {})).get("quality_score", 1.0))
        scored.append((score, index, record))
    remove_count = int(math.floor(len(scored) * exclude_fraction))
    removed_indices = {index for _, index, _ in sorted(scored, key=lambda item: (item[0], item[1]))[:remove_count]}
    kept, removed = [], []
    for index, record in enumerate(records):
        if index in removed_indices:
            removed.append({
                "identifier": record.identifier,
                "label": record.label,
                "quality_score": float(quality.get(record_key(record), quality.get(record.identifier, {})).get("quality_score", 1.0)),
            })
        else:
            kept.append(record)
    return kept, removed


def label_quality_summary(
    records: Sequence[ProteinRecord],
    quality: Mapping[str, Mapping[str, float]],
) -> Dict[str, Any]:
    values = np.asarray([
        float(quality.get(record_key(record), quality.get(record.identifier, {})).get("quality_score", 1.0))
        for record in records
    ], dtype=np.float64)
    return {
        "n_records": len(records),
        "n_with_quality": int(sum(record_key(record) in quality or record.identifier in quality for record in records)),
        "mean_quality": float(values.mean()) if len(values) else float("nan"),
        "median_quality": float(np.median(values)) if len(values) else float("nan"),
        "minimum_quality": float(values.min()) if len(values) else float("nan"),
        "suspected_issue_count": int(sum(float(quality.get(record_key(record), quality.get(record.identifier, {})).get("suspected_label_issue", 0.0)) >= 0.5 for record in records)),
    }



class TinyProteinTokenizer:
    def __init__(self):
        tokens = ["<pad>", "<cls>", "<eos>", "<mask>", "<unk>"] + list(AA_ORDER) + list("BXZJUO")
        self.token_to_id = {token: index for index, token in enumerate(tokens)}
        self.pad_token_id = self.token_to_id["<pad>"]
        self.cls_token_id = self.token_to_id["<cls>"]
        self.eos_token_id = self.token_to_id["<eos>"]
        self.mask_token_id = self.token_to_id["<mask>"]
        self.unk_token_id = self.token_to_id["<unk>"]
        self.vocab_size = len(tokens)

    def __call__(self, sequences: Sequence[str], return_tensors: str = "pt", padding: bool = True, return_special_tokens_mask: bool = True, **_: Any) -> Dict[str, torch.Tensor]:
        rows = [[self.cls_token_id] + [self.token_to_id.get(aa, self.unk_token_id) for aa in sequence] + [self.eos_token_id] for sequence in sequences]
        max_length = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), max_length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), max_length), dtype=torch.long)
        special_tokens_mask = torch.ones((len(rows), max_length), dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, :len(row)] = torch.tensor(row)
            attention_mask[index, :len(row)] = 1
            special_tokens_mask[index, 1:len(row) - 1] = 0
        return {"input_ids": input_ids, "attention_mask": attention_mask, "special_tokens_mask": special_tokens_mask}


class ProteinDataset(Dataset):
    def __init__(
        self,
        records: Sequence[ProteinRecord],
        label_quality: Optional[Mapping[str, Mapping[str, float]]] = None,
        quality_mode: str = "original",
        minimum_weight: float = 0.20,
        quality_power: float = 1.0,
        feature_mode: str = "v5_train_standardized",
    ):
        self.records = list(records)
        self.features = [torch.from_numpy(compute_global_features(record.sequence, feature_mode)) for record in self.records]
        self.label_quality = dict(label_quality or {})
        self.quality_mode = quality_mode
        self.minimum_weight = float(minimum_weight)
        self.quality_power = float(quality_power)
        if quality_mode not in {"original", "weighted", "soft"}:
            raise ValueError("label_quality_mode must be original, weighted, or soft")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        entry = self.label_quality.get(record_key(record), self.label_quality.get(record.identifier, {}))
        quality = float(np.clip(float(entry.get("quality_score", 1.0)), 0.0, 1.0))
        weight = 1.0
        if self.quality_mode in {"weighted", "soft"}:
            weight = max(self.minimum_weight, quality ** self.quality_power)
        soft_target = None
        if self.quality_mode == "soft" and record.label is not None:
            p1 = float(entry.get("soft_probability_1", float("nan")))
            if np.isfinite(p1):
                one_hot = np.asarray([1.0 - int(record.label), int(record.label)], dtype=np.float32)
                model_target = np.asarray([1.0 - p1, p1], dtype=np.float32)
                soft_target = quality * one_hot + (1.0 - quality) * model_target
                soft_target = soft_target / np.clip(soft_target.sum(), 1e-8, None)
        return {
            "record": record,
            "global_features": self.features[index],
            "sample_weight": torch.tensor(weight, dtype=torch.float32),
            "soft_target": None if soft_target is None else torch.tensor(soft_target, dtype=torch.float32),
            "quality_score": torch.tensor(quality, dtype=torch.float32),
        }


@dataclass(frozen=True)
class WindowSlice:
    sequence: str
    start: int
    end: int
    inverse_coverage: np.ndarray


def full_coverage_window_slices(sequence: str, size: int, overlap: int) -> List[WindowSlice]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid window configuration")
    if len(sequence) <= size:
        return [WindowSlice(sequence, 0, len(sequence), np.ones(len(sequence), dtype=np.float32))]
    stride = size - overlap
    starts = list(range(0, len(sequence) - size + 1, stride))
    final_start = len(sequence) - size
    if starts[-1] != final_start:
        starts.append(final_start)
    coverage = np.zeros(len(sequence), dtype=np.int32)
    for start in starts:
        coverage[start:start + size] += 1
    if np.any(coverage == 0):
        raise RuntimeError("Windowing failed to cover the entire sequence")
    inverse = 1.0 / coverage.astype(np.float32)
    return [
        WindowSlice(sequence[start:start + size], start, start + size, inverse[start:start + size].copy())
        for start in starts
    ]


def full_coverage_windows(sequence: str, size: int, overlap: int) -> List[str]:
    return [window.sequence for window in full_coverage_window_slices(sequence, size, overlap)]


class ProteinCollator:
    def __init__(self, tokenizer: Any, model_cfg: ModelConfig, feature_mean: np.ndarray, feature_std: np.ndarray, training: bool, mask_probability: float):
        self.tokenizer = tokenizer
        self.model_cfg = model_cfg
        self.feature_mean = torch.tensor(feature_mean, dtype=torch.float32)
        self.feature_std = torch.tensor(feature_std, dtype=torch.float32).clamp_min(1e-6)
        self.training = training
        self.mask_probability = mask_probability
        self.cache_size = max(0, int(model_cfg.token_cache_size))
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def _encode_record(self, record: ProteinRecord) -> Dict[str, Any]:
        key = f"{record_key(record)}:{self.model_cfg.max_residues}:{self.model_cfg.window_overlap}"
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        slices = full_coverage_window_slices(record.sequence, self.model_cfg.max_residues, self.model_cfg.window_overlap)
        windows = [item.sequence for item in slices]
        encoded = self.tokenizer(windows, return_tensors="pt", padding=True, truncation=False, return_special_tokens_mask=True)
        input_ids = encoded["input_ids"].long()
        attention_mask = encoded["attention_mask"].long()
        special_mask = encoded.get("special_tokens_mask")
        if special_mask is None:
            special_mask = torch.zeros_like(attention_mask)
            special_mask[:, 0] = 1
            last = attention_mask.sum(dim=1).clamp_min(1) - 1
            special_mask[torch.arange(len(last)), last] = 1
        residue_mask = attention_mask.bool() & ~special_mask.bool()
        residue_coverage_weight = torch.zeros_like(attention_mask, dtype=torch.float32)
        for index, item in enumerate(slices):
            positions = torch.nonzero(residue_mask[index], as_tuple=False).flatten()
            usable = min(len(positions), len(item.inverse_coverage))
            if usable:
                residue_coverage_weight[index, positions[:usable]] = torch.from_numpy(item.inverse_coverage[:usable])
        payload = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "special_mask": special_mask.long(),
            "residue_coverage_weight": residue_coverage_weight,
            "window_starts": [item.start for item in slices],
            "window_ends": [item.end for item in slices],
            "window_lengths": [len(item.sequence) for item in slices],
            "window_coverage_mass": [float(item.inverse_coverage.sum()) for item in slices],
        }
        if self.cache_size > 0:
            self._cache[key] = payload
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return payload

    @staticmethod
    def _pad_2d(tensors: Sequence[torch.Tensor], value: int | float) -> torch.Tensor:
        rows = sum(tensor.shape[0] for tensor in tensors)
        width = max(tensor.shape[1] for tensor in tensors)
        output = tensors[0].new_full((rows, width), value)
        offset = 0
        for tensor in tensors:
            output[offset:offset + tensor.shape[0], :tensor.shape[1]] = tensor
            offset += tensor.shape[0]
        return output

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        owners: List[int] = []
        records: List[ProteinRecord] = []
        features: List[torch.Tensor] = []
        sample_weights: List[torch.Tensor] = []
        quality_scores: List[torch.Tensor] = []
        soft_targets: List[Optional[torch.Tensor]] = []
        encoded_records: List[Dict[str, Any]] = []
        window_starts: List[int] = []
        window_ends: List[int] = []
        window_lengths: List[int] = []
        window_coverage_mass: List[float] = []
        for owner, sample in enumerate(samples):
            record = sample["record"]
            encoded = self._encode_record(record)
            encoded_records.append(encoded)
            n_windows = encoded["input_ids"].shape[0]
            owners.extend([owner] * n_windows)
            window_starts.extend(encoded["window_starts"])
            window_ends.extend(encoded["window_ends"])
            window_lengths.extend(encoded["window_lengths"])
            window_coverage_mass.extend(encoded["window_coverage_mass"])
            records.append(record)
            features.append(sample["global_features"])
            sample_weights.append(sample["sample_weight"])
            quality_scores.append(sample["quality_score"])
            soft_targets.append(sample["soft_target"])
        pad_token_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        input_ids = self._pad_2d([value["input_ids"] for value in encoded_records], pad_token_id).long()
        attention_mask = self._pad_2d([value["attention_mask"] for value in encoded_records], 0).long()
        special_mask = self._pad_2d([value["special_mask"] for value in encoded_records], 1).long()
        residue_coverage_weight = self._pad_2d([value["residue_coverage_weight"] for value in encoded_records], 0.0).float()
        residue_mask = attention_mask.bool() & ~special_mask.bool()
        if self.training and self.mask_probability > 0:
            mask_token_id = getattr(self.tokenizer, "mask_token_id", None)
            if mask_token_id is None:
                mask_token_id = getattr(self.tokenizer, "unk_token_id", None)
            if mask_token_id is not None:
                random_mask = (torch.rand_like(input_ids, dtype=torch.float32) < self.mask_probability) & residue_mask
                input_ids = input_ids.masked_fill(random_mask, int(mask_token_id))
        normalized_features = (torch.stack(features) - self.feature_mean) / self.feature_std
        labels = None
        if all(record.label is not None for record in records):
            labels = torch.tensor([int(record.label) for record in records], dtype=torch.long)
        soft_target_tensor = None
        if all(target is not None for target in soft_targets):
            soft_target_tensor = torch.stack([target for target in soft_targets if target is not None])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "residue_mask": residue_mask,
            "residue_coverage_weight": residue_coverage_weight,
            "window_owner": torch.tensor(owners, dtype=torch.long),
            "window_starts": torch.tensor(window_starts, dtype=torch.long),
            "window_ends": torch.tensor(window_ends, dtype=torch.long),
            "window_lengths": torch.tensor(window_lengths, dtype=torch.long),
            "window_coverage_mass": torch.tensor(window_coverage_mass, dtype=torch.float32),
            "global_features": normalized_features.float(),
            "labels": labels,
            "sample_weights": torch.stack(sample_weights),
            "quality_scores": torch.stack(quality_scores),
            "soft_targets": soft_target_tensor,
            "ids": [record.identifier for record in records],
            "headers": [record.header for record in records],
            "sequences": [record.sequence for record in records],
        }



class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float, use_rslora: bool):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = rank
        self.scaling = alpha / (math.sqrt(rank) if use_rslora else rank)
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        update = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return base_output + update * self.scaling


def resolve_module_path(root: nn.Module, path: str) -> Optional[nn.Module]:
    current: Any = root
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current if isinstance(current, nn.Module) else None


def count_linear_layers(module: nn.Module) -> int:
    return sum(isinstance(child, nn.Linear) for child in module.modules())


def find_transformer_blocks(module: nn.Module) -> Tuple[str, nn.ModuleList]:
    known_paths = (
        "transformer.blocks",
        "model.transformer.blocks",
        "esm.encoder.layer",
        "model.esm.encoder.layer",
        "encoder.layer",
        "model.encoder.layer",
        "layers",
        "blocks",
    )
    for path in known_paths:
        candidate = resolve_module_path(module, path)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0 and sum(count_linear_layers(block) for block in candidate) > 0:
            return path, candidate
    candidates: List[Tuple[str, nn.ModuleList, int]] = []
    for name, child in module.named_modules():
        if isinstance(child, nn.ModuleList) and len(child) > 0:
            linear_count = sum(count_linear_layers(block) for block in child)
            if linear_count > 0:
                candidates.append((name, child, linear_count))
    if not candidates:
        raise RuntimeError("Transformer block container was not found")
    name, blocks, _ = max(candidates, key=lambda item: (len(item[1]), item[2]))
    return name, blocks


def linear_is_target(name: str, mode: str) -> bool:
    lowered = name.lower()
    attention = any(token in lowered for token in ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "query", "key", "value", "attention", "attn", "layernorm_qkv"))
    feed_forward = any(token in lowered for token in ("fc1", "fc2", "up_proj", "down_proj", "gate_proj", "wi", "wo", "mlp", "feed_forward", "ffn"))
    if mode == "attention":
        return attention
    if mode == "attention_mlp":
        return attention or feed_forward
    if mode == "all_linear":
        return True
    raise ValueError(f"Unknown LoRA target mode: {mode}")


def inject_lora(module: nn.Module, rank: int, alpha: float, dropout: float, target_mode: str, use_rslora: bool, prefix: str = "") -> int:
    replaced = 0
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear) and linear_is_target(full_name, target_mode):
            setattr(module, child_name, LoRALinear(child, rank, alpha, dropout, use_rslora))
            replaced += 1
        else:
            replaced += inject_lora(child, rank, alpha, dropout, target_mode, use_rslora, full_name)
    return replaced


def is_normalization_module(module: nn.Module) -> bool:
    class_name = module.__class__.__name__.lower()
    return isinstance(module, nn.LayerNorm) or class_name in {"rmsnorm", "esmrmsnorm", "layernorm"}


def configure_backbone_adapters(backbone: nn.Module, cfg: ModelConfig) -> Dict[str, Any]:
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    block_name, blocks = find_transformer_blocks(backbone)
    n_blocks = len(blocks)
    if cfg.lora_scope == "last":
        start = max(0, n_blocks - cfg.lora_last_n)
    elif cfg.lora_scope == "all":
        start = 0
    else:
        raise ValueError("lora_scope must be all or last")
    block_report = []
    total_replaced = 0
    effective_target = cfg.lora_target
    if cfg.use_lora:
        for block_index, block in enumerate(blocks):
            if block_index < start:
                continue
            depth = (block_index + 1) / n_blocks
            rank = int(round(cfg.lora_rank_min + (cfg.lora_rank_max - cfg.lora_rank_min) * depth ** cfg.lora_depth_power))
            rank = max(cfg.lora_rank_min, rank)
            replaced = inject_lora(block, rank, cfg.lora_alpha, cfg.lora_dropout, effective_target, cfg.use_rslora)
            block_report.append({"block": block_index, "rank": rank, "linear_modules": replaced})
            total_replaced += replaced
        if total_replaced == 0 and cfg.backbone == "tiny" and effective_target == "attention":
            effective_target = "attention_mlp"
            block_report = []
            for block_index, block in enumerate(blocks):
                if block_index < start:
                    continue
                depth = (block_index + 1) / n_blocks
                rank = int(round(cfg.lora_rank_min + (cfg.lora_rank_max - cfg.lora_rank_min) * depth ** cfg.lora_depth_power))
                rank = max(cfg.lora_rank_min, rank)
                replaced = inject_lora(block, rank, cfg.lora_alpha, cfg.lora_dropout, effective_target, cfg.use_rslora)
                block_report.append({"block": block_index, "rank": rank, "linear_modules": replaced})
                total_replaced += replaced
    allowed_parameter_ids = set()
    for module in backbone.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad = cfg.use_lora
            module.lora_B.requires_grad = cfg.use_lora
            module.base.weight.requires_grad = False
            if module.base.bias is not None:
                module.base.bias.requires_grad = False
            allowed_parameter_ids.add(id(module.lora_A))
            allowed_parameter_ids.add(id(module.lora_B))
        if cfg.train_layer_norms and is_normalization_module(module):
            for _, parameter in module.named_parameters(recurse=False):
                parameter.requires_grad = True
                allowed_parameter_ids.add(id(parameter))
    trainable = [(name, parameter) for name, parameter in backbone.named_parameters() if parameter.requires_grad]
    invalid = [name for name, parameter in trainable if id(parameter) not in allowed_parameter_ids]
    frozen_base_violations = [
        name for name, parameter in backbone.named_parameters()
        if (".base.weight" in name or ".base.bias" in name) and parameter.requires_grad
    ]
    if invalid or frozen_base_violations:
        violations = invalid + frozen_base_violations
        raise RuntimeError("Backbone trainability allowlist violation: " + ", ".join(violations[:40]))
    total_parameters = sum(parameter.numel() for parameter in backbone.parameters())
    trainable_parameters = sum(parameter.numel() for _, parameter in trainable)
    fraction = trainable_parameters / max(1, total_parameters)
    if cfg.backbone != "tiny" and fraction > cfg.max_backbone_trainable_fraction:
        raise RuntimeError(f"Backbone trainable fraction {fraction:.6f} exceeds safety limit {cfg.max_backbone_trainable_fraction:.6f}")
    if cfg.use_lora and total_replaced == 0:
        raise RuntimeError(f"No LoRA modules matched target={cfg.lora_target} in {block_name}")
    return {
        "block_container": block_name,
        "n_blocks": n_blocks,
        "scope_start": start,
        "lora_target": effective_target,
        "total_lora_modules": total_replaced,
        "backbone_total_parameters": total_parameters,
        "backbone_trainable_parameters": trainable_parameters,
        "backbone_trainable_fraction": fraction,
        "trainable_names": [name for name, _ in trainable],
        "blocks": block_report,
    }


class TinyConvBlock(nn.Module):
    def __init__(self, dim: int, kernel: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.up_proj = nn.Linear(dim, dim * 2)
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.down_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(inputs)
        gate, value = self.up_proj(hidden).chunk(2, dim=-1)
        value = self.depthwise(value.transpose(1, 2)).transpose(1, 2)
        hidden = F.silu(gate) * value
        hidden = self.dropout(self.down_proj(hidden))
        return (inputs + hidden) * mask.unsqueeze(-1)


class TinyProteinBackbone(nn.Module):
    def __init__(self, vocab_size: int, cfg: ModelConfig):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=cfg.tiny_hidden, num_hidden_layers=cfg.tiny_layers, vocab_size=vocab_size, use_cache=False)
        self.embedding = nn.Embedding(vocab_size, cfg.tiny_hidden, padding_idx=0)
        self.blocks = nn.ModuleList([TinyConvBlock(cfg.tiny_hidden, cfg.tiny_kernel, cfg.dropout) for _ in range(cfg.tiny_layers)])
        self.final_norm = nn.LayerNorm(cfg.tiny_hidden)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, output_hidden_states: bool = True, return_dict: bool = True) -> Any:
        mask = attention_mask.bool()
        hidden = self.embedding(input_ids) * mask.unsqueeze(-1)
        states = [hidden]
        for block in self.blocks:
            hidden = block(hidden, mask)
            states.append(hidden)
        hidden = self.final_norm(hidden) * mask.unsqueeze(-1)
        states[-1] = hidden
        return SimpleNamespace(last_hidden_state=hidden, hidden_states=tuple(states))


def backbone_dtype(cfg: ModelConfig) -> torch.dtype:
    if cfg.precision == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if cfg.precision == "fp16" and torch.cuda.is_available():
        return torch.float16
    return torch.float32


def snapshot_revision_from_path(snapshot: str, requested_revision: Optional[str]) -> Optional[str]:
    path = Path(snapshot).resolve()
    parts = list(path.parts)
    if "snapshots" in parts:
        index = parts.index("snapshots")
        if index + 1 < len(parts):
            candidate = parts[index + 1]
            if re.fullmatch(r"[0-9a-fA-F]{40}", candidate):
                return candidate.lower()
    if requested_revision and re.fullmatch(r"[0-9a-fA-F]{40}", requested_revision):
        return requested_revision.lower()
    return requested_revision


def local_snapshot_manifest(snapshot: str) -> Dict[str, Any]:
    root = Path(snapshot)
    files = []
    if root.exists():
        for file_path in sorted(path for path in root.rglob("*") if path.is_file()):
            relative = str(file_path.relative_to(root))
            size = file_path.stat().st_size
            entry: Dict[str, Any] = {"path": relative, "size": size}
            if size <= 16 * 1024 * 1024 and file_path.suffix.lower() not in {".safetensors", ".bin", ".pt"}:
                entry["sha256"] = sha256_file(file_path)
            files.append(entry)
    return {"root": str(root.resolve()), "files": files}


def load_hf_backbone(cfg: ModelConfig) -> Tuple[Any, nn.Module, Dict[str, Any]]:
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
    requested_revision = cfg.model_revision
    source = Path(cfg.model_name).expanduser()
    remote_repository = not source.exists()
    if remote_repository:
        snapshot = snapshot_download(
            repo_id=cfg.model_name,
            revision=cfg.model_revision,
            cache_dir=cfg.hf_cache_dir,
            local_files_only=cfg.offline,
            max_workers=4,
        )
    else:
        snapshot = str(source.resolve())
    resolved_revision = snapshot_revision_from_path(snapshot, cfg.model_revision)
    if remote_repository and resolved_revision is None:
        raise RuntimeError("The exact Hugging Face backbone revision could not be resolved")
    if remote_repository:
        cfg.model_revision = resolved_revision
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        trust_remote_code=cfg.trust_remote_code,
        local_files_only=True,
    )
    base_kwargs: Dict[str, Any] = {
        "trust_remote_code": cfg.trust_remote_code,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    if cfg.attention_backend in {"sdpa", "flash_attention_2", "eager"}:
        base_kwargs["attn_implementation"] = cfg.attention_backend
    dtype = backbone_dtype(cfg)
    errors = []
    model = None
    for model_class in (AutoModel, AutoModelForMaskedLM):
        for dtype_key in ("dtype", "torch_dtype"):
            kwargs = dict(base_kwargs)
            kwargs[dtype_key] = dtype
            for use_attention_backend in (True, False):
                attempt = dict(kwargs)
                if not use_attention_backend:
                    attempt.pop("attn_implementation", None)
                try:
                    model = model_class.from_pretrained(snapshot, **attempt)
                    break
                except Exception as error:
                    errors.append(f"{model_class.__name__}/{dtype_key}/attention={use_attention_backend}: {error}")
            if model is not None:
                break
        if model is not None:
            break
    if model is None:
        raise RuntimeError("Unable to load ESM-C backbone\n" + "\n".join(errors))
    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
            except Exception as error:
                LOGGER.warning("Gradient checkpointing is unavailable for this ESM-C implementation: %s", error)
        except Exception as error:
            LOGGER.warning("Gradient checkpointing is unavailable for this ESM-C implementation: %s", error)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    source_report = {
        "repository": cfg.model_name if remote_repository else None,
        "snapshot": snapshot,
        "resolved_revision": resolved_revision,
        "requested_revision": requested_revision,
        "remote_repository": remote_repository,
        "snapshot_manifest": local_snapshot_manifest(snapshot),
    }
    return tokenizer, model, source_report


def load_tokenizer_and_backbone(cfg: ModelConfig) -> Tuple[Any, nn.Module, Dict[str, Any]]:
    if cfg.backbone == "tiny":
        tokenizer = TinyProteinTokenizer()
        return tokenizer, TinyProteinBackbone(tokenizer.vocab_size, cfg), {"snapshot": "tiny", "revision": "local"}
    return load_hf_backbone(cfg)




def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    sorted_values = torch.sort(shifted, descending=True, dim=dim).values
    rank = torch.arange(1, logits.shape[dim] + 1, device=logits.device, dtype=logits.dtype)
    shape = [1] * logits.ndim
    shape[dim] = -1
    rank = rank.view(shape)
    cumulative = sorted_values.cumsum(dim) - 1
    support = rank * sorted_values > cumulative
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    threshold = cumulative.gather(dim, support_size - 1) / support_size.to(logits.dtype)
    return torch.clamp(shifted - threshold, min=0)


class SparseLayerMixer(nn.Module):
    def __init__(self, n_layers: int, topk: int):
        super().__init__()
        self.n_layers = n_layers
        self.topk = max(1, min(topk, n_layers))
        self.logits = nn.Parameter(torch.zeros(n_layers))

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        selected = list(hidden_states)[-self.n_layers:]
        weights = sparsemax(self.logits[:len(selected)], dim=0)
        if self.topk < len(selected):
            selected_indices = torch.topk(weights, self.topk, dim=0).indices
            mask = torch.zeros_like(weights).scatter(0, selected_indices, 1.0)
            weights = weights * mask
        weights = weights / weights.sum().clamp_min(1e-8)
        mixed = sum(weight * hidden for weight, hidden in zip(weights, selected))
        entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum()
        return mixed, weights.unsqueeze(0), entropy


class ProteinConditionalLayerRouter(nn.Module):
    def __init__(self, n_layers: int, hidden_dim: int, route_dim: int, topk: int, dropout: float, entropy_floor: float, min_weight: float, balance_weight: float):
        super().__init__()
        self.n_layers = n_layers
        self.topk = max(1, min(topk, n_layers))
        self.entropy_floor = float(entropy_floor)
        self.min_weight = float(np.clip(min_weight, 0.0, 0.25))
        self.balance_weight = float(max(0.0, balance_weight))
        self.summary_projection = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, route_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.query_network = nn.Sequential(
            nn.LayerNorm(route_dim),
            nn.Linear(route_dim, route_dim),
            nn.SiLU(),
            nn.Linear(route_dim, route_dim),
        )
        self.layer_bias = nn.Parameter(torch.zeros(n_layers))
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor],
        residue_mask: torch.Tensor,
        owners: torch.Tensor,
        n_proteins: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        selected = list(hidden_states)[-self.n_layers:]
        protein_layer_summaries: List[torch.Tensor] = []
        for hidden in selected:
            mean, std = masked_mean_std(hidden, residue_mask)
            window_summary = torch.cat((mean, std), dim=-1)
            protein_summary = []
            for protein_index in range(n_proteins):
                current = window_summary[owners == protein_index]
                protein_summary.append(current.mean(dim=0))
            protein_layer_summaries.append(torch.stack(protein_summary))
        summaries = torch.stack(protein_layer_summaries, dim=1)
        keys = self.summary_projection(summaries)
        context = keys.mean(dim=1)
        query = self.query_network(context)
        scores = torch.einsum("pld,pd->pl", keys, query) / math.sqrt(keys.shape[-1])
        scores = scores / self.temperature.abs().clamp_min(0.25) + self.layer_bias[:len(selected)]
        
        weights = torch.softmax(scores, dim=-1)
        if self.topk < len(selected):
            indices = torch.topk(weights, self.topk, dim=-1).indices
            hard_mask = torch.zeros_like(weights).scatter(-1, indices, 1.0)
            weights = weights * hard_mask
        else:
            hard_mask = torch.ones_like(weights)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if self.min_weight > 0:
            selected_count = hard_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            floor_mass = min(0.50, self.min_weight * self.topk)
            weights = (1.0 - floor_mass) * weights + floor_mass * hard_mask / selected_count
        window_weights = weights[owners]
        stacked = torch.stack(selected, dim=1)
        mixed = (stacked * window_weights[:, :, None, None]).sum(dim=1)
        entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1)
        entropy_floor = self.entropy_floor * math.log(max(2, min(self.topk, len(selected))))
        entropy_penalty = F.relu(entropy_floor - entropy).mean()
        mean_usage = weights.mean(dim=0)
        target_usage = torch.full_like(mean_usage, 1.0 / len(selected))
        balance_penalty = F.kl_div(mean_usage.clamp_min(1e-8).log(), target_usage, reduction="sum")
        regularization = entropy_penalty + self.balance_weight * balance_penalty
        return mixed, weights, regularization


class TopKSparseBottleneck(nn.Module):
    def __init__(self, input_dim: int, dictionary_dim: int, latent_dim: int, topk: int, dropout: float):
        super().__init__()
        if topk < 1 or topk > dictionary_dim:
            raise ValueError("topk_features is outside dictionary range")
        self.topk = topk
        self.encoder = nn.Linear(input_dim, dictionary_dim)
        self.to_latent = nn.Sequential(nn.Linear(dictionary_dim, latent_dim, bias=False), nn.LayerNorm(latent_dim), nn.SiLU(), nn.Dropout(dropout))
        self.decoder = nn.Linear(dictionary_dim, input_dim, bias=False)

    def forward(self, hidden: torch.Tensor) -> Dict[str, torch.Tensor]:
        dense = F.relu(self.encoder(hidden))
        values, indices = torch.topk(dense, self.topk, dim=-1, sorted=False)
        sparse = torch.zeros_like(dense).scatter(-1, indices, values)
        latent = self.to_latent(sparse)
        zero = latent.sum() * 0
        return {
            "latent": latent,
            "reconstruction": self.decoder(sparse),
            "active_fraction": sparse.ne(0).float().mean(),
            "atom_usage": sparse.ne(0).float().mean(dim=tuple(range(sparse.ndim - 1))),
            "gate_mean": torch.ones((), device=latent.device, dtype=latent.dtype),
            "gate_regularization": zero,
        }


class AdaptiveSparseResidualBottleneck(nn.Module):
    def __init__(
        self,
        input_dim: int,
        dictionary_dim: int,
        latent_dim: int,
        topk: int,
        dropout: float,
        sparse_target: float,
    ):
        super().__init__()
        if topk < 1 or topk > dictionary_dim:
            raise ValueError("topk_features is outside dictionary range")
        self.topk = topk
        self.sparse_target = float(np.clip(sparse_target, 0.0, 1.0))
        self.encoder = nn.Linear(input_dim, dictionary_dim)
        self.sparse_projection = nn.Sequential(
            nn.Linear(dictionary_dim, latent_dim, bias=False),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.residual_projection = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gate_network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, max(32, latent_dim // 2)),
            nn.SiLU(),
            nn.Linear(max(32, latent_dim // 2), 1),
        )
        self.decoder = nn.Linear(dictionary_dim, input_dim, bias=False)

    def forward(self, hidden: torch.Tensor) -> Dict[str, torch.Tensor]:
        dense = F.relu(self.encoder(hidden))
        values, indices = torch.topk(dense, self.topk, dim=-1, sorted=False)
        sparse = torch.zeros_like(dense).scatter(-1, indices, values)
        sparse_latent = self.sparse_projection(sparse)
        residual_latent = self.residual_projection(hidden)
        gate = torch.sigmoid(self.gate_network(hidden))
        latent = gate * sparse_latent + (1.0 - gate) * residual_latent
        gate_mean = gate.mean()
        gate_entropy = -(gate.clamp_min(1e-8) * gate.clamp_min(1e-8).log() + (1.0 - gate).clamp_min(1e-8) * (1.0 - gate).clamp_min(1e-8).log()).mean()
        target_loss = (gate_mean - self.sparse_target) ** 2
        collapse_loss = F.relu(torch.tensor(0.10, device=gate.device, dtype=gate.dtype) - gate_entropy)
        return {
            "latent": latent,
            "reconstruction": self.decoder(sparse),
            "active_fraction": sparse.ne(0).float().mean(),
            "atom_usage": sparse.ne(0).float().mean(dim=tuple(range(sparse.ndim - 1))),
            "gate_mean": gate_mean,
            "gate_regularization": target_loss + 0.1 * collapse_loss,
        }


class DenseProjection(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(input_dim, latent_dim), nn.LayerNorm(latent_dim), nn.SiLU(), nn.Dropout(dropout))

    def forward(self, hidden: torch.Tensor) -> Dict[str, torch.Tensor]:
        latent = self.projection(hidden)
        zero = latent.sum() * 0
        return {
            "latent": latent,
            "reconstruction": hidden.detach(),
            "active_fraction": zero,
            "atom_usage": torch.zeros(1, device=latent.device, dtype=latent.dtype),
            "gate_mean": zero,
            "gate_regularization": zero,
        }


class SegmentTokenizer(nn.Module):
    def __init__(self, dim: int, kernel: int, stride: int, dropout: float, minimum_valid_fraction: float = 0.50):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("segment_kernel must be odd")
        self.kernel = kernel
        self.stride = stride
        self.minimum_valid_fraction = float(np.clip(minimum_valid_fraction, 0.0, 1.0))
        self.depthwise = nn.Conv1d(dim, dim, kernel, stride=stride, padding=kernel // 2, groups=dim)
        self.pointwise = nn.Conv1d(dim, dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, owners: Optional[torch.Tensor] = None, n_proteins: Optional[int] = None, residue_weights: Optional[torch.Tensor] = None, window_weights: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        hidden = self.pointwise(self.depthwise(tokens.transpose(1, 2))).transpose(1, 2)
        hidden = self.dropout(F.silu(self.norm(hidden)))
        valid_fraction = F.avg_pool1d(mask.float().unsqueeze(1), self.kernel, stride=self.stride, padding=self.kernel // 2).squeeze(1)
        pooled_mask = valid_fraction >= self.minimum_valid_fraction
        source_weights = mask.float() if residue_weights is None else residue_weights.float() * mask.float()
        segment_weights = F.avg_pool1d(source_weights.unsqueeze(1), self.kernel, stride=self.stride, padding=self.kernel // 2).squeeze(1)
        segment_weights = segment_weights / valid_fraction.clamp_min(1e-6)
        segment_weights = segment_weights * pooled_mask.float()
        zero = hidden.sum() * 0
        return {
            "tokens": hidden * pooled_mask.unsqueeze(-1),
            "mask": pooled_mask,
            "segment_weights": segment_weights,
            "scale_weights": torch.ones((max(1, int(n_proteins or 1)), 1), device=hidden.device, dtype=hidden.dtype),
            "scale_regularization": zero,
        }


class AdaptiveSegmentScaleMixer(nn.Module):
    def __init__(
        self,
        dim: int,
        scales: Sequence[int],
        stride: int,
        topk: int,
        router_dim: int,
        dropout: float,
        minimum_valid_fraction: float = 0.50,
    ):
        super().__init__()
        normalized_scales = tuple(sorted(set(int(value) for value in scales)))
        if not normalized_scales or any(value < 1 or value % 2 == 0 for value in normalized_scales):
            raise ValueError("segment_scales must contain positive odd integers")
        self.scales = normalized_scales
        self.stride = stride
        self.topk = max(1, min(int(topk), len(self.scales)))
        self.minimum_valid_fraction = float(np.clip(minimum_valid_fraction, 0.0, 1.0))
        self.operators = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel, stride=stride, padding=kernel // 2, groups=dim),
                nn.Conv1d(dim, dim, 1),
            )
            for kernel in self.scales
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in self.scales])
        self.dropout = nn.Dropout(dropout)
        self.router = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, router_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(router_dim, len(self.scales)),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, owners: torch.Tensor, n_proteins: int, residue_weights: Optional[torch.Tensor] = None, window_weights: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        scale_tokens = []
        scale_masks = []
        scale_segment_weights = []
        source_weights = mask.float() if residue_weights is None else residue_weights.float() * mask.float()
        for operator, norm, kernel in zip(self.operators, self.norms, self.scales):
            hidden = operator(tokens.transpose(1, 2)).transpose(1, 2)
            hidden = self.dropout(F.silu(norm(hidden)))
            valid_fraction = F.avg_pool1d(mask.float().unsqueeze(1), kernel, stride=self.stride, padding=kernel // 2).squeeze(1)
            pooled_mask = valid_fraction >= self.minimum_valid_fraction
            segment_weights = F.avg_pool1d(source_weights.unsqueeze(1), kernel, stride=self.stride, padding=kernel // 2).squeeze(1)
            segment_weights = segment_weights / valid_fraction.clamp_min(1e-6)
            scale_tokens.append(hidden * pooled_mask.unsqueeze(-1))
            scale_masks.append(pooled_mask)
            scale_segment_weights.append(segment_weights * pooled_mask.float())
        mean, std = masked_mean_std(tokens, mask)
        window_summary = torch.cat((mean, std), dim=-1)
        protein_summary = []
        for protein_index in range(n_proteins):
            selected = owners == protein_index
            current = window_summary[selected]
            if window_weights is None:
                protein_summary.append(current.mean(dim=0))
            else:
                current_weights = window_weights[selected].to(current.dtype)
                current_weights = current_weights / current_weights.sum().clamp_min(1e-8)
                protein_summary.append((current * current_weights[:, None]).sum(dim=0))
        scores = self.router(torch.stack(protein_summary))
        weights = sparsemax(scores, dim=-1)
        if self.topk < len(self.scales):
            indices = torch.topk(weights, self.topk, dim=-1).indices
            hard_mask = torch.zeros_like(weights).scatter(-1, indices, 1.0)
            weights = weights * hard_mask
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        window_router_weights = weights[owners]
        stacked_tokens = torch.stack(scale_tokens, dim=1)
        mixed = (stacked_tokens * window_router_weights[:, :, None, None]).sum(dim=1)
        stacked_masks = torch.stack(scale_masks, dim=1)
        mixed_mask = stacked_masks.any(dim=1)
        stacked_segment_weights = torch.stack(scale_segment_weights, dim=1)
        mixed_segment_weights = (stacked_segment_weights * window_router_weights[:, :, None]).sum(dim=1) * mixed_mask.float()
        mean_usage = weights.mean(dim=0)
        uniform = torch.full_like(mean_usage, 1.0 / len(self.scales))
        balance_loss = F.kl_div(mean_usage.clamp_min(1e-8).log(), uniform, reduction="sum")
        entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1)
        entropy_floor = 0.25 * math.log(max(2, len(self.scales)))
        collapse_loss = F.relu(entropy_floor - entropy).mean()
        return {
            "tokens": mixed * mixed_mask.unsqueeze(-1),
            "mask": mixed_mask,
            "segment_weights": mixed_segment_weights,
            "scale_weights": weights,
            "scale_regularization": balance_loss + collapse_loss,
        }


class IdentityTokenizer(nn.Module):
    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, owners: Optional[torch.Tensor] = None, n_proteins: Optional[int] = None) -> Dict[str, torch.Tensor]:
        zero = tokens.sum() * 0
        return {
            "tokens": tokens,
            "mask": mask,
            "scale_weights": torch.ones((max(1, int(n_proteins or 1)), 1), device=tokens.device, dtype=tokens.dtype),
            "scale_regularization": zero,
        }


def scalar_distribution_stats(values: torch.Tensor, tail_fraction: float) -> torch.Tensor:
    values = values.flatten()
    if values.numel() == 0:
        return torch.zeros(3, device=values.device, dtype=values.dtype)
    count = max(1, int(math.ceil(values.numel() * tail_fraction)))
    return torch.stack((values.mean(), values.var(unbiased=False).clamp_min(1e-8).sqrt(), torch.topk(values, min(count, values.numel())).values.mean()))


def weighted_scalar_distribution_stats(values: torch.Tensor, weights: torch.Tensor, tail_fraction: float) -> torch.Tensor:
    values = values.flatten()
    weights = weights.flatten().clamp_min(0)
    if values.numel() == 0:
        return torch.zeros(3, device=values.device, dtype=values.dtype)
    weights = weights / weights.sum().clamp_min(1e-8)
    mean = (values * weights).sum()
    std = (((values - mean) ** 2 * weights).sum().clamp_min(1e-8)).sqrt()
    count = max(1, int(math.ceil(values.numel() * tail_fraction)))
    top_indices = torch.topk(values, min(count, values.numel())).indices
    top_weights = weights[top_indices]
    tail_mean = (values[top_indices] * top_weights).sum() / top_weights.sum().clamp_min(1e-8)
    return torch.stack((mean, std, tail_mean))


def masked_mean_std(tokens: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    numeric_mask = mask.to(tokens.dtype).unsqueeze(-1)
    denominator = numeric_mask.sum(dim=1).clamp_min(1.0)
    mean = (tokens * numeric_mask).sum(dim=1) / denominator
    variance = ((tokens - mean[:, None, :]) ** 2 * numeric_mask).sum(dim=1) / denominator
    return mean, variance.clamp_min(1e-8).sqrt()


def masked_weighted_mean_std(tokens: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    effective = mask.to(tokens.dtype) * weights.to(tokens.dtype)
    denominator = effective.sum(dim=1, keepdim=True).clamp_min(1e-8)
    mean = (tokens * effective.unsqueeze(-1)).sum(dim=1) / denominator
    variance = ((tokens - mean[:, None, :]) ** 2 * effective.unsqueeze(-1)).sum(dim=1) / denominator
    return mean, variance.clamp_min(1e-8).sqrt()


class GlobalFiLM(nn.Module):
    def __init__(self, dim: int, dropout: float, frequencies: int = 4):
        super().__init__()
        values = 2.0 ** torch.arange(frequencies, dtype=torch.float32) * math.pi
        self.register_buffer("frequencies", values, persistent=True)
        encoded_dim = 2 + 4 * frequencies
        self.network = nn.Sequential(nn.Linear(encoded_dim, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, 2 * dim))

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        angles = values.unsqueeze(-1) * self.frequencies
        return torch.cat((values, torch.sin(angles).flatten(1), torch.cos(angles).flatten(1)), dim=-1)

    def forward(self, tokens: torch.Tensor, owners: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.network(self.encode(global_features)).chunk(2, dim=-1)
        gamma = 0.1 * torch.tanh(gamma)
        return tokens * (1.0 + gamma[owners, None, :]) + beta[owners, None, :]


class IdentityFiLM(nn.Module):
    def forward(self, tokens: torch.Tensor, owners: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        return tokens


class UncertaintyWeightedPrototypeMIL(nn.Module):
    def __init__(
        self,
        dim: int,
        n_soluble: int,
        n_insoluble: int,
        dropout: float,
        tail_fraction: float,
        uncertainty_temperature: float,
        minimum_confidence: float,
    ):
        super().__init__()
        self.n_by_class = (n_insoluble, n_soluble)
        self.max_prototypes = max(self.n_by_class)
        self.tail_fraction = tail_fraction
        self.uncertainty_temperature = float(uncertainty_temperature)
        self.minimum_confidence = float(np.clip(minimum_confidence, 0.0, 0.95))
        self.prototypes = nn.Parameter(torch.empty(2, self.max_prototypes, dim))
        nn.init.normal_(self.prototypes, std=0.02)
        valid = torch.zeros(2, self.max_prototypes, dtype=torch.bool)
        valid[0, :n_insoluble] = True
        valid[1, :n_soluble] = True
        self.register_buffer("valid", valid, persistent=True)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.log_scale = nn.Parameter(torch.tensor(math.log(8.0)))
        self.segment_weights = nn.Parameter(torch.tensor([[0.4, 0.2, 0.8], [0.4, 0.2, 0.8]]))
        self.protein_weights = nn.Parameter(torch.tensor([[0.6, 0.2, 0.7], [0.6, 0.2, 0.7]]))
        self.segment_bias = nn.Parameter(torch.zeros(2))
        self.class_bias = nn.Parameter(torch.zeros(2))
        self.window_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.SiLU())
        self.protein_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.SiLU())

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, owners: torch.Tensor, n_proteins: int, segment_weights: Optional[torch.Tensor] = None, window_weights: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        normalized_tokens = F.normalize(self.dropout(self.norm(tokens)), dim=-1)
        normalized_prototypes = F.normalize(self.prototypes, dim=-1)
        similarities = torch.einsum("wsd,cpd->wscp", normalized_tokens, normalized_prototypes) * self.log_scale.exp().clamp(1.0, 100.0)
        class_evidence = []
        class_assignments = []
        class_max_similarity = []
        utilization_terms = []
        utilization_entropies = []
        for class_index in range(2):
            current = similarities[:, :, class_index, :][:, :, self.valid[class_index]]
            class_evidence.append(torch.logsumexp(current, dim=-1) - math.log(max(1, current.shape[-1])))
            class_assignments.append(current.argmax(dim=-1))
            class_max_similarity.append(current.max(dim=-1).values)
            valid_values = current[mask]
            if valid_values.numel() > 0:
                assignments = torch.softmax(valid_values, dim=-1).mean(dim=0)
                uniform = torch.full_like(assignments, 1.0 / assignments.numel())
                utilization_terms.append(F.kl_div(assignments.clamp_min(1e-8).log(), uniform, reduction="sum"))
                utilization_entropies.append(-(assignments.clamp_min(1e-8) * assignments.clamp_min(1e-8).log()).sum() / math.log(max(2, assignments.numel())))
        evidence = torch.stack(class_evidence, dim=-1)
        assignment = torch.stack(class_assignments, dim=-1)
        maximum_similarity = torch.stack(class_max_similarity, dim=-1)
        evidence_probability = torch.softmax(evidence, dim=-1)
        entropy = -(evidence_probability.clamp_min(1e-8) * evidence_probability.clamp_min(1e-8).log()).sum(dim=-1) / math.log(2.0)
        margin = (evidence_probability[..., 1] - evidence_probability[..., 0]).abs()
        uncertainty = 0.5 * entropy + 0.5 * (1.0 - margin)
        confidence = self.minimum_confidence + (1.0 - self.minimum_confidence) * torch.exp(-self.uncertainty_temperature * uncertainty)
        confidence = confidence * mask.to(confidence.dtype)
        if segment_weights is not None:
            confidence = confidence * segment_weights.to(confidence.dtype).clamp_min(0.0)
        window_statistics = []
        for window_index in range(tokens.shape[0]):
            selected = mask[window_index]
            class_statistics = []
            for class_index in range(2):
                class_statistics.append(weighted_scalar_distribution_stats(
                    evidence[window_index, selected, class_index],
                    confidence[window_index, selected],
                    self.tail_fraction,
                ))
            window_statistics.append(torch.stack(class_statistics))
        window_statistics_tensor = torch.stack(window_statistics)
        window_logits = (window_statistics_tensor * self.segment_weights.unsqueeze(0)).sum(dim=-1) + self.segment_bias
        token_mean, token_std = masked_weighted_mean_std(tokens, mask, confidence)
        window_repr = self.window_projection(torch.cat((token_mean, token_std), dim=-1))
        window_confidence = confidence.sum(dim=1) / mask.sum(dim=1).clamp_min(1).to(confidence.dtype)
        if window_weights is not None:
            window_confidence = window_confidence * window_weights.to(window_confidence.dtype).clamp_min(0.0)
        protein_logits = []
        protein_repr = []
        protein_statistics = []
        for protein_index in range(n_proteins):
            selected_windows = owners == protein_index
            current_confidence = window_confidence[selected_windows]
            class_statistics = torch.stack([
                weighted_scalar_distribution_stats(
                    window_logits[selected_windows, class_index],
                    current_confidence,
                    self.tail_fraction,
                )
                for class_index in range(2)
            ])
            protein_statistics.append(class_statistics)
            protein_logits.append((class_statistics * self.protein_weights).sum(dim=-1) + self.class_bias)
            selected_repr = window_repr[selected_windows]
            weights = current_confidence / current_confidence.sum().clamp_min(1e-8)
            mean = (selected_repr * weights[:, None]).sum(dim=0)
            std = (((selected_repr - mean) ** 2 * weights[:, None]).sum(dim=0).clamp_min(1e-8)).sqrt()
            protein_repr.append(self.protein_projection(torch.cat((mean, std), dim=-1)))
        zero = tokens.sum() * 0
        return {
            "logits": torch.stack(protein_logits),
            "protein_repr": torch.stack(protein_repr),
            "window_logits": window_logits,
            "window_confidence": window_confidence,
            "distribution_stats": torch.stack(protein_statistics),
            "segment_evidence": evidence,
            "segment_confidence": confidence,
            "segment_uncertainty": uncertainty,
            "segment_prototype_assignment": assignment,
            "segment_prototype_similarity": maximum_similarity,
            "segment_uncertainty_mean": uncertainty[mask].mean() if mask.any() else zero,
            "segment_confidence_mean": confidence[mask].mean() if mask.any() else zero,
            "prototype_utilization_loss": torch.stack(utilization_terms).mean() if utilization_terms else zero,
            "prototype_utilization_entropy": torch.stack(utilization_entropies).mean() if utilization_entropies else zero,
        }

    def diversity_loss(self) -> torch.Tensor:
        terms = []
        for class_index, count in enumerate(self.n_by_class):
            if count <= 1:
                continue
            prototypes = F.normalize(self.prototypes[class_index, self.valid[class_index]], dim=-1)
            gram = prototypes @ prototypes.T
            identity = torch.eye(count, device=gram.device, dtype=gram.dtype)
            terms.append(((gram - identity) ** 2).sum() / (count * (count - 1)))
        return torch.stack(terms).mean() if terms else self.prototypes.sum() * 0


class DistributionalPoolingHead(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.window_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout))
        self.protein_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(dim, 2)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, owners: torch.Tensor, n_proteins: int) -> Dict[str, torch.Tensor]:
        mean, std = masked_mean_std(tokens, mask)
        window_repr = self.window_projection(torch.cat((mean, std), dim=-1))
        protein_repr = []
        logits = []
        for protein_index in range(n_proteins):
            selected = window_repr[owners == protein_index]
            representation = self.protein_projection(torch.cat((selected.mean(dim=0), selected.var(dim=0, unbiased=False).clamp_min(1e-8).sqrt()), dim=-1))
            protein_repr.append(representation)
            logits.append(self.classifier(representation))
        zero = tokens.sum() * 0
        return {
            "logits": torch.stack(logits),
            "protein_repr": torch.stack(protein_repr),
            "window_logits": self.classifier(window_repr),
            "distribution_stats": zero.reshape(1),
            "segment_uncertainty_mean": zero,
            "segment_confidence_mean": zero,
            "prototype_utilization_loss": zero,
            "prototype_utilization_entropy": zero,
        }

    def diversity_loss(self) -> torch.Tensor:
        return self.classifier.weight.sum() * 0



class AdaptiveLossBalancer(nn.Module):
    TASK_NAMES = (
        "ranking", "reconstruction", "prototype_diversity", "prototype_utilization",
        "bottleneck_gate", "scale_balance", "router_entropy", "rdrop",
    )

    def __init__(self, budget: float, temperature: float, momentum: float, gce_mix_init: float):
        super().__init__()
        initial_budget = float(np.clip(budget, 0.01, 0.50))
        self.raw_budget = nn.Parameter(torch.tensor(math.log(initial_budget / (1.0 - initial_budget)), dtype=torch.float32))
        self.temperature = float(max(0.05, temperature))
        self.momentum = float(np.clip(momentum, 0.0, 0.9999))
        self.log_variances = nn.Parameter(torch.zeros(len(self.TASK_NAMES), dtype=torch.float32))
        initial = float(np.clip(gce_mix_init, 1e-4, 1.0 - 1e-4))
        self.gce_mix_logit = nn.Parameter(torch.tensor(math.log(initial / (1.0 - initial)), dtype=torch.float32))
        self.register_buffer("ema_scales", torch.ones(len(self.TASK_NAMES), dtype=torch.float32))
        self.register_buffer("ema_initialized", torch.zeros(len(self.TASK_NAMES), dtype=torch.bool))

    def gce_mix(self) -> torch.Tensor:
        return torch.sigmoid(self.gce_mix_logit).clamp(0.01, 0.60)

    def auxiliary_budget(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_budget).clamp(0.01, 0.50)

    def forward(self, losses: Mapping[str, torch.Tensor], ramp: float) -> Tuple[torch.Tensor, Dict[str, float]]:
        reference = next(iter(losses.values()))
        stacked = torch.stack([losses[name].float() for name in self.TASK_NAMES])
        active = torch.isfinite(stacked) & (stacked.detach().abs() > 1e-12)
        with torch.no_grad():
            observed = stacked.detach().abs().clamp_min(1e-6)
            fresh = (~self.ema_initialized) & active
            self.ema_scales[fresh] = observed[fresh]
            self.ema_initialized[fresh] = True
            updated = self.momentum * self.ema_scales + (1.0 - self.momentum) * observed
            self.ema_scales[active] = updated[active]
        if not bool(active.any()):
            return reference.sum() * 0, {name: 0.0 for name in self.TASK_NAMES}
        normalized = stacked / self.ema_scales.detach().to(stacked.device).clamp_min(1e-6)
        log_variances = (self.log_variances.float() / self.temperature).clamp(-5.0, 5.0)
        precisions = torch.exp(-log_variances)
        task_terms = precisions * normalized + log_variances
        learned_budget = self.auxiliary_budget()
        auxiliary_total = float(ramp) * learned_budget * task_terms[active].mean()
        normalized_weights = torch.zeros_like(precisions)
        normalized_weights[active] = precisions[active] / precisions[active].sum().clamp_min(1e-8)
        report = {
            name: float(normalized_weights[index].detach()) if bool(active[index]) else 0.0
            for index, name in enumerate(self.TASK_NAMES)
        }
        report["auxiliary_budget"] = float(learned_budget.detach())
        return auxiliary_total.to(reference.dtype), report

class ESMCSolubilityModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tokenizer, self.backbone, self.backbone_source = load_tokenizer_and_backbone(cfg)
        hidden_dim = int(getattr(self.backbone.config, "hidden_size", 0) or getattr(self.backbone.config, "d_model", 0) or getattr(self.backbone.config, "embed_dim", 0))
        if hidden_dim <= 0:
            raise RuntimeError("Backbone hidden dimension could not be inferred")
        self.adapter_report = configure_backbone_adapters(self.backbone, cfg)
        try:
            _, blocks = find_transformer_blocks(self.backbone)
            available_states = len(blocks) + 1
        except Exception:
            available_states = int(getattr(self.backbone.config, "num_hidden_layers", 1)) + 1
        self.mix_n = max(1, min(cfg.mix_last_n, available_states))
        if cfg.use_layer_mixer and cfg.use_conditional_router:
            self.layer_mixer: nn.Module = ProteinConditionalLayerRouter(
                self.mix_n, hidden_dim, cfg.router_dim, cfg.layer_topk, cfg.dropout, cfg.router_entropy_floor,
                cfg.router_min_weight, cfg.router_balance_weight,
            )
        else:
            self.layer_mixer = SparseLayerMixer(self.mix_n, cfg.layer_topk)
        if cfg.use_sparse_bottleneck and cfg.use_residual_bottleneck:
            self.bottleneck: nn.Module = AdaptiveSparseResidualBottleneck(
                hidden_dim, cfg.dictionary_dim, cfg.latent_dim, cfg.topk_features, cfg.dropout, cfg.sparse_gate_target
            )
        elif cfg.use_sparse_bottleneck:
            self.bottleneck = TopKSparseBottleneck(hidden_dim, cfg.dictionary_dim, cfg.latent_dim, cfg.topk_features, cfg.dropout)
        else:
            self.bottleneck = DenseProjection(hidden_dim, cfg.latent_dim, cfg.dropout)
        if cfg.use_segment_tokenizer and len(cfg.segment_scales) > 1:
            self.segmenter: nn.Module = AdaptiveSegmentScaleMixer(
                cfg.latent_dim, cfg.segment_scales, cfg.segment_stride, cfg.scale_topk, cfg.scale_router_dim, cfg.dropout, cfg.minimum_segment_valid_fraction
            )
        elif cfg.use_segment_tokenizer:
            self.segmenter = SegmentTokenizer(cfg.latent_dim, cfg.segment_kernel, cfg.segment_stride, cfg.dropout, cfg.minimum_segment_valid_fraction)
        else:
            self.segmenter = IdentityTokenizer()
        self.global_film = GlobalFiLM(cfg.latent_dim, cfg.dropout) if cfg.use_film else IdentityFiLM()
        self.head = UncertaintyWeightedPrototypeMIL(
            cfg.latent_dim,
            cfg.prototypes_soluble,
            cfg.prototypes_insoluble,
            cfg.dropout,
            cfg.upper_tail_fraction,
            cfg.uncertainty_temperature,
            cfg.minimum_segment_confidence,
        ) if cfg.use_prototypes else DistributionalPoolingHead(cfg.latent_dim, cfg.dropout)
        self.loss_balancer = AdaptiveLossBalancer(
            cfg.auxiliary_loss_budget,
            cfg.loss_weight_temperature,
            cfg.loss_scale_momentum,
            cfg.gce_mix_init,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, residue_mask: torch.Tensor, residue_coverage_weight: torch.Tensor, window_owner: torch.Tensor, window_coverage_mass: torch.Tensor, global_features: torch.Tensor, n_proteins: int) -> Dict[str, torch.Tensor]:
        backbone_output = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        states = backbone_output.hidden_states if getattr(backbone_output, "hidden_states", None) is not None else (backbone_output.last_hidden_state,)
        if self.cfg.use_layer_mixer:
            if isinstance(self.layer_mixer, ProteinConditionalLayerRouter):
                hidden, layer_weights, router_regularization = self.layer_mixer(states, residue_mask, window_owner, n_proteins)
            else:
                hidden, layer_weights, router_regularization = self.layer_mixer(states)
        else:
            hidden = states[-1]
            layer_weights = torch.ones((n_proteins, 1), device=hidden.device, dtype=hidden.dtype)
            router_regularization = hidden.sum() * 0
        if self.training and self.cfg.embedding_noise_std > 0:
            hidden = hidden + torch.randn_like(hidden) * self.cfg.embedding_noise_std
        bottleneck_output = self.bottleneck(hidden)
        latent = bottleneck_output["latent"] * residue_mask.unsqueeze(-1)
        segment_output = self.segmenter(latent, residue_mask, window_owner, n_proteins, residue_coverage_weight, window_coverage_mass)
        segments = self.global_film(segment_output["tokens"], window_owner, global_features)
        head_output = self.head(segments, segment_output["mask"], window_owner, n_proteins, segment_output.get("segment_weights"), window_coverage_mass)
        if self.cfg.use_sparse_bottleneck and residue_mask.any():
            reconstruction_loss = F.smooth_l1_loss(bottleneck_output["reconstruction"][residue_mask], hidden.detach()[residue_mask])
        else:
            reconstruction_loss = hidden.sum() * 0
        return {
            **head_output,
            "reconstruction_loss": reconstruction_loss,
            "prototype_diversity_loss": self.head.diversity_loss(),
            "prototype_utilization_loss": head_output["prototype_utilization_loss"],
            "bottleneck_gate_regularization": bottleneck_output["gate_regularization"],
            "scale_regularization": segment_output["scale_regularization"],
            "router_regularization": router_regularization,
            "active_fraction": bottleneck_output["active_fraction"],
            "sparse_atom_usage": bottleneck_output["atom_usage"],
            "sparse_gate_mean": bottleneck_output["gate_mean"],
            "layer_weights": layer_weights,
            "scale_weights": segment_output["scale_weights"],
        }



def effective_number_weights(labels: Sequence[int], beta: float = 0.9999) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=2).astype(np.float64)
    weights = (1.0 - beta) / np.clip(1.0 - np.power(beta, counts), 1e-12, None)
    weights = weights / weights.sum() * 2.0
    return torch.tensor(weights, dtype=torch.float32)


def weighted_average(values: torch.Tensor, sample_weights: Optional[torch.Tensor]) -> torch.Tensor:
    if sample_weights is None:
        return values.mean()
    weights = sample_weights.to(values.dtype).clamp_min(0)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def generalized_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    q: float,
    class_weights: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
    soft_targets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=-1)
    if soft_targets is None:
        target_probability = probabilities.gather(1, labels[:, None]).squeeze(1).clamp_min(1e-8)
        class_factor = class_weights[labels]
    else:
        targets = soft_targets.to(probabilities.dtype)
        target_probability = (probabilities * targets).sum(dim=-1).clamp_min(1e-8)
        class_factor = (targets * class_weights[None, :]).sum(dim=-1)
    losses = ((1.0 - target_probability.pow(q)) / q) * class_factor
    return weighted_average(losses, sample_weights)


class CrossBatchScoreQueue:
    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        self.scores: Dict[int, deque[float]] = {0: deque(maxlen=capacity), 1: deque(maxlen=capacity)}

    def update(self, scores: torch.Tensor, labels: torch.Tensor) -> None:
        for score, label in zip(scores.detach().cpu().tolist(), labels.detach().cpu().tolist()):
            self.scores[int(label)].append(float(score))

    def sample(self, label: int, count: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        values = list(self.scores[label])
        if not values:
            return None
        if len(values) > count:
            values = random.sample(values, count)
        return torch.tensor(values, device=device, dtype=dtype)

    def state_dict(self) -> Dict[str, Any]:
        return {"capacity": self.capacity, "scores": {str(label): list(values) for label, values in self.scores.items()}}

    def load_state_dict(self, state: Optional[Mapping[str, Any]]) -> None:
        if not state:
            return
        self.capacity = int(state.get("capacity", self.capacity))
        raw = state.get("scores", {})
        self.scores = {
            label: deque((float(value) for value in raw.get(str(label), [])), maxlen=self.capacity)
            for label in (0, 1)
        }


def pairwise_ranking_loss(scores: torch.Tensor, labels: torch.Tensor, queue: CrossBatchScoreQueue) -> torch.Tensor:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if positive.numel() == 0:
        sampled = queue.sample(1, max(1, negative.numel()), scores.device, scores.dtype)
        if sampled is not None:
            positive = sampled
    if negative.numel() == 0:
        sampled = queue.sample(0, max(1, positive.numel()), scores.device, scores.dtype)
        if sampled is not None:
            negative = sampled
    if positive.numel() == 0 or negative.numel() == 0:
        return scores.sum() * 0
    differences = positive[:, None] - negative[None, :]
    return F.softplus(-differences).mean()


def symmetric_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    log_a = F.log_softmax(logits_a, dim=-1)
    log_b = F.log_softmax(logits_b, dim=-1)
    prob_a = log_a.exp()
    prob_b = log_b.exp()
    return 0.5 * (F.kl_div(log_a, prob_b, reduction="batchmean") + F.kl_div(log_b, prob_a, reduction="batchmean"))


def compute_objective(
    output_a: Mapping[str, torch.Tensor],
    output_b: Optional[Mapping[str, torch.Tensor]],
    labels: torch.Tensor,
    class_weights: torch.Tensor,
    train_cfg: TrainConfig,
    queue: CrossBatchScoreQueue,
    epoch: int,
    loss_balancer: AdaptiveLossBalancer,
    use_adaptive_loss_weighting: bool,
    sample_weights: Optional[torch.Tensor] = None,
    soft_targets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits = output_a["logits"]
    if soft_targets is None:
        ce_values = F.cross_entropy(
            logits,
            labels,
            weight=class_weights,
            label_smoothing=train_cfg.label_smoothing,
            reduction="none",
        )
    else:
        targets = soft_targets.to(logits.dtype)
        if train_cfg.label_smoothing > 0:
            targets = (1.0 - train_cfg.label_smoothing) * targets + train_cfg.label_smoothing / targets.shape[-1]
        log_probabilities = F.log_softmax(logits, dim=-1)
        class_factor = (targets * class_weights[None, :]).sum(dim=-1)
        ce_values = -(targets * log_probabilities).sum(dim=-1) * class_factor
    cross_entropy = weighted_average(ce_values, sample_weights)
    probabilities = torch.softmax(logits, dim=-1)
    if soft_targets is None:
        target_probability = probabilities.gather(1, labels[:, None]).squeeze(1).clamp(1e-6, 1.0)
    else:
        target_probability = (probabilities * soft_targets.to(probabilities.dtype)).sum(dim=-1).clamp(1e-6, 1.0)
    focal_values = (1.0 - target_probability).pow(train_cfg.focal_gamma) * ce_values
    focal = weighted_average(focal_values, sample_weights)
    if train_cfg.use_robust_objective:
        gce = generalized_cross_entropy(logits, labels, train_cfg.gce_q, class_weights, sample_weights, soft_targets)
        adaptive_gce_mix = loss_balancer.gce_mix() if use_adaptive_loss_weighting else logits.new_tensor(train_cfg.robust_gce_mix)
        robust_classification = (1.0 - adaptive_gce_mix) * cross_entropy + adaptive_gce_mix * gce
        focal_mix = float(np.clip(train_cfg.focal_mix, 0.0, 1.0))
        classification = (1.0 - focal_mix) * robust_classification + focal_mix * focal
    else:
        gce = cross_entropy.detach() * 0
        adaptive_gce_mix = logits.new_tensor(0.0)
        focal = cross_entropy.detach() * 0
        classification = cross_entropy
    score = logits[:, 1] - logits[:, 0]
    ranking = pairwise_ranking_loss(score, labels, queue) if train_cfg.use_robust_objective else score.sum() * 0
    rdrop = symmetric_kl(logits, output_b["logits"]) if output_b is not None and train_cfg.use_robust_objective else logits.sum() * 0
    ramp = min(1.0, (epoch + 1) / max(1, train_cfg.auxiliary_ramp_epochs))
    auxiliary_losses = {
        "ranking": ranking,
        "reconstruction": output_a["reconstruction_loss"],
        "prototype_diversity": output_a["prototype_diversity_loss"],
        "prototype_utilization": output_a["prototype_utilization_loss"],
        "bottleneck_gate": output_a["bottleneck_gate_regularization"],
        "scale_balance": output_a["scale_regularization"],
        "router_entropy": output_a["router_regularization"],
        "rdrop": rdrop,
    }
    if use_adaptive_loss_weighting:
        auxiliary_total, learned_weights = loss_balancer(auxiliary_losses, ramp)
        total = classification + auxiliary_total
    else:
        learned_weights = {
            "ranking": train_cfg.ranking_weight,
            "reconstruction": train_cfg.reconstruction_weight,
            "prototype_diversity": train_cfg.prototype_diversity_weight,
            "prototype_utilization": train_cfg.prototype_utilization_weight,
            "bottleneck_gate": train_cfg.bottleneck_gate_weight,
            "scale_balance": train_cfg.scale_balance_weight,
            "router_entropy": train_cfg.router_entropy_weight,
            "rdrop": train_cfg.rdrop_weight,
        }
        total = classification + ramp * sum(learned_weights[name] * value for name, value in auxiliary_losses.items())
    if bool(torch.isfinite(total).all()) and bool(torch.isfinite(score).all()):
        queue.update(score, labels)
    report = {
        "loss": float(total.detach()),
        "classification": float(classification.detach()),
        "cross_entropy": float(cross_entropy.detach()),
        "gce": float(gce.detach()),
        "focal": float(focal.detach()),
        "adaptive_gce_mix": float(adaptive_gce_mix.detach()),
        "ranking": float(ranking.detach()),
        "reconstruction": float(output_a["reconstruction_loss"].detach()),
        "prototype_diversity": float(output_a["prototype_diversity_loss"].detach()),
        "prototype_utilization": float(output_a["prototype_utilization_loss"].detach()),
        "bottleneck_gate": float(output_a["bottleneck_gate_regularization"].detach()),
        "scale_balance": float(output_a["scale_regularization"].detach()),
        "router_entropy": float(output_a["router_regularization"].detach()),
        "rdrop": float(rdrop.detach()),
        "active_fraction": float(output_a["active_fraction"].detach()),
        "sparse_gate_mean": float(output_a["sparse_gate_mean"].detach()),
        "segment_uncertainty_mean": float(output_a["segment_uncertainty_mean"].detach()),
        "segment_confidence_mean": float(output_a["segment_confidence_mean"].detach()),
        "prototype_utilization_entropy": float(output_a["prototype_utilization_entropy"].detach()),
        "mean_sample_weight": float(sample_weights.mean().detach()) if sample_weights is not None else 1.0,
    }
    for name, value in learned_weights.items():
        report[f"loss_weight_{name}"] = float(value)
    return total, report


class TrainableEMA:
    def __init__(self, model: nn.Module, decay: float, on_device: bool = True):
        self.decay = decay
        self.on_device = bool(on_device)
        self.shadow = {
            name: parameter.detach().float().clone().to(parameter.device if self.on_device else "cpu")
            for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        self.backup: Dict[str, torch.Tensor] = {}

    def is_finite(self) -> bool:
        return all(bool(torch.isfinite(tensor).all()) for tensor in self.shadow.values())

    @torch.no_grad()
    def update(self, model: nn.Module) -> bool:
        sources: Dict[str, torch.Tensor] = {}
        for name, parameter in model.named_parameters():
            if name not in self.shadow:
                continue
            source = parameter.detach().float()
            if not bool(torch.isfinite(source).all()):
                return False
            sources[name] = source
        for name, source in sources.items():
            source = source.to(self.shadow[name].device, non_blocking=True)
            self.shadow[name].mul_(self.decay).add_(source, alpha=1.0 - self.decay)
        return self.is_finite()

    @torch.no_grad()
    def apply(self, model: nn.Module) -> None:
        if not self.is_finite():
            raise FloatingPointError("EMA shadow contains non-finite values")
        self.backup = {}
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = parameter.detach().clone()
                parameter.copy_(self.shadow[name].to(device=parameter.device, dtype=parameter.dtype))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.backup:
                parameter.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "on_device": self.on_device, "shadow": {name: tensor.detach().cpu() for name, tensor in self.shadow.items()}}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.decay = float(state["decay"])
        for name, tensor in state["shadow"].items():
            target_device = self.shadow[name].device if name in self.shadow else tensor.device
            self.shadow[name] = tensor.clone().to(target_device)
        if not self.is_finite():
            raise FloatingPointError("Loaded EMA state contains non-finite values")


def move_batch(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def forward_model(model: ESMCSolubilityModel, batch: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        residue_mask=batch["residue_mask"],
        residue_coverage_weight=batch["residue_coverage_weight"],
        window_owner=batch["window_owner"],
        window_coverage_mass=batch["window_coverage_mass"],
        global_features=batch["global_features"],
        n_proteins=len(batch["ids"]),
    )



class EpochSeededSampler(Sampler[int]):
    def __init__(self, data_source: Dataset, base_seed: int):
        self.data_source = data_source
        self.base_seed = int(base_seed)
        self.epoch = 0
        self.start_index = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_start_index(self, start_index: int) -> None:
        self.start_index = max(0, min(int(start_index), len(self.data_source)))

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.base_seed + self.epoch * 1_000_003)
        order = torch.randperm(len(self.data_source), generator=generator).tolist()
        return iter(order[self.start_index:])

    def __len__(self) -> int:
        return max(0, len(self.data_source) - self.start_index)


def make_loader(
    records: Sequence[ProteinRecord],
    tokenizer: Any,
    model_cfg: ModelConfig,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    training: bool,
    batch_size: int,
    mask_probability: float,
    num_workers: int,
    label_quality: Optional[Mapping[str, Mapping[str, float]]] = None,
    quality_mode: str = "original",
    minimum_weight: float = 0.20,
    quality_power: float = 1.0,
    sampler_seed: Optional[int] = None,
) -> DataLoader:
    dataset = ProteinDataset(records, label_quality, quality_mode, minimum_weight, quality_power, model_cfg.global_feature_mode)
    collator = ProteinCollator(tokenizer, model_cfg, feature_mean, feature_std, training, mask_probability if training else 0.0)
    base_seed = int(torch.initial_seed() if sampler_seed is None else sampler_seed)
    sampler = EpochSeededSampler(dataset, base_seed) if training else None
    loader_generator = torch.Generator()
    loader_generator.manual_seed(base_seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_dataloader_worker if num_workers > 0 else None,
        generator=loader_generator,
    )


def parameter_report(model: nn.Module) -> Dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    lora = sum(parameter.numel() for name, parameter in model.named_parameters() if parameter.requires_grad and ("lora_A" in name or "lora_B" in name))
    normalization = 0
    normalization_ids = set()
    for module in model.backbone.modules() if hasattr(model, "backbone") else []:
        if is_normalization_module(module):
            normalization_ids.update(id(parameter) for _, parameter in module.named_parameters(recurse=False))
    normalization = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad and id(parameter) in normalization_ids)
    head = trainable - lora - normalization
    return {
        "total": total,
        "trainable": trainable,
        "trainable_fraction": trainable / max(1, total),
        "lora": lora,
        "normalization": normalization,
        "non_backbone_head": head,
    }


def save_trainable_parameter_table(model: nn.Module, path: Path) -> None:
    rows = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if "lora_A" in name or "lora_B" in name:
                category = "lora"
            elif name.startswith("backbone"):
                category = "normalization"
            else:
                category = "head"
            rows.append({"name": name, "shape": "x".join(map(str, parameter.shape)), "parameters": parameter.numel(), "category": category})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "shape", "parameters", "category"])
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_state(model: ESMCSolubilityModel) -> Tuple[str, Dict[str, torch.Tensor]]:
    if model.cfg.backbone == "tiny":
        return "full", {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items() if name in trainable_names}
    return "trainable", state


def load_checkpoint_state(model: ESMCSolubilityModel, mode: str, state: Mapping[str, torch.Tensor]) -> None:
    if mode == "full":
        model.load_state_dict(state, strict=True)
        return
    current = model.state_dict()
    missing = [name for name in state if name not in current]
    if missing:
        raise RuntimeError("Checkpoint parameters do not exist in current model: " + ", ".join(missing[:20]))
    current.update(state)
    model.load_state_dict(current, strict=True)


def _json_finite(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def append_jsonl(path: Optional[Path], payload: Mapping[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_finite(dict(payload)), ensure_ascii=False, allow_nan=False) + "\n")


def trainable_parameters_finite(model: nn.Module) -> bool:
    for parameter in model.parameters():
        if parameter.requires_grad and not bool(torch.isfinite(parameter.detach()).all()):
            return False
    return True


def optimizer_state_finite(optimizer: torch.optim.Optimizer) -> bool:
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
                if not bool(torch.isfinite(value).all()):
                    return False
    return True


def output_tensors_finite(output: Mapping[str, Any]) -> bool:
    critical = (
        "logits", "protein_repr", "layer_weights", "scale_weights",
        "active_fraction", "sparse_gate_mean", "sparse_atom_usage",
        "segment_uncertainty_mean", "segment_confidence_mean",
        "prototype_utilization_entropy",
    )
    for key in critical:
        value = output.get(key)
        if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
            return False
    return True


def backoff_learning_rates(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    factor: float,
) -> Dict[str, float]:
    factor = float(np.clip(factor, 0.05, 1.0))
    scheduler.base_lrs = [float(value) * factor for value in scheduler.base_lrs]
    current: Dict[str, float] = {}
    for index, group in enumerate(optimizer.param_groups):
        group["lr"] = float(group["lr"]) * factor
        if "initial_lr" in group:
            group["initial_lr"] = float(group["initial_lr"]) * factor
        current[str(group.get("group_name", index))] = float(group["lr"])
    LOGGER.warning("Numerical LR backoff applied factor=%.3f current=%s", factor, current)
    return current


def checkpoint_mapping_finite(value: Any) -> bool:
    if torch.is_tensor(value):
        if value.is_floating_point() or value.is_complex():
            return bool(torch.isfinite(value).all())
        return True
    if isinstance(value, Mapping):
        return all(checkpoint_mapping_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(checkpoint_mapping_finite(item) for item in value)
    return True


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    lora_a_parameters: List[nn.Parameter] = []
    lora_b_parameters: List[nn.Parameter] = []
    norm_parameters: List[nn.Parameter] = []
    other_adapter_parameters: List[nn.Parameter] = []
    head_parameters: List[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "lora_A" in name:
            lora_a_parameters.append(parameter)
        elif "lora_B" in name:
            lora_b_parameters.append(parameter)
        elif name.startswith("backbone") and ("norm" in name.lower() or "layer_norm" in name.lower()):
            norm_parameters.append(parameter)
        elif name.startswith("backbone"):
            other_adapter_parameters.append(parameter)
        else:
            head_parameters.append(parameter)
    groups: List[Dict[str, Any]] = []
    if lora_a_parameters:
        groups.append({"params": lora_a_parameters, "lr": cfg.adapter_lr, "weight_decay": cfg.lora_weight_decay, "group_name": "lora_A"})
    if lora_b_parameters:
        groups.append({"params": lora_b_parameters, "lr": cfg.adapter_lr * cfg.lora_plus_ratio, "weight_decay": cfg.lora_weight_decay, "group_name": "lora_B"})
    if norm_parameters:
        groups.append({"params": norm_parameters, "lr": cfg.adapter_lr * cfg.norm_lr_multiplier, "weight_decay": cfg.norm_weight_decay, "group_name": "normalization"})
    if other_adapter_parameters:
        groups.append({"params": other_adapter_parameters, "lr": cfg.adapter_lr, "weight_decay": cfg.weight_decay, "group_name": "backbone_adapter"})
    if head_parameters:
        groups.append({"params": head_parameters, "lr": cfg.head_lr, "weight_decay": cfg.head_weight_decay, "group_name": "head"})
    if not groups:
        raise RuntimeError("No trainable optimizer parameters were found")
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=cfg.optimizer_eps)


def train_epoch(
    model: ESMCSolubilityModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: Optional[torch.cuda.amp.GradScaler],
    ema: TrainableEMA,
    class_weights: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
    epoch: int,
    start_batch: int = 0,
    global_step: int = 0,
    queue_state: Optional[Mapping[str, Any]] = None,
    checkpoint_callback: Optional[Any] = None,
    stopper: Optional[GracefulStopper] = None,
    numerical_event_path: Optional[Path] = None,
) -> Tuple[Dict[str, float], int, int, bool, Dict[str, Any]]:
    model.train()
    batch_size = int(loader.batch_size or 1)
    total_batches = math.ceil(len(loader.dataset) / batch_size)
    if not 0 <= start_batch <= total_batches:
        raise ValueError(f"start_batch={start_batch} is outside [0,{total_batches}]")
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    if hasattr(loader.sampler, "set_start_index"):
        loader.sampler.set_start_index(start_batch * batch_size)
    optimizer.zero_grad(set_to_none=True)
    queue = CrossBatchScoreQueue()
    queue.load_state_dict(queue_state)
    totals: Dict[str, float] = defaultdict(float)
    valid_batches = 0
    processed_batches = 0
    skipped_batches = 0
    skipped_updates = 0
    consecutive_nonfinite = 0
    nonfinite_events = 0
    accumulation_count = 0
    next_batch = start_batch
    interrupted = False
    numerical_stop_requested = False
    oom_stop_requested = False
    fraction_limit = max(1, int(math.ceil(total_batches * max(0.0, cfg.max_nonfinite_fraction))))
    allowed_nonfinite = max(0, min(int(cfg.max_nonfinite_batches), fraction_limit))

    def register_nonfinite(reason: str, batch: Mapping[str, Any], batch_index: int, extra: Optional[Mapping[str, Any]] = None) -> None:
        nonlocal skipped_batches, consecutive_nonfinite, nonfinite_events, numerical_stop_requested, accumulation_count
        skipped_batches += 1
        consecutive_nonfinite += 1
        nonfinite_events += 1
        accumulation_count = 0
        optimizer.zero_grad(set_to_none=True)
        event = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "stage": "training",
            "epoch": int(epoch + 1),
            "batch": int(batch_index),
            "global_step": int(global_step),
            "reason": reason,
            "ids": list(batch.get("ids", [])),
            "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
        }
        if extra:
            event.update(dict(extra))
        append_jsonl(numerical_event_path, event)
        LOGGER.error("non-finite batch skipped epoch=%d batch=%d reason=%s ids=%s", epoch + 1, batch_index, reason, batch.get("ids"))
        if cfg.nonfinite_policy == "error":
            raise FloatingPointError(f"{reason} at epoch={epoch + 1} batch={batch_index} ids={batch.get('ids')}")
        if skipped_batches > allowed_nonfinite or consecutive_nonfinite >= cfg.max_consecutive_nonfinite:
            numerical_stop_requested = True
            LOGGER.error(
                "systemic numerical instability detected; ending training gracefully and using best finite checkpoint "
                "skipped=%d allowed=%d consecutive=%d",
                skipped_batches, allowed_nonfinite, consecutive_nonfinite,
            )

    for local_batch_index, raw_batch in enumerate(loader):
        absolute_batch_index = start_batch + local_batch_index
        processed_batches += 1
        next_batch = absolute_batch_index + 1
        batch = move_batch(raw_batch, device)
        try:
            with autocast_context(device, model.cfg.precision):
                output_a = forward_model(model, batch)
                output_b = forward_model(model, batch) if cfg.use_robust_objective and cfg.rdrop_weight > 0 else None
                if not output_tensors_finite(output_a) or (output_b is not None and not output_tensors_finite(output_b)):
                    register_nonfinite("nonfinite_forward_output", batch, absolute_batch_index)
                    if numerical_stop_requested:
                        break
                    continue
                loss, components = compute_objective(
                    output_a, output_b, batch["labels"], class_weights, cfg, queue, epoch, model.loss_balancer,
                    model.cfg.use_adaptive_loss_weighting, sample_weights=batch.get("sample_weights"),
                    soft_targets=batch.get("soft_targets"),
                )
                if not bool(torch.isfinite(loss).all()):
                    register_nonfinite("nonfinite_loss", batch, absolute_batch_index, {"components": components})
                    if numerical_stop_requested:
                        break
                    continue
                scaled_loss = loss / cfg.grad_accum
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        except torch.cuda.OutOfMemoryError as error:
            oom_stop_requested = True
            next_batch = absolute_batch_index
            optimizer.zero_grad(set_to_none=True)
            try:
                del output_a
            except (NameError, UnboundLocalError):
                pass
            try:
                del output_b
            except (NameError, UnboundLocalError):
                pass
            try:
                del loss
            except (NameError, UnboundLocalError):
                pass
            try:
                del scaled_loss
            except (NameError, UnboundLocalError):
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            append_jsonl(numerical_event_path, {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "stage": "training", "epoch": int(epoch + 1),
                "batch": int(absolute_batch_index), "global_step": int(global_step),
                "reason": "cuda_out_of_memory", "ids": list(batch.get("ids", [])),
                "error": str(error),
            })
            LOGGER.error("CUDA OOM detected; stopping safely at epoch=%d batch=%d. Resume on a free GPU.", epoch + 1, absolute_batch_index)
            break
        except FloatingPointError:
            raise
        except RuntimeError as error:
            lowered = str(error).lower()
            if "nan" in lowered or "inf" in lowered or "non-finite" in lowered or "nonfinite" in lowered:
                register_nonfinite("runtime_nonfinite_exception", batch, absolute_batch_index, {"error": str(error)})
                if numerical_stop_requested:
                    break
                continue
            raise

        accumulation_count += 1
        valid_batches += 1
        consecutive_nonfinite = 0
        for key, value in components.items():
            if math.isfinite(float(value)):
                totals[key] += float(value)
        update_now = accumulation_count >= cfg.grad_accum or (absolute_batch_index + 1) == total_batches
        if update_now:
            if scaler is not None:
                scaler.unscale_(optimizer)
            trainable = [
                parameter for parameter in model.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, cfg.max_grad_norm, error_if_nonfinite=False
            )
            if not bool(torch.isfinite(grad_norm).all()):
                skipped_updates += 1
                if scaler is not None:
                    scaler.update()
                register_nonfinite(
                    "nonfinite_gradient_norm", batch, absolute_batch_index,
                    {"gradient_norm": float(grad_norm.detach().float().cpu())},
                )
                if nonfinite_events % max(1, cfg.nonfinite_backoff_patience) == 0:
                    backoff_learning_rates(optimizer, scheduler, cfg.nonfinite_lr_backoff)
                if numerical_stop_requested:
                    break
                continue
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulation_count = 0
            if not trainable_parameters_finite(model) or not optimizer_state_finite(optimizer):
                event = {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "stage": "training", "epoch": int(epoch + 1),
                    "batch": int(absolute_batch_index), "global_step": int(global_step),
                    "reason": "nonfinite_parameter_or_optimizer_after_step",
                    "ids": list(batch.get("ids", [])),
                }
                append_jsonl(numerical_event_path, event)
                LOGGER.error("parameters became non-finite after optimizer step; stopping gracefully")
                numerical_stop_requested = True
                break
            scheduler.step()
            if not ema.update(model):
                append_jsonl(numerical_event_path, {
                    "stage": "training", "epoch": int(epoch + 1), "batch": int(absolute_batch_index),
                    "global_step": int(global_step), "reason": "ema_update_rejected_nonfinite",
                    "ids": list(batch.get("ids", [])),
                })
                LOGGER.error("EMA update rejected a non-finite model; stopping gracefully")
                numerical_stop_requested = True
                break
            global_step += 1
            consecutive_nonfinite = 0
            periodic = cfg.checkpoint_every_steps > 0 and global_step % cfg.checkpoint_every_steps == 0
            requested = bool(stopper is not None and stopper.requested)
            if checkpoint_callback is not None and (periodic or requested):
                checkpoint_callback(epoch, next_batch, global_step, queue.state_dict())
            if requested:
                interrupted = True
        if interrupted or numerical_stop_requested or oom_stop_requested:
            break

    report = {key: value / max(1, valid_batches) for key, value in totals.items()}
    report["processed_batches"] = float(processed_batches)
    report["valid_batches"] = float(valid_batches)
    report["skipped_nonfinite_batches"] = float(skipped_batches)
    report["skipped_nonfinite_updates"] = float(skipped_updates)
    report["allowed_nonfinite_batches"] = float(allowed_nonfinite)
    report["numerical_stop_requested"] = float(numerical_stop_requested)
    report["oom_stop_requested"] = float(oom_stop_requested)
    report["start_batch"] = float(start_batch)
    report["next_batch"] = float(next_batch)
    report["global_optimizer_step"] = float(global_step)
    return report, next_batch, global_step, interrupted, queue.state_dict()


def _extract_local_regions(output: Mapping[str, torch.Tensor], batch: Mapping[str, Any], model_cfg: ModelConfig) -> List[List[Dict[str, Any]]]:
    evidence_tensor = output.get("segment_evidence")
    confidence_tensor = output.get("segment_confidence")
    uncertainty_tensor = output.get("segment_uncertainty")
    assignment_tensor = output.get("segment_prototype_assignment")
    similarity_tensor = output.get("segment_prototype_similarity")
    if evidence_tensor is None or confidence_tensor is None:
        return [[] for _ in batch["ids"]]
    mask_tensor = output.get("segment_mask")
    if mask_tensor is None:
        mask_tensor = confidence_tensor > 0

    
    evidence = evidence_tensor.detach().float().cpu().numpy()
    confidence = confidence_tensor.detach().float().cpu().numpy()
    uncertainty = uncertainty_tensor.detach().float().cpu().numpy()
    assignments = assignment_tensor.detach().cpu().numpy()
    similarities = similarity_tensor.detach().float().cpu().numpy()
    mask = mask_tensor.detach().cpu().numpy().astype(bool)
    owners = batch["window_owner"].detach().cpu().numpy()
    starts = batch["window_starts"].detach().cpu().numpy()
    ends = batch["window_ends"].detach().cpu().numpy()
    scale_weights = output["scale_weights"].detach().float().cpu().numpy()
    scales = tuple(model_cfg.segment_scales) if model_cfg.segment_scales else (model_cfg.segment_kernel,)
    per_class_limit = max(1, int(model_cfg.local_evidence_topk))
    result: List[List[Dict[str, Any]]] = []

    for protein_index in range(len(batch["ids"])):
        window_indices = np.flatnonzero(owners == protein_index)
        protein_scale = scale_weights[protein_index] if scale_weights.ndim > 1 else scale_weights
        dominant_scale = int(scales[int(np.argmax(protein_scale))]) if len(scales) else int(model_cfg.segment_kernel)
        candidates: List[Dict[str, Any]] = []
        for class_index in (0, 1):
            scored: List[Tuple[float, int, int]] = []
            for window_index in window_indices.tolist():
                segment_indices = np.flatnonzero(mask[window_index])
                if segment_indices.size == 0:
                    continue
                values = evidence[window_index, segment_indices, class_index] * confidence[window_index, segment_indices]
                keep = min(max(per_class_limit * 4, per_class_limit), segment_indices.size)
                if keep < segment_indices.size:
                    local = np.argpartition(values, -keep)[-keep:]
                    segment_indices = segment_indices[local]
                    values = values[local]
                scored.extend((float(score), window_index, int(segment_index)) for score, segment_index in zip(values, segment_indices))
            scored.sort(reverse=True, key=lambda item: item[0])
            selected_class: List[Dict[str, Any]] = []
            for _, window_index, segment_index in scored:
                center = int(starts[window_index]) + segment_index * int(model_cfg.segment_stride)
                left = max(int(starts[window_index]), center - dominant_scale // 2)
                right = min(int(ends[window_index]), center + dominant_scale // 2 + 1)
                item = {
                    "start": left,
                    "end": right,
                    "scale": dominant_scale,
                    "class": class_index,
                    "evidence": float(evidence[window_index, segment_index, class_index]),
                    "confidence": float(confidence[window_index, segment_index]),
                    "uncertainty": float(uncertainty[window_index, segment_index]),
                    "prototype": int(assignments[window_index, segment_index, class_index]),
                    "prototype_similarity": float(similarities[window_index, segment_index, class_index]),
                }
                if any(max(left, prior["start"]) < min(right, prior["end"]) for prior in selected_class):
                    continue
                selected_class.append(item)
                if len(selected_class) >= per_class_limit:
                    break
            candidates.extend(selected_class)
        candidates.sort(key=lambda item: item["evidence"] * item["confidence"], reverse=True)
        result.append(candidates)
    return result


@torch.no_grad()
def evaluate_once(
    model: ESMCSolubilityModel,
    loader: DataLoader,
    device: torch.device,
    stochastic: bool = False,
    collect_local_evidence: bool = False,
    nonfinite_policy: str = "skip",
    max_nonfinite_batches: int = 16,
    numerical_event_path: Optional[Path] = None,
    stage: str = "evaluation",
) -> Dict[str, Any]:
    if stochastic:
        enable_mc_dropout(model)
    else:
        model.eval()
    logits: List[np.ndarray] = []
    representations: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    ids: List[str] = []
    headers: List[str] = []
    sequences: List[str] = []
    local_regions: List[List[Dict[str, Any]]] = []
    layer_weight_rows: List[np.ndarray] = []
    scale_weight_rows: List[np.ndarray] = []
    active_fractions: List[float] = []
    sparse_gate_means: List[float] = []
    segment_uncertainties: List[float] = []
    segment_confidences: List[float] = []
    prototype_utilization_entropies: List[float] = []
    atom_usage_rows: List[np.ndarray] = []
    skipped_ids: List[str] = []
    skipped_batches = 0
    for batch_index, raw_batch in enumerate(loader):
        batch = move_batch(raw_batch, device)
        try:
            with autocast_context(device, model.cfg.precision):
                output = forward_model(model, batch)
        except RuntimeError as error:
            lowered = str(error).lower()
            if not any(token in lowered for token in ("nan", "inf", "non-finite", "nonfinite")):
                raise
            output = {}
        if not output or not output_tensors_finite(output):
            skipped_batches += 1
            current_ids = list(batch.get("ids", []))
            skipped_ids.extend(current_ids)
            append_jsonl(numerical_event_path, {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "stage": stage, "batch": int(batch_index),
                "reason": "nonfinite_evaluation_output", "ids": current_ids,
                "stochastic": bool(stochastic),
            })
            LOGGER.error("non-finite evaluation batch skipped stage=%s batch=%d ids=%s", stage, batch_index, current_ids)
            if nonfinite_policy == "error":
                raise FloatingPointError(f"Non-finite evaluation output stage={stage} ids={current_ids}")
            if skipped_batches > max_nonfinite_batches:
                raise FloatingPointError(
                    f"Too many non-finite evaluation batches at stage={stage}: "
                    f"{skipped_batches}>{max_nonfinite_batches}"
                )
            continue
        output["segment_mask"] = output.get("segment_confidence", torch.empty(0, device=device)) > 0
        logits.append(output["logits"].float().cpu().numpy())
        representations.append(output["protein_repr"].float().cpu().numpy())
        if batch["labels"] is not None:
            labels.append(batch["labels"].cpu().numpy())
        ids.extend(batch["ids"])
        headers.extend(batch["headers"])
        sequences.extend(batch["sequences"])
        if collect_local_evidence and not stochastic:
            local_regions.extend(_extract_local_regions(output, batch, model.cfg))
        current_layer_weights = output["layer_weights"].float().cpu().numpy()
        if current_layer_weights.ndim == 1:
            current_layer_weights = current_layer_weights[None, :]
        if current_layer_weights.shape[0] == 1 and len(batch["ids"]) > 1:
            current_layer_weights = np.repeat(current_layer_weights, len(batch["ids"]), axis=0)
        if current_layer_weights.shape[0] != len(batch["ids"]):
            raise RuntimeError("Layer-router diagnostics do not align with protein batch size")
        layer_weight_rows.append(current_layer_weights)
        current_scale_weights = output["scale_weights"].float().cpu().numpy()
        if current_scale_weights.ndim == 1:
            current_scale_weights = current_scale_weights[None, :]
        if current_scale_weights.shape[0] == 1 and len(batch["ids"]) > 1:
            current_scale_weights = np.repeat(current_scale_weights, len(batch["ids"]), axis=0)
        if current_scale_weights.shape[0] != len(batch["ids"]):
            raise RuntimeError("Scale-router diagnostics do not align with protein batch size")
        scale_weight_rows.append(current_scale_weights)
        active_fractions.append(float(output["active_fraction"].float().cpu()))
        sparse_gate_means.append(float(output["sparse_gate_mean"].float().cpu()))
        segment_uncertainties.append(float(output["segment_uncertainty_mean"].float().cpu()))
        segment_confidences.append(float(output["segment_confidence_mean"].float().cpu()))
        prototype_utilization_entropies.append(float(output["prototype_utilization_entropy"].float().cpu()))
        atom_usage_rows.append(output["sparse_atom_usage"].float().cpu().numpy())
    if not logits:
        raise FloatingPointError(f"No finite predictions were produced at stage={stage}")
    layer_matrix = np.concatenate(layer_weight_rows, axis=0)
    scale_matrix = np.concatenate(scale_weight_rows, axis=0)
    atom_usage = np.mean(np.stack(atom_usage_rows), axis=0)
    return {
        "logits": np.concatenate(logits),
        "representations": np.concatenate(representations),
        "labels": np.concatenate(labels) if labels else None,
        "ids": ids,
        "headers": headers,
        "sequences": sequences,
        "local_regions": local_regions if collect_local_evidence else [[] for _ in ids],
        "layer_weights": layer_matrix.mean(axis=0).tolist(),
        "layer_weights_by_protein": layer_matrix,
        "scale_weights": scale_matrix.mean(axis=0).tolist(),
        "scale_weights_by_protein": scale_matrix,
        "active_fraction": float(np.mean(active_fractions)),
        "sparse_gate_mean": float(np.mean(sparse_gate_means)),
        "sparse_atom_usage": atom_usage,
        "segment_uncertainty_mean": float(np.mean(segment_uncertainties)),
        "segment_confidence_mean": float(np.mean(segment_confidences)),
        "prototype_utilization_entropy": float(np.mean(prototype_utilization_entropies)),
        "skipped_nonfinite_ids": skipped_ids,
        "skipped_nonfinite_batches": int(skipped_batches),
    }


def enable_mc_dropout(model: nn.Module) -> None:
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def evaluate_mc(
    model: ESMCSolubilityModel,
    loader: DataLoader,
    device: torch.device,
    samples: int,
    nonfinite_policy: str = "skip",
    max_nonfinite_batches: int = 16,
    numerical_event_path: Optional[Path] = None,
    stage: str = "mc_evaluation",
) -> Dict[str, Any]:
    started = time.perf_counter()
    deterministic_started = time.perf_counter()
    deterministic_output = evaluate_once(
        model, loader, device, stochastic=False, collect_local_evidence=True,
        nonfinite_policy=nonfinite_policy, max_nonfinite_batches=max_nonfinite_batches,
        numerical_event_path=numerical_event_path, stage=f"{stage}:deterministic",
    )
    deterministic_seconds = time.perf_counter() - deterministic_started
    deterministic_probabilities = torch.softmax(torch.from_numpy(deterministic_output["logits"]), dim=-1).numpy()[:, 1]
    if samples <= 1:
        deterministic_output.update({
            "mean_probability_raw": deterministic_probabilities,
            "mc_mean_probability_raw": deterministic_probabilities,
            "deterministic_probability_raw": deterministic_probabilities,
            "mc_probability_variance": np.zeros_like(deterministic_probabilities),
            "predictive_entropy": binary_entropy(deterministic_probabilities),
            "expected_entropy": binary_entropy(deterministic_probabilities),
            "mutual_information": np.zeros_like(deterministic_probabilities),
            "mc_samples_used": 1,
            "mc_fallback_values": 0,
            "deterministic_seconds": deterministic_seconds,
            "total_evaluation_seconds": time.perf_counter() - started,
        })
        return deterministic_output
    deterministic_ids = list(deterministic_output["ids"])
    probability_passes: List[np.ndarray] = []
    fallback_values = 0
    for sample_index in range(samples):
        current = evaluate_once(
            model, loader, device, stochastic=True, collect_local_evidence=False,
            nonfinite_policy=nonfinite_policy, max_nonfinite_batches=max_nonfinite_batches,
            numerical_event_path=numerical_event_path, stage=f"{stage}:mc_{sample_index + 1}",
        )
        current_probability = torch.softmax(torch.from_numpy(current["logits"]), dim=-1).numpy()[:, 1]
        lookup = {identifier: float(value) for identifier, value in zip(current["ids"], current_probability)}
        aligned = deterministic_probabilities.copy()
        for index, identifier in enumerate(deterministic_ids):
            if identifier in lookup:
                aligned[index] = lookup[identifier]
            else:
                fallback_values += 1
        probability_passes.append(aligned)
    probability_matrix = np.stack(probability_passes)
    mc_mean_probability = probability_matrix.mean(axis=0)
    expected_entropy = binary_entropy(probability_matrix).mean(axis=0)
    predictive_entropy = binary_entropy(mc_mean_probability)
    deterministic_output.update({
        "mean_probability_raw": deterministic_probabilities,
        "mc_mean_probability_raw": mc_mean_probability,
        "deterministic_probability_raw": deterministic_probabilities,
        "mc_probability_variance": probability_matrix.var(axis=0, ddof=0),
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": np.maximum(0.0, predictive_entropy - expected_entropy),
        "mc_samples_used": int(samples),
        "mc_fallback_values": int(fallback_values),
        "deterministic_seconds": deterministic_seconds,
        "total_evaluation_seconds": time.perf_counter() - started,
    })
    model.eval()
    return deterministic_output


def binary_entropy(probability: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return -(values * np.log(values) + (1.0 - values) * np.log(1.0 - values))



def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


class ProteinMemoryIndex:
    def __init__(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        identifiers: Sequence[str],
        center: Optional[np.ndarray] = None,
        scale: Optional[np.ndarray] = None,
    ):
        raw = np.asarray(embeddings, dtype=np.float32)
        self.center = raw.mean(axis=0, keepdims=True) if center is None else np.asarray(center, dtype=np.float32).reshape(1, -1)
        centered = raw - self.center
        self.scale = centered.std(axis=0, keepdims=True).clip(1e-3) if scale is None else np.asarray(scale, dtype=np.float32).reshape(1, -1).clip(1e-3)
        self.embeddings = normalize_rows(centered / self.scale)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.identifiers = np.asarray(list(identifiers), dtype=str)
        self.faiss_index = None
        try:
            import faiss
            self.faiss_index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.faiss_index.add(self.embeddings)
        except Exception:
            self.faiss_index = None

    def transform(self, values: np.ndarray) -> np.ndarray:
        raw = np.asarray(values, dtype=np.float32)
        return normalize_rows((raw - self.center) / self.scale)

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        normalized = self.transform(queries)
        k = min(k, len(self.embeddings))
        if self.faiss_index is not None:
            similarities, indices = self.faiss_index.search(normalized, k)
            return similarities.astype(np.float32), indices.astype(np.int64)
        all_similarities = []
        all_indices = []
        block_size = 512
        memory_transposed = self.embeddings.T
        for start in range(0, len(normalized), block_size):
            block = normalized[start:start + block_size] @ memory_transposed
            candidate_indices = np.argpartition(block, -k, axis=1)[:, -k:]
            candidate_values = np.take_along_axis(block, candidate_indices, axis=1)
            order = np.argsort(candidate_values, axis=1)[:, ::-1]
            all_indices.append(np.take_along_axis(candidate_indices, order, axis=1).astype(np.int64))
            all_similarities.append(np.take_along_axis(candidate_values, order, axis=1).astype(np.float32))
        return np.concatenate(all_similarities), np.concatenate(all_indices)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            embeddings=self.embeddings.astype(np.float16),
            labels=self.labels.astype(np.int8),
            identifiers=self.identifiers,
            center=self.center.astype(np.float32),
            scale=self.scale.astype(np.float32),
            transformed=np.asarray([1], dtype=np.int8),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ProteinMemoryIndex":
        data = np.load(path, allow_pickle=False)
        instance = cls.__new__(cls)
        instance.embeddings = data["embeddings"].astype(np.float32)
        instance.labels = data["labels"].astype(np.int64)
        instance.identifiers = data["identifiers"].astype(str)
        instance.center = data["center"].astype(np.float32) if "center" in data.files else np.zeros((1, instance.embeddings.shape[1]), dtype=np.float32)
        instance.scale = data["scale"].astype(np.float32) if "scale" in data.files else np.ones((1, instance.embeddings.shape[1]), dtype=np.float32)
        instance.faiss_index = None
        try:
            import faiss
            instance.faiss_index = faiss.IndexFlatIP(instance.embeddings.shape[1])
            instance.faiss_index.add(instance.embeddings)
        except Exception:
            instance.faiss_index = None
        return instance


def neighbor_evidence(similarities: np.ndarray, labels: np.ndarray, tau: float) -> Dict[str, np.ndarray]:
    scaled = similarities / max(tau, 1e-4)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    weights = np.exp(scaled)
    weights = weights / np.clip(weights.sum(axis=1, keepdims=True), 1e-12, None)
    probability = np.sum(weights * labels.astype(np.float64), axis=1)
    probability = np.clip(probability, 1e-6, 1.0 - 1e-6)
    entropy = binary_entropy(probability) / math.log(2.0)
    return {
        "probability": probability,
        "logit": np.log(probability / (1.0 - probability)),
        "agreement": 1.0 - entropy,
        "maximum_similarity": similarities.max(axis=1),
    }


class ReliabilityCalibrator:
    MODES = {"identity", "temperature", "platt", "beta", "retrieval"}

    def __init__(self, mode: str = "temperature"):
        if mode not in self.MODES:
            raise ValueError(f"Unknown calibration mode: {mode}")
        self.mode = mode
        self.log_temperature = 0.0
        self.log_scale = 0.0
        self.bias = 0.0
        identity_beta = math.log(math.expm1(1.0))
        self.raw_beta_a = identity_beta
        self.raw_beta_b = identity_beta
        self.raw_retrieval_strength = -3.0
        self.raw_retrieval_tau = -2.0
        self.similarity_center = 0.5
        self.raw_similarity_scale = -2.0

    @staticmethod
    def softplus(value: float | np.ndarray) -> float | np.ndarray:
        return np.logaddexp(0.0, value)

    def transformed(self) -> Dict[str, float]:
        return {
            "temperature": float(np.clip(np.exp(self.log_temperature), 0.05, 20.0)),
            "scale": float(np.clip(np.exp(self.log_scale), 0.02, 50.0)),
            "bias": float(np.clip(self.bias, -20.0, 20.0)),
            "beta_a": float(np.clip(self.softplus(self.raw_beta_a), 1e-3, 50.0)),
            "beta_b": float(np.clip(self.softplus(self.raw_beta_b), 1e-3, 50.0)),
            "retrieval_strength": float(np.clip(self.softplus(self.raw_retrieval_strength), 0.0, 20.0)) if self.mode == "retrieval" else 0.0,
            "retrieval_tau": float(np.clip(self.softplus(self.raw_retrieval_tau), 0.01, 2.0)),
            "similarity_center": float(np.clip(self.similarity_center, -1.0, 1.0)),
            "similarity_scale": float(np.clip(self.softplus(self.raw_similarity_scale), 1e-3, 2.0)),
        }

    def predict(self, logits: np.ndarray, similarities: Optional[np.ndarray] = None, neighbor_labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        parameters = self.transformed()
        margin = np.asarray(logits[:, 1] - logits[:, 0], dtype=np.float64)
        if self.mode == "identity":
            final_margin = margin
        elif self.mode == "temperature":
            final_margin = margin / parameters["temperature"]
        elif self.mode in {"platt", "retrieval"}:
            final_margin = parameters["scale"] * margin + parameters["bias"]
        else:
            raw_probability = 1.0 / (1.0 + np.exp(-np.clip(margin, -40.0, 40.0)))
            raw_probability = np.clip(raw_probability, 1e-8, 1.0 - 1e-8)
            final_margin = (
                parameters["beta_a"] * np.log(raw_probability)
                - parameters["beta_b"] * np.log1p(-raw_probability)
                + parameters["bias"]
            )
        diagnostics: Dict[str, Any] = dict(parameters)
        if self.mode == "retrieval":
            if similarities is None or neighbor_labels is None:
                raise ValueError("Retrieval calibration requires neighbor evidence")
            evidence = neighbor_evidence(similarities, neighbor_labels, parameters["retrieval_tau"])
            standardized_similarity = (evidence["maximum_similarity"] - parameters["similarity_center"]) / parameters["similarity_scale"]
            similarity_reliability = 1.0 / (1.0 + np.exp(-np.clip(standardized_similarity, -40.0, 40.0)))
            reliability = similarity_reliability * evidence["agreement"]
            final_margin = final_margin + parameters["retrieval_strength"] * reliability * evidence["logit"]
            diagnostics.update({
                "neighbor_probability": evidence["probability"],
                "neighbor_reliability": reliability,
                "maximum_similarity": evidence["maximum_similarity"],
            })
        probability = 1.0 / (1.0 + np.exp(-np.clip(final_margin, -40.0, 40.0)))
        return probability.astype(np.float64), diagnostics

    def _vector(self) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
        if self.mode == "identity":
            return np.asarray([], dtype=np.float64), []
        if self.mode == "temperature":
            return np.asarray([self.log_temperature]), [(-5.0, 5.0)]
        if self.mode == "platt":
            return np.asarray([self.log_scale, self.bias]), [(-5.0, 5.0), (-20.0, 20.0)]
        if self.mode == "beta":
            return np.asarray([self.raw_beta_a, self.raw_beta_b, self.bias]), [(-8.0, 8.0), (-8.0, 8.0), (-20.0, 20.0)]
        return np.asarray([
            self.log_scale,
            self.bias,
            self.raw_retrieval_strength,
            self.raw_retrieval_tau,
            self.similarity_center,
            self.raw_similarity_scale,
        ]), [(-5.0, 5.0), (-20.0, 20.0), (-8.0, 8.0), (-8.0, 8.0), (-1.0, 1.0), (-8.0, 8.0)]

    def _assign(self, values: np.ndarray) -> None:
        if self.mode == "temperature":
            self.log_temperature = float(values[0])
        elif self.mode == "platt":
            self.log_scale, self.bias = map(float, values)
        elif self.mode == "beta":
            self.raw_beta_a, self.raw_beta_b, self.bias = map(float, values)
        else:
            (
                self.log_scale,
                self.bias,
                self.raw_retrieval_strength,
                self.raw_retrieval_tau,
                self.similarity_center,
                self.raw_similarity_scale,
            ) = map(float, values)

    @staticmethod
    def _bounded_coordinate_search(
        objective: Any,
        initial: np.ndarray,
        bounds: Sequence[Tuple[float, float]],
        max_rounds: int = 32,
        tolerance: float = 1e-4,
    ) -> Tuple[np.ndarray, float]:
        lower = np.asarray([bound[0] for bound in bounds], dtype=np.float64)
        upper = np.asarray([bound[1] for bound in bounds], dtype=np.float64)
        current = np.clip(np.asarray(initial, dtype=np.float64), lower, upper)
        steps = np.maximum((upper - lower) * 0.125, tolerance * 8.0)
        best = float(objective(current))
        if not np.isfinite(best):
            current = (lower + upper) * 0.5
            best = float(objective(current))
        for _ in range(max_rounds):
            improved = False
            for dimension in range(len(current)):
                candidates = []
                for direction in (-1.0, 1.0):
                    proposal = current.copy()
                    proposal[dimension] = np.clip(
                        proposal[dimension] + direction * steps[dimension],
                        lower[dimension],
                        upper[dimension],
                    )
                    candidates.append(proposal)
                for proposal in candidates:
                    value = float(objective(proposal))
                    if np.isfinite(value) and value + 1e-12 < best:
                        current = proposal
                        best = value
                        improved = True
            steps *= 0.78 if improved else 0.5
            if float(np.max(steps)) <= tolerance:
                break
        return current, best

    def fit(self, logits: np.ndarray, labels: np.ndarray, similarities: Optional[np.ndarray] = None, neighbor_labels: Optional[np.ndarray] = None) -> Dict[str, float]:
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if logits.ndim != 2 or logits.shape[1] != 2 or len(logits) != len(labels):
            raise ValueError("Calibration requires logits with shape [n, 2] and matching labels")
        if len(logits) == 0 or not np.all(np.isfinite(logits)):
            raise ValueError("Calibration logits must be non-empty and finite")
        if self.mode == "retrieval":
            if similarities is None or neighbor_labels is None:
                raise ValueError("Retrieval calibration requires neighbor evidence")
            similarities = np.asarray(similarities, dtype=np.float64)
            neighbor_labels = np.asarray(neighbor_labels, dtype=np.int64)
            if similarities.shape != neighbor_labels.shape or similarities.shape[0] != len(labels):
                raise ValueError("Neighbor similarities and labels must have matching [n, k] shapes")
            if not np.all(np.isfinite(similarities)):
                raise ValueError("Neighbor similarities must be finite")
        initial, bounds = self._vector()
        if self.mode == "identity":
            return self.transformed()

        def objective(values: np.ndarray) -> float:
            self._assign(values)
            probability, parameters = self.predict(logits, similarities, neighbor_labels)
            probability = np.clip(probability, 1e-8, 1.0 - 1e-8)
            value = log_loss(labels, np.column_stack((1.0 - probability, probability)), labels=[0, 1])
            if self.mode in {"platt", "retrieval"}:
                value += 1e-5 * (parameters["scale"] - 1.0) ** 2 + 1e-5 * parameters["bias"] ** 2
            if self.mode == "beta":
                value += 1e-5 * ((parameters["beta_a"] - 1.0) ** 2 + (parameters["beta_b"] - 1.0) ** 2 + parameters["bias"] ** 2)
            if self.mode == "retrieval":
                value += 1e-4 * parameters["retrieval_strength"] ** 2
            return float(value) if np.isfinite(value) else float("inf")

        if self.mode == "temperature":
            grid = np.linspace(bounds[0][0], bounds[0][1], 101, dtype=np.float64)
            values = np.asarray([objective(np.asarray([candidate])) for candidate in grid])
            finite = np.isfinite(values)
            if finite.any():
                best_index = int(np.where(finite)[0][np.argmin(values[finite])])
                initial = np.asarray([grid[best_index]], dtype=np.float64)
                local_width = float(grid[1] - grid[0])
                bounds = [(max(bounds[0][0], initial[0] - local_width), min(bounds[0][1], initial[0] + local_width))]
        optimized, _ = self._bounded_coordinate_search(
            objective,
            initial,
            bounds,
            max_rounds=20 if self.mode == "temperature" else 32,
            tolerance=1e-4,
        )
        if np.all(np.isfinite(optimized)):
            self._assign(optimized)
        return self.transformed()

    def export(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "log_temperature": self.log_temperature,
            "log_scale": self.log_scale,
            "bias": self.bias,
            "raw_beta_a": self.raw_beta_a,
            "raw_beta_b": self.raw_beta_b,
            "raw_retrieval_strength": self.raw_retrieval_strength,
            "raw_retrieval_tau": self.raw_retrieval_tau,
            "similarity_center": self.similarity_center,
            "raw_similarity_scale": self.raw_similarity_scale,
        }

    @classmethod
    def from_export(cls, values: Mapping[str, Any]) -> "ReliabilityCalibrator":
        instance = cls(str(values["mode"]))
        for key in (
            "log_temperature", "log_scale", "bias", "raw_beta_a", "raw_beta_b",
            "raw_retrieval_strength", "raw_retrieval_tau", "similarity_center", "raw_similarity_scale",
        ):
            if key in values:
                setattr(instance, key, float(values[key]))
        return instance


def select_calibrator(
    logits: np.ndarray,
    labels: np.ndarray,
    similarities: np.ndarray,
    neighbor_labels: np.ndarray,
    allow_retrieval: bool,
    seed: int,
    requested_folds: int,
    bins: int,
    minimum_improvement: float = 5e-4,
) -> Tuple[ReliabilityCalibrator, Dict[str, Any], np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2)
    n_splits = min(max(2, requested_folds), int(class_counts.min())) if class_counts.min() >= 2 else 1
    retrieval_eligible = bool(
        allow_retrieval and len(labels) >= 100 and int(class_counts.min()) >= 20
        and similarities.ndim == 2 and similarities.shape[0] == len(labels)
    )
    candidates = ["identity", "temperature", "platt", "beta"] + (["retrieval"] if retrieval_eligible else [])
    if n_splits >= 2:
        folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(logits, labels))
    else:
        indices = np.arange(len(labels), dtype=np.int64)
        folds = [(indices, indices)]
    candidate_reports = []
    oof_by_mode: Dict[str, np.ndarray] = {}
    for mode in candidates:
        fold_reports = []
        oof = np.full(len(labels), np.nan, dtype=np.float64)
        for fit_indices, evaluation_indices in folds:
            calibrator = ReliabilityCalibrator(mode)
            calibrator.fit(
                logits[fit_indices], labels[fit_indices],
                similarities[fit_indices] if mode == "retrieval" else None,
                neighbor_labels[fit_indices] if mode == "retrieval" else None,
            )
            probability, _ = calibrator.predict(
                logits[evaluation_indices],
                similarities[evaluation_indices] if mode == "retrieval" else None,
                neighbor_labels[evaluation_indices] if mode == "retrieval" else None,
            )
            oof[evaluation_indices] = probability
            fold_reports.append({
                "nll": float(log_loss(labels[evaluation_indices], np.column_stack((1.0 - probability, probability)), labels=[0, 1])),
                "brier": float(brier_score_loss(labels[evaluation_indices], probability)),
                "ece": expected_calibration_error(labels[evaluation_indices], probability, bins=bins, equal_mass=False),
            })
        if np.isnan(oof).any():
            raise RuntimeError(f"OOF calibration probabilities are incomplete for {mode}")
        oof_by_mode[mode] = oof
        candidate_reports.append({
            "mode": mode,
            "folds": fold_reports,
            "mean_nll": float(np.mean([report["nll"] for report in fold_reports])),
            "std_nll": float(np.std([report["nll"] for report in fold_reports], ddof=1)) if len(fold_reports) > 1 else 0.0,
            "se_nll": float(np.std([report["nll"] for report in fold_reports], ddof=1) / math.sqrt(len(fold_reports))) if len(fold_reports) > 1 else 0.0,
            "mean_brier": float(np.mean([report["brier"] for report in fold_reports])),
            "mean_ece": float(np.mean([report["ece"] for report in fold_reports])),
        })
    complexity_order = ["identity", "temperature", "platt", "beta", "retrieval"]
    report_by_mode = {report["mode"]: report for report in candidate_reports}
    best_report = min(candidate_reports, key=lambda item: item["mean_nll"])
    one_se_limit = best_report["mean_nll"] + best_report["se_nll"]
    identity_nll = report_by_mode["identity"]["mean_nll"]
    eligible = [
        mode for mode in complexity_order if mode in report_by_mode
        and report_by_mode[mode]["mean_nll"] <= one_se_limit
        and (mode == "identity" or identity_nll - report_by_mode[mode]["mean_nll"] >= float(minimum_improvement))
    ]
    selected_mode = eligible[0] if eligible else "identity"
    selected = ReliabilityCalibrator(selected_mode)
    selected.fit(
        logits, labels,
        similarities if selected_mode == "retrieval" else None,
        neighbor_labels if selected_mode == "retrieval" else None,
    )
    raw_probability = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()[:, 1]
    calibrated_probability, _ = selected.predict(
        logits,
        similarities if selected_mode == "retrieval" else None,
        neighbor_labels if selected_mode == "retrieval" else None,
    )
    report = {
        "selected_mode": selected_mode,
        "selection_rule": "simplest calibrator within one standard error of best cross-validated NLL and exceeding the minimum improvement over identity",
        "best_cv_mode": best_report["mode"],
        "one_standard_error_limit": float(one_se_limit),
        "retrieval_calibration_eligible": retrieval_eligible,
        "cross_validation_folds": n_splits,
        "minimum_nll_improvement": float(minimum_improvement),
        "candidate_validation": candidate_reports,
        "final_parameters": selected.transformed(),
        "raw": {
            "nll": float(log_loss(labels, np.column_stack((1.0 - raw_probability, raw_probability)), labels=[0, 1])),
            "brier": float(brier_score_loss(labels, raw_probability)),
            "ece": expected_calibration_error(labels, raw_probability, bins=bins, equal_mass=False),
        },
        "calibrated_refit": {
            "nll": float(log_loss(labels, np.column_stack((1.0 - calibrated_probability, calibrated_probability)), labels=[0, 1])),
            "brier": float(brier_score_loss(labels, calibrated_probability)),
            "ece": expected_calibration_error(labels, calibrated_probability, bins=bins, equal_mass=False),
        },
        "selected_oof": {
            "nll": float(log_loss(labels, np.column_stack((1.0 - oof_by_mode[selected_mode], oof_by_mode[selected_mode])), labels=[0, 1])),
            "brier": float(brier_score_loss(labels, oof_by_mode[selected_mode])),
            "ece": expected_calibration_error(labels, oof_by_mode[selected_mode], bins=bins, equal_mass=False),
        },
    }
    return selected, report, oof_by_mode[selected_mode]


class ConformalClassifier:
    def __init__(self, alpha: float, mode: str):
        if not 0.0 < alpha < 1.0:
            raise ValueError("conformal_alpha must be in (0, 1)")
        if mode not in {"marginal", "mondrian"}:
            raise ValueError("conformal_mode must be marginal or mondrian")
        self.alpha = alpha
        self.mode = mode
        self.quantiles: Dict[int, float] = {}

    @staticmethod
    def higher_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        try:
            return float(np.quantile(scores, level, method="higher"))
        except TypeError:
            return float(np.quantile(scores, level, interpolation="higher"))

    def fit(self, labels: np.ndarray, probabilities: np.ndarray) -> Dict[str, Any]:
        probability_matrix = np.column_stack((1.0 - probabilities, probabilities))
        true_scores = 1.0 - probability_matrix[np.arange(len(labels)), labels]
        if self.mode == "marginal":
            quantile = self.higher_quantile(true_scores, self.alpha)
            self.quantiles = {0: quantile, 1: quantile}
        else:
            self.quantiles = {}
            for label in (0, 1):
                class_scores = true_scores[labels == label]
                if len(class_scores) == 0:
                    raise ValueError(f"Conformal calibration has no examples for class {label}")
                self.quantiles[label] = self.higher_quantile(class_scores, self.alpha)
        return {"mode": self.mode, "alpha": self.alpha, "quantiles": self.quantiles, "n": int(len(labels))}

    def predict_sets(self, probabilities: np.ndarray) -> List[str]:
        probability_matrix = np.column_stack((1.0 - probabilities, probabilities))
        sets = []
        for row in probability_matrix:
            included = [str(label) for label in (0, 1) if 1.0 - row[label] <= self.quantiles[label]]
            sets.append("|".join(included) if included else "empty")
        return sets

    def evaluate(self, labels: np.ndarray, probabilities: np.ndarray, confidence: float = 0.95) -> Dict[str, Any]:
        sets = self.predict_sets(probabilities)
        sizes = np.asarray([0 if value == "empty" else len(value.split("|")) for value in sets])
        covered = np.asarray([str(int(label)) in value.split("|") if value != "empty" else False for label, value in zip(labels, sets)])
        lower, upper = clopper_pearson_interval(int(covered.sum()), len(covered), confidence)
        report: Dict[str, Any] = {
            "marginal_coverage": float(covered.mean()),
            "marginal_coverage_ci": [lower, upper],
            "nominal_coverage": 1.0 - self.alpha,
            "coverage_gap": float(covered.mean() - (1.0 - self.alpha)),
            "mean_set_size": float(sizes.mean()),
            "singleton_rate": float((sizes == 1).mean()),
            "ambiguous_rate": float((sizes == 2).mean()),
            "empty_rate": float((sizes == 0).mean()),
            "set_counts": dict(Counter(sets)),
        }
        for label in (0, 1):
            selected = labels == label
            if selected.any():
                class_covered = covered[selected]
                class_lower, class_upper = clopper_pearson_interval(int(class_covered.sum()), len(class_covered), confidence)
                report[f"class_{label}_coverage"] = float(class_covered.mean())
                report[f"class_{label}_coverage_ci"] = [class_lower, class_upper]
            else:
                report[f"class_{label}_coverage"] = None
                report[f"class_{label}_coverage_ci"] = None
        return report

    def export(self) -> Dict[str, Any]:
        return {"alpha": self.alpha, "mode": self.mode, "quantiles": {str(key): value for key, value in self.quantiles.items()}}

    @classmethod
    def from_export(cls, values: Mapping[str, Any]) -> "ConformalClassifier":
        instance = cls(float(values["alpha"]), str(values["mode"]))
        instance.quantiles = {int(key): float(value) for key, value in values["quantiles"].items()}
        return instance


def clopper_pearson_interval(successes: int, trials: int, confidence: float) -> Tuple[float, float]:
    if trials <= 0:
        return 0.0, 1.0
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta_distribution.ppf(alpha / 2.0, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta_distribution.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    return lower, upper


def clopper_pearson_upper(errors: int, trials: int, confidence: float) -> float:
    if trials <= 0:
        return 1.0
    if errors >= trials:
        return 1.0
    return float(beta_distribution.ppf(confidence, errors + 1, trials - errors))


def uncertainty_candidates(output: Mapping[str, Any], probabilities: np.ndarray, similarities: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "predictive_entropy": np.asarray(output["predictive_entropy"], dtype=np.float64) / math.log(2.0),
        "mutual_information": np.asarray(output["mutual_information"], dtype=np.float64) / math.log(2.0),
        "mc_variance": np.asarray(output["mc_probability_variance"], dtype=np.float64),
        "confidence_gap": 1.0 - np.abs(2.0 * np.asarray(probabilities, dtype=np.float64) - 1.0),
        "retrieval_novelty": 1.0 - np.asarray(similarities[:, 0], dtype=np.float64),
    }


def split_indices_stratified(labels: np.ndarray, fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("Split fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    left: List[int] = []
    right: List[int] = []
    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        boundary = max(1, min(len(indices) - 1, int(round(len(indices) * fraction))))
        left.extend(indices[:boundary].tolist())
        right.extend(indices[boundary:].tolist())
    rng.shuffle(left)
    rng.shuffle(right)
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)


class SelectiveRiskPolicy:
    def __init__(self, target_risk: float, confidence: float):
        if not 0.0 < target_risk < 1.0:
            raise ValueError("risk_target must be in (0, 1)")
        if not 0.5 < confidence < 1.0:
            raise ValueError("risk_confidence must be in (0.5, 1)")
        self.target_risk = target_risk
        self.confidence = confidence
        self.metric_name = "predictive_entropy"
        self.cutoff: Optional[float] = None
        self.certified = False

    def fit(
        self,
        labels: np.ndarray,
        probabilities: np.ndarray,
        threshold: float,
        candidates: Mapping[str, np.ndarray],
        seed: int,
        metric_fraction: float,
        tuning_fraction: float = 0.33,
    ) -> Dict[str, Any]:
        labels = np.asarray(labels, dtype=np.int64)
        if metric_fraction <= 0 or tuning_fraction <= 0 or metric_fraction + tuning_fraction >= 0.9:
            raise ValueError("Risk split fractions must leave an independent certification subset")
        metric_indices, remainder = split_indices_stratified(labels, metric_fraction, seed)
        remainder_labels = labels[remainder]
        relative_tuning = tuning_fraction / (1.0 - metric_fraction)
        tuning_local, certification_local = split_indices_stratified(remainder_labels, relative_tuning, seed + 1)
        tuning_indices = remainder[tuning_local]
        certification_indices = remainder[certification_local]

        metric_errors = ((probabilities[metric_indices] >= threshold).astype(np.int64) != labels[metric_indices]).astype(np.int64)
        candidate_reports = []
        for name, values in candidates.items():
            selected_values = np.asarray(values, dtype=np.float64)[metric_indices]
            if len(np.unique(metric_errors)) == 2 and np.isfinite(selected_values).all():
                auroc = float(roc_auc_score(metric_errors, selected_values))
                auprc = float(average_precision_score(metric_errors, selected_values))
            else:
                auroc = 0.5
                auprc = float(metric_errors.mean())
            candidate_reports.append({"metric": name, "error_detection_auroc": auroc, "error_detection_auprc": auprc})
        self.metric_name = max(candidate_reports, key=lambda item: (item["error_detection_auroc"], item["error_detection_auprc"]))["metric"]

        tuning_uncertainty = np.asarray(candidates[self.metric_name], dtype=np.float64)[tuning_indices]
        tuning_errors = ((probabilities[tuning_indices] >= threshold).astype(np.int64) != labels[tuning_indices]).astype(np.int64)
        order = np.argsort(tuning_uncertainty, kind="mergesort")
        tuning_uncertainty = tuning_uncertainty[order]
        tuning_errors = tuning_errors[order]
        cumulative = np.cumsum(tuning_errors)
        candidate_counts = [int(np.searchsorted(tuning_uncertainty, value, side="right")) for value in np.unique(tuning_uncertainty)]
        
        feasible_tuning = []
        for count in candidate_counts:
            empirical = float(cumulative[count - 1] / count)
            if empirical <= self.target_risk:
                feasible_tuning.append((count, int(cumulative[count - 1]), empirical, float(tuning_uncertainty[count - 1])))
        proposed_cutoff = max(feasible_tuning, key=lambda item: item[0])[3] if feasible_tuning else None

        certification_uncertainty = np.asarray(candidates[self.metric_name], dtype=np.float64)[certification_indices]
        certification_errors_all = ((probabilities[certification_indices] >= threshold).astype(np.int64) != labels[certification_indices]).astype(np.int64)
        if proposed_cutoff is not None:
            accepted = certification_uncertainty <= proposed_cutoff
            accepted_n = int(accepted.sum())
            errors = int(certification_errors_all[accepted].sum()) if accepted_n else 0
            upper = clopper_pearson_upper(errors, accepted_n, self.confidence) if accepted_n else 1.0
            self.certified = bool(accepted_n > 0 and upper <= self.target_risk)
            self.cutoff = float(proposed_cutoff) if self.certified else None
        else:
            accepted_n, errors, upper = 0, 0, 1.0
            self.certified = False
            self.cutoff = None
        return {
            "target_risk": self.target_risk,
            "confidence": self.confidence,
            "selected_metric": self.metric_name,
            "candidate_selection": candidate_reports,
            "metric_selection_n": int(len(metric_indices)),
            "cutoff_tuning_n": int(len(tuning_indices)),
            "independent_certification_n": int(len(certification_indices)),
            "proposed_cutoff": proposed_cutoff,
            "accepted_certification_n": accepted_n,
            "accepted_certification_coverage": float(accepted_n / max(1, len(certification_indices))),
            "accepted_certification_errors": errors,
            "accepted_certification_empirical_risk": float(errors / accepted_n) if accepted_n else None,
            "accepted_certification_risk_upper_bound": float(upper),
            "cutoff": self.cutoff,
            "certified": self.certified,
            "validity_note": "The uncertainty metric and cutoff are selected without using the independent certification labels; one fixed cutoff is then certified with an exact one-sided Clopper-Pearson bound.",
        }

    def accepted(self, candidates: Mapping[str, np.ndarray]) -> np.ndarray:
        values = np.asarray(candidates[self.metric_name], dtype=np.float64)
        if not self.certified or self.cutoff is None:
            return np.zeros(len(values), dtype=bool)
        return values <= self.cutoff

    def evaluate(self, labels: np.ndarray, probabilities: np.ndarray, threshold: float, candidates: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        accepted = self.accepted(candidates)
        predictions = (probabilities >= threshold).astype(np.int64)
        errors = predictions != labels
        count = int(accepted.sum())
        error_count = int(errors[accepted].sum()) if count else 0
        lower, upper = clopper_pearson_interval(error_count, count, self.confidence) if count else (0.0, 1.0)
        return {
            "metric": self.metric_name,
            "cutoff": self.cutoff,
            "certified": self.certified,
            "accepted_n": count,
            "coverage": float(accepted.mean()),
            "empirical_risk": float(error_count / count) if count else None,
            "empirical_risk_ci": [lower, upper],
            "target_risk": self.target_risk,
            "accepted_accuracy": float(1.0 - error_count / count) if count else None,
        }

    def export(self) -> Dict[str, Any]:
        return {"target_risk": self.target_risk, "confidence": self.confidence, "metric_name": self.metric_name, "cutoff": self.cutoff, "certified": self.certified}

    @classmethod
    def from_export(cls, values: Mapping[str, Any]) -> "SelectiveRiskPolicy":
        instance = cls(float(values["target_risk"]), float(values["confidence"]))
        instance.metric_name = str(values["metric_name"])
        cutoff = values.get("cutoff")
        instance.cutoff = None if cutoff is None else float(cutoff)
        instance.certified = bool(values.get("certified", cutoff is not None))
        return instance




def expected_calibration_error(labels: np.ndarray, probabilities: np.ndarray, bins: int = 15, equal_mass: bool = False) -> float:
    if equal_mass:
        quantiles = np.quantile(probabilities, np.linspace(0.0, 1.0, bins + 1))
        edges = np.unique(quantiles)
        if len(edges) < 2:
            return 0.0
    else:
        edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(len(edges) - 1):
        lower, upper = edges[index], edges[index + 1]
        selected = (probabilities >= lower) & (probabilities < upper if index < len(edges) - 2 else probabilities <= upper)
        if selected.any():
            error += selected.mean() * abs(probabilities[selected].mean() - labels[selected].mean())
    return float(error)


def maximum_calibration_error(labels: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    values = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        selected = (probabilities >= edges[index]) & (probabilities < edges[index + 1] if index < bins - 1 else probabilities <= edges[index + 1])
        if selected.any():
            values.append(abs(probabilities[selected].mean() - labels[selected].mean()))
    return float(max(values) if values else 0.0)


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray, objective: str) -> Tuple[float, float]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must be aligned one-dimensional arrays")
    if not np.isfinite(probabilities).all():
        bad = np.flatnonzero(~np.isfinite(probabilities))
        raise FloatingPointError(f"choose_threshold received non-finite probabilities at indices={bad[:20].tolist()}")
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return 0.5, 0.0
    candidates = np.unique(np.concatenate((
        np.linspace(0.01, 0.99, 991),
        np.quantile(probabilities, np.linspace(0.0, 1.0, 401)),
    )))
    order = np.argsort(probabilities, kind="mergesort")
    sorted_probability = probabilities[order]
    sorted_labels = labels[order]
    prefix_positive = np.concatenate(([0], np.cumsum(sorted_labels, dtype=np.int64)))
    split = np.searchsorted(sorted_probability, candidates, side="left")
    fn = prefix_positive[split].astype(np.float64)
    tn = split.astype(np.float64) - fn
    total_positive = float(prefix_positive[-1])
    total_negative = float(len(labels) - prefix_positive[-1])
    tp = total_positive - fn
    fp = total_negative - tn
    if objective == "mcc":
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        scores = np.divide(tp * tn - fp * fn, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    elif objective == "f1":
        denominator = 2.0 * tp + fp + fn
        scores = np.divide(2.0 * tp, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    elif objective == "balanced_accuracy":
        sensitivity = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
        scores = 0.5 * (sensitivity + specificity)
    else:
        raise ValueError("Unknown threshold objective")
    best_score = float(np.max(scores))
    ties = np.flatnonzero(np.isclose(scores, best_score, rtol=0.0, atol=1e-12))
    
    best_index = int(min(ties.tolist(), key=lambda index: (abs(float(candidates[index]) - 0.5), -float(candidates[index]))))
    return float(candidates[best_index]), best_score


def selective_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float, uncertainty: np.ndarray) -> Dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.int64)
    errors = (predictions != labels).astype(np.float64)
    order = np.argsort(uncertainty, kind="mergesort")
    ordered_errors = errors[order]
    cumulative_errors = np.cumsum(ordered_errors)
    coverage = np.arange(1, len(labels) + 1, dtype=np.float64) / len(labels)
    risk = cumulative_errors / np.arange(1, len(labels) + 1, dtype=np.float64)
    aurc = float(np.trapezoid(risk, coverage))
    base_error = float(errors.mean())
    optimal_order = np.argsort(errors, kind="mergesort")
    optimal_risk = np.cumsum(errors[optimal_order]) / np.arange(1, len(labels) + 1, dtype=np.float64)
    optimal_aurc = float(np.trapezoid(optimal_risk, coverage))
    if len(np.unique(errors)) == 2:
        error_detection_auroc = float(roc_auc_score(errors, uncertainty))
        error_detection_auprc = float(average_precision_score(errors, uncertainty))
    else:
        error_detection_auroc = None
        error_detection_auprc = None
    report: Dict[str, Any] = {
        "aurc": aurc,
        "eaurc": aurc - optimal_aurc,
        "base_error": base_error,
        "error_detection_auroc": error_detection_auroc,
        "error_detection_auprc": error_detection_auprc,
        "coverage": coverage,
        "risk": risk,
    }
    for target in (0.25, 0.50, 0.75, 1.00):
        index = max(0, min(len(risk) - 1, int(math.ceil(target * len(risk))) - 1))
        report[f"risk_at_{int(target * 100)}pct_coverage"] = float(risk[index])
    return report


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float, bins: int = 15) -> Dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must be aligned one-dimensional arrays")
    if not np.isfinite(probabilities).all():
        bad = np.flatnonzero(~np.isfinite(probabilities))
        raise FloatingPointError(f"classification_metrics received non-finite probabilities at indices={bad[:20].tolist()}")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("Probabilities are outside [0, 1]")
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    matrix = np.column_stack((1.0 - probabilities, probabilities))
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "nll": float(log_loss(labels, matrix, labels=[0, 1])),
        "brier": float(brier_score_loss(labels, probabilities)),
        "ece": expected_calibration_error(labels, probabilities, bins=bins, equal_mass=False),
        "adaptive_ece": expected_calibration_error(labels, probabilities, bins=bins, equal_mass=True),
        "mce": maximum_calibration_error(labels, probabilities, bins=bins),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_confidence_intervals(labels: np.ndarray, probabilities: np.ndarray, threshold: float, samples: int, seed: int, bins: int) -> Dict[str, List[float]]:
    if samples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    collected: Dict[str, List[float]] = defaultdict(list)
    class_indices = {label: np.flatnonzero(labels == label) for label in (0, 1)}
    names = ("auroc", "auprc", "accuracy", "balanced_accuracy", "f1", "mcc", "precision", "sensitivity", "specificity", "nll", "brier", "ece")
    for _ in range(samples):
        indices = np.concatenate([rng.choice(values, len(values), replace=True) for values in class_indices.values()])
        rng.shuffle(indices)
        result = classification_metrics(labels[indices], probabilities[indices], threshold, bins)
        for name in names:
            collected[name].append(float(result[name]))
    return {name: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] for name, values in collected.items()}




def save_json_metrics_csv(metrics_by_split: Mapping[str, Mapping[str, Any]], path: Path) -> None:
    rows = []
    for split, metrics in metrics_by_split.items():
        for metric, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)) or value is None:
                rows.append({"split": split, "metric": metric, "value": value})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def save_predictions(
    path: Path,
    output: Mapping[str, Any],
    probabilities: np.ndarray,
    threshold: float,
    conformal_sets_values: Sequence[str],
    neighbor_indices: Optional[np.ndarray],
    neighbor_similarities: Optional[np.ndarray],
    memory: Optional[ProteinMemoryIndex],
    uncertainty_metric: Optional[str] = None,
    uncertainty_values: Optional[np.ndarray] = None,
    accepted_by_risk_policy: Optional[np.ndarray] = None,
) -> None:
    fields = [
        "identifier", "sequence_hash", "header", "label", "probability_raw_deterministic", "probability_raw_mc_mean",
        "probability_calibrated", "prediction", "threshold", "mc_variance", "predictive_entropy",
        "expected_entropy", "mutual_information", "uncertainty_metric", "uncertainty_score",
        "accepted_by_risk_policy", "conformal_set", "nearest_identifier", "nearest_label", "nearest_similarity",
        "top_local_regions_json",
    ]
    local_stem = path.stem.replace("_predictions", "_local_evidence") if "_predictions" in path.stem else path.stem + "_local_evidence"
    local_table = path.with_name(local_stem + ".csv")
    with path.open("w", newline="", encoding="utf-8") as handle, local_table.open("w", newline="", encoding="utf-8") as local_handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        local_fields = ["identifier", "rank", "start", "end", "scale", "class", "evidence", "confidence", "uncertainty", "prototype", "prototype_similarity", "sequence_fragment"]
        local_writer = csv.DictWriter(local_handle, fieldnames=local_fields)
        local_writer.writeheader()
        for index, identifier in enumerate(output["ids"]):
            nearest_identifier = nearest_label = nearest_similarity = None
            if memory is not None and neighbor_indices is not None and neighbor_similarities is not None:
                nearest = int(neighbor_indices[index, 0])
                nearest_identifier = str(memory.identifiers[nearest])
                nearest_label = int(memory.labels[nearest])
                nearest_similarity = float(neighbor_similarities[index, 0])
            regions = list(output.get("local_regions", [[] for _ in output["ids"]])[index])
            for rank, region in enumerate(regions, start=1):
                local_writer.writerow({
                    "identifier": identifier,
                    "rank": rank,
                    **region,
                    "sequence_fragment": output["sequences"][index][int(region["start"]):int(region["end"])],
                })
            writer.writerow({
                "identifier": identifier,
                "sequence_hash": sequence_hash(output["sequences"][index]),
                "header": output["headers"][index],
                "label": None if output["labels"] is None else int(output["labels"][index]),
                "probability_raw_deterministic": float(output["deterministic_probability_raw"][index]),
                "probability_raw_mc_mean": float(output["mc_mean_probability_raw"][index]),
                "probability_calibrated": float(probabilities[index]),
                "prediction": int(probabilities[index] >= threshold),
                "threshold": threshold,
                "mc_variance": float(output["mc_probability_variance"][index]),
                "predictive_entropy": float(output["predictive_entropy"][index]),
                "expected_entropy": float(output["expected_entropy"][index]),
                "mutual_information": float(output["mutual_information"][index]),
                "uncertainty_metric": uncertainty_metric,
                "uncertainty_score": None if uncertainty_values is None else float(uncertainty_values[index]),
                "accepted_by_risk_policy": None if accepted_by_risk_policy is None else int(bool(accepted_by_risk_policy[index])),
                "conformal_set": conformal_sets_values[index],
                "nearest_identifier": nearest_identifier,
                "nearest_label": nearest_label,
                "nearest_similarity": nearest_similarity,
                "top_local_regions_json": json.dumps(regions, ensure_ascii=False, separators=(",", ":")),
            })


def save_history(history: Sequence[Mapping[str, Any]], tables_dir: Path, plots_dir: Path) -> None:
    rows: List[Dict[str, Any]] = []
    for entry in history:
        row: Dict[str, Any] = {
            "epoch": entry.get("epoch"),
            "seconds": entry.get("seconds"),
            "status": entry.get("status", "completed_epoch"),
            "selection_score": entry.get("selection_score"),
            "selection_threshold": entry.get("selection_threshold"),
            "generalization_gap_auroc": entry.get("generalization_gap_auroc"),
            "generalization_gap_mcc": entry.get("generalization_gap_mcc"),
            "selection_skipped_nonfinite_batches": entry.get("selection_skipped_nonfinite_batches", 0),
            "monitor_skipped_nonfinite_batches": entry.get("monitor_skipped_nonfinite_batches", 0),
        }
        for key, value in entry.get("train", {}).items():
            row[f"train_{key}"] = value
        for key, value in entry.get("selection_metrics", {}).items():
            if isinstance(value, (int, float)):
                row[f"selection_{key}"] = value
        for key, value in entry.get("monitor_train_metrics", {}).items():
            if isinstance(value, (int, float)):
                row[f"monitor_train_{key}"] = value
        rows.append(row)
    if not rows:
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with (tables_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    scored_rows = [row for row in rows if row.get("selection_score") is not None]
    if not scored_rows:
        return
    epochs = [row["epoch"] for row in scored_rows]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [row.get("train_loss", np.nan) for row in scored_rows], marker="o", label="Training loss")
    plt.plot(epochs, [row.get("selection_mcc", np.nan) for row in scored_rows], marker="o", label="Selection MCC")
    plt.plot(epochs, [row.get("selection_auroc", np.nan) for row in scored_rows], marker="o", label="Selection AUROC")
    plt.plot(epochs, [row.get("monitor_train_auroc", np.nan) for row in scored_rows], marker="o", label="Train-monitor AUROC")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "training_curves.png", dpi=220)
    plt.close()
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [row.get("generalization_gap_auroc", np.nan) for row in scored_rows], marker="o", label="AUROC gap")
    plt.plot(epochs, [row.get("generalization_gap_mcc", np.nan) for row in scored_rows], marker="o", label="MCC gap")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Train-monitor minus selection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "generalization_gap.png", dpi=220)
    plt.close()


def plot_roc_pr(labels: np.ndarray, probabilities: np.ndarray, plots_dir: Path, prefix: str) -> None:
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(false_positive_rate, true_positive_rate, label=f"AUROC = {roc_auc_score(labels, probabilities):.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_roc_curve.png", dpi=220)
    plt.close()
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"AUPRC = {average_precision_score(labels, probabilities):.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_precision_recall_curve.png", dpi=220)
    plt.close()


def plot_reliability(labels: np.ndarray, probabilities: np.ndarray, plots_dir: Path, prefix: str, bins: int) -> None:
    edges = np.linspace(0.0, 1.0, bins + 1)
    confidence = []
    accuracy = []
    counts = []
    for index in range(bins):
        selected = (probabilities >= edges[index]) & (probabilities < edges[index + 1] if index < bins - 1 else probabilities <= edges[index + 1])
        if selected.any():
            confidence.append(float(probabilities[selected].mean()))
            accuracy.append(float(labels[selected].mean()))
            counts.append(int(selected.sum()))
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.plot(confidence, accuracy, marker="o", label="Model")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_reliability_diagram.png", dpi=220)
    plt.close()
    with (plots_dir.parent / "tables" / f"{prefix}_reliability_bins.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["mean_probability", "observed_frequency", "count"])
        writer.writeheader()
        writer.writerows([{"mean_probability": x, "observed_frequency": y, "count": n} for x, y, n in zip(confidence, accuracy, counts)])


def plot_calibration_comparison(labels: np.ndarray, raw: np.ndarray, calibrated: np.ndarray, path: Path, bins: int) -> None:
    edges = np.linspace(0.0, 1.0, bins + 1)
    plt.figure(figsize=(6, 5))
    for name, probabilities in (("Raw", raw), ("Calibrated", calibrated)):
        x_values = []
        y_values = []
        for index in range(bins):
            selected = (probabilities >= edges[index]) & (probabilities < edges[index + 1] if index < bins - 1 else probabilities <= edges[index + 1])
            if selected.any():
                x_values.append(float(probabilities[selected].mean()))
                y_values.append(float(labels[selected].mean()))
        plt.plot(x_values, y_values, marker="o", label=name)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_confusion(labels: np.ndarray, probabilities: np.ndarray, threshold: float, plots_dir: Path, prefix: str) -> None:
    matrix = confusion_matrix(labels, probabilities >= threshold, labels=[0, 1])
    plt.figure(figsize=(5, 5))
    plt.imshow(matrix)
    plt.xticks([0, 1], ["Predicted 0", "Predicted 1"])
    plt.yticks([0, 1], ["True 0", "True 1"])
    for row in range(2):
        for column in range(2):
            plt.text(column, row, str(matrix[row, column]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_confusion_matrix.png", dpi=220)
    plt.close()


def plot_risk_coverage(selective: Mapping[str, Any], plots_dir: Path, prefix: str) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot(selective["coverage"], selective["risk"])
    plt.xlabel("Coverage")
    plt.ylabel("Selective risk")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_risk_coverage.png", dpi=220)
    plt.close()


def plot_threshold_curve(labels: np.ndarray, probabilities: np.ndarray, plots_dir: Path, prefix: str) -> None:
    thresholds = np.linspace(0.05, 0.95, 181)
    mcc_values = []
    f1_values = []
    for threshold in thresholds:
        predictions = probabilities >= threshold
        mcc_values.append(matthews_corrcoef(labels, predictions))
        f1_values.append(f1_score(labels, predictions, zero_division=0))
    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, mcc_values, label="MCC")
    plt.plot(thresholds, f1_values, label="F1")
    plt.xlabel("Threshold")
    plt.ylabel("Metric")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_threshold_curve.png", dpi=220)
    plt.close()


def plot_uncertainty(labels: np.ndarray, probabilities: np.ndarray, threshold: float, uncertainty: np.ndarray, plots_dir: Path, prefix: str) -> None:
    errors = ((probabilities >= threshold).astype(np.int64) != labels)
    plt.figure(figsize=(7, 5))
    correct_values = uncertainty[~errors]
    incorrect_values = uncertainty[errors]
    if len(correct_values):
        plt.hist(correct_values, bins=min(30, max(5, len(correct_values))), alpha=0.6, density=False, label="Correct")
    if len(incorrect_values):
        plt.hist(incorrect_values, bins=min(30, max(5, len(incorrect_values))), alpha=0.6, density=False, label="Incorrect")
    plt.xlabel("Predictive uncertainty")
    plt.ylabel("Count")
    if len(correct_values) or len(incorrect_values):
        plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_uncertainty_by_correctness.png", dpi=220)
    plt.close()


def plot_score_distribution(labels: np.ndarray, probabilities: np.ndarray, plots_dir: Path, prefix: str) -> None:
    plt.figure(figsize=(7, 5))
    plt.hist(probabilities[labels == 0], bins=30, alpha=0.6, density=True, label="Class 0")
    plt.hist(probabilities[labels == 1], bins=30, alpha=0.6, density=True, label="Class 1")
    plt.xlabel("Calibrated probability")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_probability_distribution.png", dpi=220)
    plt.close()


def plot_layer_weights(weights: Sequence[float], plots_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    positions = np.arange(len(weights))
    plt.bar(positions, weights)
    plt.xticks(positions, [f"L-{len(weights) - index - 1}" for index in positions])
    plt.xlabel("Selected hidden state")
    plt.ylabel("Sparsemax weight")
    plt.tight_layout()
    plt.savefig(plots_dir / "final_layer_weights.png", dpi=220)
    plt.close()


def save_architecture_diagnostics(output: Mapping[str, Any], paths: RunPaths, prefix: str, generate_plots: bool = False, plot_dpi: int = 160) -> Dict[str, Any]:
    layer_matrix = np.asarray(output["layer_weights_by_protein"], dtype=np.float64)
    scale_matrix = np.asarray(output["scale_weights_by_protein"], dtype=np.float64)
    atom_usage = np.asarray(output.get("sparse_atom_usage", []), dtype=np.float64)
    identifiers = list(output["ids"])
    table_path = paths.tables / f"{prefix}_routing_weights.csv"
    fields = ["identifier"] + [f"layer_{index}" for index in range(layer_matrix.shape[1])] + [f"scale_{index}" for index in range(scale_matrix.shape[1])]
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row_index, identifier in enumerate(identifiers):
            row: Dict[str, Any] = {"identifier": identifier}
            row.update({f"layer_{index}": float(value) for index, value in enumerate(layer_matrix[row_index])})
            row.update({f"scale_{index}": float(value) for index, value in enumerate(scale_matrix[row_index])})
            writer.writerow(row)
    if generate_plots:
        plt.figure(figsize=(7, 5))
        positions = np.arange(scale_matrix.shape[1])
        plt.bar(positions, scale_matrix.mean(axis=0))
        plt.xticks(positions, [str(value) for value in range(scale_matrix.shape[1])])
        plt.xlabel("Adaptive segment scale")
        plt.ylabel("Mean routing weight")
        plt.tight_layout()
        plt.savefig(paths.plots / f"{prefix}_scale_weights.png", dpi=plot_dpi)
        plt.close()
        display_count = min(100, len(identifiers))
        plt.figure(figsize=(8, max(4, display_count * 0.08)))
        plt.imshow(layer_matrix[:display_count], aspect="auto", interpolation="nearest")
        plt.xlabel("Selected hidden-state index")
        plt.ylabel("Protein index")
        plt.colorbar(label="Routing weight")
        plt.tight_layout()
        plt.savefig(paths.plots / f"{prefix}_layer_routing_heatmap.png", dpi=plot_dpi)
        plt.close()
    positive_usage = atom_usage[atom_usage > 0]
    normalized_usage = positive_usage / positive_usage.sum() if positive_usage.size and positive_usage.sum() > 0 else positive_usage
    diagnostics = {
        "mean_layer_weights": layer_matrix.mean(axis=0).tolist(),
        "mean_scale_weights": scale_matrix.mean(axis=0).tolist(),
        "mean_layer_entropy": float(np.mean(-(np.clip(layer_matrix, 1e-12, 1.0) * np.log(np.clip(layer_matrix, 1e-12, 1.0))).sum(axis=1))),
        "mean_scale_entropy": float(np.mean(-(np.clip(scale_matrix, 1e-12, 1.0) * np.log(np.clip(scale_matrix, 1e-12, 1.0))).sum(axis=1))),
        "instantaneous_support_fraction": float(output["active_fraction"]),
        "dead_atom_fraction": float(np.mean(atom_usage <= 0)) if atom_usage.size else None,
        "atom_utilization_entropy_normalized": float(-(normalized_usage * np.log(np.clip(normalized_usage, 1e-12, 1.0))).sum() / math.log(max(2, len(atom_usage)))) if normalized_usage.size else None,
        "sparse_gate_mean": float(output["sparse_gate_mean"]),
        "segment_uncertainty_mean": float(output["segment_uncertainty_mean"]),
        "segment_confidence_mean": float(output["segment_confidence_mean"]),
        "prototype_utilization_entropy": float(output["prototype_utilization_entropy"]),
        "routing_table": str(table_path),
    }
    atomic_json_dump(diagnostics, paths.tables / f"{prefix}_architecture_diagnostics.json")
    return diagnostics

def plot_conformal_counts(set_counts: Mapping[str, int], plots_dir: Path, prefix: str) -> None:
    keys = list(set_counts)
    values = [set_counts[key] for key in keys]
    positions = np.arange(len(keys))
    plt.figure(figsize=(6, 5))
    plt.bar(positions, values)
    plt.xticks(positions, keys)
    plt.xlabel("Prediction set")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_conformal_sets.png", dpi=220)
    plt.close()



def model_selection_score(
    metrics: Mapping[str, Any],
    gap_auroc: float = 0.0,
    gap_mcc: float = 0.0,
    gap_tolerance: float = 0.06,
    penalty_strength: float = 0.20,
    mcc_weight: float = 0.55,
    auroc_weight: float = 0.25,
    f1_weight: float = 0.10,
    balanced_accuracy_weight: float = 0.10,
) -> float:
    weights = np.asarray([mcc_weight, auroc_weight, f1_weight, balanced_accuracy_weight], dtype=np.float64)
    weights = np.clip(weights, 0.0, None)
    if float(weights.sum()) <= 0:
        raise ValueError("At least one model-selection weight must be positive")
    weights /= weights.sum()
    base = (
        weights[0] * (float(metrics["mcc"]) + 1.0) / 2.0
        + weights[1] * float(metrics["auroc"])
        + weights[2] * float(metrics["f1"])
        + weights[3] * float(metrics["balanced_accuracy"])
    )
    excess_auroc = max(0.0, float(gap_auroc) - gap_tolerance)
    excess_mcc = max(0.0, float(gap_mcc) - gap_tolerance)
    return float(base - penalty_strength * (0.5 * excess_auroc + excess_mcc))


def create_grad_scaler(device: torch.device, precision: str) -> Optional[Any]:
    if device.type != "cuda" or precision != "fp16":
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:
        return torch.cuda.amp.GradScaler()


def save_training_checkpoint(
    path: Path,
    model: ESMCSolubilityModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: Optional[Any],
    ema: TrainableEMA,
    current_epoch: int,
    next_batch: int,
    global_step: int,
    queue_state: Optional[Mapping[str, Any]],
    best_score: float,
    bad_epochs: int,
    history: Sequence[Mapping[str, Any]],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    eval_cfg: EvalConfig,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
) -> None:
    if not trainable_parameters_finite(model) or not optimizer_state_finite(optimizer) or not ema.is_finite():
        LOGGER.error("Refusing to overwrite resume checkpoint with a non-finite training state: %s", path)
        append_jsonl(path.parent.parent / "logs" / "numerical_events.jsonl", {
            "stage": "checkpoint", "reason": "nonfinite_state_checkpoint_rejected", "path": str(path),
            "current_epoch": int(current_epoch), "next_batch": int(next_batch), "global_step": int(global_step),
        })
        return
    state_mode, state = checkpoint_state(model)
    model_dict = asdict(model_cfg)
    train_dict = asdict(train_cfg)
    eval_dict = asdict(eval_cfg)
    config_fingerprint = hashlib.sha256(
        json.dumps({"model": model_dict, "train": train_dict, "evaluation": eval_dict}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    atomic_torch_save({
        "format": "esmc-solr-resume",
        "state_mode": state_mode,
        "model_state": state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "ema": ema.state_dict(),
        "current_epoch": int(current_epoch),
        "next_batch": int(next_batch),
        "global_step": int(global_step),
        "queue_state": dict(queue_state or {}),
        "best_score": best_score,
        "bad_epochs": bad_epochs,
        "history": list(history),
        "model_config": model_dict,
        "train_config": train_dict,
        "evaluation_config": eval_dict,
        "config_fingerprint": config_fingerprint,
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }, path)


def save_safetensors_bundle(state: Mapping[str, torch.Tensor], metadata: Mapping[str, Any], weight_path: Path, metadata_path: Path) -> None:
    try:
        from safetensors.torch import save_file
    except Exception as error:
        LOGGER.warning("safetensors unavailable; safe bundle not written: %s", error)
        return
    weight_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in state.items()}, str(weight_path))
    atomic_json_dump(dict(metadata), metadata_path)


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    cuda_states = state.get("cuda")
    if not torch.cuda.is_available() or cuda_states is None:
        return
    cuda_states = list(cuda_states)
    visible = torch.cuda.device_count()
    if visible <= 0 or not cuda_states:
        return
    if len(cuda_states) >= visible:
        torch.cuda.set_rng_state_all(cuda_states[:visible])
    else:
        torch.cuda.set_rng_state(cuda_states[0], device=torch.cuda.current_device())

def optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def verify_model_contract(model: ESMCSolubilityModel, records: Sequence[ProteinRecord], feature_mean: np.ndarray, feature_std: np.ndarray, train_cfg: TrainConfig, device: torch.device) -> Dict[str, Any]:
    sample = sorted(records, key=lambda record: len(record.sequence))[:1]
    loader = make_loader(sample, model.tokenizer, model.cfg, feature_mean, feature_std, False, 1, 0.0, 0)
    batch = move_batch(next(iter(loader)), device)
    model.eval()
    with torch.no_grad(), autocast_context(device, model.cfg.precision):
        output = forward_model(model, batch)
    if output["logits"].shape != (1, 2):
        raise RuntimeError(f"Unexpected logits shape: {tuple(output['logits'].shape)}")
    if output["protein_repr"].shape != (1, model.cfg.latent_dim):
        raise RuntimeError(f"Unexpected representation shape: {tuple(output['protein_repr'].shape)}")
    model.zero_grad(set_to_none=True)
    model.train()
    with autocast_context(device, model.cfg.precision):
        gradient_output = forward_model(model, batch)
        gradient_loss = F.cross_entropy(gradient_output["logits"].float(), batch["labels"])
    gradient_loss.backward()
    lora_gradient_parameters = 0
    trainable_gradient_parameters = 0
    frozen_gradient_violations = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is not None and torch.isfinite(parameter.grad).all():
            trainable_gradient_parameters += parameter.numel()
            if "lora_A" in name or "lora_B" in name:
                lora_gradient_parameters += parameter.numel()
        if not parameter.requires_grad and parameter.grad is not None and float(parameter.grad.detach().abs().sum()) > 0:
            frozen_gradient_violations.append(name)
    model.zero_grad(set_to_none=True)
    model.eval()
    if frozen_gradient_violations:
        raise RuntimeError("Frozen parameter received gradients: " + ", ".join(frozen_gradient_violations[:20]))
    if trainable_gradient_parameters == 0:
        raise RuntimeError("No trainable parameter received a finite gradient")
    if model.cfg.use_lora and lora_gradient_parameters == 0:
        raise RuntimeError("LoRA parameters did not receive gradients")
    return {
        "logits_shape": list(output["logits"].shape),
        "representation_shape": list(output["protein_repr"].shape),
        "sequence_length": len(sample[0].sequence),
        "windows": len(full_coverage_windows(sample[0].sequence, model.cfg.max_residues, model.cfg.window_overlap)),
        "gradient_loss": float(gradient_loss.detach().cpu()),
        "trainable_parameters_with_gradients": int(trainable_gradient_parameters),
        "lora_parameters_with_gradients": int(lora_gradient_parameters),
        "frozen_gradient_violations": frozen_gradient_violations,
    }


def prepare_data(args: argparse.Namespace, paths: RunPaths, eval_cfg: EvalConfig) -> Dict[str, Any]:
    if bool(getattr(args, "_prepared_split", False)):
        train_records = read_fasta(args.train_fasta, True)
        validation_records = read_fasta(args.val_fasta, True)
        test_records = read_fasta(args.test_fasta, True)
        data_protocol = {"protocol": "locked_prepared_original_split_for_internal_experiment_suite"}
    elif bool(getattr(args, "merge_and_resplit", False)):
        train_records, validation_records, test_records, data_protocol = prepare_merged_resplit(args, paths)
    else:
        train_records = read_fasta(args.train_fasta, True)
        validation_records = read_fasta(args.val_fasta, True)
        test_records = read_fasta(args.test_fasta, True)
        data_protocol = {
            "protocol": "preserve_original_benchmark_splits",
            "merge_and_resplit": False,
            "test_set_modified": False,
            "note": "Validation is partitioned into independent roles, but source train/validation/test membership is preserved.",
        }
    external_records = read_fasta(args.external_fasta, True) if args.external_fasta else []
    train_records = stratified_limit(train_records, args.limit_train, args.data_seed)
    validation_records = stratified_limit(validation_records, args.limit_val, args.data_seed + 1)
    test_records = stratified_limit(test_records, args.limit_test, args.data_seed + 2)
    external_records = stratified_limit(external_records, args.limit_external, args.data_seed + 3) if external_records else []
    train_records, injected_noise = inject_label_noise(
        train_records, args.label_noise_rate, args.label_noise_mode, args.data_seed + 911
    )
    label_quality = read_label_quality_file(args.label_quality_file)
    train_records, removed_low_quality = apply_label_quality_filter(
        train_records, label_quality, args.label_exclude_fraction
    )
    validation_partitions = stratified_multi_split(
        validation_records,
        (
            eval_cfg.selection_fraction,
            eval_cfg.probability_calibration_fraction,
            eval_cfg.conformal_fraction,
            eval_cfg.risk_control_fraction,
        ),
        args.data_seed + 17,
    )
    selection_records, calibration_records, conformal_records, risk_control_records = validation_partitions
    splits: Dict[str, Sequence[ProteinRecord]] = {
        "train": train_records,
        "selection": selection_records,
        "probability_calibration": calibration_records,
        "conformal_calibration": conformal_records,
        "risk_control_calibration": risk_control_records,
        "test": test_records,
    }
    if external_records:
        splits["external"] = external_records
    for name, records in splits.items():
        validate_binary_records(records, name)
    audit = audit_splits(splits)
    overlap_pairs = {
        key: value for key, value in audit["exact_overlap"].items()
        if int(value["count"]) > 0
    }
    if overlap_pairs:
        message = "Exact sequence overlap detected in preserved benchmark roles: " + ", ".join(
            f"{key}={value['count']}" for key, value in overlap_pairs.items()
        )
        if bool(getattr(args, "strict_overlap_audit", False)):
            raise RuntimeError(message)
        LOGGER.warning("%s. Splits are preserved for benchmark comparability; report this audit explicitly.", message)
    audit["overlap_policy"] = "error" if bool(getattr(args, "strict_overlap_audit", False)) else "warn_and_preserve_original_split"
    audit["label_quality"] = label_quality_summary(train_records, label_quality)
    audit["injected_label_noise"] = {
        "rate": float(args.label_noise_rate),
        "mode": str(args.label_noise_mode),
        "changes": injected_noise,
    }
    audit["removed_low_quality"] = removed_low_quality
    audit["label_quality_mode"] = str(args.label_quality_mode)
    audit["label_exclude_fraction"] = float(args.label_exclude_fraction)
    audit["validation_partition_fractions"] = {
        "selection": eval_cfg.selection_fraction,
        "probability_calibration": eval_cfg.probability_calibration_fraction,
        "conformal_calibration": eval_cfg.conformal_fraction,
        "risk_control_calibration": eval_cfg.risk_control_fraction,
    }
    audit["data_protocol"] = data_protocol
    audit["source_files"] = {
        "train": {"path": str(Path(args.train_fasta).resolve()), "sha256": sha256_file(Path(args.train_fasta))},
        "validation": {"path": str(Path(args.val_fasta).resolve()), "sha256": sha256_file(Path(args.val_fasta))},
        "test": {"path": str(Path(args.test_fasta).resolve()), "sha256": sha256_file(Path(args.test_fasta))},
    }
    if args.external_fasta:
        audit["source_files"]["external"] = {"path": str(Path(args.external_fasta).resolve()), "sha256": sha256_file(Path(args.external_fasta))}
    atomic_json_dump(audit, paths.tables / "dataset_audit.json")
    return {
        "train": train_records,
        "selection": selection_records,
        "calibration": calibration_records,
        "conformal": conformal_records,
        "risk_control": risk_control_records,
        "test": test_records,
        "external": external_records,
        "audit": audit,
        "label_quality": label_quality,
    }


def build_configs(args: argparse.Namespace) -> Tuple[ModelConfig, TrainConfig, EvalConfig]:
    model_cfg = ModelConfig(
        backbone=args.backbone,
        model_name=args.model_name,
        model_revision=args.model_revision,
        hf_cache_dir=args.hf_cache_dir,
        offline=args.offline,
        trust_remote_code=args.trust_remote_code,
        attention_backend=args.attention_backend,
        precision=args.precision,
        max_residues=args.max_residues,
        window_overlap=args.window_overlap,
        mix_last_n=args.mix_last_n,
        layer_topk=args.layer_topk,
        latent_dim=args.latent_dim,
        dictionary_dim=args.dictionary_dim,
        topk_features=args.topk_features,
        segment_kernel=args.segment_kernel,
        segment_stride=args.segment_stride,
        upper_tail_fraction=args.upper_tail_fraction,
        prototypes_soluble=args.prototypes_soluble,
        prototypes_insoluble=args.prototypes_insoluble,
        dropout=args.dropout,
        embedding_noise_std=args.embedding_noise_std,
        use_layer_mixer=not args.disable_layer_mixer,
        use_sparse_bottleneck=not args.disable_sparse_bottleneck,
        use_segment_tokenizer=not args.disable_segment_tokenizer,
        use_film=not args.disable_film,
        use_prototypes=not args.disable_prototypes,
        use_conditional_router=not args.disable_conditional_router,
        router_dim=args.router_dim,
        router_entropy_floor=args.router_entropy_floor,
        router_min_weight=args.router_min_weight,
        router_balance_weight=args.router_balance_weight,
        use_residual_bottleneck=not args.disable_residual_bottleneck,
        sparse_gate_target=args.sparse_gate_target,
        segment_scales=tuple(int(value) for value in str(args.segment_scales).split(",") if str(value).strip()),
        scale_topk=args.scale_topk,
        scale_router_dim=args.scale_router_dim,
        uncertainty_temperature=args.uncertainty_temperature,
        minimum_segment_confidence=args.minimum_segment_confidence,
        use_lora=not args.disable_lora,
        lora_scope=args.lora_scope,
        lora_last_n=args.lora_last_n,
        lora_rank_min=args.lora_rank_min,
        lora_rank_max=args.lora_rank_max,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_depth_power=args.lora_depth_power,
        lora_target=args.lora_target,
        use_rslora=not args.disable_rslora,
        train_layer_norms=not args.freeze_layer_norms,
        gradient_checkpointing=not args.disable_gradient_checkpointing,
        max_backbone_trainable_fraction=args.max_backbone_trainable_fraction,
        use_adaptive_loss_weighting=not args.disable_adaptive_loss_weighting,
        auxiliary_loss_budget=args.auxiliary_loss_budget,
        loss_weight_temperature=args.loss_weight_temperature,
        loss_scale_momentum=args.loss_scale_momentum,
        gce_mix_init=args.gce_mix_init,
        minimum_segment_valid_fraction=args.minimum_segment_valid_fraction,
        global_feature_clip=args.global_feature_clip,
        global_feature_mode=args.global_feature_mode,
        token_cache_size=args.token_cache_size,
        local_evidence_topk=args.local_evidence_topk,
        tiny_hidden=args.tiny_hidden,
        tiny_layers=args.tiny_layers,
        tiny_kernel=args.tiny_kernel,
    )
    train_cfg = TrainConfig(
        seed=args.seed,
        data_seed=args.data_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum=args.grad_accum,
        adapter_lr=args.adapter_lr,
        head_lr=args.head_lr,
        lora_plus_ratio=args.lora_plus_ratio,
        norm_lr_multiplier=args.norm_lr_multiplier,
        lora_weight_decay=args.lora_weight_decay,
        norm_weight_decay=args.norm_weight_decay,
        head_weight_decay=args.head_weight_decay,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        warmup_start_factor=args.warmup_start_factor,
        max_grad_norm=args.max_grad_norm,
        optimizer_eps=args.optimizer_eps,
        patience=args.patience,
        min_delta=args.min_delta,
        num_workers=args.num_workers,
        deterministic=args.deterministic,
        residue_mask_probability=args.residue_mask_probability,
        label_smoothing=args.label_smoothing,
        robust_gce_mix=args.robust_gce_mix,
        gce_q=args.gce_q,
        focal_mix=args.focal_mix,
        focal_gamma=args.focal_gamma,
        class_balance_beta=args.class_balance_beta,
        ranking_weight=args.ranking_weight,
        reconstruction_weight=args.reconstruction_weight,
        prototype_diversity_weight=args.prototype_diversity_weight,
        prototype_utilization_weight=args.prototype_utilization_weight,
        bottleneck_gate_weight=args.bottleneck_gate_weight,
        scale_balance_weight=args.scale_balance_weight,
        router_entropy_weight=args.router_entropy_weight,
        rdrop_weight=args.rdrop_weight,
        auxiliary_ramp_epochs=args.auxiliary_ramp_epochs,
        ema_decay=args.ema_decay,
        use_robust_objective=not args.disable_robust_objective,
        monitor_train_size=args.monitor_train_size,
        label_quality_mode=args.label_quality_mode,
        label_quality_min_weight=args.label_quality_min_weight,
        label_quality_power=args.label_quality_power,
        label_exclude_fraction=args.label_exclude_fraction,
        resume=not args.no_resume,
        require_cuda_for_esmc=not args.allow_cpu_esmc,
        overfit_gap_tolerance=args.overfit_gap_tolerance,
        overfit_penalty=args.overfit_penalty,
        selection_mcc_weight=args.selection_mcc_weight,
        selection_auroc_weight=args.selection_auroc_weight,
        selection_f1_weight=args.selection_f1_weight,
        selection_balanced_accuracy_weight=args.selection_balanced_accuracy_weight,
        ema_on_device=not args.ema_on_cpu,
        checkpoint_every_steps=max(0, int(args.checkpoint_every_steps)),
        checkpoint_on_signal=not args.no_checkpoint_on_signal,
        strict_resume_config=not args.allow_resume_config_mismatch,
        nonfinite_policy=args.nonfinite_policy,
        max_nonfinite_batches=max(0, int(args.max_nonfinite_batches)),
        max_nonfinite_fraction=max(0.0, float(args.max_nonfinite_fraction)),
        max_consecutive_nonfinite=max(1, int(args.max_consecutive_nonfinite)),
        nonfinite_lr_backoff=float(args.nonfinite_lr_backoff),
        nonfinite_backoff_patience=max(1, int(args.nonfinite_backoff_patience)),
        evaluation_max_nonfinite_batches=max(0, int(args.evaluation_max_nonfinite_batches)),
        minimum_free_gpu_gib=max(0.0, float(args.minimum_free_gpu_gib)),
    )
    eval_cfg = EvalConfig(
        selection_fraction=args.selection_fraction,
        probability_calibration_fraction=args.probability_calibration_fraction,
        conformal_fraction=args.conformal_fraction,
        risk_control_fraction=args.risk_control_fraction,
        mc_samples=args.mc_samples,
        retrieval_k=args.retrieval_k,
        use_retrieval=not args.disable_retrieval,
        conformal_alpha=args.conformal_alpha,
        conformal_mode=args.conformal_mode,
        calibration_folds=args.calibration_folds,
        risk_target=args.risk_target,
        risk_confidence=args.risk_confidence,
        risk_policy_selection_fraction=args.risk_policy_selection_fraction,
        bootstrap_samples=args.bootstrap_samples,
        calibration_bins=args.calibration_bins,
        threshold_objective=args.threshold_objective,
        calibrator_min_improvement=args.calibrator_min_improvement,
        risk_metric_fraction=args.risk_metric_fraction,
        risk_tuning_fraction=args.risk_tuning_fraction,
        risk_targets=tuple(float(value) for value in str(args.risk_targets).split(",") if value.strip()),
        generate_plots=args.generate_plots,
        plot_dpi=args.plot_dpi,
    )
    fractions = (
        eval_cfg.selection_fraction,
        eval_cfg.probability_calibration_fraction,
        eval_cfg.conformal_fraction,
        eval_cfg.risk_control_fraction,
    )
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Selection, calibration, conformal, and risk-control fractions must sum to 1.0")
    if eval_cfg.risk_metric_fraction <= 0 or eval_cfg.risk_tuning_fraction <= 0 or eval_cfg.risk_metric_fraction + eval_cfg.risk_tuning_fraction >= 0.9:
        raise ValueError("Risk metric/tuning fractions must leave at least 10% for independent certification")
    return model_cfg, train_cfg, eval_cfg


def calibrate_split(output: Mapping[str, Any], calibrator: ReliabilityCalibrator, memory: ProteinMemoryIndex, retrieval_k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    similarities, indices = memory.search(output["representations"], retrieval_k)
    neighbor_labels = memory.labels[indices]
    if calibrator.mode == "retrieval":
        probabilities, diagnostics = calibrator.predict(output["logits"], similarities, neighbor_labels)
    else:
        probabilities, diagnostics = calibrator.predict(output["logits"])
    return probabilities, similarities, indices, diagnostics


def evaluate_and_export_split(
    name: str,
    output: Mapping[str, Any],
    probabilities: np.ndarray,
    threshold: float,
    conformal: ConformalClassifier,
    risk_policy: SelectiveRiskPolicy,
    similarities: np.ndarray,
    indices: np.ndarray,
    memory: ProteinMemoryIndex,
    eval_cfg: EvalConfig,
    paths: RunPaths,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    labels = output["labels"]
    metrics = classification_metrics(labels, probabilities, threshold, eval_cfg.calibration_bins)
    candidates = uncertainty_candidates(output, probabilities, similarities)
    selected_uncertainty = candidates[risk_policy.metric_name]
    selective = selective_metrics(labels, probabilities, threshold, selected_uncertainty)
    risk_report = risk_policy.evaluate(labels, probabilities, threshold, candidates)
    conformal_report = conformal.evaluate(labels, probabilities, eval_cfg.risk_confidence)
    sets = conformal.predict_sets(probabilities)
    accepted = risk_policy.accepted(candidates)
    save_predictions(
        paths.predictions / f"{name}_predictions.csv", output, probabilities, threshold, sets,
        indices, similarities, memory, risk_policy.metric_name, selected_uncertainty, accepted,
    )
    if eval_cfg.generate_plots:
        plot_roc_pr(labels, probabilities, paths.plots, name)
        plot_reliability(labels, probabilities, paths.plots, name, eval_cfg.calibration_bins)
        plot_confusion(labels, probabilities, threshold, paths.plots, name)
        plot_risk_coverage(selective, paths.plots, name)
        plot_threshold_curve(labels, probabilities, paths.plots, name)
        plot_uncertainty(labels, probabilities, threshold, selected_uncertainty, paths.plots, name)
        plot_score_distribution(labels, probabilities, paths.plots, name)
        plot_conformal_counts(conformal_report["set_counts"], paths.plots, name)
    selective_summary = {key: value for key, value in selective.items() if key not in {"coverage", "risk"}}
    return metrics, selective_summary, conformal_report, risk_report


def train_single(args: argparse.Namespace) -> Dict[str, Any]:
    model_cfg, train_cfg, eval_cfg = build_configs(args)
    global VU_FEATURE_CLIP
    VU_FEATURE_CLIP = float(model_cfg.global_feature_clip)
    set_seed(train_cfg.seed, train_cfg.deterministic)
    paths = make_run_paths(args.output_dir)
    configure_logging(paths.logs / "run.log", args.verbose)
    data = prepare_data(args, paths, eval_cfg)
    feature_mean, feature_std = compute_feature_normalization(data["train"], model_cfg.global_feature_mode)
    feature_report = {
        "names": GLOBAL_FEATURE_NAMES,
        "mode": model_cfg.global_feature_mode,
        "mean": feature_mean.tolist(), "std": feature_std.tolist(),
        "estimated_from_test": False,
    }
    if model_cfg.global_feature_mode == "v5_train_standardized":
        feature_report.update({
            "source": "V5 log1p(length) and Asp/Glu fraction; mean/std estimated on training records only",
            "estimated_from_current_train_only": True,
            "scientific_caveat": "This is unsupervised train-only normalization and does not use validation/test labels or statistics.",
        })
    else:
        feature_report.update({
            "source": "fixed, pre-published Vu-Nguyen PLOS ONE composite-delta constants",
            "source_doi": VU_SOURCE_DOI, "formula": VU_FORMULA,
            "constants": {
                "length_median": VU_LENGTH_MEDIAN, "length_iqr": VU_LENGTH_IQR,
                "negative_median": VU_NEGATIVE_MEDIAN, "negative_iqr": VU_NEGATIVE_IQR,
                "length_effect": VU_LENGTH_EFFECT, "negative_effect": VU_NEGATIVE_EFFECT,
                "clip": model_cfg.global_feature_clip,
            },
            "estimated_from_current_train_only": False,
            "scientific_caveat": "Treat the published coefficients as a frozen prior and report the no_film ablation.",
        })
    atomic_json_dump(feature_report, paths.tables / "global_feature_normalization.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_cfg.backbone == "esmc" and train_cfg.require_cuda_for_esmc and device.type != "cuda":
        raise RuntimeError("ESM-C production training requires CUDA")
    if device.type == "cuda" and train_cfg.minimum_free_gpu_gib > 0:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_gib = free_bytes / (1024 ** 3)
        total_gib = total_bytes / (1024 ** 3)
        if free_gib < train_cfg.minimum_free_gpu_gib:
            raise RuntimeError(
                f"Selected GPU is already busy: free={free_gib:.2f} GiB / total={total_gib:.2f} GiB; "
                f"required free >= {train_cfg.minimum_free_gpu_gib:.2f} GiB. Choose another GPU or wait."
            )
    runtime_memory_cleanup()
    model = ESMCSolubilityModel(model_cfg).to(device)
    runtime_manifest(paths, model_cfg, train_cfg, eval_cfg)
    p_report = parameter_report(model)
    atomic_json_dump(p_report, paths.tables / "parameter_report.json")
    atomic_json_dump(model.adapter_report, paths.tables / "adapter_report.json")
    atomic_json_dump(model.backbone_source, paths.tables / "backbone_source.json")
    save_trainable_parameter_table(model, paths.tables / "trainable_parameters.csv")
    contract = verify_model_contract(model, data["train"], feature_mean, feature_std, train_cfg, device)
    atomic_json_dump(contract, paths.tables / "model_contract.json")
    train_loader = make_loader(
        data["train"], model.tokenizer, model_cfg, feature_mean, feature_std, True,
        train_cfg.batch_size, train_cfg.residue_mask_probability, train_cfg.num_workers,
        data.get("label_quality"), train_cfg.label_quality_mode,
        train_cfg.label_quality_min_weight, train_cfg.label_quality_power,
        sampler_seed=train_cfg.seed + 17,
    )
    training_memory_loader = make_loader(data["train"], model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers)
    monitor_records = stratified_limit(data["train"], train_cfg.monitor_train_size, train_cfg.data_seed + 401)
    monitor_loader = make_loader(monitor_records, model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers)
    selection_loader = make_loader(data["selection"], model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers)
    calibration_loader = make_loader(data["calibration"], model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers)
    conformal_loader = make_loader(data["conformal"], model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers)
    risk_control_loader = make_loader(data["risk_control"], model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers)
    test_loader = make_loader(data["test"], model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers)
    external_loader = make_loader(data["external"], model.tokenizer, model_cfg, feature_mean, feature_std, False, train_cfg.eval_batch_size, 0.0, train_cfg.num_workers) if data["external"] else None
    class_weights = effective_number_weights([int(record.label) for record in data["train"]], beta=train_cfg.class_balance_beta).to(device)
    optimizer = build_optimizer(model, train_cfg)
    updates_per_epoch = math.ceil(len(train_loader) / train_cfg.grad_accum)
    total_steps = max(1, updates_per_epoch * train_cfg.epochs)
    warmup_steps = int(round(total_steps * train_cfg.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_schedule(step, total_steps, warmup_steps, train_cfg.warmup_start_factor),
    )
    scaler = create_grad_scaler(device, model_cfg.precision)
    ema = TrainableEMA(model, train_cfg.ema_decay, train_cfg.ema_on_device)
    history: List[Dict[str, Any]] = []
    best_score = -float("inf")
    bad_epochs = 0
    start_epoch = 0
    start_batch = 0
    global_step = 0
    resume_queue_state: Optional[Mapping[str, Any]] = None
    best_path = paths.checkpoints / "best_model.pt"
    resume_path = paths.checkpoints / "last_training_state.pt"
    current_fingerprint = hashlib.sha256(
        json.dumps({
            "model": asdict(model_cfg), "train": asdict(train_cfg), "evaluation": asdict(eval_cfg)
        }, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    if train_cfg.resume and resume_path.exists():
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        resume_finite = (
            checkpoint_mapping_finite(resume.get("model_state", {}))
            and checkpoint_mapping_finite(resume.get("optimizer", {}))
            and checkpoint_mapping_finite(resume.get("ema", {}))
        )
        if not resume_finite:
            corrupt_path = resume_path.with_name(
                f"{resume_path.stem}.corrupt_{time.strftime('%Y%m%d_%H%M%S')}{resume_path.suffix}"
            )
            os.replace(resume_path, corrupt_path)
            LOGGER.error("Corrupt/non-finite resume checkpoint moved to %s; starting from a clean state", corrupt_path)
            append_jsonl(paths.logs / "numerical_events.jsonl", {
                "stage": "resume", "reason": "nonfinite_resume_quarantined",
                "source": str(resume_path), "quarantine": str(corrupt_path),
            })
        else:
            saved_fingerprint = resume.get("config_fingerprint")
            if train_cfg.strict_resume_config and saved_fingerprint and saved_fingerprint != current_fingerprint:
                raise RuntimeError(
                    "Resume checkpoint configuration differs from the current run. "
                    "Use --allow_resume_config_mismatch only after verifying every changed field."
                )
            load_checkpoint_state(model, resume["state_mode"], resume["model_state"])
            optimizer.load_state_dict(resume["optimizer"])
            optimizer_to_device(optimizer, device)
            scheduler.load_state_dict(resume["scheduler"])
            if scaler is not None and resume.get("scaler") is not None:
                scaler.load_state_dict(resume["scaler"])
            ema.load_state_dict(resume["ema"])
            start_epoch = int(resume.get("current_epoch", resume.get("next_epoch", 0)))
            start_batch = int(resume.get("next_batch", 0))
            global_step = int(resume.get("global_step", scheduler.last_epoch + 1))
            resume_queue_state = resume.get("queue_state")
            best_score = float(resume["best_score"])
            bad_epochs = int(resume["bad_epochs"])
            history = list(resume["history"])
            restore_rng_state(resume["rng"])
            LOGGER.info(
                "resumed checkpoint epoch=%d next_batch=%d global_step=%d",
                start_epoch + 1, start_batch, global_step,
            )
    training_started = time.time()
    stopper = GracefulStopper(train_cfg.checkpoint_on_signal)
    stopper.install()

    def save_progress(current_epoch: int, next_batch: int, step: int, queue_state: Mapping[str, Any]) -> None:
        save_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler, ema, current_epoch, next_batch, step, queue_state,
            best_score, bad_epochs, history, model_cfg, train_cfg, eval_cfg, feature_mean, feature_std,
        )

    try:
        for epoch in range(start_epoch, train_cfg.epochs):
            epoch_started = time.time()
            epoch_start_batch = start_batch if epoch == start_epoch else 0
            epoch_queue_state = resume_queue_state if epoch == start_epoch else None
            train_log, next_batch, global_step, interrupted, final_queue_state = train_epoch(
                model, train_loader, optimizer, scheduler, scaler, ema, class_weights, train_cfg, device, epoch,
                start_batch=epoch_start_batch, global_step=global_step, queue_state=epoch_queue_state,
                checkpoint_callback=save_progress, stopper=stopper,
                numerical_event_path=paths.logs / "numerical_events.jsonl",
            )
            if bool(train_log.get("oom_stop_requested", 0.0)):
                save_progress(epoch, next_batch, global_step, final_queue_state)
                oom_report = {
                    "status": "cuda_oom_checkpoint_saved",
                    "current_epoch": epoch, "next_batch": next_batch,
                    "global_step": global_step, "resume_checkpoint": str(resume_path),
                    "message": "GPU memory became unavailable. Resume the same command on a GPU with sufficient free VRAM.",
                    "output_directory": str(paths.root),
                }
                atomic_json_dump(oom_report, paths.root / "cuda_oom_state.json")
                LOGGER.error("CUDA OOM handled safely; resume checkpoint saved at %s", resume_path)
                return oom_report
            if interrupted:
                save_progress(epoch, next_batch, global_step, final_queue_state)
                interruption_report = {
                    "status": "interrupted_checkpoint_saved",
                    "signal": stopper.signal_name,
                    "current_epoch": epoch,
                    "next_batch": next_batch,
                    "global_step": global_step,
                    "resume_checkpoint": str(resume_path),
                    "output_directory": str(paths.root),
                }
                atomic_json_dump(interruption_report, paths.root / "interrupted_state.json")
                LOGGER.warning("Training interrupted safely; rerun the same command to continue")
                return interruption_report
            start_batch = 0
            resume_queue_state = None
            if bool(train_log.get("numerical_stop_requested", 0.0)):
                history.append({
                    "epoch": epoch + 1, "seconds": time.time() - epoch_started, "train": train_log,
                    "status": "numerical_stop_before_epoch_evaluation",
                    "global_optimizer_step": global_step,
                })
                LOGGER.error("Training ended gracefully at epoch=%d due to systemic numerical instability; best finite checkpoint will be used", epoch + 1)
                break
            ema_applied = False
            try:
                ema.apply(model)
                ema_applied = True
                selection_output_epoch = evaluate_once(
                    model, selection_loader, device,
                    nonfinite_policy=train_cfg.nonfinite_policy,
                    max_nonfinite_batches=train_cfg.evaluation_max_nonfinite_batches,
                    numerical_event_path=paths.logs / "numerical_events.jsonl",
                    stage=f"epoch_{epoch + 1}:selection",
                )
                selection_probability_epoch = torch.softmax(torch.from_numpy(selection_output_epoch["logits"]), dim=-1).numpy()[:, 1]
                selection_threshold_epoch, _ = choose_threshold(selection_output_epoch["labels"], selection_probability_epoch, eval_cfg.threshold_objective)
                selection_metrics_epoch = classification_metrics(selection_output_epoch["labels"], selection_probability_epoch, selection_threshold_epoch, eval_cfg.calibration_bins)
                monitor_output_epoch = evaluate_once(
                    model, monitor_loader, device,
                    nonfinite_policy=train_cfg.nonfinite_policy,
                    max_nonfinite_batches=train_cfg.evaluation_max_nonfinite_batches,
                    numerical_event_path=paths.logs / "numerical_events.jsonl",
                    stage=f"epoch_{epoch + 1}:train_monitor",
                )
                monitor_probability_epoch = torch.softmax(torch.from_numpy(monitor_output_epoch["logits"]), dim=-1).numpy()[:, 1]
                monitor_metrics_epoch = classification_metrics(monitor_output_epoch["labels"], monitor_probability_epoch, selection_threshold_epoch, eval_cfg.calibration_bins)
                gap_auroc_epoch = float(monitor_metrics_epoch["auroc"] - selection_metrics_epoch["auroc"])
                gap_mcc_epoch = float(monitor_metrics_epoch["mcc"] - selection_metrics_epoch["mcc"])
                score = model_selection_score(
                    selection_metrics_epoch, gap_auroc_epoch, gap_mcc_epoch,
                    train_cfg.overfit_gap_tolerance, train_cfg.overfit_penalty,
                    train_cfg.selection_mcc_weight, train_cfg.selection_auroc_weight,
                    train_cfg.selection_f1_weight, train_cfg.selection_balanced_accuracy_weight,
                )
            except FloatingPointError as error:
                append_jsonl(paths.logs / "numerical_events.jsonl", {
                    "stage": "epoch_evaluation", "epoch": int(epoch + 1),
                    "reason": "epoch_evaluation_failed", "error": str(error),
                })
                history.append({
                    "epoch": epoch + 1, "seconds": time.time() - epoch_started, "train": train_log,
                    "status": "numerical_stop_during_epoch_evaluation", "error": str(error),
                    "global_optimizer_step": global_step,
                })
                LOGGER.error("Epoch evaluation failed numerically; ending training gracefully and using best checkpoint: %s", error)
                break
            finally:
                if ema_applied:
                    ema.restore(model)
            history.append({
                "epoch": epoch + 1,
                "seconds": time.time() - epoch_started,
                "train": train_log,
                "selection_threshold": selection_threshold_epoch,
                "selection_metrics": selection_metrics_epoch,
                "monitor_train_metrics": monitor_metrics_epoch,
                "generalization_gap_auroc": gap_auroc_epoch,
                "generalization_gap_mcc": gap_mcc_epoch,
                "selection_score": score,
                "layer_weights": selection_output_epoch["layer_weights"],
                "scale_weights": selection_output_epoch["scale_weights"],
                "sparse_gate_mean": selection_output_epoch["sparse_gate_mean"],
                "segment_uncertainty_mean": selection_output_epoch["segment_uncertainty_mean"],
                "segment_confidence_mean": selection_output_epoch["segment_confidence_mean"],
                "prototype_utilization_entropy": selection_output_epoch["prototype_utilization_entropy"],
                "selection_skipped_nonfinite_batches": int(selection_output_epoch.get("skipped_nonfinite_batches", 0)),
                "monitor_skipped_nonfinite_batches": int(monitor_output_epoch.get("skipped_nonfinite_batches", 0)),
                "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
                "global_optimizer_step": global_step,
            })
            if score > best_score + train_cfg.min_delta:
                best_score = score
                bad_epochs = 0
                if not trainable_parameters_finite(model) or not ema.is_finite():
                    LOGGER.error("Best checkpoint candidate rejected because model or EMA is non-finite")
                    break
                ema.apply(model)
                state_mode, state = checkpoint_state(model)
                atomic_torch_save({
                    "format": "esmc-solr-best",
                    "state_mode": state_mode,
                    "model_state": state,
                    "model_config": asdict(model_cfg),
                    "train_config": asdict(train_cfg),
                    "evaluation_config": asdict(eval_cfg),
                    "feature_mean": feature_mean,
                    "feature_std": feature_std,
                    "epoch": epoch + 1,
                    "selection_score": best_score,
                    "backbone_source": model.backbone_source,
                }, best_path)
                ema.restore(model)
            else:
                bad_epochs += 1
            save_training_checkpoint(
                resume_path, model, optimizer, scheduler, scaler, ema, epoch + 1, 0, global_step, None,
                best_score, bad_epochs, history, model_cfg, train_cfg, eval_cfg, feature_mean, feature_std,
            )
            LOGGER.info(
                "epoch=%d loss=%.5f selection_auroc=%.5f selection_mcc=%.5f train_monitor_auroc=%.5f gap=%.5f score=%.5f",
                epoch + 1, train_log["loss"], selection_metrics_epoch["auroc"], selection_metrics_epoch["mcc"],
                monitor_metrics_epoch["auroc"], monitor_metrics_epoch["auroc"] - selection_metrics_epoch["auroc"], score,
            )
            if bad_epochs >= train_cfg.patience:
                break
    finally:
        stopper.restore()
    if not best_path.exists():
        failure = {
            "status": "no_finite_checkpoint",
            "message": "Training produced no finite epoch checkpoint. Review logs/numerical_events.jsonl.",
            "output_directory": str(paths.root),
        }
        atomic_json_dump(failure, paths.root / "numerical_failure.json")
        raise RuntimeError(failure["message"])
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    load_checkpoint_state(model, best_checkpoint["state_mode"], best_checkpoint["model_state"])
    model.eval()
    save_history(history, paths.tables, paths.plots)
    scored_history = [entry for entry in history if entry.get("selection_score") is not None]
    best_history = next((entry for entry in scored_history if entry["epoch"] == best_checkpoint["epoch"]), scored_history[-1])
    last_scored_history = scored_history[-1]
    numerical_stop = any(str(entry.get("status", "")).startswith("numerical_stop") for entry in history)
    overfitting_report = {
        "best_epoch": int(best_checkpoint["epoch"]),
        "trained_epochs": len(scored_history),
        "history_records": len(history),
        "early_stopped": len(scored_history) < train_cfg.epochs,
        "numerical_stop": bool(numerical_stop),
        "best_generalization_gap_auroc": float(best_history.get("generalization_gap_auroc", 0.0)),
        "best_generalization_gap_mcc": float(best_history.get("generalization_gap_mcc", 0.0)),
        "selection_score_at_best": float(best_checkpoint["selection_score"]),
        "selection_score_last": float(last_scored_history["selection_score"]),
        "selection_score_drop_after_best": float(best_checkpoint["selection_score"] - last_scored_history["selection_score"]),
    }
    atomic_json_dump(overfitting_report, paths.tables / "overfitting_report.json")
    runtime_memory_cleanup()
    LOGGER.info("encoding training retrieval memory")
    training_output = evaluate_once(
        model, training_memory_loader, device,
        nonfinite_policy=train_cfg.nonfinite_policy,
        max_nonfinite_batches=train_cfg.evaluation_max_nonfinite_batches,
        numerical_event_path=paths.logs / "numerical_events.jsonl", stage="training_memory",
    )
    memory = ProteinMemoryIndex(training_output["representations"], training_output["labels"], training_output["ids"])
    memory_path = paths.artifacts / "retrieval_memory.npz"
    memory.save(memory_path)
    runtime_memory_cleanup()
    LOGGER.info("running Monte Carlo inference and independent reliability calibration")
    selection_output = evaluate_mc(model, selection_loader, device, eval_cfg.mc_samples, train_cfg.nonfinite_policy, train_cfg.evaluation_max_nonfinite_batches, paths.logs / "numerical_events.jsonl", "selection")
    LOGGER.info("evaluation stage=selection complete")
    calibration_output = evaluate_mc(model, calibration_loader, device, eval_cfg.mc_samples, train_cfg.nonfinite_policy, train_cfg.evaluation_max_nonfinite_batches, paths.logs / "numerical_events.jsonl", "probability_calibration")
    LOGGER.info("evaluation stage=probability_calibration complete")
    conformal_output = evaluate_mc(model, conformal_loader, device, eval_cfg.mc_samples, train_cfg.nonfinite_policy, train_cfg.evaluation_max_nonfinite_batches, paths.logs / "numerical_events.jsonl", "conformal")
    LOGGER.info("evaluation stage=conformal_calibration complete")
    risk_control_output = evaluate_mc(model, risk_control_loader, device, eval_cfg.mc_samples, train_cfg.nonfinite_policy, train_cfg.evaluation_max_nonfinite_batches, paths.logs / "numerical_events.jsonl", "risk_control")
    LOGGER.info("evaluation stage=risk_control_calibration complete")
    test_output = evaluate_mc(model, test_loader, device, eval_cfg.mc_samples, train_cfg.nonfinite_policy, train_cfg.evaluation_max_nonfinite_batches, paths.logs / "numerical_events.jsonl", "test")
    LOGGER.info("evaluation stage=test complete")
    external_output = evaluate_mc(model, external_loader, device, eval_cfg.mc_samples, train_cfg.nonfinite_policy, train_cfg.evaluation_max_nonfinite_batches, paths.logs / "numerical_events.jsonl", "external") if external_loader is not None else None
    calibration_similarities, calibration_indices = memory.search(calibration_output["representations"], eval_cfg.retrieval_k)
    calibration_neighbor_labels = memory.labels[calibration_indices]
    LOGGER.info("reliability stage=calibrator_selection start")
    calibrator, calibration_report, calibration_oof_probability = select_calibrator(
        calibration_output["logits"],
        calibration_output["labels"],
        calibration_similarities,
        calibration_neighbor_labels,
        eval_cfg.use_retrieval,
        train_cfg.data_seed + 31,
        eval_cfg.calibration_folds,
        eval_cfg.calibration_bins,
        eval_cfg.calibrator_min_improvement,
    )
    LOGGER.info("reliability stage=calibrator_selection complete mode=%s", calibrator.mode)
    calibration_probability, _, _, calibration_diagnostics = calibrate_split(calibration_output, calibrator, memory, eval_cfg.retrieval_k)
    threshold, threshold_score = choose_threshold(calibration_output["labels"], calibration_oof_probability, eval_cfg.threshold_objective)
    conformal_probability, conformal_similarities, conformal_indices, _ = calibrate_split(conformal_output, calibrator, memory, eval_cfg.retrieval_k)
    conformal = ConformalClassifier(eval_cfg.conformal_alpha, eval_cfg.conformal_mode)
    conformal_fit_report = conformal.fit(conformal_output["labels"], conformal_probability)
    risk_probability, risk_similarities, risk_indices, _ = calibrate_split(risk_control_output, calibrator, memory, eval_cfg.retrieval_k)
    risk_policy = SelectiveRiskPolicy(eval_cfg.risk_target, eval_cfg.risk_confidence)
    risk_policy_fit_report = risk_policy.fit(
        risk_control_output["labels"],
        risk_probability,
        threshold,
        uncertainty_candidates(risk_control_output, risk_probability, risk_similarities),
        train_cfg.data_seed + 47,
        eval_cfg.risk_metric_fraction,
        eval_cfg.risk_tuning_fraction,
    )
    selection_probability, selection_similarities, selection_indices, _ = calibrate_split(selection_output, calibrator, memory, eval_cfg.retrieval_k)
    test_probability, test_similarities, test_indices, test_diagnostics = calibrate_split(test_output, calibrator, memory, eval_cfg.retrieval_k)
    external_probability = external_similarities = external_indices = None
    if external_output is not None:
        external_probability, external_similarities, external_indices, _ = calibrate_split(external_output, calibrator, memory, eval_cfg.retrieval_k)
    metrics_by_split: Dict[str, Dict[str, Any]] = {}
    selective_by_split: Dict[str, Dict[str, Any]] = {}
    conformal_by_split: Dict[str, Dict[str, Any]] = {}
    risk_by_split: Dict[str, Dict[str, Any]] = {}
    evaluation_splits = [
        ("selection", selection_output, selection_probability, selection_similarities, selection_indices),
        ("probability_calibration", calibration_output, calibration_probability, calibration_similarities, calibration_indices),
        ("conformal_calibration", conformal_output, conformal_probability, conformal_similarities, conformal_indices),
        ("risk_control_calibration", risk_control_output, risk_probability, risk_similarities, risk_indices),
        ("test", test_output, test_probability, test_similarities, test_indices),
    ]
    for name, output, probability, similarities, indices in evaluation_splits:
        split_metrics, split_selective, split_conformal, split_risk = evaluate_and_export_split(
            name, output, probability, threshold, conformal, risk_policy, similarities, indices, memory, eval_cfg, paths
        )
        metrics_by_split[name] = split_metrics
        selective_by_split[name] = split_selective
        conformal_by_split[name] = split_conformal
        risk_by_split[name] = split_risk
    if external_output is not None and external_probability is not None and external_similarities is not None and external_indices is not None:
        split_metrics, split_selective, split_conformal, split_risk = evaluate_and_export_split(
            "external", external_output, external_probability, threshold, conformal, risk_policy,
            external_similarities, external_indices, memory, eval_cfg, paths
        )
        metrics_by_split["external"] = split_metrics
        selective_by_split["external"] = split_selective
        conformal_by_split["external"] = split_conformal
        risk_by_split["external"] = split_risk
    raw_test_at_05 = classification_metrics(test_output["labels"], test_output["mean_probability_raw"], 0.5, eval_cfg.calibration_bins)
    raw_test_at_operating_threshold = classification_metrics(test_output["labels"], test_output["mean_probability_raw"], threshold, eval_cfg.calibration_bins)
    operating_points: Dict[str, Any] = {
        "calibrated_fixed_0_5": {
            "threshold": 0.5,
            "selection_split": "fixed",
            "test_metrics": classification_metrics(test_output["labels"], test_probability, 0.5, eval_cfg.calibration_bins),
        }
    }
    for objective_name in ("mcc", "f1", "balanced_accuracy"):
        objective_threshold, objective_score = choose_threshold(
            calibration_output["labels"], calibration_oof_probability, objective_name
        )
        operating_points[f"calibrated_{objective_name}_optimal"] = {
            "threshold": objective_threshold,
            "selection_split": "probability_calibration",
            "calibration_objective_score": objective_score,
            "test_metrics": classification_metrics(
                test_output["labels"], test_probability, objective_threshold, eval_cfg.calibration_bins
            ),
        }
    atomic_json_dump(operating_points, paths.tables / "test_operating_points.json")
    intervals = bootstrap_confidence_intervals(test_output["labels"], test_probability, threshold, eval_cfg.bootstrap_samples, train_cfg.seed + 101, eval_cfg.calibration_bins)
    if eval_cfg.generate_plots:
        plot_layer_weights(test_output["layer_weights"], paths.plots)
    architecture_diagnostics = save_architecture_diagnostics(test_output, paths, "test", eval_cfg.generate_plots, eval_cfg.plot_dpi)
    if eval_cfg.generate_plots:
        plot_calibration_comparison(
        calibration_output["labels"],
        calibration_output["mean_probability_raw"],
        calibration_probability,
        paths.plots / "probability_calibration_before_after.png",
            eval_cfg.calibration_bins,
        )
    atomic_json_dump(calibration_report, paths.tables / "calibration_model_selection.json")
    atomic_json_dump({"fit": conformal_fit_report, "evaluation": conformal_by_split}, paths.tables / "conformal_report.json")
    atomic_json_dump({"fit": risk_policy_fit_report, "evaluation": risk_by_split}, paths.tables / "risk_control_report.json")
    risk_target_grid: Dict[str, Any] = {}
    for target in eval_cfg.risk_targets:
        policy = SelectiveRiskPolicy(float(target), eval_cfg.risk_confidence)
        fit_report = policy.fit(
            risk_control_output["labels"], risk_probability, threshold,
            uncertainty_candidates(risk_control_output, risk_probability, risk_similarities),
            train_cfg.data_seed + 47, eval_cfg.risk_metric_fraction, eval_cfg.risk_tuning_fraction,
        )
        risk_target_grid[str(target)] = {
            "fit": fit_report,
            "test": policy.evaluate(test_output["labels"], test_probability, threshold, uncertainty_candidates(test_output, test_probability, test_similarities)),
        }
    atomic_json_dump(risk_target_grid, paths.tables / "risk_coverage_target_grid.json")
    runtime_report = {
        name: {
            "n": len(output["ids"]),
            "mc_samples_used": int(output.get("mc_samples_used", 1)),
            "deterministic_seconds": float(output.get("deterministic_seconds", 0.0)),
            "total_evaluation_seconds": float(output.get("total_evaluation_seconds", 0.0)),
            "proteins_per_second_total": float(len(output["ids"]) / max(1e-9, output.get("total_evaluation_seconds", 0.0))),
            "skipped_nonfinite_batches": int(output.get("skipped_nonfinite_batches", 0)),
            "skipped_nonfinite_ids": list(output.get("skipped_nonfinite_ids", [])),
            "mc_fallback_values": int(output.get("mc_fallback_values", 0)),
        }
        for name, output in (("selection", selection_output), ("probability_calibration", calibration_output), ("conformal", conformal_output), ("risk_control", risk_control_output), ("test", test_output))
    }
    if torch.cuda.is_available():
        runtime_report["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
    atomic_json_dump(runtime_report, paths.tables / "runtime_and_memory.json")

    atomic_json_dump(selective_by_split, paths.tables / "selective_prediction_report.json")
    atomic_json_dump(intervals, paths.tables / "test_bootstrap_confidence_intervals.json")
    save_json_metrics_csv(metrics_by_split, paths.tables / "metrics_long.csv")
    final_state_mode, final_state = checkpoint_state(model)
    final_checkpoint = {
        "format": "esmc-solr-final",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "state_mode": final_state_mode,
        "model_state": final_state,
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "evaluation_config": asdict(eval_cfg),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "calibrator": calibrator.export(),
        "conformal": conformal.export(),
        "risk_policy": risk_policy.export(),
        "threshold": threshold,
        "retrieval_memory_file": memory_path.name,
        "best_epoch": best_checkpoint["epoch"],
        "backbone_source": model.backbone_source,
    }
    final_model_path = paths.artifacts / "calibrated_model.pt"
    atomic_torch_save(final_checkpoint, final_model_path)
    save_safetensors_bundle(
        final_state,
        {
            "format": "esmc-solr-safe-bundle",
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "state_mode": final_state_mode,
            "model_config": asdict(model_cfg),
            "train_config": asdict(train_cfg),
            "evaluation_config": asdict(eval_cfg),
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
            "calibrator": calibrator.export(),
            "conformal": conformal.export(),
            "risk_policy": risk_policy.export(),
            "threshold": threshold,
            "retrieval_memory_file": memory_path.name,
            "best_epoch": best_checkpoint["epoch"],
            "backbone_source": model.backbone_source,
        },
        paths.artifacts / "calibrated_model.safetensors",
        paths.artifacts / "calibrated_model.metadata.json",
    )
    diagnostic_summary: Dict[str, Any] = {"mode": calibrator.mode}
    for key, value in calibration_diagnostics.items():
        if isinstance(value, np.ndarray):
            diagnostic_summary[key] = {
                "mean": float(np.mean(value)),
                "std": float(np.std(value)),
                "min": float(np.min(value)),
                "max": float(np.max(value)),
            }
        elif isinstance(value, (int, float, np.integer, np.floating)):
            diagnostic_summary[key] = float(value)
    training_nonfinite_skips = int(sum(float(entry.get("train", {}).get("skipped_nonfinite_batches", 0.0)) for entry in history))
    final_eval_skips = {
        name: int(output.get("skipped_nonfinite_batches", 0))
        for name, output in (("selection", selection_output), ("calibration", calibration_output), ("conformal", conformal_output), ("risk_control", risk_control_output), ("test", test_output))
    }
    if external_output is not None:
        final_eval_skips["external"] = int(external_output.get("skipped_nonfinite_batches", 0))
    numerical_stability = {
        "policy": train_cfg.nonfinite_policy,
        "training_skipped_nonfinite_batches": training_nonfinite_skips,
        "final_evaluation_skipped_nonfinite_batches": final_eval_skips,
        "numerical_stop": bool(overfitting_report.get("numerical_stop", False)),
        "event_log": str(paths.logs / "numerical_events.jsonl"),
    }
    any_numerical_skip = training_nonfinite_skips > 0 or any(value > 0 for value in final_eval_skips.values()) or numerical_stability["numerical_stop"]
    final_results = {
        "status": "completed_with_numerical_skips" if any_numerical_skip else "completed",
        "best_epoch": best_checkpoint["epoch"],
        "best_selection_score": best_checkpoint["selection_score"],
        "threshold": threshold,
        "threshold_objective": eval_cfg.threshold_objective,
        "threshold_score_on_probability_calibration": threshold_score,
        "calibration": calibration_report,
        "calibration_diagnostics": diagnostic_summary,
        "conformal_fit": conformal_fit_report,
        "risk_policy_fit": risk_policy_fit_report,
        "risk_target_grid": risk_target_grid,
        "runtime_and_memory": runtime_report,
        "numerical_stability": numerical_stability,
        "metrics": metrics_by_split,
        "test_raw_at_0_5": raw_test_at_05,
        "test_raw_at_operating_threshold": raw_test_at_operating_threshold,
        "test_operating_points": operating_points,
        "selective_prediction": selective_by_split,
        "risk_control": risk_by_split,
        "conformal_evaluation": conformal_by_split,
        "test_bootstrap_95pct": intervals,
        "overfitting": overfitting_report,
        "parameter_report": p_report,
        "adapter_report": model.adapter_report,
        "backbone_source": model.backbone_source,
        "final_layer_weights": test_output["layer_weights"],
        "final_scale_weights": test_output["scale_weights"],
        "architecture_diagnostics": architecture_diagnostics,
        "label_quality": data["audit"].get("label_quality", {}),
        "mean_test_mc_variance": float(np.mean(test_output["mc_probability_variance"])),
        "mean_test_predictive_entropy": float(np.mean(test_output["predictive_entropy"])),
        "mean_test_mutual_information": float(np.mean(test_output["mutual_information"])),
        "mean_test_nearest_similarity": float(np.mean(test_similarities[:, 0])),
        "elapsed_training_and_evaluation_seconds": time.time() - training_started,
        "output_directory": str(paths.root),
        "final_model": str(final_model_path),
        "safe_model": str(paths.artifacts / "calibrated_model.safetensors"),
        "safe_model_metadata": str(paths.artifacts / "calibrated_model.metadata.json"),
    }
    atomic_json_dump(final_results, paths.root / "final_results.json")
    if getattr(args, "baseline_predictions", None):
        comparison = compare_prediction_files(
            paths.predictions / "test_predictions.csv",
            Path(args.baseline_predictions),
            paths.tables / "baseline_comparison.json",
            args.comparison_permutations,
            train_cfg.seed + 701,
        )
        final_results["baseline_comparison"] = comparison
        atomic_json_dump(final_results, paths.root / "final_results.json")
    LOGGER.info(
        "completed test_auroc=%.5f test_mcc=%.5f test_ece=%.5f risk_coverage=%.5f",
        metrics_by_split["test"]["auroc"],
        metrics_by_split["test"]["mcc"],
        metrics_by_split["test"]["ece"],
        risk_by_split["test"]["coverage"],
    )
    return final_results




def load_final_model(checkpoint_path: str | Path, device: torch.device, allow_unsafe_checkpoint: bool = False) -> Tuple[ESMCSolubilityModel, Mapping[str, Any]]:
    path = Path(checkpoint_path)
    if path.suffix == ".safetensors":
        metadata_path = path.with_suffix(".metadata.json")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Safe-model metadata not found: {metadata_path}")
        try:
            from safetensors.torch import load_file
        except Exception as error:
            raise RuntimeError("Loading .safetensors models requires the safetensors package") from error
        checkpoint = json.loads(metadata_path.read_text(encoding="utf-8"))
        checkpoint["model_state"] = load_file(str(path), device="cpu")
    else:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as error:
            if not allow_unsafe_checkpoint:
                raise RuntimeError(
                    "The checkpoint cannot be loaded in safe weights-only mode. Use the generated .safetensors bundle, "
                    "or pass --allow_unsafe_checkpoint only for a checkpoint you trust."
                ) from error
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") not in {
        "esmc-solr-final", "esmc-solr-safe-bundle"
    }:
        raise RuntimeError("Unsupported checkpoint format")
    model_cfg = ModelConfig(**checkpoint["model_config"])
    train_cfg = TrainConfig(**checkpoint["train_config"])
    global VU_FEATURE_CLIP
    VU_FEATURE_CLIP = float(model_cfg.global_feature_clip)
    set_seed(train_cfg.seed, train_cfg.deterministic)
    model = ESMCSolubilityModel(model_cfg).to(device)
    load_checkpoint_state(model, checkpoint["state_mode"], checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def predict_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "prediction.log", args.verbose)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_final_model(args.checkpoint, device, bool(getattr(args, "allow_unsafe_checkpoint", False)))
    feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    feature_std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    eval_cfg = EvalConfig(**checkpoint["evaluation_config"])
    if args.mc_samples is not None:
        eval_cfg.mc_samples = args.mc_samples
    records = read_fasta(args.input_fasta, require_labels=args.labels_present)
    loader = make_loader(records, model.tokenizer, model.cfg, feature_mean, feature_std, False, args.batch_size, 0.0, args.num_workers)
    output = evaluate_mc(model, loader, device, eval_cfg.mc_samples)
    memory_path = Path(args.retrieval_memory) if args.retrieval_memory else Path(args.checkpoint).resolve().parent / checkpoint["retrieval_memory_file"]
    memory = ProteinMemoryIndex.load(memory_path)
    calibrator = ReliabilityCalibrator.from_export(checkpoint["calibrator"])
    probabilities, similarities, indices, _ = calibrate_split(output, calibrator, memory, eval_cfg.retrieval_k)
    conformal = ConformalClassifier.from_export(checkpoint["conformal"])
    risk_policy = SelectiveRiskPolicy.from_export(checkpoint["risk_policy"])
    sets = conformal.predict_sets(probabilities)
    candidates = uncertainty_candidates(output, probabilities, similarities)
    selected_uncertainty = candidates[risk_policy.metric_name]
    accepted = risk_policy.accepted(candidates)
    output_path = output_dir / "predictions.csv"
    save_predictions(
        output_path,
        output,
        probabilities,
        float(checkpoint["threshold"]),
        sets,
        indices,
        similarities,
        memory,
        risk_policy.metric_name,
        selected_uncertainty,
        accepted,
    )
    summary: Dict[str, Any] = {
        "n": len(records),
        "threshold": float(checkpoint["threshold"]),
        "mean_probability": float(probabilities.mean()),
        "mean_predictive_entropy": float(output["predictive_entropy"].mean()),
        "mean_mutual_information": float(output["mutual_information"].mean()),
        "prediction_counts": dict(Counter((probabilities >= float(checkpoint["threshold"])).astype(int).tolist())),
        "conformal_set_counts": dict(Counter(sets)),
        "risk_policy_metric": risk_policy.metric_name,
        "risk_policy_accepted": int(accepted.sum()),
        "risk_policy_coverage": float(accepted.mean()),
        "output_csv": str(output_path),
    }
    if output["labels"] is not None:
        summary["metrics"] = classification_metrics(output["labels"], probabilities, float(checkpoint["threshold"]), eval_cfg.calibration_bins)
        summary["conformal"] = conformal.evaluate(output["labels"], probabilities, eval_cfg.risk_confidence)
        summary["risk_control"] = risk_policy.evaluate(output["labels"], probabilities, float(checkpoint["threshold"]), candidates)
    atomic_json_dump(summary, output_dir / "prediction_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def expand_prediction_paths(values: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for value in values:
        if any(character in value for character in "*?[]"):
            paths.extend(Path(match) for match in sorted(glob.glob(value, recursive=True)))
        else:
            paths.append(Path(value))
    resolved = [path.resolve() for path in paths if path.is_file()]
    if not resolved:
        raise FileNotFoundError("No prediction files were found")
    return list(dict.fromkeys(resolved))

def read_source_confidence(path: Optional[str | Path]) -> Dict[str, float]:
    if not path:
        return {}
    result: Dict[str, float] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"identifier", "source_confidence"}.issubset(set(reader.fieldnames or [])):
            raise ValueError("Source-confidence CSV must contain identifier and source_confidence")
        for row in reader:
            result[str(row["identifier"])] = float(np.clip(float(row["source_confidence"]), 0.0, 1.0))
    return result

def build_label_quality_report(
    train_fasta: str | Path,
    prediction_files: Sequence[str | Path],
    output_dir: str | Path,
    source_confidence_file: Optional[str | Path] = None,
) -> Dict[str, Any]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = read_fasta(train_fasta, True)
    identifier_counts = Counter(record.identifier for record in records)
    duplicate_identifiers = sorted(identifier for identifier, count in identifier_counts.items() if count > 1)
    if duplicate_identifiers:
        raise ValueError("Label-quality audit requires unique identifiers; duplicates: " + ", ".join(duplicate_identifiers[:20]))
    record_map = {record.identifier: record for record in records}
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for prediction_file in prediction_files:
        with Path(prediction_file).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                identifier = str(row.get("identifier", ""))
                if identifier not in record_map:
                    continue
                observed_hash = str(row.get("sequence_hash", "")).strip()
                expected_hash = sequence_hash(record_map[identifier].sequence)
                if observed_hash and observed_hash != expected_hash:
                    raise ValueError(f"Prediction sequence hash mismatch for {identifier}")
                probability_value = row.get("probability_calibrated", row.get("probability_raw", ""))
                if probability_value in (None, ""):
                    continue
                grouped[identifier].append({
                    "probability": float(probability_value),
                    "nearest_label": None if row.get("nearest_label") in (None, "") else int(float(row["nearest_label"])),
                    "nearest_similarity": None if row.get("nearest_similarity") in (None, "") else float(row["nearest_similarity"]),
                    "file": str(prediction_file),
                })
    missing = [identifier for identifier in record_map if identifier not in grouped]
    if missing:
        raise RuntimeError(f"OOF predictions are missing for {len(missing)} training records")
    source_confidence = read_source_confidence(source_confidence_file)
    mean_probabilities = {identifier: float(np.mean([row["probability"] for row in rows])) for identifier, rows in grouped.items()}
    class_thresholds = {}
    for class_index in (0, 1):
        class_values = []
        for identifier, record in record_map.items():
            if int(record.label) == class_index:
                p1 = mean_probabilities[identifier]
                class_values.append(p1 if class_index == 1 else 1.0 - p1)
        class_thresholds[class_index] = float(np.mean(class_values)) if class_values else 0.5
    rows_output: List[Dict[str, Any]] = []
    confident_joint = np.zeros((2, 2), dtype=np.int64)
    for identifier, record in record_map.items():
        entries = grouped[identifier]
        probabilities = np.asarray([entry["probability"] for entry in entries], dtype=np.float64)
        mean_p1 = float(probabilities.mean())
        standard_deviation = float(probabilities.std(ddof=0))
        label = int(record.label)
        p_label = mean_p1 if label == 1 else 1.0 - mean_p1
        predicted = int(mean_p1 >= 0.5)
        predicted_confidence = mean_p1 if predicted == 1 else 1.0 - mean_p1
        suspected = bool(predicted != label and predicted_confidence >= class_thresholds[predicted])
        if predicted_confidence >= class_thresholds[predicted]:
            confident_joint[label, predicted] += 1
        neighbor_weight = 0.0
        neighbor_agreement_sum = 0.0
        for entry in entries:
            if entry["nearest_label"] is None:
                continue
            similarity = max(0.0, float(entry["nearest_similarity"] or 0.0))
            neighbor_weight += max(similarity, 1e-3)
            neighbor_agreement_sum += max(similarity, 1e-3) * float(int(entry["nearest_label"]) == label)
        neighbor_agreement = neighbor_agreement_sum / neighbor_weight if neighbor_weight > 0 else 1.0
        stability = float(math.exp(-4.0 * standard_deviation))
        source_score = float(source_confidence.get(identifier, 1.0))
        components = np.clip(np.asarray([p_label, stability, neighbor_agreement, source_score]), 1e-6, 1.0)
        exponents = np.asarray([0.55, 0.20, 0.15, 0.10], dtype=np.float64)
        quality_score = float(np.exp(np.sum(exponents * np.log(components))))
        rows_output.append({
            "identifier": identifier,
            "label": label,
            "mean_probability": mean_p1,
            "soft_probability_1": mean_p1,
            "prediction_std": standard_deviation,
            "self_confidence": p_label,
            "seed_stability": stability,
            "neighbor_agreement": neighbor_agreement,
            "source_confidence": source_score,
            "quality_score": quality_score,
            "suspected_label_issue": int(suspected),
            "n_oof_predictions": len(entries),
        })
    rows_output.sort(key=lambda row: (row["quality_score"], row["identifier"]))
    csv_path = output / "label_quality_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_output[0].keys()))
        writer.writeheader()
        writer.writerows(rows_output)
    qualities = np.asarray([row["quality_score"] for row in rows_output], dtype=np.float64)
    issue_flags = np.asarray([row["suspected_label_issue"] for row in rows_output], dtype=np.int64)
    plt.figure(figsize=(7, 5))
    plt.hist(qualities, bins=30)
    plt.xlabel("Label-quality score")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output / "label_quality_distribution.png", dpi=180)
    plt.close()
    plt.figure(figsize=(7, 5))
    plt.scatter(
        [row["mean_probability"] for row in rows_output],
        qualities,
        s=18,
        alpha=0.7,
    )
    plt.xlabel("OOF probability of soluble class")
    plt.ylabel("Label-quality score")
    plt.tight_layout()
    plt.savefig(output / "label_quality_probability_scatter.png", dpi=180)
    plt.close()
    report = {
        "n_records": len(rows_output),
        "n_prediction_files": len(prediction_files),
        "class_self_confidence_thresholds": {str(key): value for key, value in class_thresholds.items()},
        "confident_joint_observed_by_confident_predicted": confident_joint.tolist(),
        "suspected_label_issue_count": int(issue_flags.sum()),
        "suspected_label_issue_fraction": float(issue_flags.mean()),
        "quality_mean": float(qualities.mean()),
        "quality_median": float(np.median(qualities)),
        "quality_quantiles": {str(value): float(np.quantile(qualities, value)) for value in (0.01, 0.05, 0.10, 0.25, 0.50)},
        "quality_csv": str(csv_path),
        "method": "out-of-fold self-confidence with seed stability, nearest-neighbor agreement, and optional source confidence; no labels are automatically changed",
    }
    atomic_json_dump(report, output / "label_quality_report.json")
    return report

def label_audit_command(args: argparse.Namespace) -> None:
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    configure_logging(Path(args.output_dir) / "label_audit.log", args.verbose)
    paths = expand_prediction_paths(args.prediction_files)
    report = build_label_quality_report(args.train_fasta, paths, args.output_dir, args.source_confidence_file)
    print(json.dumps(report, ensure_ascii=False, indent=2))

def oof_suite_command(args: argparse.Namespace) -> None:
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    configure_logging(root / "oof_suite.log", args.verbose)
    records = read_fasta(args.train_fasta, True)
    labels = np.asarray([int(record.label) for record in records], dtype=np.int64)
    splitter = StratifiedKFold(n_splits=args.oof_folds, shuffle=True, random_state=args.data_seed)
    fold_indices = list(splitter.split(np.zeros(len(records)), labels))
    seeds = [int(value) for value in str(args.oof_seeds).split(",") if value.strip()]
    folds_root = root / "fold_data"
    jobs: List[Dict[str, Any]] = []
    prediction_files: List[Path] = []
    for fold_index, (train_indices, holdout_indices) in enumerate(fold_indices):
        fold_train = [records[int(index)] for index in train_indices]
        fold_holdout = [records[int(index)] for index in holdout_indices]
        fold_train_path = folds_root / f"fold_{fold_index}_train.fasta"
        fold_holdout_path = folds_root / f"fold_{fold_index}_holdout.fasta"
        write_records_fasta(fold_train, fold_train_path)
        write_records_fasta(fold_holdout, fold_holdout_path)
        for seed in seeds:
            run_args = copy.deepcopy(args)
            run_args.command = "train"
            run_args.train_fasta = str(fold_train_path)
            run_args.test_fasta = str(fold_holdout_path)
            run_args.output_dir = str(root / "runs" / f"fold_{fold_index}" / f"seed_{seed}")
            run_args.seed = seed
            run_args.label_quality_file = None
            run_args.label_quality_mode = "original"
            run_args.label_exclude_fraction = 0.0
            run_args.label_noise_rate = 0.0
            run_args.filter_homology_leakage = False
            run_args.homology_audit_mode = "none"
            run_args.baseline_predictions = None
            run_args.bootstrap_samples = min(int(run_args.bootstrap_samples), 100)
            run_args.comparison_permutations = min(int(run_args.comparison_permutations), 200)
            run_directory = Path(run_args.output_dir)
            prediction_file = run_directory / "predictions" / "test_predictions.csv"
            jobs.append({
                "name": f"oof-fold={fold_index}:seed={seed}",
                "command": train_namespace_command(run_args),
                "log": run_directory / "oof_child_process.log",
                "expected": prediction_file,
                "environment": {
                    "MPLCONFIGDIR": str(run_directory / ".matplotlib"),
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "ESMC_SOLR_CPU_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                },
            })
            prediction_files.append(prediction_file)
    execute_isolated_jobs(jobs, root / "run_oof_jobs.sh")
    report = build_label_quality_report(
        args.train_fasta,
        prediction_files,
        root / "label_quality",
        args.source_confidence_file,
    )
    manifest = {
        "folds": args.oof_folds,
        "seeds": seeds,
        "prediction_files": [str(path) for path in prediction_files],
        "label_quality": report,
        "job_script": str(root / "run_oof_jobs.sh"),
    }
    atomic_json_dump(manifest, root / "oof_suite_manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

def noise_suite_command(args: argparse.Namespace) -> None:
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    configure_logging(root / "noise_suite.log", args.verbose)
    rates = [float(value) for value in str(args.noise_rates).split(",") if value.strip()]
    modes = [value.strip() for value in str(args.noise_modes).split(",") if value.strip()]
    seeds = [int(value) for value in str(args.noise_seeds).split(",") if value.strip()]
    jobs: List[Dict[str, Any]] = []
    metadata: List[Dict[str, Any]] = []
    for mode in modes:
        for rate in rates:
            for seed in seeds:
                run_args = copy.deepcopy(args)
                run_args.command = "train"
                run_args.output_dir = str(root / "runs" / mode / f"rate_{rate:.3f}" / f"seed_{seed}")
                run_args.seed = seed
                run_args.label_noise_rate = rate
                run_args.label_noise_mode = mode
                run_args.baseline_predictions = None
                run_directory = Path(run_args.output_dir)
                result_path = run_directory / "final_results.json"
                jobs.append({
                    "name": f"noise={mode}:rate={rate}:seed={seed}",
                    "command": train_namespace_command(run_args),
                    "log": run_directory / "noise_child_process.log",
                    "expected": result_path,
                    "environment": {
                        "MPLCONFIGDIR": str(run_directory / ".matplotlib"),
                        "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "NUMEXPR_NUM_THREADS": "1",
                        "ESMC_SOLR_CPU_THREADS": "1",
                        "TOKENIZERS_PARALLELISM": "false",
                    },
                })
                metadata.append({"mode": mode, "rate": rate, "seed": seed, "result_path": result_path, "output_dir": run_args.output_dir})
    execute_isolated_jobs(jobs, root / "run_noise_jobs.sh")
    rows: List[Dict[str, Any]] = []
    for item in metadata:
        result = json.loads(item["result_path"].read_text(encoding="utf-8"))
        metrics = result["metrics"]["test"]
        rows.append({
            "mode": item["mode"],
            "rate": item["rate"],
            "seed": item["seed"],
            "auroc": metrics["auroc"],
            "auprc": metrics["auprc"],
            "mcc": metrics["mcc"],
            "accuracy": metrics["accuracy"],
            "ece": metrics["ece"],
            "output_dir": item["output_dir"],
        })
    table_path = root / "noise_robustness_results.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for metric in ("auroc", "mcc", "ece"):
        plt.figure(figsize=(7, 5))
        for mode in modes:
            means = []
            for rate in rates:
                values = [float(row[metric]) for row in rows if row["mode"] == mode and math.isclose(float(row["rate"]), rate)]
                means.append(float(np.mean(values)))
            plt.plot(rates, means, marker="o", label=mode)
        plt.xlabel("Injected label-noise rate")
        plt.ylabel(metric.upper())
        plt.legend()
        plt.tight_layout()
        plt.savefig(root / f"noise_robustness_{metric}.png", dpi=180)
        plt.close()
    summary = {
        "rates": rates,
        "modes": modes,
        "seeds": seeds,
        "results_csv": str(table_path),
        "n_runs": len(rows),
        "job_script": str(root / "run_noise_jobs.sh"),
    }
    atomic_json_dump(summary, root / "noise_suite_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

def audit_command(args: argparse.Namespace) -> None:
    configure_logging(None, args.verbose)
    splits: Dict[str, Sequence[ProteinRecord]] = {
        "train": stratified_limit(read_fasta(args.train_fasta, True), args.limit_train, 1),
        "validation": stratified_limit(read_fasta(args.val_fasta, True), args.limit_val, 2),
        "test": stratified_limit(read_fasta(args.test_fasta, True), args.limit_test, 3),
    }
    if args.external_fasta:
        splits["external"] = stratified_limit(read_fasta(args.external_fasta, True), args.limit_external, 4)
    report = audit_splits(splits)
    report["source_files"] = {name: {"path": str(Path(path).resolve()), "sha256": sha256_file(Path(path))} for name, path in {
        "train": args.train_fasta,
        "validation": args.val_fasta,
        "test": args.test_fasta,
        **({"external": args.external_fasta} if args.external_fasta else {}),
    }.items()}
    output_path = Path(args.output).resolve() if args.output else Path("dataset_audit.json").resolve()
    audit_paths = make_run_paths(output_path.parent / f"{output_path.stem}_artifacts")
    references = {name: records for name, records in splits.items() if name != "train"}
    homology_report, matched_train = audit_train_holdout_homology(
        args.homology_audit_mode,
        splits["train"],
        references,
        audit_paths,
        args.homology_min_identity,
        args.homology_min_coverage,
        args.homology_kmer_size,
        args.homology_sketch_size,
        args.homology_max_candidates,
    )
    report["homology_audit"] = homology_report
    report["homologous_train_indices_count"] = len(matched_train)
    atomic_json_dump(report, output_path)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

def read_prediction_table(path: str | Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            identifier = row["identifier"]
            if identifier in rows:
                raise ValueError(f"Duplicate identifier in {path}: {identifier}")
            if row.get("label", "") in {"", None}:
                raise ValueError(f"Prediction file has no labels: {path}")
            rows[identifier] = {
                "label": int(float(row["label"])),
                "probability": float(row["probability_calibrated"]),
                "prediction": int(float(row["prediction"])),
                "threshold": float(row.get("threshold", 0.5)),
            }
    if not rows:
        raise ValueError(f"Prediction file is empty: {path}")
    return rows


def compute_midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    n = len(values)
    midranks = np.zeros(n, dtype=np.float64)
    index = 0
    while index < n:
        end = index + 1
        while end < n and sorted_values[end] == sorted_values[index]:
            end += 1
        midranks[index:end] = 0.5 * (index + end - 1) + 1.0
        index = end
    result = np.empty(n, dtype=np.float64)
    result[order] = midranks
    return result


def fast_delong(predictions_sorted_transposed: np.ndarray, positive_count: int) -> Tuple[np.ndarray, np.ndarray]:
    classifiers, total = predictions_sorted_transposed.shape
    negative_count = total - positive_count
    positive = predictions_sorted_transposed[:, :positive_count]
    negative = predictions_sorted_transposed[:, positive_count:]
    tx = np.empty((classifiers, positive_count), dtype=np.float64)
    ty = np.empty((classifiers, negative_count), dtype=np.float64)
    tz = np.empty((classifiers, total), dtype=np.float64)
    for classifier in range(classifiers):
        tx[classifier] = compute_midrank(positive[classifier])
        ty[classifier] = compute_midrank(negative[classifier])
        tz[classifier] = compute_midrank(predictions_sorted_transposed[classifier])
    aucs = tz[:, :positive_count].sum(axis=1) / (positive_count * negative_count) - (positive_count + 1.0) / (2.0 * negative_count)
    v01 = (tz[:, :positive_count] - tx) / negative_count
    v10 = 1.0 - (tz[:, positive_count:] - ty) / positive_count
    covariance = np.cov(v01) / positive_count + np.cov(v10) / negative_count
    return aucs, np.atleast_2d(covariance)


def delong_test(labels: np.ndarray, probability_a: np.ndarray, probability_b: np.ndarray) -> Dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels)) != 2:
        return {"difference": None, "z": None, "p_value": None}
    order = np.argsort(-labels, kind="mergesort")
    positive_count = int(labels.sum())
    predictions = np.vstack((probability_a, probability_b))[:, order]
    aucs, covariance = fast_delong(predictions, positive_count)
    contrast = np.asarray([[1.0, -1.0]])
    variance = float((contrast @ covariance @ contrast.T).item())
    difference = float(aucs[0] - aucs[1])
    if variance <= 0 or not np.isfinite(variance):
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "difference": difference, "z": None, "p_value": None}
    z_value = difference / math.sqrt(variance)
    p_value = float(2.0 * norm.sf(abs(z_value)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "difference": difference, "z": float(z_value), "p_value": p_value}


def paired_metric_value(name: str, labels: np.ndarray, probabilities: np.ndarray, predictions: np.ndarray, bins: int = 15) -> float:
    if name == "auroc":
        return float(roc_auc_score(labels, probabilities))
    if name == "auprc":
        return float(average_precision_score(labels, probabilities))
    if name == "accuracy":
        return float(accuracy_score(labels, predictions))
    if name == "f1":
        return float(f1_score(labels, predictions, zero_division=0))
    if name == "mcc":
        return float(matthews_corrcoef(labels, predictions))
    if name == "brier":
        return float(brier_score_loss(labels, probabilities))
    if name == "nll":
        return float(log_loss(labels, np.column_stack((1.0 - probabilities, probabilities)), labels=[0, 1]))
    if name == "ece":
        return expected_calibration_error(labels, probabilities, bins=bins)
    raise ValueError(name)


def prediction_metric_values(labels: np.ndarray, probabilities: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
    return {
        name: paired_metric_value(name, labels, probabilities, predictions)
        for name in ("auroc", "auprc", "accuracy", "f1", "mcc", "brier", "nll", "ece")
    }


def paired_bootstrap_difference(
    labels: np.ndarray,
    probability_a: np.ndarray,
    prediction_a: np.ndarray,
    probability_b: np.ndarray,
    prediction_b: np.ndarray,
    metric: str,
    samples: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    class_indices = {label: np.flatnonzero(labels == label) for label in (0, 1)}
    observed = paired_metric_value(metric, labels, probability_a, prediction_a) - paired_metric_value(metric, labels, probability_b, prediction_b)
    values = []
    for _ in range(samples):
        indices = np.concatenate([rng.choice(index, len(index), replace=True) for index in class_indices.values()])
        rng.shuffle(indices)
        values.append(
            paired_metric_value(metric, labels[indices], probability_a[indices], prediction_a[indices])
            - paired_metric_value(metric, labels[indices], probability_b[indices], prediction_b[indices])
        )
    return {
        "difference_a_minus_b": float(observed),
        "bootstrap_95pct": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
    }


def paired_permutation_test(
    labels: np.ndarray,
    probability_a: np.ndarray,
    prediction_a: np.ndarray,
    probability_b: np.ndarray,
    prediction_b: np.ndarray,
    metric: str,
    permutations: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    observed = paired_metric_value(metric, labels, probability_a, prediction_a) - paired_metric_value(metric, labels, probability_b, prediction_b)
    extreme = 0
    for _ in range(permutations):
        swap = rng.random(len(labels)) < 0.5
        permuted_probability_a = np.where(swap, probability_b, probability_a)
        permuted_probability_b = np.where(swap, probability_a, probability_b)
        permuted_prediction_a = np.where(swap, prediction_b, prediction_a)
        permuted_prediction_b = np.where(swap, prediction_a, prediction_b)
        difference = paired_metric_value(metric, labels, permuted_probability_a, permuted_prediction_a) - paired_metric_value(metric, labels, permuted_probability_b, permuted_prediction_b)
        if abs(difference) >= abs(observed) - 1e-15:
            extreme += 1
    return float((extreme + 1) / (permutations + 1))


def holm_adjust(p_values: Mapping[str, Optional[float]]) -> Dict[str, Optional[float]]:
    valid = sorted((name, float(value)) for name, value in p_values.items() if value is not None and np.isfinite(value))
    adjusted: Dict[str, Optional[float]] = {name: None for name in p_values}
    running = 0.0
    total = len(valid)
    for rank, (name, value) in enumerate(valid):
        candidate = min(1.0, (total - rank) * value)
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def compare_prediction_files(
    file_a: str | Path,
    file_b: str | Path,
    output: Optional[str | Path],
    permutations: int,
    seed: int,
) -> Dict[str, Any]:
    table_a = read_prediction_table(file_a)
    table_b = read_prediction_table(file_b)
    common = sorted(set(table_a).intersection(table_b))
    if len(common) != len(table_a) or len(common) != len(table_b):
        raise ValueError("Prediction files must contain exactly the same identifiers")
    labels = np.asarray([table_a[identifier]["label"] for identifier in common], dtype=np.int64)
    labels_b = np.asarray([table_b[identifier]["label"] for identifier in common], dtype=np.int64)
    if not np.array_equal(labels, labels_b):
        raise ValueError("Prediction files contain inconsistent labels")
    probability_a = np.asarray([table_a[identifier]["probability"] for identifier in common], dtype=np.float64)
    probability_b = np.asarray([table_b[identifier]["probability"] for identifier in common], dtype=np.float64)
    prediction_a = np.asarray([table_a[identifier]["prediction"] for identifier in common], dtype=np.int64)
    prediction_b = np.asarray([table_b[identifier]["prediction"] for identifier in common], dtype=np.int64)
    threshold_values_a = sorted({float(table_a[identifier]["threshold"]) for identifier in common})
    threshold_values_b = sorted({float(table_b[identifier]["threshold"]) for identifier in common})
    common_prediction_a = (probability_a >= 0.5).astype(np.int64)
    common_prediction_b = (probability_b >= 0.5).astype(np.int64)
    metrics = ("auroc", "auprc", "accuracy", "f1", "mcc", "brier", "nll", "ece")
    comparisons: Dict[str, Any] = {}
    p_values: Dict[str, Optional[float]] = {}
    for index, metric in enumerate(metrics):
        report = paired_bootstrap_difference(labels, probability_a, prediction_a, probability_b, prediction_b, metric, max(200, permutations), seed + index * 17)
        p_value = paired_permutation_test(labels, probability_a, prediction_a, probability_b, prediction_b, metric, permutations, seed + index * 101)
        report["permutation_p_value"] = p_value
        comparisons[metric] = report
        p_values[metric] = p_value
    correct_a = prediction_a == labels
    correct_b = prediction_b == labels
    discordant_a = int(np.sum(correct_a & ~correct_b))
    discordant_b = int(np.sum(~correct_a & correct_b))
    mcnemar_p = float(binomtest(discordant_a, discordant_a + discordant_b, 0.5).pvalue) if discordant_a + discordant_b else 1.0
    delong = delong_test(labels, probability_a, probability_b)
    p_values["mcnemar_accuracy"] = mcnemar_p
    p_values["delong_auroc"] = delong.get("p_value")
    adjusted = holm_adjust(p_values)
    common_correct_a = common_prediction_a == labels
    common_correct_b = common_prediction_b == labels
    common_discordant_a = int(np.sum(common_correct_a & ~common_correct_b))
    common_discordant_b = int(np.sum(~common_correct_a & common_correct_b))
    common_mcnemar_p = float(binomtest(common_discordant_a, common_discordant_a + common_discordant_b, 0.5).pvalue) if common_discordant_a + common_discordant_b else 1.0
    report = {
        "file_a": str(Path(file_a).resolve()),
        "file_b": str(Path(file_b).resolve()),
        "n": len(common),
        "metrics": comparisons,
        "decision_protocols": {
            "stored_operating_thresholds": {
                "thresholds_a": threshold_values_a,
                "thresholds_b": threshold_values_b,
                "metrics_a": prediction_metric_values(labels, probability_a, prediction_a),
                "metrics_b": prediction_metric_values(labels, probability_b, prediction_b),
            },
            "common_threshold_0_5": {
                "metrics_a": prediction_metric_values(labels, probability_a, common_prediction_a),
                "metrics_b": prediction_metric_values(labels, probability_b, common_prediction_b),
                "mcnemar": {
                    "a_correct_b_wrong": common_discordant_a,
                    "a_wrong_b_correct": common_discordant_b,
                    "p_value": common_mcnemar_p,
                },
            },
        },
        "mcnemar": {"a_correct_b_wrong": discordant_a, "a_wrong_b_correct": discordant_b, "p_value": mcnemar_p},
        "delong": delong,
        "holm_adjusted_p_values": adjusted,
        "permutations": permutations,
    }
    if output:
        atomic_json_dump(report, Path(output))
    return report


def compare_command(args: argparse.Namespace) -> None:
    configure_logging(None, args.verbose)
    report = compare_prediction_files(args.file_a, args.file_b, args.output, args.permutations, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def apply_ablation(args: argparse.Namespace, name: str) -> argparse.Namespace:
    updated = copy.deepcopy(args)
    def minimal_architecture() -> None:
        updated.disable_layer_mixer = True
        updated.disable_conditional_router = True
        updated.mix_last_n = 1
        updated.disable_sparse_bottleneck = True
        updated.disable_residual_bottleneck = True
        updated.disable_segment_tokenizer = True
        updated.disable_film = True
        updated.disable_prototypes = True
        updated.disable_retrieval = True
    if name == "full":
        return updated
    if name == "minimal_baseline":
        minimal_architecture()
    elif name == "no_conditional_router":
        updated.disable_conditional_router = True
    elif name == "no_sparse":
        updated.disable_sparse_bottleneck = True
    elif name == "no_multiscale":
        updated.segment_scales = str(updated.segment_kernel)
    elif name == "no_uncertainty_weighting":
        updated.uncertainty_temperature = 0.0
        updated.minimum_segment_confidence = 1.0
    elif name == "fixed_loss":
        updated.disable_adaptive_loss_weighting = True
    elif name == "adaptive_loss":
        updated.disable_adaptive_loss_weighting = False
    elif name == "vu_prior_features":
        updated.global_feature_mode = "vu_prior"
    elif name == "v5_train_standardized_features":
        updated.global_feature_mode = "v5_train_standardized"
    elif name == "simplified_audit":
        updated.disable_layer_mixer = True
        updated.disable_conditional_router = True
        updated.mix_last_n = 1
        updated.segment_scales = "15,31"
        updated.disable_retrieval = True
    elif name == "last_layer_only":
        updated.disable_layer_mixer = True
        updated.disable_conditional_router = True
        updated.mix_last_n = 1
    elif name == "frozen_backbone":
        updated.disable_lora = True
        updated.freeze_layer_norms = True
    elif name == "no_film":
        updated.disable_film = True
    elif name == "no_prototypes":
        updated.disable_prototypes = True
    elif name == "no_retrieval":
        updated.disable_retrieval = True
    elif name.startswith("add_") or name.startswith("interaction_"):
        minimal_architecture()
        enabled = set(name.replace("interaction_", "").replace("add_", "").split("_and_"))
        if "router" in enabled:
            updated.disable_layer_mixer = False
            updated.disable_conditional_router = False
            updated.mix_last_n = max(3, int(updated.mix_last_n))
        if "sparse" in enabled:
            updated.disable_sparse_bottleneck = False
            updated.disable_residual_bottleneck = False
        if "multiscale" in enabled:
            updated.disable_segment_tokenizer = False
            updated.segment_scales = "15,31"
        if "film" in enabled:
            updated.disable_film = False
        if "prototypes" in enabled:
            updated.disable_prototypes = False
        if "retrieval" in enabled:
            updated.disable_retrieval = False
    else:
        raise ValueError(f"Unknown experiment variant: {name}")
    return updated


def exact_sign_flip_pvalue(differences: np.ndarray, seed: int, samples: int = 20000) -> float:
    differences = np.asarray(differences, dtype=np.float64)
    differences = differences[np.isfinite(differences)]
    if len(differences) == 0:
        return 1.0
    observed = abs(float(differences.mean()))
    if len(differences) <= 18:
        values = []
        for mask in range(1 << len(differences)):
            signs = np.asarray([1.0 if mask & (1 << index) else -1.0 for index in range(len(differences))])
            values.append(abs(float(np.mean(signs * differences))))
        return float(np.mean(np.asarray(values) >= observed - 1e-15))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(samples):
        signs = rng.choice((-1.0, 1.0), size=len(differences))
        if abs(float(np.mean(signs * differences))) >= observed - 1e-15:
            extreme += 1
    return float((extreme + 1) / (samples + 1))


def mean_confidence_interval(values: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1:
        value = float(values[0]) if len(values) else float("nan")
        return value, value
    mean = float(values.mean())
    standard_error = float(values.std(ddof=1) / math.sqrt(len(values)))
    critical = float(student_t.ppf(0.5 + confidence / 2.0, df=len(values) - 1))
    return mean - critical * standard_error, mean + critical * standard_error


def train_namespace_command(arguments: argparse.Namespace) -> List[str]:
    command = [sys.executable, str(Path(__file__).resolve()), "train"]
    ignored = {
        "command", "seeds", "variants", "profiles", "verbose", "show_warnings",
        "noninferiority_auroc", "noninferiority_mcc", "noninferiority_brier", "noninferiority_ece",
    }
    boolean_optional = {
    "trust_remote_code",
    "deterministic",
    "generate_plots",
    }

    boolean_flag_pairs = {
        "disable_conditional_router": (
            "--disable_conditional_router",
            "--enable_conditional_router",
        ),
        "disable_adaptive_loss_weighting": (
            "--disable_adaptive_loss_weighting",
            "--enable_adaptive_loss_weighting",
        ),
        "freeze_layer_norms": (
            "--freeze_layer_norms",
            "--train_layer_norms",
        ),
        "disable_gradient_checkpointing": (
            "--disable_gradient_checkpointing",
            "--enable_gradient_checkpointing",
        ),
    }

    for key, value in vars(arguments).items():
        if key in ignored or value is None:
            continue

        option = f"--{key}"

        if key in boolean_flag_pairs:
            true_flag, false_flag = boolean_flag_pairs[key]
            command.append(true_flag if bool(value) else false_flag)

        elif key in boolean_optional:
            command.append(option if bool(value) else f"--no-{key}")

        elif isinstance(value, bool):
            if value:
                command.append(option)

        else:
            command.extend((option, str(value)))
    return command


def execute_isolated_jobs(jobs: Sequence[Mapping[str, Any]], script_path: Path) -> None:
    script_path.parent.mkdir(parents=True, exist_ok=True)
    reproducibility_lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    failures: List[Dict[str, Any]] = []
    for job in jobs:
        command = [str(value) for value in job["command"]]
        log_path = Path(job["log"]).resolve()
        expected = Path(job["expected"]).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if expected.exists():
            reproducibility_lines.append(f"# SKIPPED existing completed output: {shlex.quote(str(expected))}")
            continue
        environment = dict(os.environ)
        environment.update({str(key): str(value) for key, value in dict(job.get("environment", {})).items()})
        environment.setdefault("PYTHONUNBUFFERED", "1")
        environment.setdefault("ESMC_SOLR_ISOLATED_CHILD", "1")
        assignments = " ".join(
            f"{key}={shlex.quote(str(value))}"
            for key, value in sorted(dict(job.get("environment", {})).items())
        )
        prefix = f"PYTHONUNBUFFERED=1 {assignments} " if assignments else "PYTHONUNBUFFERED=1 "
        command_line = f"{prefix}{shlex.join(command)} > {shlex.quote(str(log_path))} 2>&1"
        reproducibility_lines.extend([
            f"mkdir -p {shlex.quote(str(log_path.parent))}",
            command_line,
        ])
        with log_path.open("wb") as log_handle:
            completed = subprocess.run(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=environment,
                check=False,
                close_fds=True,
                start_new_session=True,
            )
        if completed.returncode != 0 or not expected.exists():
            failures.append({
                "name": job.get("name"),
                "returncode": int(completed.returncode),
                "log": str(log_path),
                "expected": str(expected),
            })
            break
    script_path.write_text("\n".join(reproducibility_lines) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError(f"Isolated job failed: {failures}")
    missing = [str(job["expected"]) for job in jobs if not Path(job["expected"]).exists()]
    if missing:
        raise RuntimeError("Isolated jobs completed without required outputs: " + ", ".join(missing))

def write_records_fasta(records: Sequence[ProteinRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for record in records:
        lines.append(f">{record.header}")
        for start in range(0, len(record.sequence), 80):
            lines.append(record.sequence[start:start + 80])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_suite_shared_data(args: argparse.Namespace, root: Path) -> Dict[str, Optional[str]]:
    shared_paths = make_run_paths(root / "shared_data")
    if bool(getattr(args, "merge_and_resplit", False)):
        train_records, validation_records, test_records, data_protocol = prepare_merged_resplit(args, shared_paths)
    else:
        train_records = read_fasta(args.train_fasta, True)
        validation_records = read_fasta(args.val_fasta, True)
        test_records = read_fasta(args.test_fasta, True)
        data_protocol = {
            "protocol": "preserve_original_benchmark_splits_for_all_suite_jobs",
            "merge_and_resplit": False,
            "test_set_modified": False,
        }
    train_records = stratified_limit(train_records, args.limit_train, args.data_seed)
    validation_records = stratified_limit(validation_records, args.limit_val, args.data_seed + 1)
    test_records = stratified_limit(test_records, args.limit_test, args.data_seed + 2)
    external_records = stratified_limit(read_fasta(args.external_fasta, True), args.limit_external, args.data_seed + 3) if args.external_fasta else []
    splits: Dict[str, Sequence[ProteinRecord]] = {"train": train_records, "validation": validation_records, "test": test_records}
    if external_records:
        splits["external"] = external_records
    audit = audit_splits(splits)
    overlap_pairs = {key: value for key, value in audit["exact_overlap"].items() if int(value["count"]) > 0}
    if overlap_pairs:
        message = "Prepared suite splits contain exact overlap: " + ", ".join(
            f"{key}={value['count']}" for key, value in overlap_pairs.items()
        )
        if bool(getattr(args, "strict_overlap_audit", False)):
            raise RuntimeError(message)
        LOGGER.warning("%s. Preserving benchmark membership.", message)
    audit["data_protocol"] = data_protocol
    audit["overlap_policy"] = "error" if bool(getattr(args, "strict_overlap_audit", False)) else "warn_and_preserve_original_split"
    atomic_json_dump(audit, shared_paths.tables / "suite_shared_dataset_audit.json")
    train_path = shared_paths.artifacts / "train_prepared.fasta"
    validation_path = shared_paths.artifacts / "validation_prepared.fasta"
    test_path = shared_paths.artifacts / "test_prepared.fasta"
    write_records_fasta(train_records, train_path)
    write_records_fasta(validation_records, validation_path)
    write_records_fasta(test_records, test_path)
    external_path: Optional[Path] = None
    if external_records:
        external_path = shared_paths.artifacts / "external_prepared.fasta"
        write_records_fasta(external_records, external_path)
    return {
        "train_fasta": str(train_path),
        "val_fasta": str(validation_path),
        "test_fasta": str(test_path),
        "external_fasta": str(external_path) if external_path else None,
        "audit": str(shared_paths.tables / "suite_shared_dataset_audit.json"),
    }


def suite_command(args: argparse.Namespace) -> None:
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    configure_logging(root / "suite.log", args.verbose)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    variants = [value.strip() for value in args.variants.split(",") if value.strip()]
    for required in ("full", "minimal_baseline"):
        if required not in variants:
            variants.insert(0 if required == "full" else 1, required)
    shared_data = prepare_suite_shared_data(args, root)
    jobs: List[Dict[str, Any]] = []
    metadata: List[Dict[str, Any]] = []
    for variant in variants:
        for seed in seeds:
            run_args = apply_ablation(args, variant)
            run_args.command = "train"
            run_args._prepared_split = True
            run_args.seed = seed
            run_args.output_dir = str(root / variant / f"seed_{seed}")
            run_args.baseline_predictions = None
            run_args.train_fasta = shared_data["train_fasta"]
            run_args.val_fasta = shared_data["val_fasta"]
            run_args.test_fasta = shared_data["test_fasta"]
            run_args.external_fasta = shared_data["external_fasta"]
            run_args.limit_train = run_args.limit_val = run_args.limit_test = run_args.limit_external = 0
            run_directory = Path(run_args.output_dir)
            result_path = run_directory / "final_results.json"
            jobs.append({
                "name": f"{variant}:seed={seed}",
                "command": train_namespace_command(run_args),
                "log": run_directory / "suite_child.log",
                "expected": result_path,
                "environment": {
                    "MPLCONFIGDIR": str(run_directory / ".matplotlib"),
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "FAISS_NUM_THREADS": "1",
                    "ESMC_SOLR_CPU_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
                },
            })
            metadata.append({"variant": variant, "seed": seed, "run_directory": run_directory, "result_path": result_path})
    execute_isolated_jobs(jobs, root / "run_suite_jobs.sh")
    rows: List[Dict[str, Any]] = []
    by_variant_seed: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for item in metadata:
        result = json.loads(item["result_path"].read_text(encoding="utf-8"))
        test = result["metrics"]["test"]
        row = {
            "variant": item["variant"], "seed": item["seed"],
            "auroc": test["auroc"], "auprc": test["auprc"], "accuracy": test["accuracy"],
            "f1": test["f1"], "mcc": test["mcc"], "brier": test["brier"], "nll": test["nll"], "ece": test["ece"],
            "aurc": result["selective_prediction"]["test"]["aurc"],
            "conformal_coverage": result["conformal_evaluation"]["test"]["marginal_coverage"],
            "risk_control_coverage": result["risk_control"]["test"]["coverage"],
            "risk_control_risk": result["risk_control"]["test"]["empirical_risk"],
            "trainable_parameters": result["parameter_report"]["trainable"],
            "total_parameters": result["parameter_report"]["total"],
            "elapsed_seconds": result["elapsed_training_and_evaluation_seconds"],
            "prediction_file": str(item["run_directory"] / "predictions" / "test_predictions.csv"),
            "run_directory": str(item["run_directory"]),
        }
        rows.append(row)
        by_variant_seed[(item["variant"], item["seed"])] = row
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    with (tables / "suite_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    metric_names = ("auroc", "auprc", "accuracy", "f1", "mcc", "brier", "nll", "ece", "aurc")
    aggregate: List[Dict[str, Any]] = []
    for variant in variants:
        selected = [row for row in rows if row["variant"] == variant]
        output: Dict[str, Any] = {"variant": variant, "n_seeds": len(selected)}
        for metric in metric_names:
            values = np.asarray([row[metric] for row in selected if row[metric] is not None], dtype=np.float64)
            if len(values):
                lower, upper = mean_confidence_interval(values)
                output[f"{metric}_mean"] = float(values.mean())
                output[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                output[f"{metric}_ci95"] = [lower, upper]
        output["trainable_parameters_mean"] = float(np.mean([row["trainable_parameters"] for row in selected]))
        output["elapsed_seconds_mean"] = float(np.mean([row["elapsed_seconds"] for row in selected]))
        aggregate.append(output)
    reference_map: Dict[str, str] = {}
    for variant in variants:
        if variant.startswith("no_") or variant in {"fixed_loss", "last_layer_only", "frozen_backbone"}:
            reference_map[variant] = "full"
        elif variant.startswith("add_"):
            reference_map[variant] = "minimal_baseline"
    sample_reports: List[Dict[str, Any]] = []
    seed_effects: List[Dict[str, Any]] = []
    global_p_values: Dict[str, Optional[float]] = {}
    for variant, reference in reference_map.items():
        common_seeds = [seed for seed in seeds if (variant, seed) in by_variant_seed and (reference, seed) in by_variant_seed]
        for seed in common_seeds:
            if reference == "full":
                file_a = by_variant_seed[(reference, seed)]["prediction_file"]
                file_b = by_variant_seed[(variant, seed)]["prediction_file"]
                direction = "reference_minus_variant"
            else:
                file_a = by_variant_seed[(variant, seed)]["prediction_file"]
                file_b = by_variant_seed[(reference, seed)]["prediction_file"]
                direction = "variant_minus_reference"
            report_path = root / "comparisons" / variant / f"seed_{seed}.json"
            report = compare_prediction_files(file_a, file_b, report_path, args.comparison_permutations, args.seed + seed)
            sample_reports.append({"variant": variant, "reference": reference, "seed": seed, "direction": direction, "report": str(report_path)})
            for metric, metric_report in report["metrics"].items():
                global_p_values[f"{variant}:{seed}:{metric}"] = metric_report.get("permutation_p_value")
        for metric in metric_names:
            differences = []
            for seed in common_seeds:
                if reference == "full":
                    differences.append(by_variant_seed[(reference, seed)][metric] - by_variant_seed[(variant, seed)][metric])
                else:
                    differences.append(by_variant_seed[(variant, seed)][metric] - by_variant_seed[(reference, seed)][metric])
            values = np.asarray(differences, dtype=np.float64)
            if metric in {"brier", "nll", "ece", "aurc"}:
                values = -values
            lower, upper = mean_confidence_interval(values)
            p_value = exact_sign_flip_pvalue(values, args.seed + len(seed_effects) * 37)
            global_p_values[f"seed:{variant}:{metric}"] = p_value
            seed_effects.append({
                "variant": variant, "reference": reference, "metric": metric, "n_seeds": len(values),
                "benefit_mean": float(values.mean()) if len(values) else None,
                "benefit_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "benefit_ci95": [lower, upper], "wins": int(np.sum(values > 0)),
                "sign_flip_p_value": p_value,
            })
    interaction_specs = {
        "interaction_film_and_prototypes": ("add_film", "add_prototypes"),
        "interaction_multiscale_and_prototypes": ("add_multiscale", "add_prototypes"),
        "interaction_sparse_and_multiscale": ("add_sparse", "add_multiscale"),
    }
    interaction_effects: List[Dict[str, Any]] = []
    for interaction, (left, right) in interaction_specs.items():
        if interaction not in variants or left not in variants or right not in variants:
            continue
        common_seeds = [seed for seed in seeds if all((name, seed) in by_variant_seed for name in (interaction, left, right, "minimal_baseline"))]
        for metric in metric_names:
            values = np.asarray([
                by_variant_seed[(interaction, seed)][metric] - by_variant_seed[(left, seed)][metric]
                - by_variant_seed[(right, seed)][metric] + by_variant_seed[("minimal_baseline", seed)][metric]
                for seed in common_seeds
            ], dtype=np.float64)
            if metric in {"brier", "nll", "ece", "aurc"}:
                values = -values
            lower, upper = mean_confidence_interval(values)
            p_value = exact_sign_flip_pvalue(values, args.seed + len(interaction_effects) * 41)
            global_p_values[f"interaction:{interaction}:{metric}"] = p_value
            interaction_effects.append({
                "interaction": interaction, "metric": metric, "n_seeds": len(values),
                "synergy_mean": float(values.mean()) if len(values) else None,
                "synergy_ci95": [lower, upper], "sign_flip_p_value": p_value,
            })
    adjusted = holm_adjust(global_p_values)
    for row in seed_effects:
        row["holm_adjusted_p_value"] = adjusted.get(f"seed:{row['variant']}:{row['metric']}")
    for row in interaction_effects:
        row["holm_adjusted_p_value"] = adjusted.get(f"interaction:{row['interaction']}:{row['metric']}")
    attribution = {
        "necessity_and_sufficiency": seed_effects,
        "interactions": interaction_effects,
        "sample_level_comparisons": sample_reports,
        "multiple_testing": "Holm correction across seed-level and sample-level tests",
        "global_holm_adjusted_p_values": adjusted,
    }
    atomic_json_dump({"runs": rows, "aggregate": aggregate, "attribution": attribution, "shared_dataset_audit": shared_data["audit"]}, root / "suite_results.json")
    atomic_json_dump(attribution, tables / "component_attribution.json")
    print(json.dumps({"output_directory": str(root), "runs": len(rows), "variants": variants}, ensure_ascii=False, indent=2))


def adapter_and_windowing_regression_test() -> Dict[str, Any]:
    class RegressionBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.layernorm_qkv = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 48))
            self.out_proj = nn.Linear(16, 16)
            self.ffn = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16))

    class RegressionBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([RegressionBlock(), RegressionBlock()])
            self.final_norm = nn.LayerNorm(16)

    cfg = ModelConfig(
        backbone="tiny",
        lora_target="attention_mlp",
        lora_rank_min=2,
        lora_rank_max=4,
        train_layer_norms=True,
    )
    backbone = RegressionBackbone()
    report = configure_backbone_adapters(backbone, cfg)
    base_violations = [
        name for name, parameter in backbone.named_parameters()
        if ".base." in name and parameter.requires_grad
    ]
    invalid_trainable = [
        name for name, parameter in backbone.named_parameters()
        if parameter.requires_grad
        and "lora_A" not in name
        and "lora_B" not in name
        and not any(
            parameter is direct_parameter
            for module in backbone.modules()
            if is_normalization_module(module)
            for direct_parameter in module.parameters(recurse=False)
        )
    ]
    if base_violations or invalid_trainable:
        raise RuntimeError(f"Adapter regression failed: base={base_violations}, invalid={invalid_trainable}")
    sequence = "ACDEFGHIKLMNPQRSTVWY" * 140
    windows = full_coverage_windows(sequence, 1000, 128)
    if len(windows) < 2 or any(len(window) > 1000 for window in windows):
        raise RuntimeError("Long-sequence windowing regression failed")
    return {
        "adapter_report": report,
        "base_weight_violations": base_violations,
        "invalid_trainable_parameters": invalid_trainable,
        "long_sequence_length": len(sequence),
        "window_count": len(windows),
        "maximum_window_length": max(map(len, windows)),
    }


def write_synthetic_fasta(path: Path, examples_per_class: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    pools = {
        0: np.asarray(list("AVILMFWYCGP")),
        1: np.asarray(list("DEKRHSTNQAG")),
    }
    lines = []
    for label in (0, 1):
        for index in range(examples_per_class):
            length = int(rng.integers(28, 64))
            sequence = "".join(rng.choice(pools[label], size=length).tolist())
            sequence = sequence[: max(1, index % max(2, length - 1))] + ("D" if label else "W") + sequence[max(1, index % max(2, length - 1)) + 1:]
            lines.extend((f">synthetic_{label}_{index} A-{label}", sequence))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_model_profile(args: argparse.Namespace, profile: str) -> argparse.Namespace:


    updated = copy.deepcopy(args)
    updated.disable_layer_mixer = False
    updated.disable_sparse_bottleneck = False
    updated.disable_segment_tokenizer = False
    updated.disable_film = False
    updated.disable_prototypes = False
    updated.disable_conditional_router = False
    updated.disable_residual_bottleneck = False
    updated.disable_lora = False
    updated.disable_rslora = False
    updated.disable_adaptive_loss_weighting = True
    updated.disable_robust_objective = False
    updated.disable_retrieval = False
    if profile == "ultra_compact_full":
        updated.mix_last_n = 2
        updated.layer_topk = 2
        updated.latent_dim = 64
        updated.dictionary_dim = 160
        updated.topk_features = 10
        updated.router_dim = 24
        updated.scale_router_dim = 24
        updated.prototypes_soluble = 2
        updated.prototypes_insoluble = 2
        updated.lora_last_n = 6
        updated.lora_rank_min = 2
        updated.lora_rank_max = 4
    elif profile == "compact_full":
        updated.mix_last_n = 3
        updated.layer_topk = 2
        updated.latent_dim = 80
        updated.dictionary_dim = 224
        updated.topk_features = 14
        updated.router_dim = 28
        updated.scale_router_dim = 28
        updated.prototypes_soluble = 2
        updated.prototypes_insoluble = 3
        updated.lora_last_n = 6
        updated.lora_rank_min = 2
        updated.lora_rank_max = 5
    elif profile == "balanced_full":
        updated.mix_last_n = 3
        updated.layer_topk = 2
        updated.latent_dim = 96
        updated.dictionary_dim = 256
        updated.topk_features = 16
        updated.router_dim = 32
        updated.scale_router_dim = 32
        updated.prototypes_soluble = 2
        updated.prototypes_insoluble = 3
        updated.lora_last_n = 8
        updated.lora_rank_min = 2
        updated.lora_rank_max = 6
    elif profile == "expanded_full":
        updated.mix_last_n = 3
        updated.layer_topk = 2
        updated.latent_dim = 128
        updated.dictionary_dim = 384
        updated.topk_features = 24
        updated.router_dim = 48
        updated.scale_router_dim = 48
        updated.prototypes_soluble = 2
        updated.prototypes_insoluble = 4
        updated.lora_last_n = 12
        updated.lora_rank_min = 2
        updated.lora_rank_max = 8
    else:
        raise ValueError(f"Unknown model profile: {profile}")
    return updated


def _profile_noninferiority(
    reference_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    margins: Mapping[str, float],
) -> Dict[str, Any]:
    reference_by_seed = {int(row["seed"]): row for row in reference_rows}
    candidate_by_seed = {int(row["seed"]): row for row in candidate_rows}
    seeds = sorted(set(reference_by_seed).intersection(candidate_by_seed))
    if len(seeds) < 2:
        return {"noninferior": False, "reason": "at least two matched seeds are required", "matched_seeds": seeds}
    checks: Dict[str, Any] = {}
    noninferior = True
    for metric in ("auroc", "mcc"):
        differences = np.asarray([
            float(candidate_by_seed[seed][metric]) - float(reference_by_seed[seed][metric]) for seed in seeds
        ])
        lower, upper = mean_confidence_interval(differences)
        margin = float(margins[metric])
        passed = lower >= -margin
        checks[metric] = {"mean_difference": float(differences.mean()), "ci95": [lower, upper], "margin": margin, "passed": passed}
        noninferior = noninferior and passed
    for metric in ("brier", "ece"):
        
        differences = np.asarray([
            float(candidate_by_seed[seed][metric]) - float(reference_by_seed[seed][metric]) for seed in seeds
        ])
        lower, upper = mean_confidence_interval(differences)
        margin = float(margins[metric])
        passed = upper <= margin
        checks[metric] = {"mean_difference": float(differences.mean()), "ci95": [lower, upper], "margin": margin, "passed": passed}
        noninferior = noninferior and passed
    return {"noninferior": bool(noninferior), "matched_seeds": seeds, "checks": checks}


def compact_suite_command(args: argparse.Namespace) -> None:
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    configure_logging(root / "compact_suite.log", args.verbose)
    seeds = [int(value) for value in str(args.seeds).split(",") if value.strip()]
    profiles = [value.strip() for value in str(args.profiles).split(",") if value.strip()]
    if "balanced_full" not in profiles:
        profiles.append("balanced_full")
    shared_data = prepare_suite_shared_data(args, root)
    jobs: List[Dict[str, Any]] = []
    metadata: List[Dict[str, Any]] = []
    for profile in profiles:
        for seed in seeds:
            run_args = apply_model_profile(args, profile)
            run_args.command = "train"
            run_args._prepared_split = True
            run_args.seed = seed
            run_args.output_dir = str(root / profile / f"seed_{seed}")
            run_args.train_fasta = shared_data["train_fasta"]
            run_args.val_fasta = shared_data["val_fasta"]
            run_args.test_fasta = shared_data["test_fasta"]
            run_args.external_fasta = shared_data["external_fasta"]
            run_args.limit_train = run_args.limit_val = run_args.limit_test = run_args.limit_external = 0
            run_args.baseline_predictions = None
            run_dir = Path(run_args.output_dir)
            jobs.append({
                "name": f"profile={profile}:seed={seed}",
                "command": train_namespace_command(run_args),
                "log": run_dir / "compact_suite_child.log",
                "expected": run_dir / "final_results.json",
                "environment": {
                    "MPLCONFIGDIR": str(run_dir / ".matplotlib"),
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1", "ESMC_SOLR_CPU_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                },
            })
            metadata.append({"profile": profile, "seed": seed, "run_dir": run_dir})
    execute_isolated_jobs(jobs, root / "run_compact_suite_jobs.sh")
    rows: List[Dict[str, Any]] = []
    for item in metadata:
        result = json.loads((item["run_dir"] / "final_results.json").read_text(encoding="utf-8"))
        metrics = result["metrics"]["selection"]
        parameters = result["parameter_report"]
        rows.append({
            "profile": item["profile"], "seed": item["seed"],
            "auroc": metrics["auroc"], "auprc": metrics["auprc"], "mcc": metrics["mcc"],
            "f1": metrics["f1"], "brier": metrics["brier"], "ece": metrics["ece"],
            "trainable_parameters": parameters["trainable"], "total_parameters": parameters["total"],
            "elapsed_seconds": result["elapsed_training_and_evaluation_seconds"],
            "run_directory": result["output_directory"],
        })
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    with (tables / "compact_suite_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    aggregates: List[Dict[str, Any]] = []
    for profile in profiles:
        selected = [row for row in rows if row["profile"] == profile]
        aggregate: Dict[str, Any] = {"profile": profile, "n_seeds": len(selected)}
        for metric in ("auroc", "auprc", "mcc", "f1", "brier", "ece", "trainable_parameters", "elapsed_seconds"):
            values = np.asarray([float(row[metric]) for row in selected], dtype=np.float64)
            aggregate[f"{metric}_mean"] = float(values.mean())
            aggregate[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        aggregates.append(aggregate)
    
    def reference_score(row: Mapping[str, Any]) -> float:
        return 0.45 * float(row["auroc_mean"]) + 0.25 * (float(row["mcc_mean"]) + 1.0) / 2.0 + 0.20 * float(row["auprc_mean"]) - 0.05 * float(row["brier_mean"]) - 0.05 * float(row["ece_mean"])
    reference = max(aggregates, key=reference_score)
    reference_rows = [row for row in rows if row["profile"] == reference["profile"]]
    margins = {
        "auroc": float(args.noninferiority_auroc), "mcc": float(args.noninferiority_mcc),
        "brier": float(args.noninferiority_brier), "ece": float(args.noninferiority_ece),
    }
    comparisons: Dict[str, Any] = {}
    eligible = []
    for aggregate in aggregates:
        profile = str(aggregate["profile"])
        candidate_rows = [row for row in rows if row["profile"] == profile]
        comparison = {"noninferior": True, "reference": True} if profile == reference["profile"] else _profile_noninferiority(reference_rows, candidate_rows, margins)
        comparisons[profile] = comparison
        if comparison.get("noninferior"):
            eligible.append(aggregate)
    recommendation = min(eligible, key=lambda row: (float(row["trainable_parameters_mean"]), float(row["elapsed_seconds_mean"])))
    report = {
                "profiles": profiles, "seeds": seeds, "margins": margins,
        "reference_profile": reference["profile"], "recommended_profile": recommendation["profile"],
        "selection_rule": (
        "smallest trainable parameter count among profiles non-inferior "
        "to the best mean composite profile using selection-split metrics "
        "and matched-seed 95% t intervals; test metrics are not used for profile selection"
    ),
        "aggregate": aggregates, "noninferiority": comparisons,
        "shared_dataset_audit": shared_data["audit"],
    }
    atomic_json_dump(report, root / "compact_suite_results.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def selftest_command(args: argparse.Namespace) -> None:
    root = Path(args.output_dir).resolve() if args.output_dir else Path(tempfile.mkdtemp(prefix="esmc_solr_selftest_"))
    root.mkdir(parents=True, exist_ok=True)
    train_fasta = root / "train.fasta"
    validation_fasta = root / "validation.fasta"
    test_fasta = root / "test.fasta"
    write_synthetic_fasta(train_fasta, 16, 101)
    write_synthetic_fasta(validation_fasta, 16, 202)
    write_synthetic_fasta(test_fasta, 8, 303)
    parser = build_parser()
    train_args = parser.parse_args([
        "train", "--_prepared_split", "--backbone", "tiny",
        "--train_fasta", str(train_fasta), "--val_fasta", str(validation_fasta), "--test_fasta", str(test_fasta),
        "--output_dir", str(root / "run"), "--epochs", "1", "--batch_size", "2", "--eval_batch_size", "2",
        "--grad_accum", "2", "--tiny_hidden", "24", "--tiny_layers", "2", "--tiny_kernel", "5",
        "--latent_dim", "16", "--dictionary_dim", "32", "--topk_features", "8", "--segment_kernel", "7",
        "--segment_stride", "2", "--lora_rank_min", "2", "--lora_rank_max", "4", "--lora_target", "all_linear",
        "--monitor_train_size", "8", "--mc_samples", "2", "--calibration_folds", "2", "--bootstrap_samples", "10",
        "--comparison_permutations", "50", "--no_resume",
    ])
    train_args.verbose = args.verbose
    result = train_single(train_args)
    checkpoint = Path(result["safe_model"])
    predict_args = parser.parse_args([
        "predict", "--checkpoint", str(checkpoint), "--input_fasta", str(test_fasta),
        "--output_dir", str(root / "prediction"), "--labels_present", "--batch_size", "2", "--mc_samples", "2",
    ])
    predict_args.verbose = args.verbose
    predict_command(predict_args)
    prediction_file = root / "prediction" / "predictions.csv"
    comparison = compare_prediction_files(prediction_file, prediction_file, root / "self_comparison.json", 50, 404)
    required = [
        root / "run" / "final_results.json", root / "run" / "artifacts" / "calibrated_model.safetensors",
        root / "run" / "artifacts" / "retrieval_memory.npz", root / "run" / "tables" / "risk_control_report.json",
        root / "run" / "tables" / "conformal_report.json", prediction_file,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("Self-test output files are missing: " + ", ".join(missing))
    regression = adapter_and_windowing_regression_test()
    report = {
        "status": "passed", "script_sha256": sha256_file(Path(__file__).resolve()), "output_directory": str(root),
        "adapter_and_windowing_regression": regression, "test_metrics": result["metrics"]["test"],
        "risk_control": result["risk_control"]["test"], "conformal": result["conformal_evaluation"]["test"],
        "self_comparison_delong": comparison["delong"], "required_files": [str(path) for path in required],
    }
    atomic_json_dump(report, root / "selftest_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))




def add_common_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train_fasta", default="Train_dataset.fasta")
    parser.add_argument("--val_fasta", default="validation_dataset.fasta")
    parser.add_argument("--test_fasta", default="test_dataset.fasta")
    parser.add_argument("--external_fasta")
    parser.add_argument(
        "--merge_and_resplit", action="store_true",
        help="Opt-in audit protocol: merge, deduplicate, MMseqs-cluster and repartition all source splits. Default preserves the original benchmark splits.",
    )
    parser.add_argument(
        "--strict_overlap_audit", action="store_true",
        help="Fail on exact sequence overlap across preserved roles. Default warns and keeps benchmark membership unchanged.",
    )
    parser.add_argument("--resplit_train_fraction", type=float, default=0.80)
    parser.add_argument("--resplit_val_fraction", type=float, default=0.15)
    parser.add_argument("--resplit_test_fraction", type=float, default=0.05)
    parser.add_argument("--resplit_stratification_bins", type=int, default=5)
    parser.add_argument("--resplit_cluster_identity", type=float, default=0.40)
    parser.add_argument("--resplit_cluster_coverage", type=float, default=0.80)
    parser.add_argument("--resplit_conflict_policy", choices=["drop", "majority"], default="drop")
    parser.add_argument("--mmseqs_executable")
    parser.add_argument("--homology_audit_mode", choices=["none", "auto", "mmseqs", "internal"], default="auto")
    parser.add_argument("--homology_min_identity", type=float, default=0.40)
    parser.add_argument("--homology_min_coverage", type=float, default=0.80)
    parser.add_argument("--homology_kmer_size", type=int, default=6)
    parser.add_argument("--homology_sketch_size", type=int, default=32)
    parser.add_argument("--homology_max_candidates", type=int, default=5)
    parser.add_argument("--filter_homology_leakage", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--limit_train", type=int, default=0)
    parser.add_argument("--limit_val", type=int, default=0)
    parser.add_argument("--limit_test", type=int, default=0)
    parser.add_argument("--limit_external", type=int, default=0)
    parser.add_argument("--_prepared_split", action="store_true", help=argparse.SUPPRESS)


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_data_arguments(parser)
    parser.add_argument("--output_dir", default="runs/esmc_solr_v11_v5_audited_maxmcc")
    parser.add_argument("--backbone", choices=["esmc", "tiny"], default="esmc")
    parser.add_argument("--model_name", default="biohub/ESMC-600M")
    parser.add_argument("--model_revision")
    parser.add_argument("--hf_cache_dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--attention_backend", choices=["sdpa", "flash_attention_2", "eager"], default="sdpa")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max_residues", type=int, default=1000)
    parser.add_argument("--window_overlap", type=int, default=128)
    parser.add_argument("--mix_last_n", type=int, default=6)
    parser.add_argument("--layer_topk", type=int, default=3)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--dictionary_dim", type=int, default=768)
    parser.add_argument("--topk_features", type=int, default=48)
    parser.add_argument("--segment_kernel", type=int, default=31)
    parser.add_argument("--segment_stride", type=int, default=8)
    parser.add_argument("--upper_tail_fraction", type=float, default=0.15)
    parser.add_argument("--prototypes_soluble", type=int, default=3)
    parser.add_argument("--prototypes_insoluble", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--embedding_noise_std", type=float, default=0.005)
    parser.add_argument("--disable_layer_mixer", action="store_true")
    parser.add_argument("--disable_sparse_bottleneck", action="store_true")
    parser.add_argument("--disable_segment_tokenizer", action="store_true")
    parser.add_argument("--disable_film", action="store_true")
    parser.add_argument("--disable_prototypes", action="store_true")
    parser.add_argument("--disable_conditional_router", action="store_true", default=False)
    parser.add_argument("--enable_conditional_router", action="store_false", dest="disable_conditional_router")
    parser.add_argument("--router_dim", type=int, default=96)
    parser.add_argument("--router_entropy_floor", type=float, default=0.35)
    parser.add_argument("--router_min_weight", type=float, default=0.0)
    parser.add_argument("--router_balance_weight", type=float, default=0.0)
    parser.add_argument("--disable_residual_bottleneck", action="store_true")
    parser.add_argument("--sparse_gate_target", type=float, default=0.75)
    parser.add_argument("--segment_scales", default="15,31,63")
    parser.add_argument("--scale_topk", type=int, default=2)
    parser.add_argument("--scale_router_dim", type=int, default=96)
    parser.add_argument("--uncertainty_temperature", type=float, default=2.0)
    parser.add_argument("--minimum_segment_confidence", type=float, default=0.10)
    parser.add_argument("--disable_lora", action="store_true")
    parser.add_argument("--lora_scope", choices=["all", "last"], default="all")
    parser.add_argument("--lora_last_n", type=int, default=12)
    parser.add_argument("--lora_rank_min", type=int, default=2)
    parser.add_argument("--lora_rank_max", type=int, default=24)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_depth_power", type=float, default=1.5)
    parser.add_argument("--lora_target", choices=["all_linear", "attention", "attention_mlp"], default="attention_mlp")
    parser.add_argument("--disable_rslora", action="store_true")
    parser.add_argument("--freeze_layer_norms", action="store_true", default=False)
    parser.add_argument("--train_layer_norms", action="store_false", dest="freeze_layer_norms")
    parser.add_argument("--disable_gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--enable_gradient_checkpointing", action="store_false", dest="disable_gradient_checkpointing")
    parser.add_argument("--max_backbone_trainable_fraction", type=float, default=0.05)
    parser.add_argument("--disable_adaptive_loss_weighting", action="store_true", default=True)
    parser.add_argument("--enable_adaptive_loss_weighting", action="store_false", dest="disable_adaptive_loss_weighting")
    parser.add_argument("--auxiliary_loss_budget", type=float, default=0.10)
    parser.add_argument("--loss_weight_temperature", type=float, default=1.0)
    parser.add_argument("--loss_scale_momentum", type=float, default=0.98)
    parser.add_argument("--gce_mix_init", type=float, default=0.08)
    parser.add_argument("--minimum_segment_valid_fraction", type=float, default=0.50)
    parser.add_argument("--global_feature_clip", type=float, default=0.0, help="Only used with --global_feature_mode vu_prior")
    parser.add_argument("--global_feature_mode", choices=["vu_prior", "v5_train_standardized"], default="vu_prior", help="Frozen published formula is the primary profile; V5 train-only standardized features remain available as an explicit ablation")
    parser.add_argument("--token_cache_size", type=int, default=8192)
    parser.add_argument("--local_evidence_topk", type=int, default=8)
    parser.add_argument("--tiny_hidden", type=int, default=80)
    parser.add_argument("--tiny_layers", type=int, default=4)
    parser.add_argument("--tiny_kernel", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--adapter_lr", type=float, default=8e-5)
    parser.add_argument("--head_lr", type=float, default=2.5e-4)
    parser.add_argument("--lora_plus_ratio", type=float, default=1.0, help="Learning-rate multiplier for LoRA B matrices")
    parser.add_argument("--norm_lr_multiplier", type=float, default=1.0)
    parser.add_argument("--lora_weight_decay", type=float, default=0.01)
    parser.add_argument("--norm_weight_decay", type=float, default=0.01)
    parser.add_argument("--head_weight_decay", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_start_factor", type=float, default=0.0, help="Initial fraction of base LR during warmup")
    parser.add_argument("--optimizer_eps", type=float, default=1e-8)
    parser.add_argument("--nonfinite_policy", choices=["skip", "error"], default="skip")
    parser.add_argument("--max_nonfinite_batches", type=int, default=64)
    parser.add_argument("--max_nonfinite_fraction", type=float, default=0.002)
    parser.add_argument("--max_consecutive_nonfinite", type=int, default=8)
    parser.add_argument("--nonfinite_lr_backoff", type=float, default=0.50)
    parser.add_argument("--nonfinite_backoff_patience", type=int, default=2)
    parser.add_argument("--evaluation_max_nonfinite_batches", type=int, default=16)
    parser.add_argument("--minimum_free_gpu_gib", type=float, default=30.0, help="Fail fast before model loading when the selected GPU is already occupied")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--residue_mask_probability", type=float, default=0.025)
    parser.add_argument("--label_smoothing", type=float, default=0.01)
    parser.add_argument("--robust_gce_mix", type=float, default=0.20)
    parser.add_argument("--gce_q", type=float, default=0.7)
    parser.add_argument("--focal_mix", type=float, default=0.0)
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--class_balance_beta", type=float, default=0.9999)
    parser.add_argument("--ranking_weight", type=float, default=0.06)
    parser.add_argument("--reconstruction_weight", type=float, default=0.012)
    parser.add_argument("--prototype_diversity_weight", type=float, default=0.006)
    parser.add_argument("--prototype_utilization_weight", type=float, default=0.004)
    parser.add_argument("--bottleneck_gate_weight", type=float, default=0.004)
    parser.add_argument("--scale_balance_weight", type=float, default=0.004)
    parser.add_argument("--router_entropy_weight", type=float, default=0.002)
    parser.add_argument("--rdrop_weight", type=float, default=0.10)
    parser.add_argument("--auxiliary_ramp_epochs", type=int, default=3)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--disable_robust_objective", action="store_true")
    parser.add_argument("--monitor_train_size", type=int, default=1024)
    parser.add_argument("--label_quality_file")
    parser.add_argument("--label_quality_mode", choices=["original", "weighted", "soft"], default="original")
    parser.add_argument("--label_quality_min_weight", type=float, default=0.20)
    parser.add_argument("--label_quality_power", type=float, default=1.0)
    parser.add_argument("--label_exclude_fraction", type=float, default=0.0)
    parser.add_argument("--label_noise_rate", type=float, default=0.0)
    parser.add_argument("--label_noise_mode", choices=["symmetric", "zero_to_one", "one_to_zero"], default="symmetric")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--checkpoint_every_steps", type=int, default=100, help="Save an atomic mid-epoch resume state every N optimizer steps; 0 disables periodic saves")
    parser.add_argument("--no_checkpoint_on_signal", action="store_true", help="Disable graceful SIGINT/SIGTERM checkpointing")
    parser.add_argument("--allow_resume_config_mismatch", action="store_true", help="Permit resume with a different configuration; unsafe")
    parser.add_argument("--allow_cpu_esmc", action="store_true")
    parser.add_argument("--overfit_gap_tolerance", type=float, default=0.06)
    parser.add_argument("--overfit_penalty", type=float, default=0.0)
    parser.add_argument("--selection_mcc_weight", type=float, default=0.50)
    parser.add_argument("--selection_auroc_weight", type=float, default=0.50)
    parser.add_argument("--selection_f1_weight", type=float, default=0.0)
    parser.add_argument("--selection_balanced_accuracy_weight", type=float, default=0.0)
    parser.add_argument("--ema_on_cpu", action="store_true")
    parser.add_argument("--selection_fraction", type=float, default=0.35)
    parser.add_argument("--probability_calibration_fraction", type=float, default=0.25)
    parser.add_argument("--conformal_fraction", type=float, default=0.20)
    parser.add_argument("--risk_control_fraction", type=float, default=0.20)
    parser.add_argument("--mc_samples", type=int, default=20)
    parser.add_argument("--retrieval_k", type=int, default=15)
    parser.add_argument("--disable_retrieval", action="store_true")
    parser.add_argument("--conformal_alpha", type=float, default=0.10)
    parser.add_argument("--conformal_mode", choices=["marginal", "mondrian"], default="mondrian")
    parser.add_argument("--calibration_folds", type=int, default=5)
    parser.add_argument("--risk_target", type=float, default=0.10)
    parser.add_argument("--risk_confidence", type=float, default=0.95)
    parser.add_argument("--risk_policy_selection_fraction", type=float, default=0.34, help="Deprecated alias for risk_metric_fraction")
    parser.add_argument("--risk_metric_fraction", type=float, default=0.34)
    parser.add_argument("--risk_tuning_fraction", type=float, default=0.33)
    parser.add_argument("--risk_targets", default="0.05,0.10,0.15,0.20")
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--calibration_bins", type=int, default=15)
    parser.add_argument("--calibrator_min_improvement", type=float, default=5e-4)
    parser.add_argument("--threshold_objective", choices=["mcc", "f1", "balanced_accuracy"], default="mcc")
    parser.add_argument("--baseline_predictions")
    parser.add_argument("--comparison_permutations", type=int, default=2000)
    parser.add_argument("--generate_plots", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--plot_dpi", type=int, default=160)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--show_warnings", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_train_arguments(train_parser)
    suite_parser = subparsers.add_parser("suite", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_train_arguments(suite_parser)
    suite_parser.add_argument("--seeds", default="42,52,62")
    suite_parser.add_argument(
        "--variants",
        default="full,minimal_baseline,simplified_audit,no_conditional_router,no_sparse,no_multiscale,no_film,no_prototypes,no_retrieval,adaptive_loss,v5_train_standardized_features,last_layer_only,frozen_backbone,add_router,add_sparse,add_multiscale,add_film,add_prototypes,add_retrieval,interaction_film_and_prototypes,interaction_multiscale_and_prototypes,interaction_sparse_and_multiscale",
    )
    compact_parser = subparsers.add_parser("compact-suite", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_train_arguments(compact_parser)
    compact_parser.add_argument("--seeds", default="42,52,62")
    compact_parser.add_argument("--profiles", default="ultra_compact_full,compact_full,balanced_full,expanded_full")
    compact_parser.add_argument("--noninferiority_auroc", type=float, default=0.005)
    compact_parser.add_argument("--noninferiority_mcc", type=float, default=0.015)
    compact_parser.add_argument("--noninferiority_brier", type=float, default=0.005)
    compact_parser.add_argument("--noninferiority_ece", type=float, default=0.010)
    predict_parser = subparsers.add_parser("predict", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--allow_unsafe_checkpoint", action="store_true")
    predict_parser.add_argument("--retrieval_memory")
    predict_parser.add_argument("--input_fasta", required=True)
    predict_parser.add_argument("--output_dir", required=True)
    predict_parser.add_argument("--labels_present", action=argparse.BooleanOptionalAction, default=False)
    predict_parser.add_argument("--batch_size", type=int, default=2)
    predict_parser.add_argument("--mc_samples", type=int)
    predict_parser.add_argument("--num_workers", type=int, default=0)
    audit_parser = subparsers.add_parser("audit", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_data_arguments(audit_parser)
    audit_parser.add_argument("--output")
    label_audit_parser = subparsers.add_parser("label-audit", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    label_audit_parser.add_argument("--train_fasta", required=True)
    label_audit_parser.add_argument("--prediction_files", nargs="+", required=True)
    label_audit_parser.add_argument("--source_confidence_file")
    label_audit_parser.add_argument("--output_dir", required=True)
    oof_parser = subparsers.add_parser("oof-suite", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_train_arguments(oof_parser)
    oof_parser.add_argument("--oof_folds", type=int, default=5)
    oof_parser.add_argument("--oof_seeds", default="42,52,62")
    oof_parser.add_argument("--source_confidence_file")
    noise_parser = subparsers.add_parser("noise-suite", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_train_arguments(noise_parser)
    noise_parser.add_argument("--noise_rates", default="0.0,0.05,0.10,0.20,0.30")
    noise_parser.add_argument("--noise_modes", default="symmetric,zero_to_one,one_to_zero")
    noise_parser.add_argument("--noise_seeds", default="42,52,62")
    compare_parser = subparsers.add_parser("compare", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    compare_parser.add_argument("--file_a", required=True)
    compare_parser.add_argument("--file_b", required=True)
    compare_parser.add_argument("--output")
    compare_parser.add_argument("--permutations", type=int, default=5000)
    compare_parser.add_argument("--seed", type=int, default=42)
    selftest_parser = subparsers.add_parser("selftest", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    selftest_parser.add_argument("--output_dir")
    return parser


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
    requested_threads = int(os.environ.get("ESMC_SOLR_CPU_THREADS", min(8, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, requested_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    parser = build_parser()
    args = parser.parse_args()
    if not args.show_warnings:
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=UserWarning, module=r"torch|transformers|huggingface_hub")
    if args.command == "train":
        print(json.dumps(train_single(args), ensure_ascii=False, indent=2))
    elif args.command == "suite":
        suite_command(args)
    elif args.command == "compact-suite":
        compact_suite_command(args)
    elif args.command == "predict":
        predict_command(args)
    elif args.command == "audit":
        audit_command(args)
    elif args.command == "label-audit":
        label_audit_command(args)
    elif args.command == "oof-suite":
        oof_suite_command(args)
    elif args.command == "noise-suite":
        noise_suite_command(args)
    elif args.command == "compare":
        compare_command(args)
    elif args.command == "selftest":
        selftest_command(args)
    else:
        parser.error("Unknown command")
    if os.environ.get("ESMC_SOLR_ISOLATED_CHILD") == "1":
        sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__ == "__main__":
    main()
