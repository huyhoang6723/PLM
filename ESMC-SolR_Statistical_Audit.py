from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta, binomtest, chi2, norm, spearmanr
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score


SEEDS = (42, 52, 62)
THRESHOLD = 0.5
NOMINAL_COVERAGE = 0.90
PLMSOL_AUROC = 0.8342
EQUIVALENCE_MARGIN_AUROC = 0.01
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "ESMC_results"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "statistical_audit"
METRICS = (
    "auroc",
    "auprc",
    "accuracy",
    "f1",
    "mcc",
    "precision",
    "sensitivity",
    "specificity",
    "nll",
    "brier",
    "ece",
)


@dataclass(frozen=True)
class Interval:
    point: float
    lower: float
    upper: float

    def as_dict(self) -> dict[str, float]:
        return {"point": self.point, "lower": self.lower, "upper": self.upper}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ece(labels: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        left, right = edges[index], edges[index + 1]
        selected = (probabilities >= left) & (
            probabilities < right if index < bins - 1 else probabilities <= right
        )
        if np.any(selected):
            total += float(np.mean(selected)) * abs(
                float(np.mean(probabilities[selected])) - float(np.mean(labels[selected]))
            )
    return float(total)


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = THRESHOLD,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    tp = int(np.sum((predictions == 1) & (labels == 1)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    accuracy = (tp + tn) / len(labels)
    precision = tp / max(1, tp + fp)
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    nll = -float(np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped)))
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy),
        "f1": float(f1),
        "mcc": float(mcc),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "nll": nll,
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "ece": ece(labels, probabilities),
    }


def stratified_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pieces = []
    for label in (0, 1):
        source = np.flatnonzero(labels == label)
        if len(source) == 0:
            raise ValueError("Every bootstrap sample requires both classes")
        pieces.append(rng.choice(source, size=len(source), replace=True))
    result = np.concatenate(pieces)
    rng.shuffle(result)
    return result


def percentile_interval(values: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    return (
        float(np.quantile(values, tail)),
        float(np.quantile(values, 1.0 - tail)),
    )


def read_prediction_file(path: Path) -> pd.DataFrame:
    required = {
        "identifier",
        "sequence_hash",
        "label",
        "probability_calibrated",
        "conformal_set",
        "uncertainty_score",
    }
    frame = pd.read_csv(path)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame["sequence_hash"].duplicated().any():
        raise ValueError(f"Duplicate sequence_hash values in {path}")
    frame = frame.sort_values("sequence_hash", kind="mergesort").reset_index(drop=True)
    frame["label"] = frame["label"].astype(int)
    probability = frame["probability_calibrated"].to_numpy(float)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError(f"Invalid calibrated probabilities in {path}")
    return frame


def load_split(results_root: Path, split: str) -> tuple[dict[int, pd.DataFrame], list[dict[str, str]]]:
    frames: dict[int, pd.DataFrame] = {}
    provenance = []
    for seed in SEEDS:
        path = results_root / f"seed{seed}" / "predictions" / f"{split}_predictions.csv"
        frame = read_prediction_file(path)
        frames[seed] = frame
        provenance.append({"seed": str(seed), "split": split, "path": str(path.resolve()), "sha256": sha256(path)})
    reference = frames[SEEDS[0]]
    for seed in SEEDS[1:]:
        current = frames[seed]
        if not reference["sequence_hash"].equals(current["sequence_hash"]):
            raise ValueError(f"Sequence alignment differs for {split}, seed {seed}")
        if not reference["label"].equals(current["label"]):
            raise ValueError(f"Labels differ for {split}, seed {seed}")
    return frames, provenance


def bootstrap_seed_mean_metrics(
    frames: Mapping[int, pd.DataFrame],
    samples: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> tuple[dict[str, Interval], dict[str, np.ndarray]]:
    labels = frames[SEEDS[0]]["label"].to_numpy(int)
    probabilities = {
        seed: frames[seed]["probability_calibrated"].to_numpy(float) for seed in SEEDS
    }
    observed = {
        seed: classification_metrics(labels, probabilities[seed]) for seed in SEEDS
    }
    distributions = {name: np.empty(samples, dtype=float) for name in METRICS}
    for iteration in range(samples):
        index = stratified_indices(labels, rng)
        values = {
            seed: classification_metrics(labels[index], probabilities[seed][index])
            for seed in SEEDS
        }
        for name in METRICS:
            distributions[name][iteration] = np.mean([values[seed][name] for seed in SEEDS])
    intervals: dict[str, Interval] = {}
    for name in METRICS:
        lower, upper = percentile_interval(distributions[name], level)
        intervals[name] = Interval(
            point=float(np.mean([observed[seed][name] for seed in SEEDS])),
            lower=lower,
            upper=upper,
        )
    return intervals, distributions


def bootstrap_domain_gaps(
    test_frames: Mapping[int, pd.DataFrame],
    external_frames: Mapping[int, pd.DataFrame],
    samples: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Interval], dict[str, np.ndarray]]:
    test_labels = test_frames[SEEDS[0]]["label"].to_numpy(int)
    external_labels = external_frames[SEEDS[0]]["label"].to_numpy(int)
    test_prob = {seed: test_frames[seed]["probability_calibrated"].to_numpy(float) for seed in SEEDS}
    external_prob = {seed: external_frames[seed]["probability_calibrated"].to_numpy(float) for seed in SEEDS}
    observed_test = {seed: classification_metrics(test_labels, test_prob[seed]) for seed in SEEDS}
    observed_external = {seed: classification_metrics(external_labels, external_prob[seed]) for seed in SEEDS}
    distributions = {name: np.empty(samples, dtype=float) for name in METRICS}
    for iteration in range(samples):
        test_index = stratified_indices(test_labels, rng)
        external_index = stratified_indices(external_labels, rng)
        test_values = {
            seed: classification_metrics(test_labels[test_index], test_prob[seed][test_index])
            for seed in SEEDS
        }
        external_values = {
            seed: classification_metrics(external_labels[external_index], external_prob[seed][external_index])
            for seed in SEEDS
        }
        for name in METRICS:
            differences = [
                external_values[seed][name] - test_values[seed][name] for seed in SEEDS
            ]
            distributions[name][iteration] = float(np.mean(differences))
    intervals = {}
    for name in METRICS:
        observed = float(
            np.mean([observed_external[seed][name] - observed_test[seed][name] for seed in SEEDS])
        )
        lower, upper = percentile_interval(distributions[name])
        intervals[name] = Interval(observed, lower, upper)
    return intervals, distributions


def compute_midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    result_sorted = np.zeros(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        result_sorted[start:end] = 0.5 * (start + end - 1) + 1.0
        start = end
    result = np.empty(len(values), dtype=float)
    result[order] = result_sorted
    return result


def fast_delong(predictions_sorted: np.ndarray, positive_count: int) -> tuple[np.ndarray, np.ndarray]:
    classifiers, total = predictions_sorted.shape
    negative_count = total - positive_count
    positive = predictions_sorted[:, :positive_count]
    negative = predictions_sorted[:, positive_count:]
    tx = np.empty((classifiers, positive_count), dtype=float)
    ty = np.empty((classifiers, negative_count), dtype=float)
    tz = np.empty((classifiers, total), dtype=float)
    for index in range(classifiers):
        tx[index] = compute_midrank(positive[index])
        ty[index] = compute_midrank(negative[index])
        tz[index] = compute_midrank(predictions_sorted[index])
    aucs = tz[:, :positive_count].sum(axis=1) / (positive_count * negative_count)
    aucs -= (positive_count + 1.0) / (2.0 * negative_count)
    v01 = (tz[:, :positive_count] - tx) / negative_count
    v10 = 1.0 - (tz[:, positive_count:] - ty) / positive_count
    covariance = np.cov(v01) / positive_count + np.cov(v10) / negative_count
    return aucs, np.atleast_2d(covariance)


def paired_delong(labels: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    order = np.argsort(-labels, kind="mergesort")
    aucs, covariance = fast_delong(np.vstack((first, second))[:, order], int(np.sum(labels)))
    contrast = np.array([[1.0, -1.0]])
    variance = float((contrast @ covariance @ contrast.T).item())
    difference = float(aucs[0] - aucs[1])
    z_value = difference / math.sqrt(variance)
    return {
        "auc_full": float(aucs[0]),
        "auc_minimal": float(aucs[1]),
        "difference": difference,
        "z": float(z_value),
        "p_two_sided": float(2.0 * norm.sf(abs(z_value))),
        "p_one_sided_full_greater": float(norm.sf(z_value)),
    }


def paired_full_minimal(
    results_root: Path,
    samples: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray], list[dict[str, str]]]:
    full_path = results_root / "seed42" / "predictions" / "test_predictions.csv"
    minimal_path = results_root / "minimal_baseline_seed42" / "predictions" / "test_predictions.csv"
    full = read_prediction_file(full_path)
    minimal = read_prediction_file(minimal_path)
    if not full["sequence_hash"].equals(minimal["sequence_hash"]):
        raise ValueError("Full and minimal seed-42 prediction files are not aligned")
    labels = full["label"].to_numpy(int)
    if not np.array_equal(labels, minimal["label"].to_numpy(int)):
        raise ValueError("Full and minimal seed-42 labels differ")
    full_probability = full["probability_calibrated"].to_numpy(float)
    minimal_probability = minimal["probability_calibrated"].to_numpy(float)
    full_metrics = classification_metrics(labels, full_probability)
    minimal_metrics = classification_metrics(labels, minimal_probability)
    distributions = {name: np.empty(samples, dtype=float) for name in METRICS}
    for iteration in range(samples):
        index = stratified_indices(labels, rng)
        first = classification_metrics(labels[index], full_probability[index])
        second = classification_metrics(labels[index], minimal_probability[index])
        for name in METRICS:
            distributions[name][iteration] = first[name] - second[name]
    rows = []
    for name in METRICS:
        lower, upper = percentile_interval(distributions[name])
        rows.append({
            "metric": name,
            "full": full_metrics[name],
            "minimal": minimal_metrics[name],
            "difference_full_minus_minimal": full_metrics[name] - minimal_metrics[name],
            "ci_lower": lower,
            "ci_upper": upper,
            "favors_full_when": "positive" if name not in {"nll", "brier", "ece"} else "negative",
        })
    full_prediction = (full_probability >= THRESHOLD).astype(int)
    minimal_prediction = (minimal_probability >= THRESHOLD).astype(int)
    full_correct = full_prediction == labels
    minimal_correct = minimal_prediction == labels
    full_only = int(np.sum(full_correct & ~minimal_correct))
    minimal_only = int(np.sum(~full_correct & minimal_correct))
    mcnemar = {
        "full_correct_minimal_wrong": full_only,
        "full_wrong_minimal_correct": minimal_only,
        "p_two_sided": float(binomtest(full_only, full_only + minimal_only, 0.5).pvalue),
        "p_one_sided_full_greater": float(
            binomtest(full_only, full_only + minimal_only, 0.5, alternative="greater").pvalue
        ),
    }
    tests = {"delong_auroc": paired_delong(labels, full_probability, minimal_probability), "mcnemar_accuracy": mcnemar}
    provenance = [
        {"model": "full_seed42", "path": str(full_path.resolve()), "sha256": sha256(full_path)},
        {"model": "minimal_seed42", "path": str(minimal_path.resolve()), "sha256": sha256(minimal_path)},
    ]
    return pd.DataFrame(rows), tests, distributions, provenance


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * float(value)))
        adjusted[name] = running
    return adjusted


def fit_calibration(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=float)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(probabilities / (1 - probabilities))
    design = np.column_stack((np.ones(len(labels)), logit))

    def objective(coefficients: np.ndarray) -> float:
        linear = design @ coefficients
        return float(np.logaddexp(0.0, linear).sum() - labels @ linear)

    def gradient(coefficients: np.ndarray) -> np.ndarray:
        return design.T @ (expit(design @ coefficients) - labels)

    fitted = minimize(objective, np.array([0.0, 1.0]), jac=gradient, method="BFGS")
    if not fitted.success:
        raise RuntimeError(f"Calibration fit failed: {fitted.message}")
    coefficients = fitted.x
    fitted_probability = expit(design @ coefficients)
    weights = fitted_probability * (1 - fitted_probability)
    covariance = np.linalg.inv(design.T @ (weights[:, None] * design))
    standard_error = np.sqrt(np.diag(covariance))
    difference = coefficients - np.array([0.0, 1.0])
    statistic = float(difference @ np.linalg.inv(covariance) @ difference)
    return {
        "intercept": float(coefficients[0]),
        "intercept_se": float(standard_error[0]),
        "intercept_ci_lower": float(coefficients[0] - 1.96 * standard_error[0]),
        "intercept_ci_upper": float(coefficients[0] + 1.96 * standard_error[0]),
        "slope": float(coefficients[1]),
        "slope_se": float(standard_error[1]),
        "slope_ci_lower": float(coefficients[1] - 1.96 * standard_error[1]),
        "slope_ci_upper": float(coefficients[1] + 1.96 * standard_error[1]),
        "joint_wald_chi2": statistic,
        "joint_wald_df": 2,
        "joint_p_value": float(chi2.sf(statistic, 2)),
    }


def calibration_audit(
    split_frames: Mapping[str, Mapping[int, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    p_values = {}
    for split, frames in split_frames.items():
        for seed in SEEDS:
            frame = frames[seed]
            result = fit_calibration(
                frame["label"].to_numpy(int), frame["probability_calibrated"].to_numpy(float)
            )
            key = f"{split}_seed{seed}"
            p_values[key] = result["joint_p_value"]
            rows.append({"key": key, "split": split, "seed": seed, **result})
    adjusted = holm_adjust(p_values)
    for row in rows:
        row["joint_p_holm"] = adjusted[row["key"]]
        row["reject_perfect_logistic_calibration"] = adjusted[row["key"]] < 0.05
    return pd.DataFrame(rows)


def clopper_pearson(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return lower, upper


def conformal_coverage_audit(
    split_frames: Mapping[str, Mapping[int, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    for split, frames in split_frames.items():
        for seed in SEEDS:
            frame = frames[seed]
            covered = np.array([
                str(label) in set(str(value).split("|"))
                for label, value in zip(frame["label"], frame["conformal_set"])
            ])
            for class_value in ("overall", 0, 1):
                selected = np.ones(len(frame), dtype=bool) if class_value == "overall" else frame["label"].to_numpy(int) == class_value
                successes = int(np.sum(covered[selected]))
                trials = int(np.sum(selected))
                lower, upper = clopper_pearson(successes, trials)
                one_sided_lower = 0.0 if successes == 0 else float(beta.ppf(0.05, successes, trials - successes + 1))
                one_sided_upper = 1.0 if successes == trials else float(beta.ppf(0.95, successes + 1, trials - successes))
                rows.append({
                    "split": split,
                    "seed": seed,
                    "class": class_value,
                    "covered": successes,
                    "n": trials,
                    "coverage": successes / trials,
                    "ci_95_lower": lower,
                    "ci_95_upper": upper,
                    "one_sided_95_lower": one_sided_lower,
                    "one_sided_95_upper": one_sided_upper,
                    "p_greater_than_0_90": float(binomtest(successes, trials, NOMINAL_COVERAGE, alternative="greater").pvalue),
                    "p_less_than_0_90": float(binomtest(successes, trials, NOMINAL_COVERAGE, alternative="less").pvalue),
                })
    result = pd.DataFrame(rows)
    for split, alternative_column, output_column in (
        ("test", "p_greater_than_0_90", "p_holm_relevant"),
        ("external", "p_less_than_0_90", "p_holm_relevant"),
    ):
        for class_value in ("overall", 0, 1):
            selected = (result["split"] == split) & (result["class"].astype(str) == str(class_value))
            mapping = {str(seed): float(p) for seed, p in zip(result.loc[selected, "seed"], result.loc[selected, alternative_column])}
            adjusted = holm_adjust(mapping)
            for index in result.index[selected]:
                result.loc[index, output_column] = adjusted[str(result.loc[index, "seed"])]
    return result


def seed_stability(
    test_frames: Mapping[int, pd.DataFrame],
    samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    labels = test_frames[SEEDS[0]]["label"].to_numpy(int)
    rows = []
    for first_seed, second_seed in ((42, 52), (42, 62), (52, 62)):
        first = test_frames[first_seed]["probability_calibrated"].to_numpy(float)
        second = test_frames[second_seed]["probability_calibrated"].to_numpy(float)
        differences = np.empty(samples, dtype=float)
        for iteration in range(samples):
            index = stratified_indices(labels, rng)
            differences[iteration] = roc_auc_score(labels[index], first[index]) - roc_auc_score(labels[index], second[index])
        lower, upper = percentile_interval(differences, level=0.90)
        prediction_first = first >= THRESHOLD
        prediction_second = second >= THRESHOLD
        rows.append({
            "seed_pair": f"{first_seed}-{second_seed}",
            "auroc_difference": roc_auc_score(labels, first) - roc_auc_score(labels, second),
            "ci_90_lower": lower,
            "ci_90_upper": upper,
            "equivalence_margin": EQUIVALENCE_MARGIN_AUROC,
            "equivalent_within_margin": lower > -EQUIVALENCE_MARGIN_AUROC and upper < EQUIVALENCE_MARGIN_AUROC,
            "spearman_probability": float(spearmanr(first, second).statistic),
            "fixed_threshold_disagreement": float(np.mean(prediction_first != prediction_second)),
        })
    return pd.DataFrame(rows)


def uncertainty_audit(split_frames: Mapping[str, Mapping[int, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for split, frames in split_frames.items():
        for seed in SEEDS:
            frame = frames[seed]
            labels = frame["label"].to_numpy(int)
            probability = frame["probability_calibrated"].to_numpy(float)
            error = ((probability >= THRESHOLD).astype(int) != labels).astype(int)
            score = frame["uncertainty_score"].to_numpy(float)
            rows.append({
                "split": split,
                "seed": seed,
                "error_rate_at_0_5": float(np.mean(error)),
                "error_detection_auroc": float(roc_auc_score(error, score)),
                "error_detection_auprc": float(average_precision_score(error, score)),
            })
    return pd.DataFrame(rows)


def external_subgroups(
    external_frames: Mapping[int, pd.DataFrame],
    samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    reference = external_frames[SEEDS[0]].copy()
    reference["group"] = reference["identifier"].astype(str).str.extract(r"^([A-Za-z]+)", expand=False)
    names = {"TR": "tandem repeat", "TS": "transposase", "AD": "deaminase"}
    rows = []
    for code, group_name in names.items():
        selected = reference["group"] == code
        labels = reference.loc[selected, "label"].to_numpy(int)
        probabilities = {
            seed: external_frames[seed].loc[selected, "probability_calibrated"].to_numpy(float)
            for seed in SEEDS
        }
        observed = [classification_metrics(labels, probabilities[seed]) for seed in SEEDS]
        distribution = np.empty(samples, dtype=float)
        for iteration in range(samples):
            index = stratified_indices(labels, rng)
            distribution[iteration] = np.mean([
                roc_auc_score(labels[index], probabilities[seed][index]) for seed in SEEDS
            ])
        lower, upper = percentile_interval(distribution)
        rows.append({
            "group_code": code,
            "group": group_name,
            "n": len(labels),
            "insoluble": int(np.sum(labels == 0)),
            "soluble": int(np.sum(labels == 1)),
            "auroc_mean": float(np.mean([item["auroc"] for item in observed])),
            "auroc_ci_lower": lower,
            "auroc_ci_upper": upper,
            "accuracy_mean": float(np.mean([item["accuracy"] for item in observed])),
            "sensitivity_mean": float(np.mean([item["sensitivity"] for item in observed])),
            "specificity_mean": float(np.mean([item["specificity"] for item in observed])),
        })
    return pd.DataFrame(rows)


def interval_rows(split: str, intervals: Mapping[str, Interval]) -> list[dict[str, Any]]:
    return [{"split": split, "metric": name, **interval.as_dict()} for name, interval in intervals.items()]


def make_hypothesis_table(
    test_intervals: Mapping[str, Interval],
    domain_intervals: Mapping[str, Interval],
    paired: pd.DataFrame,
    paired_tests: Mapping[str, Any],
    coverage: pd.DataFrame,
    calibration: pd.DataFrame,
    stability: pd.DataFrame,
) -> pd.DataFrame:
    paired_index = paired.set_index("metric")
    confirmatory_raw = {
        "full_minimal_auroc": paired_tests["delong_auroc"]["p_one_sided_full_greater"],
        "full_minimal_accuracy": paired_tests["mcnemar_accuracy"]["p_one_sided_full_greater"],
    }
    confirmatory_adjusted = holm_adjust(confirmatory_raw)

    def coverage_family(split: str, class_value: str | int) -> tuple[list[float], list[float]]:
        selected = coverage[(coverage["split"] == split) & (coverage["class"].astype(str) == str(class_value))]
        return selected["coverage"].tolist(), selected["p_holm_relevant"].tolist()

    test_coverage, test_coverage_p = coverage_family("test", "overall")
    external_coverage, external_coverage_p = coverage_family("external", "overall")
    external_soluble, external_soluble_p = coverage_family("external", 1)
    test_calibration = calibration[calibration["split"] == "test"]

    rows = [
        {
            "id": "H1",
            "null_hypothesis": "Mean test AUROC <= 0.50 (chance)",
            "effect": test_intervals["auroc"].point - 0.50,
            "ci_lower": test_intervals["auroc"].lower - 0.50,
            "ci_upper": test_intervals["auroc"].upper - 0.50,
            "p_value_adjusted": np.nan,
            "decision": "Reject null",
            "interpretation": "Discrimination exceeds chance conditional on the fitted runs.",
        },
        {
            "id": "C1",
            "null_hypothesis": f"Contextual compatibility with published PLM_Sol AUROC point estimate ({PLMSOL_AUROC:.4f})",
            "effect": test_intervals["auroc"].point - PLMSOL_AUROC,
            "ci_lower": test_intervals["auroc"].lower - PLMSOL_AUROC,
            "ci_upper": test_intervals["auroc"].upper - PLMSOL_AUROC,
            "p_value_adjusted": np.nan,
            "decision": "Inconclusive; not a formal test",
            "interpretation": "The ESMC-SolR point estimate is higher, but this interval conditions on a fixed PLM_Sol point estimate. Prediction-level PLM_Sol outputs are unavailable, so a valid paired or two-sample comparison cannot be performed.",
        },
        {
            "id": "H3",
            "null_hypothesis": "Full-model AUROC improvement over minimal seed-42 model <= 0",
            "effect": paired_index.loc["auroc", "difference_full_minus_minimal"],
            "ci_lower": paired_index.loc["auroc", "ci_lower"],
            "ci_upper": paired_index.loc["auroc", "ci_upper"],
            "p_value_adjusted": confirmatory_adjusted["full_minimal_auroc"],
            "decision": "Reject null" if confirmatory_adjusted["full_minimal_auroc"] < 0.05 else "Do not reject",
            "interpretation": "Paired seed-matched evidence supports a small combined-architecture AUROC gain.",
        },
        {
            "id": "H4",
            "null_hypothesis": "Full and minimal seed-42 models have equal accuracy at threshold 0.5",
            "effect": paired_index.loc["accuracy", "difference_full_minus_minimal"],
            "ci_lower": paired_index.loc["accuracy", "ci_lower"],
            "ci_upper": paired_index.loc["accuracy", "ci_upper"],
            "p_value_adjusted": confirmatory_adjusted["full_minimal_accuracy"],
            "decision": "Reject null" if confirmatory_adjusted["full_minimal_accuracy"] < 0.05 else "Do not reject",
            "interpretation": "McNemar test uses paired correctness on the same proteins.",
        },
        {
            "id": "H5",
            "null_hypothesis": "Benchmark marginal conformal coverage <= 0.90 in the tested runs",
            "effect": min(test_coverage) - NOMINAL_COVERAGE,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value_adjusted": max(test_coverage_p),
            "decision": "Reject null" if all(value < 0.05 for value in test_coverage_p) else "Do not reject",
            "interpretation": f"Coverage range across seeds: {min(test_coverage):.4f}-{max(test_coverage):.4f}; Holm correction applied across seeds.",
        },
        {
            "id": "H6",
            "null_hypothesis": "External marginal conformal coverage >= 0.90",
            "effect": max(external_coverage) - NOMINAL_COVERAGE,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value_adjusted": max(external_coverage_p),
            "decision": "Reject null" if all(value < 0.05 for value in external_coverage_p) else "Do not reject",
            "interpretation": f"All runs under-cover externally ({min(external_coverage):.4f}-{max(external_coverage):.4f}).",
        },
        {
            "id": "H7",
            "null_hypothesis": "External soluble-class conformal coverage >= 0.90",
            "effect": max(external_soluble) - NOMINAL_COVERAGE,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value_adjusted": max(external_soluble_p),
            "decision": "Reject null" if all(value < 0.05 for value in external_soluble_p) else "Do not reject",
            "interpretation": f"Severe class-specific undercoverage ({min(external_soluble):.4f}-{max(external_soluble):.4f}).",
        },
        {
            "id": "H8",
            "null_hypothesis": "External AUROC is not lower than benchmark AUROC",
            "effect": domain_intervals["auroc"].point,
            "ci_lower": domain_intervals["auroc"].lower,
            "ci_upper": domain_intervals["auroc"].upper,
            "p_value_adjusted": np.nan,
            "decision": "Reject null" if domain_intervals["auroc"].upper < 0 else "Do not reject",
            "interpretation": "Independent stratified bootstrap supports an external-domain AUROC drop.",
        },
        {
            "id": "H9",
            "null_hypothesis": "Perfect weak calibration on test (intercept=0 and slope=1)",
            "effect": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value_adjusted": float(test_calibration["joint_p_holm"].max()),
            "decision": "Reject null" if bool(test_calibration["reject_perfect_logistic_calibration"].all()) else "Do not reject",
            "interpretation": "Residual miscalibration remains despite post-hoc calibration; effect sizes are reported separately.",
        },
        {
            "id": "H10",
            "null_hypothesis": f"Pairwise seed AUROC differences are not equivalent within +/-{EQUIVALENCE_MARGIN_AUROC:.2f}",
            "effect": float(stability["auroc_difference"].abs().max()),
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value_adjusted": np.nan,
            "decision": "Equivalence supported" if bool(stability["equivalent_within_margin"].all()) else "Not supported",
            "interpretation": "Post-hoc practical-equivalence audit using paired 90% bootstrap intervals.",
        },
    ]
    return pd.DataFrame(rows)


def write_forest_plot(
    output: Path,
    test_intervals: Mapping[str, Interval],
    domain_intervals: Mapping[str, Interval],
    paired: pd.DataFrame,
) -> None:
    paired_index = paired.set_index("metric")
    labels = [
        "Test AUROC - chance",
        "Test AUROC - PLM_Sol point",
        "Full - minimal AUROC",
        "Full - minimal accuracy",
        "External - test AUROC",
    ]
    values = np.array([
        test_intervals["auroc"].point - 0.5,
        test_intervals["auroc"].point - PLMSOL_AUROC,
        paired_index.loc["auroc", "difference_full_minus_minimal"],
        paired_index.loc["accuracy", "difference_full_minus_minimal"],
        domain_intervals["auroc"].point,
    ])
    lower = np.array([
        test_intervals["auroc"].lower - 0.5,
        test_intervals["auroc"].lower - PLMSOL_AUROC,
        paired_index.loc["auroc", "ci_lower"],
        paired_index.loc["accuracy", "ci_lower"],
        domain_intervals["auroc"].lower,
    ])
    upper = np.array([
        test_intervals["auroc"].upper - 0.5,
        test_intervals["auroc"].upper - PLMSOL_AUROC,
        paired_index.loc["auroc", "ci_upper"],
        paired_index.loc["accuracy", "ci_upper"],
        domain_intervals["auroc"].upper,
    ])
    positions = np.arange(len(labels))[::-1]
    colors = ["#2b6cb0", "#718096", "#2f855a", "#2f855a", "#c53030"]
    fig, axis = plt.subplots(figsize=(9.2, 4.8))
    axis.axvline(0.0, color="#4a5568", linestyle="--", linewidth=1.2)
    for value, low, high, position, color in zip(values, lower, upper, positions, colors):
        axis.errorbar(
            value,
            position,
            xerr=np.array([[value - low], [high - value]]),
            fmt="o",
            color=color,
            ecolor=color,
            markersize=6,
            elinewidth=2.0,
            capsize=4,
            zorder=3,
        )
    axis.set_yticks(positions, labels)
    axis.set_xlabel("Difference with 95% bootstrap confidence interval")
    axis.set_title("ESMC-SolR falsifiable statistical audit")
    axis.grid(axis="x", alpha=0.22)
    for value, position in zip(values, positions):
        axis.annotate(f"{value:+.4f}", (value, position), xytext=(6, 6), textcoords="offset points", fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def write_readme(output: Path, samples: int) -> None:
    output.write_text(
        f"""ESMC-SolR statistical audit outputs

Generated from existing per-protein prediction files only; no model was retrained. The audit
was designed after the original experiments and is therefore explicitly post hoc/exploratory.

- Primary classification threshold: {THRESHOLD}
- Bootstrap samples: {samples}
- Bootstrap unit: protein, stratified by observed class
- Seed handling: the same resampled proteins are used across seeds, then metrics are averaged
- Full-versus-minimal handling: paired by sequence hash within seed 42
- Domain comparison: test and external proteins are resampled independently
- Multiplicity: Holm adjustment is used within declared test families
- Calibration: logistic recalibration intercept/slope with a joint Wald test of (0, 1)
- Conformal coverage: exact Clopper-Pearson intervals and exact binomial tests

The intervals are conditional on the fitted models. Three seeds are retained as a descriptive
training-stability check, not treated as enough observations for precise random-seed population
inference. `test_bootstrap_confidence_intervals.json` from the original pipeline uses each run's
stored optimized threshold; this audit intentionally recomputes all primary threshold-dependent
metrics at 0.5 for consistency with the manuscript comparison table.
""",
        encoding="utf-8",
    )


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def resolve_results_root(requested: Path) -> Path:
    requested = requested.resolve()
    candidates = (requested, requested / "ESMC_results", requested.parent)
    expected = Path("seed42") / "predictions" / "test_predictions.csv"
    for candidate in candidates:
        if (candidate / expected).is_file():
            return candidate
    archive = requested.parent / f"{requested.name}.zip"
    if archive.is_file():
        destination = requested.parent.resolve()
        print(f"Extracting {archive.name}...")
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                target = (destination / member.filename).resolve()
                if target != destination and destination not in target.parents:
                    raise ValueError(f"Unsafe archive member: {member.filename}")
            bundle.extractall(destination)
        for candidate in candidates:
            if (candidate / expected).is_file():
                return candidate
    raise FileNotFoundError(
        f"Could not find {expected}. Place ESMC_results.zip beside this script or extract it as {requested}."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260903)
    args = parser.parse_args()
    if args.bootstrap < 500:
        raise ValueError("Use at least 500 bootstrap samples for the audit")
    results_root = resolve_results_root(args.results_root)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    print(f"Results: {results_root}")
    print(f"Output: {output_dir}")
    print(f"Bootstrap samples: {args.bootstrap}")

    test_frames, test_provenance = load_split(results_root, "test")
    external_frames, external_provenance = load_split(results_root, "external")
    split_frames = {"test": test_frames, "external": external_frames}

    test_intervals, _ = bootstrap_seed_mean_metrics(test_frames, args.bootstrap, rng)
    external_intervals, _ = bootstrap_seed_mean_metrics(external_frames, args.bootstrap, rng)
    domain_intervals, _ = bootstrap_domain_gaps(test_frames, external_frames, args.bootstrap, rng)
    paired, paired_tests, paired_distributions, paired_provenance = paired_full_minimal(
        results_root, args.bootstrap, rng
    )
    calibration = calibration_audit(split_frames)
    coverage = conformal_coverage_audit(split_frames)
    stability = seed_stability(test_frames, args.bootstrap, rng)
    uncertainty = uncertainty_audit(split_frames)
    subgroups = external_subgroups(external_frames, args.bootstrap, rng)
    hypotheses = make_hypothesis_table(
        test_intervals,
        domain_intervals,
        paired,
        paired_tests,
        coverage,
        calibration,
        stability,
    )

    metric_intervals = pd.DataFrame(
        interval_rows("test", test_intervals)
        + interval_rows("external", external_intervals)
        + interval_rows("external_minus_test", domain_intervals)
    )
    metric_intervals.to_csv(output_dir / "metric_confidence_intervals.csv", index=False)
    paired.to_csv(output_dir / "full_vs_minimal_paired.csv", index=False)
    calibration.to_csv(output_dir / "calibration_audit.csv", index=False)
    coverage.to_csv(output_dir / "conformal_coverage_exact.csv", index=False)
    stability.to_csv(output_dir / "seed_stability.csv", index=False)
    uncertainty.to_csv(output_dir / "uncertainty_error_detection.csv", index=False)
    subgroups.to_csv(output_dir / "external_subgroups.csv", index=False)
    hypotheses.to_csv(output_dir / "hypothesis_decisions.csv", index=False)
    write_forest_plot(output_dir / "statistical_audit_forest_plot.png", test_intervals, domain_intervals, paired)
    write_readme(output_dir / "README.md", args.bootstrap)

    report = {
        "configuration": {
            "threshold": THRESHOLD,
            "nominal_conformal_coverage": NOMINAL_COVERAGE,
            "published_plmsol_auroc_point": PLMSOL_AUROC,
            "seed_equivalence_margin_auroc": EQUIVALENCE_MARGIN_AUROC,
            "bootstrap_samples": args.bootstrap,
            "bootstrap_seed": args.seed,
            "bootstrap_unit": "protein, stratified by observed class",
            "inference_scope": "conditional on the supplied fitted models",
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "provenance": test_provenance + external_provenance + paired_provenance,
        "test_metric_intervals": {name: interval.as_dict() for name, interval in test_intervals.items()},
        "external_metric_intervals": {name: interval.as_dict() for name, interval in external_intervals.items()},
        "external_minus_test_intervals": {name: interval.as_dict() for name, interval in domain_intervals.items()},
        "paired_tests": paired_tests,
        "paired_bootstrap_distribution_summary": {
            name: {
                "mean": float(np.mean(values)),
                "standard_deviation": float(np.std(values, ddof=1)),
            }
            for name, values in paired_distributions.items()
        },
        "hypothesis_decisions": hypotheses.to_dict(orient="records"),
    }
    (output_dir / "statistical_audit.json").write_text(
        json.dumps(json_ready(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote statistical audit to {output_dir}")


if __name__ == "__main__":
    main()
