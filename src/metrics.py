"""
Modulo centralizzato delle metriche di valutazione, calibrazione e incertezza
per la tesi vPGM (Fasi 2, 4, 5 e 6).
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, roc_auc_score


EPS = 1e-12


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax numericamente stabile."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Applica Temperature Scaling (p = softmax(logits / T))."""
    if temperature <= 0:
        raise ValueError(f"La temperatura deve essere positiva, ricevuto {temperature}")
    return softmax(np.asarray(logits, dtype=np.float64) / float(temperature), axis=-1)


def multiclass_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Negative Log-Likelihood (cross-entropy media) multiclasse."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def fit_temperature(
    logits_cal: np.ndarray,
    y_true_cal: np.ndarray,
    bounds: Tuple[float, float] = (0.05, 10.0),
) -> float:
    """Stima la temperatura ottima T* minimizzando la NLL su PV-cal-prob."""
    logits_cal = np.asarray(logits_cal, dtype=np.float64)
    y_true_cal = np.asarray(y_true_cal, dtype=int)

    def objective(log_t: float) -> float:
        t = float(np.exp(log_t))
        return multiclass_nll(y_true_cal, apply_temperature(logits_cal, t))

    res = minimize_scalar(
        objective,
        bounds=(np.log(bounds[0]), np.log(bounds[1])),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(np.exp(res.x))


def macro_f1(y_true: np.ndarray, probs_or_preds: np.ndarray, n_classes: int = 4) -> float:
    """Macro-F1 su tutte le classi canoniche."""
    arr = np.asarray(probs_or_preds)
    y_pred = np.argmax(arr, axis=-1) if arr.ndim == 2 else arr.astype(int)
    return float(
        f1_score(
            np.asarray(y_true, dtype=int),
            y_pred,
            labels=list(range(n_classes)),
            average="macro",
            zero_division=0,
        )
    )


def per_class_f1(
    y_true: np.ndarray,
    probs_or_preds: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    """F1 separata per ciascuna classe."""
    arr = np.asarray(probs_or_preds)
    y_pred = np.argmax(arr, axis=-1) if arr.ndim == 2 else arr.astype(int)
    scores = f1_score(
        np.asarray(y_true, dtype=int),
        y_pred,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0,
    )
    return {name: float(s) for name, s in zip(class_names, scores)}


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """
    Brier score multiclasse: media su i di sum_k (p_{ik} - 1[y_i == k])^2.
    Varia in [0, 2]; 0 indica predizioni perfette e perfettamente calibrate.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    n, k = p.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def adaptive_ece_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, List[Dict[str, float]]]:
    """
    Adaptive Expected Calibration Error (ECE adattivo a bin di uguale numerosità)
    calcolato sulla confidenza massima p_hat = max_k p_{ik}.
    Restituisce (ece, lista_bin) per i diagrammi di affidabilità.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    confidences = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == y).astype(np.float64)

    order = np.argsort(confidences, kind="mergesort")
    conf_sorted = confidences[order]
    corr_sorted = correct[order]

    n = len(y)
    splits = np.array_split(np.arange(n), min(n_bins, n))
    ece = 0.0
    bins_info: List[Dict[str, float]] = []

    for b_idx, idxs in enumerate(splits):
        if len(idxs) == 0:
            continue
        b_conf = float(np.mean(conf_sorted[idxs]))
        b_acc = float(np.mean(corr_sorted[idxs]))
        b_weight = len(idxs) / n
        ece += b_weight * abs(b_acc - b_conf)
        bins_info.append({
            "bin": b_idx,
            "count": int(len(idxs)),
            "min_conf": float(conf_sorted[idxs[0]]),
            "max_conf": float(conf_sorted[idxs[-1]]),
            "mean_conf": b_conf,
            "accuracy": b_acc,
            "gap": abs(b_acc - b_conf),
        })

    return float(ece), bins_info


def adaptive_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    ece, _ = adaptive_ece_bins(y_true, probs, n_bins=n_bins)
    return ece


def compute_multiclass_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: Optional[List[str]] = None,
    ece_n_bins: int = 10,
) -> Dict[str, object]:
    """Calcola il set completo di metriche multiclasse (Macro-F1, Acc, NLL, Brier, ECE adattivo)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    n_classes = p.shape[1]
    preds = np.argmax(p, axis=1)
    out: Dict[str, object] = {
        "n": int(len(y)),
        "accuracy": float(np.mean(preds == y)),
        "macro_f1": macro_f1(y, p, n_classes=n_classes),
        "nll": multiclass_nll(y, p),
        "brier": multiclass_brier_score(y, p),
        "adaptive_ece": adaptive_ece(y, p, n_bins=ece_n_bins),
    }
    if class_names is not None:
        out["per_class_f1"] = per_class_f1(y, p, class_names)
    return out


def compute_binary_discordance_metrics(y_true_d: np.ndarray, probs_d: np.ndarray) -> Dict[str, float]:
    """Metriche binarie per la rilevazione della discordanza D (AUROC, NLL, Brier)."""
    y = np.asarray(y_true_d, dtype=int)
    p = np.clip(np.asarray(probs_d, dtype=np.float64), EPS, 1.0 - EPS)
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    return {"n": int(len(y)), "auroc": auroc, "nll": nll, "brier": brier}


def paired_cluster_bootstrap_ci(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    cluster_ids: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Bootstrap appaiato a grappoli (cluster = base_image_id) per stimare la differenza
    delta = metric(B) - metric(A) con intervallo di confidenza al (1 - alpha)%.
    """
    y = np.asarray(y_true)
    pa = np.asarray(probs_a)
    pb = np.asarray(probs_b)
    clusters = np.asarray(cluster_ids)

    point_a = float(metric_fn(y, pa))
    point_b = float(metric_fn(y, pb))
    point_diff = point_b - point_a

    # Mappa ogni cluster ai propri indici di riga
    unique_clusters, inv = np.unique(clusters, return_inverse=True)
    n_clusters = len(unique_clusters)
    cluster_rows = [np.where(inv == c)[0] for c in range(n_clusters)]

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    vals_a = np.empty(n_resamples, dtype=np.float64)
    vals_b = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([cluster_rows[c] for c in sampled])
        ma = float(metric_fn(y[idx], pa[idx]))
        mb = float(metric_fn(y[idx], pb[idx]))
        vals_a[b] = ma
        vals_b[b] = mb
        diffs[b] = mb - ma

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "metric_a": point_a,
        "metric_b": point_b,
        "diff_b_minus_a": point_diff,
        "ci_low": float(np.nanpercentile(diffs, lo_q)),
        "ci_high": float(np.nanpercentile(diffs, hi_q)),
        "a_ci_low": float(np.nanpercentile(vals_a, lo_q)),
        "a_ci_high": float(np.nanpercentile(vals_a, hi_q)),
        "b_ci_low": float(np.nanpercentile(vals_b, lo_q)),
        "b_ci_high": float(np.nanpercentile(vals_b, hi_q)),
        "n_clusters": int(n_clusters),
        "n_resamples": int(n_resamples),
    }


def save_reliability_diagram(
    y_true: np.ndarray,
    series: Dict[str, np.ndarray],
    out_path: Path,
    title: str,
    n_bins: int = 10,
) -> None:
    """Salva un diagramma di affidabilità (ECE adattivo) confrontando uno o più modelli."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Calibrazione perfetta")

    markers = ["o", "s", "^", "D"]
    for idx, (label, probs) in enumerate(series.items()):
        ece, bins_info = adaptive_ece_bins(y_true, probs, n_bins=n_bins)
        xs = [b["mean_conf"] for b in bins_info]
        ys = [b["accuracy"] for b in bins_info]
        ax.plot(
            xs,
            ys,
            marker=markers[idx % len(markers)],
            linewidth=1.8,
            markersize=6,
            label=f"{label} (aECE={ece:.4f})",
        )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Confidenza media del bin (max p)")
    ax.set_ylabel("Accuratezza empirica del bin")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)