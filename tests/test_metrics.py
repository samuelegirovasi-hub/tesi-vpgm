import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from metrics import (
    adaptive_ece,
    apply_temperature,
    compute_binary_discordance_metrics,
    compute_multiclass_metrics,
    fit_temperature,
    macro_f1,
    multiclass_brier_score,
    multiclass_nll,
    paired_cluster_bootstrap_ci,
    softmax,
)


def test_softmax_and_temperature_properties():
    """Verifica normalizzazione, invarianza per traslazione e direzione di T < 1 vs T > 1."""
    logits = np.array([[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    probs = softmax(logits)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(probs[1], [0.25, 0.25, 0.25, 0.25], atol=1e-12)

    # Aggiungere una costante a tutti i logit non deve cambiare le probabilità
    assert np.allclose(softmax(logits + 100.0), probs, atol=1e-12)

    # T = 1 coincide con softmax; T < 1 concentra la massa; T > 1 la appiattisce
    p_t1 = apply_temperature(logits, 1.0)
    p_sharp = apply_temperature(logits, 0.5)
    p_flat = apply_temperature(logits, 2.0)

    assert np.allclose(p_t1, probs, atol=1e-12)
    assert p_sharp[0, 0] > p_t1[0, 0] > p_flat[0, 0]
    assert np.argmax(p_sharp[0]) == np.argmax(p_t1[0]) == np.argmax(p_flat[0]) == 0


def test_multiclass_nll_known_result():
    """
    Caso sintetico calcolato a mano:
      - campione 0 (y=0): p_true = 0.8 -> -ln(0.8)
      - campione 1 (y=1): p_true = 0.5 -> -ln(0.5)
      Media esatta = -0.5 * (ln(0.8) + ln(0.5))
    """
    y_true = np.array([0, 1], dtype=np.int64)
    probs = np.array(
        [
            [0.8, 0.2, 0.0, 0.0],
            [0.1, 0.5, 0.2, 0.2],
        ],
        dtype=np.float64,
    )
    expected = -0.5 * (math.log(0.8) + math.log(0.5))
    assert math.isclose(multiclass_nll(y_true, probs), expected, rel_tol=1e-9, abs_tol=1e-9)


def test_multiclass_brier_known_result():
    """
    Brier multiclasse (somma sui 4 stati, range [0, 2]) calcolato a mano:
      - campione 0 (y=0, one-hot [1,0,0,0], p=[0.7,0.1,0.1,0.1]):
          (-0.3)^2 + 0.1^2 + 0.1^2 + 0.1^2 = 0.09 + 0.03 = 0.12
      - campione 1 (y=1, one-hot [0,1,0,0], p=[0.2,0.6,0.1,0.1]):
          0.2^2 + (-0.4)^2 + 0.1^2 + 0.1^2 = 0.04 + 0.16 + 0.02 = 0.22
      Media esatta = (0.12 + 0.22) / 2 = 0.17
    """
    y_true = np.array([0, 1], dtype=np.int64)
    probs = np.array(
        [
            [0.7, 0.1, 0.1, 0.1],
            [0.2, 0.6, 0.1, 0.1],
        ],
        dtype=np.float64,
    )
    assert math.isclose(multiclass_brier_score(y_true, probs), 0.17, rel_tol=1e-9, abs_tol=1e-9)


def test_macro_f1_known_result():
    """
    8 campioni su 4 classi (2 per classe); solo il campione 5 (vero=2) è predetto come 3:
      - classe 0: F1 = 1.0
      - classe 1: F1 = 1.0
      - classe 2: P = 1/1, R = 1/2 -> F1 = 2/3
      - classe 3: P = 2/3, R = 2/2 -> F1 = 4/5 = 0.8
      Macro-F1 esatta = (1 + 1 + 2/3 + 4/5) / 4 = 13 / 15
    """
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    pred_cls = [0, 0, 1, 1, 2, 3, 3, 3]
    probs = np.full((8, 4), 0.05, dtype=np.float64)
    for i, c in enumerate(pred_cls):
        probs[i, c] = 0.85

    expected = 13.0 / 15.0
    assert math.isclose(macro_f1(y_true, probs), expected, rel_tol=1e-9, abs_tol=1e-9)


def test_adaptive_ece_known_results():
    """
    Verifica aECE con 2 bin di uguale dimensione su 4 campioni:
      1) Caso perfettamente calibrato:
         - Bin 1 (conf=0.50, 1 giusto e 1 sbagliato -> acc=0.50): scarto = 0.00
         - Bin 2 (conf=1.00, 2 giusti su 2         -> acc=1.00): scarto = 0.00
         -> aECE esatto = 0.00
      2) Caso miscalibrato noto:
         - Bin 1 (conf=0.60, 0 giusti su 2 -> acc=0.00): scarto = 0.60
         - Bin 2 (conf=0.80, 2 giusti su 2 -> acc=1.00): scarto = 0.20
         -> aECE esatto = 0.5 * 0.60 + 0.5 * 0.20 = 0.40
    """
    y_cal = np.array([0, 1, 2, 3], dtype=np.int64)
    p_cal = np.array(
        [
            [0.50, 0.40, 0.05, 0.05],  # pred 0 -> giusto
            [0.50, 0.40, 0.05, 0.05],  # pred 0 -> sbagliato
            [0.00, 0.00, 1.00, 0.00],  # pred 2 -> giusto
            [0.00, 0.00, 0.00, 1.00],  # pred 3 -> giusto
        ],
        dtype=np.float64,
    )
    assert math.isclose(adaptive_ece(y_cal, p_cal, n_bins=2), 0.0, abs_tol=1e-9)

    y_mis = np.array([1, 1, 2, 3], dtype=np.int64)
    p_mis = np.array(
        [
            [0.60, 0.20, 0.10, 0.10],  # pred 0 -> sbagliato (conf 0.60)
            [0.60, 0.20, 0.10, 0.10],  # pred 0 -> sbagliato (conf 0.60)
            [0.05, 0.05, 0.80, 0.10],  # pred 2 -> giusto    (conf 0.80)
            [0.05, 0.05, 0.10, 0.80],  # pred 3 -> giusto    (conf 0.80)
        ],
        dtype=np.float64,
    )
    assert math.isclose(adaptive_ece(y_mis, p_mis, n_bins=2), 0.40, rel_tol=1e-9, abs_tol=1e-9)


def test_fit_temperature_recovers_over_and_under_confidence():
    """
    Verifica che fit_temperature:
      - stimi T > 1 su logit artificialmente sovraconfidenti (con errori) riducendo la NLL;
      - stimi T < 1 su logit sottoconfidenti (100% corretti ma piatti) riducendo la NLL.
    """
    # 1) Modello sovraconfidente: 8 corretti e 2 errori con logit molto grandi
    y_over = np.array([0] * 8 + [1] * 2, dtype=np.int64)
    logits_over = np.tile(np.array([6.0, 0.0, -2.0, -2.0]), (10, 1))
    T_over = fit_temperature(logits_over, y_over)
    assert T_over > 1.0
    assert multiclass_nll(y_over, apply_temperature(logits_over, T_over)) < multiclass_nll(
        y_over, softmax(logits_over)
    )

    # 2) Modello sottoconfidente: sempre corretto ma con logit quasi piatti
    y_under = np.array([0, 1, 2, 3] * 5, dtype=np.int64)
    logits_under = np.zeros((len(y_under), 4), dtype=np.float64)
    for i, c in enumerate(y_under):
        logits_under[i, c] = 0.3
    T_under = fit_temperature(logits_under, y_under)
    assert T_under < 1.0
    assert multiclass_nll(y_under, apply_temperature(logits_under, T_under)) < multiclass_nll(
        y_under, softmax(logits_under)
    )


def test_binary_discordance_metrics_known_results():
    """Verifica AUROC, Brier binario e NLL binaria su separazione perfetta e su caso costante 0.5."""
    y_bin = np.array([0, 0, 1, 1], dtype=np.int64)

    # Separazione perfetta: p = [0.1, 0.2, 0.8, 0.9]
    p_good = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    res_good = compute_binary_discordance_metrics(y_bin, p_good)
    expected_brier = (0.1**2 + 0.2**2 + 0.2**2 + 0.1**2) / 4.0  # 0.025
    expected_nll = -0.25 * (math.log(0.9) + math.log(0.8) + math.log(0.8) + math.log(0.9))
    assert math.isclose(res_good["auroc"], 1.0, abs_tol=1e-9)
    assert math.isclose(res_good["brier"], expected_brier, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(res_good["nll"], expected_nll, rel_tol=1e-9, abs_tol=1e-9)

    # Predizioni costanti 0.5 -> AUROC = 0.5, Brier = 0.25, NLL = ln(2)
    p_const = np.full(4, 0.5, dtype=np.float64)
    res_const = compute_binary_discordance_metrics(y_bin, p_const)
    assert math.isclose(res_const["auroc"], 0.5, abs_tol=1e-9)
    assert math.isclose(res_const["brier"], 0.25, abs_tol=1e-9)
    assert math.isclose(res_const["nll"], math.log(2.0), rel_tol=1e-9, abs_tol=1e-9)


def test_paired_cluster_bootstrap_ci_known_and_deterministic():
    """
    Verifica il bootstrap appaiato a grappoli su tre casi:
      1) Modelli identici -> diff = 0 e IC = [0, 0].
      2) Miglioramento costante identico in tutti i cluster -> diff = ci_low = ci_high = ln(0.5/0.8).
      3) Miglioramento con variabilità tra cluster -> ci_low < diff < ci_high < 0 e determinismo con stesso seed.
    """
    n_clusters = 20
    cluster_ids = np.repeat([f"img_{i:012x}" for i in range(n_clusters)], 2)
    y_true = np.zeros(2 * n_clusters, dtype=np.int64)

    p_a = np.tile(np.array([0.5, 0.2, 0.2, 0.1]), (2 * n_clusters, 1))
    p_b = np.tile(np.array([0.8, 0.1, 0.05, 0.05]), (2 * n_clusters, 1))

    # 1) Modelli identici
    ci_zero = paired_cluster_bootstrap_ci(
        y_true, p_a, p_a, cluster_ids, multiclass_nll, n_resamples=300, alpha=0.05, seed=42
    )
    assert math.isclose(ci_zero["diff_b_minus_a"], 0.0, abs_tol=1e-12)
    assert math.isclose(ci_zero["ci_low"], 0.0, abs_tol=1e-12)
    assert math.isclose(ci_zero["ci_high"], 0.0, abs_tol=1e-12)

    # 2) Differenza costante in ogni cluster: NLL_B - NLL_A = -ln(0.8) - (-ln(0.5)) = ln(0.625)
    ci_const = paired_cluster_bootstrap_ci(
        y_true, p_a, p_b, cluster_ids, multiclass_nll, n_resamples=300, alpha=0.05, seed=42
    )
    expected_diff = math.log(0.5 / 0.8)
    assert math.isclose(ci_const["diff_b_minus_a"], expected_diff, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ci_const["ci_low"], expected_diff, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ci_const["ci_high"], expected_diff, rel_tol=1e-9, abs_tol=1e-9)

    # 3) Variabilità tra cluster + determinismo esatto a parità di seed
    p_b_var = p_b.copy()
    for c in range(n_clusters):
        p_true_c = 0.70 + 0.01 * c  # varia tra 0.70 e 0.89 nei 20 cluster
        rem = (1.0 - p_true_c) / 3.0
        p_b_var[2 * c : 2 * c + 2] = [p_true_c, rem, rem, rem]

    ci_1 = paired_cluster_bootstrap_ci(
        y_true, p_a, p_b_var, cluster_ids, multiclass_nll, n_resamples=500, alpha=0.05, seed=123
    )
    ci_2 = paired_cluster_bootstrap_ci(
        y_true, p_a, p_b_var, cluster_ids, multiclass_nll, n_resamples=500, alpha=0.05, seed=123
    )
    assert ci_1 == ci_2
    assert ci_1["ci_low"] < ci_1["diff_b_minus_a"] < ci_1["ci_high"] < 0.0


def test_compute_multiclass_metrics_wrapper_consistency():
    """Controlla che il dizionario aggregato coincida con le singole funzioni."""
    y_true = np.array([0, 1, 2, 3], dtype=np.int64)
    probs = np.array(
        [
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.1, 0.1, 0.7],
        ],
        dtype=np.float64,
    )
    out = compute_multiclass_metrics(y_true, probs, ece_n_bins=2)
    assert out["n"] == 4
    assert math.isclose(out["accuracy"], 1.0, abs_tol=1e-9)
    assert math.isclose(out["macro_f1"], 1.0, abs_tol=1e-9)
    assert math.isclose(out["nll"], -math.log(0.7), rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(out["brier"], 0.12, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(out["adaptive_ece"], 0.30, rel_tol=1e-9, abs_tol=1e-9)


if __name__ == "__main__":
    tests = [
        test_softmax_and_temperature_properties,
        test_multiclass_nll_known_result,
        test_multiclass_brier_known_result,
        test_macro_f1_known_result,
        test_adaptive_ece_known_results,
        test_fit_temperature_recovers_over_and_under_confidence,
        test_binary_discordance_metrics_known_results,
        test_paired_cluster_bootstrap_ci_known_and_deterministic,
        test_compute_multiclass_metrics_wrapper_consistency,
    ]
    for fn in tests:
        fn()
        print(f"✅ PASS: {fn.__name__}")
    print("\n🎉 Tutti i 9 test unitari su src/metrics.py sono SUPERATI!")