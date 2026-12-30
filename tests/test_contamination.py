import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"
CONFIG_PATH = CONFIGS_DIR / "generator_config.yaml"
MANIFEST_DIR = ROOT / "data_manifests"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = RESULTS_DIR / "artifacts"

CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
CANONICAL_CLASSES = CFG["classes"]["canonical_order"]
ATTRIBUTE_NAMES = CFG["notes"]["attribute_names"]
WEATHER_VARS = list(CFG["weather"]["variables"].keys())

FORBIDDEN_REGEXES = [
    re.compile(pat, flags=re.IGNORECASE) for pat in CFG["notes"]["forbidden_patterns"]
]
FORBIDDEN_KEYS = {
    "true_class",
    "confounding_class",
    "scenario",
    "is_discordant",
    "altered_source",
    "weather_profile_class",
    "note_profile_class",
    "rule_id",
    "canonical_label",
    "intervention_is_noop",
    "intervention_text_is_noop",
}

OPAQUE_IMG_ID_RE = re.compile(r"^img_[0-9a-f]{12}$")
OPAQUE_CASE_ID_RE = re.compile(r"^c_[0-9a-f]{12}$")
SCENARIO_HINT_RE = re.compile(
    r"(_coh\b|_dis\b|\bcoh\b|\bdis\b|\bswap\b|\bcoherent\b|\bdiscordant\b)",
    flags=re.IGNORECASE,
)


def _find_forbidden(text: str):
    return [rx.pattern for rx in FORBIDDEN_REGEXES if rx.search(text)]


def test_required_configs_and_artifacts_exist():
    """Verifica la presenza di configurazioni, manifesti, report e artefatti versionabili."""
    required_files = [
        CONFIGS_DIR / "vision_config.yaml",
        CONFIGS_DIR / "generator_config.yaml",
        CONFIGS_DIR / "generator_config_v1.0.0.yaml",
        MANIFEST_DIR / "manifest.csv",
        MANIFEST_DIR / "manual_qc_exclusions.csv",
        MANIFEST_DIR / "cross_split_phash_groups.csv",
        MANIFEST_DIR / "synthetic_audit_records.csv",
        MANIFEST_DIR / "synthetic_intra_class_swap_audit.csv",
        MANIFEST_DIR / "llm_subsets.json",
        ARTIFACTS_DIR / "b0_linear_weights.npz",
        ARTIFACTS_DIR / "vision_dev_cal_logits.npz",
        ARTIFACTS_DIR / "b2_model_params.npz",
        ARTIFACTS_DIR / "b2_dev_cal_predictions.npz",
        RESULTS_DIR / "gate3_contamination_audit.json",
        RESULTS_DIR / "noop_interventions_summary.json",
        RESULTS_DIR / "b2_dev_summary.json",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required_files if not p.exists()]
    assert not missing, f"File richiesti mancanti: {missing}"


def test_generator_yaml_is_clean_and_valid():
    """Verifica pesi miscela = 1, probabilità attributi a somma 1 e zero termini vietati nel YAML."""
    w_trunc = float(CFG["weather"]["sampling"]["truncated_normal_weight"])
    w_unif = float(CFG["weather"]["sampling"]["uniform_weight"])
    assert abs((w_trunc + w_unif) - 1.0) < 1e-6

    for attr in ATTRIBUTE_NAMES:
        spec = CFG["notes"]["attribute_probabilities"][attr]
        for cls in CANONICAL_CLASSES:
            assert abs(sum(spec[cls]) - 1.0) < 1e-6, f"Somma != 1 in {attr}/{cls}"
        for _, clauses in CFG["notes"]["verbalization_clauses"][attr].items():
            for clause in clauses:
                assert not _find_forbidden(clause), f"Parola vietata nel YAML: {clause!r}"

    for filler in CFG["notes"]["neutral_fillers"]:
        assert not _find_forbidden(filler), f"Parola vietata nel filler: {filler!r}"


def test_no_forbidden_keys_terms_or_id_hints_in_model_inputs(synthetic_records):
    """Scansiona TUTTI i 13.750 record primari + 50 swap (anche da clone pulito via fixture)."""
    main_records, swap_records = synthetic_records
    assert len(main_records) == 13750
    assert len(swap_records) == 50

    seen_sets = []
    for label, records in [("main", main_records), ("swap", swap_records)]:
        cids = []
        for rec in records:
            cid = rec["case_id"]
            bid = rec["base_image_id"]
            cids.append(cid)

            assert OPAQUE_CASE_ID_RE.match(cid), f"case_id non opaco ({label}): {cid}"
            assert OPAQUE_IMG_ID_RE.match(bid), f"base_image_id non opaco ({label}): {bid}"
            assert FORBIDDEN_KEYS.isdisjoint(rec.keys()), (
                f"Chiavi vietate in {cid}: {FORBIDDEN_KEYS.intersection(rec.keys())}"
            )

            serialized = json.dumps(rec, ensure_ascii=False)
            assert not _find_forbidden(serialized), f"Termine vietato in {cid}: {_find_forbidden(serialized)}"
            assert not SCENARIO_HINT_RE.search(serialized), f"Indizio scenario/swap in {cid}"

        assert len(cids) == len(set(cids)), f"case_id duplicati in {label}!"
        assert cids == sorted(cids), f"Record {label} non ordinati per case_id opaco!"
        seen_sets.append(set(cids))

    assert seen_sets[0].isdisjoint(seen_sets[1]), "Collisione case_id tra primari e swap!"


def test_weather_domains_and_note_constraints(synthetic_records):
    """Controlla limiti fisici del meteo, coerenza flag missing e lunghezza/attributi delle note."""
    main_records, _ = synthetic_records
    w_vars = CFG["weather"]["variables"]
    min_w, max_w = CFG["notes"]["word_count_range"]
    min_a = int(CFG["notes"]["min_final_attributes"])
    max_a = int(CFG["notes"]["max_final_attributes"])

    for rec in main_records:
        for var, spec in w_vars.items():
            val = rec["sensors"][var]
            flag = rec["sensor_missing"][f"{var}_missing"]
            if val is None:
                assert flag == 1
            else:
                assert flag == 0
                assert spec["min"] <= val <= spec["max"], f"Valore fuori dominio: {rec['case_id']} {var}={val}"

        wc = len(rec["field_note"].split())
        assert min_w <= wc <= max_w, f"Lunghezza nota fuori [{min_w},{max_w}]: {wc}"
        active_attrs = sum(v is not None for v in rec["note_attributes"].values())
        assert min_a <= active_attrs <= max_a, f"Numero attributi fuori [{min_a},{max_a}]: {active_attrs}"


def test_gate3_unimodal_audit_recomputed(synthetic_records):
    """
    Test NON tautologico sul Cancello 3: riaddestra le regressioni logistiche unimodali
    (Solo Meteo S e Solo Nota N, standard e balanced) su PV-fit (D=0) -> PV-dev (D=0),
    verifica che rientrino in [0.40, 0.80] e che coincidano col report salvato.
    """
    main_records, _ = synthetic_records
    model_map = {r["case_id"]: r for r in main_records}
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    cls_to_idx = {c: i for i, c in enumerate(CANONICAL_CLASSES)}

    fit_d0 = audit_df[(audit_df["split"] == "PV-fit") & (audit_df["is_discordant"] == 0)].reset_index(drop=True)
    dev_d0 = audit_df[(audit_df["split"] == "PV-dev") & (audit_df["is_discordant"] == 0)].reset_index(drop=True)
    y_fit = fit_d0["true_class"].map(cls_to_idx).to_numpy()
    y_dev = dev_d0["true_class"].map(cls_to_idx).to_numpy()

    def build_weather(df_slice):
        vals = np.full((len(df_slice), len(WEATHER_VARS)), np.nan, dtype=np.float64)
        miss = np.zeros((len(df_slice), len(WEATHER_VARS)), dtype=np.float64)
        for i, cid in enumerate(df_slice["case_id"]):
            m = model_map[cid]
            for j, v in enumerate(WEATHER_VARS):
                x = m["sensors"][v]
                if x is None:
                    miss[i, j] = 1.0
                else:
                    vals[i, j] = float(x)
        return vals, miss

    W_fit, M_fit = build_weather(fit_d0)
    W_dev, M_dev = build_weather(dev_d0)
    means, stds = np.nanmean(W_fit, axis=0), np.nanstd(W_fit, axis=0)
    X_fit_S = np.hstack([(np.where(np.isnan(W_fit), means, W_fit) - means) / stds, M_fit])
    X_dev_S = np.hstack([(np.where(np.isnan(W_dev), means, W_dev) - means) / stds, M_dev])

    vocab = [(a, v) for a in ATTRIBUTE_NAMES for v in CFG["notes"]["attribute_probabilities"][a]["values"]]

    def build_note(df_slice):
        X = np.zeros((len(df_slice), len(vocab)), dtype=np.float64)
        for i, cid in enumerate(df_slice["case_id"]):
            attrs = model_map[cid]["note_attributes"]
            for j, (a, v) in enumerate(vocab):
                if attrs.get(a) == v:
                    X[i, j] = 1.0
        return X

    X_fit_N, X_dev_N = build_note(fit_d0), build_note(dev_d0)

    lo = float(CFG["audit_thresholds"]["unimodal_macro_f1_min"])
    hi = float(CFG["audit_thresholds"]["unimodal_macro_f1_max"])
    rep = json.loads((RESULTS_DIR / "gate3_contamination_audit.json").read_text(encoding="utf-8"))

    checks = [
        ("weather_unimodal_standard", X_fit_S, X_dev_S, None),
        ("weather_unimodal_balanced", X_fit_S, X_dev_S, "balanced"),
        ("note_unimodal_standard", X_fit_N, X_dev_N, None),
        ("note_unimodal_balanced", X_fit_N, X_dev_N, "balanced"),
    ]
    for key, X_tr, X_va, cw in checks:
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42, class_weight=cw)
        clf.fit(X_tr, y_fit)
        f1_recomp = float(f1_score(y_dev, clf.predict(X_va), average="macro", zero_division=0))
        assert lo <= f1_recomp <= hi, f"{key} ricalcolato = {f1_recomp:.4f} fuori [{lo}, {hi}]!"
        f1_saved = float(rep[key]["macro_f1_at_C1"])
        assert abs(f1_recomp - f1_saved) < 1e-4, f"Discrepanza {key}: {f1_recomp:.4f} vs {f1_saved:.4f}"


def test_intra_class_swap_is_valid():
    """Verifica che i 50 casi di scambio intra-classe usino foglie diverse della stessa malattia."""
    manifest = pd.read_csv(MANIFEST_DIR / "manifest.csv", keep_default_na=False).set_index("base_image_id")
    swap_audit = pd.read_csv(MANIFEST_DIR / "synthetic_intra_class_swap_audit.csv", keep_default_na=False)

    assert len(swap_audit) == 50
    assert (swap_audit["expected_is_discordant"] == 0).all()
    assert (swap_audit["swapped_source"] == "weather").sum() == 25
    assert (swap_audit["swapped_source"] == "note").sum() == 25

    for row in swap_audit.itertuples(index=False):
        assert OPAQUE_CASE_ID_RE.match(row.case_id)
        assert row.base_image_id != row.donor_base_image_id
        assert manifest.loc[row.base_image_id, "leaf_id"] != manifest.loc[row.donor_base_image_id, "leaf_id"]
        assert manifest.loc[row.base_image_id, "canonical_label"] == manifest.loc[
            row.donor_base_image_id, "canonical_label"
        ]