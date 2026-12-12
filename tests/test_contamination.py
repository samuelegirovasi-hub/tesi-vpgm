import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "generator_config.yaml"
CACHE_DIR = ROOT / "cache"
MANIFEST_DIR = ROOT / "data_manifests"
RESULTS_DIR = ROOT / "results"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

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
}


def _find_forbidden(text: str):
    return [rx.pattern for rx in FORBIDDEN_REGEXES if rx.search(text)]


def test_generator_yaml_is_clean_and_valid():
    """Verifica che il file YAML non contenga parole vietate e che le probabilità sommino a 1."""
    classes = CFG["classes"]["canonical_order"]
    for attr in CFG["notes"]["attribute_names"]:
        spec = CFG["notes"]["attribute_probabilities"][attr]
        for cls in classes:
            assert abs(sum(spec[cls]) - 1.0) < 1e-6, f"Somma != 1 in {attr}/{cls}"
        for val, clauses in CFG["notes"]["verbalization_clauses"][attr].items():
            for clause in clauses:
                assert not _find_forbidden(clause), f"Parola vietata nel YAML: {clause!r}"

    for filler in CFG["notes"]["neutral_fillers"]:
        assert not _find_forbidden(filler), f"Parola vietata nel filler: {filler!r}"


def test_no_forbidden_keys_or_terms_in_model_inputs():
    """Scansiona TUTTI i record visti dai modelli (13.786 principali + 50 swap) contro ogni leakage."""
    jsonl_files = [
        CACHE_DIR / "synthetic_model_records.jsonl",
        CACHE_DIR / "synthetic_intra_class_swap_model.jsonl",
    ]
    total_checked = 0

    for path in jsonl_files:
        assert path.exists(), f"File mancante: {path}"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                # 1. Nessuna chiave segreta nel record passato ai modelli
                leaked_keys = FORBIDDEN_KEYS.intersection(rec.keys())
                assert not leaked_keys, f"Chiavi vietate in {rec['case_id']}: {leaked_keys}"

                # 2. Nessun termine vietato (malattie/patogeni) nell'intero JSON serializzato
                hits = _find_forbidden(json.dumps(rec, ensure_ascii=False))
                assert not hits, f"Termine vietato in {rec['case_id']}: {hits}"
                total_checked += 1

    assert total_checked == 13786 + 50


def test_weather_domains_and_note_constraints():
    """Controlla limiti fisici del meteo, coerenza flag missing e lunghezza/attributi delle note."""
    w_vars = CFG["weather"]["variables"]
    min_w, max_w = CFG["notes"]["word_count_range"]
    min_a = int(CFG["notes"]["min_final_attributes"])
    max_a = int(CFG["notes"]["max_final_attributes"])

    with open(CACHE_DIR / "synthetic_model_records.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for var, spec in w_vars.items():
                val = rec["sensors"][var]
                flag = rec["sensor_missing"][f"{var}_missing"]
                if val is None:
                    assert flag == 1, f"Flag missing errato per {rec['case_id']}/{var}"
                else:
                    assert flag == 0, f"Flag missing errato per {rec['case_id']}/{var}"
                    assert spec["min"] <= val <= spec["max"], (
                        f"Valore fuori dominio fisico: {rec['case_id']} {var}={val}"
                    )

            wc = len(rec["field_note"].split())
            assert min_w <= wc <= max_w, f"Lunghezza nota fuori [{min_w},{max_w}]: {wc}"

            active_attrs = sum(v is not None for v in rec["note_attributes"].values())
            assert min_a <= active_attrs <= max_a, f"Numero attributi fuori [{min_a},{max_a}]: {active_attrs}"


def test_gate3_unimodal_audit_passed():
    """Verifica che il report salvato del Cancello 3 rientri in [0.40, 0.80] con zero violazioni."""
    report_path = RESULTS_DIR / "gate3_contamination_audit.json"
    assert report_path.exists(), "Manca results/gate3_contamination_audit.json!"
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    assert rep["regex_violations"] == 0
    assert rep["gate3_passed"] is True

    lo = float(CFG["audit_thresholds"]["unimodal_macro_f1_min"])
    hi = float(CFG["audit_thresholds"]["unimodal_macro_f1_max"])
    crit = float(CFG["audit_thresholds"]["unimodal_macro_f1_critical_leakage"])

    for key in ["weather_unimodal_macro_f1_by_C", "note_unimodal_macro_f1_by_C"]:
        scores = rep[key]
        f1_c1 = float(scores.get("1.0", scores.get(1.0)))
        assert lo <= f1_c1 <= hi, f"{key} (C=1.0) = {f1_c1} fuori fascia [{lo}, {hi}]!"
        assert max(float(v) for v in scores.values()) <= crit


def test_intra_class_swap_is_valid():
    """Verifica che i 50 casi di scambio intra-classe scambino fonti solo tra foglie diverse della stessa malattia."""
    manifest = pd.read_csv(MANIFEST_DIR / "manifest.csv", keep_default_na=False).set_index("base_image_id")
    swap_audit = pd.read_csv(MANIFEST_DIR / "synthetic_intra_class_swap_audit.csv", keep_default_na=False)

    assert len(swap_audit) == 50
    assert (swap_audit["expected_is_discordant"] == 0).all()
    assert (swap_audit["swapped_source"] == "weather").sum() == 25
    assert (swap_audit["swapped_source"] == "note").sum() == 25

    for row in swap_audit.itertuples(index=False):
        assert row.base_image_id != row.donor_base_image_id
        t_leaf = manifest.loc[row.base_image_id, "leaf_id"]
        d_leaf = manifest.loc[row.donor_base_image_id, "leaf_id"]
        assert t_leaf != d_leaf, f"Stessa foglia nello scambio intra-classe {row.case_id}!"
        assert manifest.loc[row.base_image_id, "canonical_label"] == manifest.loc[
            row.donor_base_image_id, "canonical_label"
        ]