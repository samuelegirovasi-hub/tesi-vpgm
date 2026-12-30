import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"
CONFIG_PATH = CONFIGS_DIR / "generator_config.yaml"
CACHE_DIR = ROOT / "cache"
MANIFEST_DIR = ROOT / "data_manifests"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = RESULTS_DIR / "artifacts"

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
    "intervention_is_noop",
    "intervention_text_is_noop",
}

OPAQUE_IMG_ID_RE = re.compile(r"^img_[0-9a-f]{12}$")
OPAQUE_CASE_ID_RE = re.compile(r"^c_[0-9a-f]{12}$")
ID_HINT_RE = re.compile(
    r"(coh|dis|swap|bacterial|early|late|septoria|blight|test|dev|fit|cal|plantdoc)",
    flags=re.IGNORECASE,
)

SEALED_SPLITS = {"PV-test-ID", "PlantDoc-ext"}
ALLOWED_DEV_CAL_SPLITS = {"PV-fit", "PV-dev", "PV-cal-prob", "PV-cal-conformal"}


def _find_forbidden(text: str):
    return [rx.pattern for rx in FORBIDDEN_REGEXES if rx.search(text)]


def _to_bool_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1"])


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
    """Verifica che il YAML abbia probabilità a somma 1, pesi miscela = 1 e zero parole vietate."""
    w_trunc = float(CFG["weather"]["sampling"]["truncated_normal_weight"])
    w_unif = float(CFG["weather"]["sampling"]["uniform_weight"])
    assert abs((w_trunc + w_unif) - 1.0) < 1e-6, f"Pesi miscela != 1: {w_trunc} + {w_unif}"

    classes = CFG["classes"]["canonical_order"]
    for attr in CFG["notes"]["attribute_names"]:
        spec = CFG["notes"]["attribute_probabilities"][attr]
        for cls in classes:
            assert abs(sum(spec[cls]) - 1.0) < 1e-6, f"Somma != 1 in {attr}/{cls}"
        for _, clauses in CFG["notes"]["verbalization_clauses"][attr].items():
            for clause in clauses:
                assert not _find_forbidden(clause), f"Parola vietata nel YAML: {clause!r}"

    for filler in CFG["notes"]["neutral_fillers"]:
        assert not _find_forbidden(filler), f"Parola vietata nel filler: {filler!r}"


def test_manifest_integrity_and_zero_leaf_leakage():
    """Verifica ID opachi, zero leakage di foglia ufficiale e integrità di PlantDoc-ext (424 + 12)."""
    df = pd.read_csv(MANIFEST_DIR / "manifest.csv", keep_default_na=False)
    assert len(df) > 0, "manifest.csv vuoto!"

    # 1. base_image_id opachi, unici e ordinati
    ids = df["base_image_id"].tolist()
    assert df["base_image_id"].is_unique, "base_image_id duplicati in manifest.csv!"
    assert ids == sorted(ids), "manifest.csv non è ordinato per base_image_id opaco!"
    bad_ids = [x for x in ids if not OPAQUE_IMG_ID_RE.match(x) or ID_HINT_RE.search(x)]
    assert not bad_ids, f"base_image_id non opachi trovati: {bad_ids[:5]}"

    # 2. Zero foglie ufficiali (leaf_map) condivise tra split diversi
    if "leaf_id_source" in df.columns:
        mapped = df[df["leaf_id_source"] == "leaf_map"]
        assert len(mapped) > 0, "Nessuna riga con leaf_id_source == 'leaf_map'!"
        leaked_leaves = mapped.groupby("leaf_id")["split"].nunique()
        leaked_leaves = leaked_leaves[leaked_leaves > 1]
        assert len(leaked_leaves) == 0, f"Leakage di foglie ufficiali tra split: {len(leaked_leaves)}"

        # 3. Zero unmatched in PV-dev, PV-cal-prob e PV-cal-conformal
        dev_cal = df[df["split"].isin(["PV-dev", "PV-cal-prob", "PV-cal-conformal"])]
        unmatched_dev_cal = dev_cal[dev_cal["leaf_id_source"] == "unmatched"]
        assert len(unmatched_dev_cal) == 0, f"Trovate {len(unmatched_dev_cal)} unmatched in dev/cal!"

    # 4. PlantDoc-ext: esattamente 424 immagini primarie e 12 esclusioni manuali documentate
    primary_mask = _to_bool_series(df["in_primary_set"])
    pd_primary = df[(df["split"] == "PlantDoc-ext") & primary_mask]
    pd_non_primary = df[(df["split"] == "PlantDoc-ext") & (~primary_mask)]
    assert len(pd_primary) == 424, f"Attese 424 primarie PlantDoc-ext, trovate {len(pd_primary)}"
    assert len(pd_non_primary) == 12, f"Attese 12 esclusioni manuali PlantDoc-ext, trovate {len(pd_non_primary)}"

    manual_qc = pd.read_csv(MANIFEST_DIR / "manual_qc_exclusions.csv", keep_default_na=False)
    assert len(manual_qc) == 12, f"Attese 12 righe in manual_qc_exclusions.csv, trovate {len(manual_qc)}"

    # 5. Zero conflitti di etichetta su pHash identico in PlantDoc-ext primario
    phash_classes = pd_primary.groupby("phash")["canonical_label"].nunique()
    conflicting_phash = phash_classes[phash_classes > 1]
    assert len(conflicting_phash) == 0, f"Conflitti pHash identico in PlantDoc-ext: {len(conflicting_phash)}"


def test_no_forbidden_keys_or_terms_and_opaque_ids_in_model_inputs():
    """Scansiona TUTTI i record visti dai modelli (13.750 primari + 50 swap) e llm_subsets.json."""
    def check_jsonl(path: Path) -> list:
        assert path.exists(), f"File mancante: {path}"
        case_ids = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                rec = json.loads(line)
                cid = rec["case_id"]
                bid = rec["base_image_id"]
                case_ids.append(cid)

                assert OPAQUE_CASE_ID_RE.match(cid), f"case_id non opaco in {path.name}:{line_no} -> {cid}"
                assert not ID_HINT_RE.search(cid), f"Indizio nel case_id {cid}"
                assert OPAQUE_IMG_ID_RE.match(bid), f"base_image_id non opaco in {path.name}:{line_no} -> {bid}"

                leaked_keys = FORBIDDEN_KEYS.intersection(rec.keys())
                assert not leaked_keys, f"Chiavi vietate in {cid}: {leaked_keys}"

                hits = _find_forbidden(json.dumps(rec, ensure_ascii=False))
                assert not hits, f"Termine vietato in {cid}: {hits}"

        assert len(case_ids) == len(set(case_ids)), f"case_id duplicati in {path.name}!"
        assert case_ids == sorted(case_ids), f"{path.name} non è ordinato per case_id opaco!"
        return case_ids

    main_cids = check_jsonl(CACHE_DIR / "synthetic_model_records.jsonl")
    swap_cids = check_jsonl(CACHE_DIR / "synthetic_intra_class_swap_model.jsonl")

    assert len(main_cids) == 13750, f"Attesi 13750 record primari, trovati {len(main_cids)}"
    assert len(swap_cids) == 50, f"Attesi 50 record swap, trovati {len(swap_cids)}"
    assert set(main_cids).isdisjoint(set(swap_cids)), "Collisione di case_id tra primari e swap!"

    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    valid_cids = set(audit_df["case_id"])
    subsets = json.loads((MANIFEST_DIR / "llm_subsets.json").read_text(encoding="utf-8"))

    for name, cid_list in subsets.items():
        for cid in cid_list:
            assert OPAQUE_CASE_ID_RE.match(cid), f"ID non opaco in llm_subsets[{name}]: {cid}"
            assert cid in valid_cids, f"ID assente dall'audit in llm_subsets[{name}]: {cid}"

    assert set(subsets["test_id_llm_reduced"]).issubset(set(subsets["test_id_llm_ordinary"]))
    assert set(subsets["ext_llm_reduced"]).issubset(set(subsets["ext_llm_ordinary"]))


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
    """Verifica che il Cancello 3 revisionato (standard e balanced) rientri in [0.40, 0.80]."""
    report_path = RESULTS_DIR / "gate3_contamination_audit.json"
    assert report_path.exists(), "Manca results/gate3_contamination_audit.json!"
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    assert rep["regex_violations"] == 0
    assert rep["opaque_id_violations"] == 0
    assert rep["gate3_passed"] is True

    lo = float(CFG["audit_thresholds"]["unimodal_macro_f1_min"])
    hi = float(CFG["audit_thresholds"]["unimodal_macro_f1_max"])
    crit = float(CFG["audit_thresholds"]["unimodal_macro_f1_critical_leakage"])

    for section in [
        "weather_unimodal_standard",
        "weather_unimodal_balanced",
        "note_unimodal_standard",
        "note_unimodal_balanced",
    ]:
        scores = rep[section]["macro_f1_by_C"]
        f1_c1 = float(rep[section]["macro_f1_at_C1"])
        assert lo <= f1_c1 <= hi, f"{section} (C=1.0) = {f1_c1} fuori fascia [{lo}, {hi}]!"
        assert max(float(v) for v in scores.values()) <= crit


def test_intra_class_swap_is_valid():
    """Verifica che i 50 casi di scambio intra-classe usino foglie diverse della stessa malattia."""
    manifest = pd.read_csv(MANIFEST_DIR / "manifest.csv", keep_default_na=False).set_index("base_image_id")
    swap_audit = pd.read_csv(MANIFEST_DIR / "synthetic_intra_class_swap_audit.csv", keep_default_na=False)

    assert len(swap_audit) == 50
    assert (swap_audit["expected_is_discordant"] == 0).all()
    assert (swap_audit["swapped_source"] == "weather").sum() == 25
    assert (swap_audit["swapped_source"] == "note").sum() == 25

    for row in swap_audit.itertuples(index=False):
        assert OPAQUE_CASE_ID_RE.match(row.case_id), f"case_id swap non opaco: {row.case_id}"
        assert row.base_image_id != row.donor_base_image_id
        t_leaf = manifest.loc[row.base_image_id, "leaf_id"]
        d_leaf = manifest.loc[row.donor_base_image_id, "leaf_id"]
        assert t_leaf != d_leaf, f"Stessa foglia nello scambio intra-classe {row.case_id}!"
        assert manifest.loc[row.base_image_id, "canonical_label"] == manifest.loc[
            row.donor_base_image_id, "canonical_label"
        ]


def test_sealed_test_sets_absent_from_predictions_and_artifacts():
    """Verifica il sigillo dei test: zero file pre-revisione e zero PV-test-ID/PlantDoc-ext nei .npz."""
    stale_files = [
        CACHE_DIR / "vision_predictions.npz",
        CACHE_DIR / "b2_predictions.npz",
        CACHE_DIR / "mobilenetv3_features.npz",
    ]
    found_stale = [str(p.relative_to(ROOT)) for p in stale_files if p.exists()]
    assert not found_stale, f"Trovati file pre-revisione da rimuovere in cache/: {found_stale}"

    npz_files = list(ARTIFACTS_DIR.glob("*.npz")) + list(CACHE_DIR.glob("*.npz"))
    assert len(npz_files) > 0, "Nessun file .npz trovato in results/artifacts/!"

    for npz_path in npz_files:
        data = np.load(npz_path, allow_pickle=False)
        if "split" in data.files:
            splits_found = set(data["split"].astype(str).tolist())
            leaked = splits_found.intersection(SEALED_SPLITS)
            assert not leaked, f"SIGILLO VIOLATO: {npz_path.relative_to(ROOT)} contiene {leaked}!"
            unexpected = splits_found - ALLOWED_DEV_CAL_SPLITS
            assert not unexpected, f"Split imprevisti in {npz_path.relative_to(ROOT)}: {unexpected}"


if __name__ == "__main__":
    tests = [
        test_required_configs_and_artifacts_exist,
        test_generator_yaml_is_clean_and_valid,
        test_manifest_integrity_and_zero_leaf_leakage,
        test_no_forbidden_keys_or_terms_and_opaque_ids_in_model_inputs,
        test_weather_domains_and_note_constraints,
        test_gate3_unimodal_audit_passed,
        test_intra_class_swap_is_valid,
        test_sealed_test_sets_absent_from_predictions_and_artifacts,
    ]
    for fn in tests:
        fn()
        print(f"✅ PASS: {fn.__name__}")
    print("\n🎉 Tutti gli 8 test di integrità, anti-contaminazione e sigillo test sono SUPERATI!")