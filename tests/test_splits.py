import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "data_manifests"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = RESULTS_DIR / "artifacts"
PV_LEAF_MAP_PATH = ROOT / "data_raw" / "PlantVillage_official_meta" / "leaf-map.json"
CONFIG_PATH = ROOT / "configs" / "generator_config.yaml"

CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

OPAQUE_IMG_ID_RE = re.compile(r"^img_[0-9a-f]{12}$")
OPAQUE_CASE_ID_RE = re.compile(r"^c_[0-9a-f]{12}$")
SEALED_SPLITS = {"PV-test-ID", "PlantDoc-ext"}
ALLOWED_DEV_CAL_SPLITS = {"PV-fit", "PV-dev", "PV-cal-prob", "PV-cal-conformal"}


def _to_bool_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1"])


def test_manifest_integrity_and_plantdoc_rules():
    """Verifica manifest.csv: ID opachi, zero duplicati, zero unmatched in dev/cal e PlantDoc 424 + 12."""
    df = pd.read_csv(MANIFEST_DIR / "manifest.csv", keep_default_na=False)
    assert len(df) == 7235, f"Attese 7235 righe nel manifest, trovate {len(df)}"

    # 1. ID immagine opachi, ordinati e SHA-256 unici
    ids = df["base_image_id"].tolist()
    assert df["base_image_id"].is_unique, "Trovati base_image_id duplicati!"
    assert df["sha256"].is_unique, "Trovati hash SHA-256 duplicati!"
    assert ids == sorted(ids), "manifest.csv non è ordinato per base_image_id opaco!"
    assert all(OPAQUE_IMG_ID_RE.match(x) for x in ids), "base_image_id non opaco trovato!"

    # 2. Split PlantVillage: tutte le 5 partizioni con tutte le 4 classi
    pv_df = df[df["dataset"] == "PlantVillage"]
    expected_pv_splits = {"PV-fit", "PV-dev", "PV-cal-prob", "PV-cal-conformal", "PV-test-ID"}
    assert set(pv_df["split"].unique()) == expected_pv_splits
    for sp in expected_pv_splits:
        assert pv_df[pv_df["split"] == sp]["canonical_label"].nunique() == 4, (
            f"Manca una classe nello split {sp}!"
        )

    # 3. Zero foglie leaf_map condivise tra split; zero unmatched in dev/cal; zero overlap nei sub-split del train
    lm_df = pv_df[pv_df["leaf_id_source"] == "leaf_map"]
    assert len(lm_df) == 5046, f"Attese 5046 immagini in leaf_map, trovate {len(lm_df)}"
    assert (lm_df.groupby("leaf_id")["split"].nunique() == 1).all(), (
        "ERRORE LEAKAGE: foglia leaf_map condivisa tra split diversi!"
    )

    dev_cal = pv_df[pv_df["split"].isin(["PV-dev", "PV-cal-prob", "PV-cal-conformal"])]
    assert (dev_cal["leaf_id_source"] != "unmatched").all(), "Trovate immagini unmatched in dev/cal!"

    pv_train = pv_df[pv_df["source_split"] == "train"]
    assert (pv_train.groupby("leaf_id")["split"].nunique() == 1).all(), (
        "ERRORE LEAKAGE: foglia del train condivisa tra sub-split PV-fit/dev/cal!"
    )

    # 4. PlantDoc sigillato al 100% in PlantDoc-ext: 424 primarie + 12 manual QC, zero conflitti pHash
    pd_df = df[df["dataset"] == "PlantDoc"]
    assert set(pd_df["split"].unique()) == {"PlantDoc-ext"}
    primary_mask = _to_bool_series(pd_df["in_primary_set"])
    pd_primary = pd_df[primary_mask]
    pd_manual = pd_df[~primary_mask]

    assert len(pd_primary) == 424, f"Attese 424 immagini primarie PlantDoc-ext, trovate {len(pd_primary)}"
    assert len(pd_manual) == 12, f"Attese 12 esclusioni manuali PlantDoc-ext, trovate {len(pd_manual)}"

    expected_counts = {
        "tomato_bacterial_spot": 98,
        "tomato_early_blight": 78,
        "tomato_late_blight": 110,
        "tomato_septoria_leaf_spot": 138,
    }
    assert pd_primary["canonical_label"].value_counts().to_dict() == expected_counts

    phash_conflicts = pd_primary.groupby("phash")["canonical_label"].nunique()
    assert (phash_conflicts == 1).all(), "Conflitto pHash identico tra classi in PlantDoc-ext primario!"

    manual_qc = pd.read_csv(MANIFEST_DIR / "manual_qc_exclusions.csv", keep_default_na=False)
    assert len(manual_qc) == 12
    assert set(manual_qc["path"]) == set(pd_manual["path"])
    assert (manual_qc["predictions_consulted"].astype(str).str.lower() == "false").all()


def test_official_leaf_map_zero_leakage_recomputed():
    """
    Test NON tautologico: apre direttamente leaf-map.json ufficiale di PlantVillage,
    ricalcola da zero l'appartenenza alla foglia fisica e richiede 0 foglie in più split.
    Salta con motivazione esplicita su clone pulito privo di data_raw/.
    """
    if not PV_LEAF_MAP_PATH.exists():
        pytest.skip(
            "data_raw/PlantVillage_official_meta/leaf-map.json non presente nel clone pulito: "
            "test di ricalcolo diretto dalle immagini/metadati grezzi saltato."
        )

    leaf_map = json.loads(PV_LEAF_MAP_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(MANIFEST_DIR / "manifest.csv", keep_default_na=False)
    pv_df = df[df["dataset"] == "PlantVillage"]

    matched_rows = []
    for row in pv_df.itertuples(index=False):
        fname = Path(row.path).name
        cls_name = row.original_label
        ident = fname.replace("_final_masked", "")
        if "___" in ident:
            ident = ident.split("___")[-1]
        ident = ident.split("copy")[0]
        for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
            ident = ident.replace(ext, "")
        key = ident.strip().lower()

        if key in leaf_map:
            suggestions = leaf_map[key]
            exact = [s for s in suggestions if s.startswith(f"{cls_name}:::")]
            hit = exact[0] if exact else next((s for s in suggestions if cls_name in s), None)
            if hit is not None:
                matched_rows.append((hit, row.split))

    recomputed_df = pd.DataFrame(matched_rows, columns=["official_leaf", "split"])
    assert len(recomputed_df) == 5046, f"Attese 5046 corrispondenze ufficiali, trovate {len(recomputed_df)}"
    splits_per_leaf = recomputed_df.groupby("official_leaf")["split"].nunique()
    leaked = splits_per_leaf[splits_per_leaf > 1]
    assert len(leaked) == 0, f"ERRORE LEAKAGE: {len(leaked)} foglie ufficiali in più di uno split!"


def test_no_plantdoc_paths_in_training_and_calibration_logs():
    """Verifica che nessun percorso PlantDoc compaia nei log di estrazione, B0/B1 e B2."""
    for fname in [
        "feature_extraction_meta.json",
        "b0_b1_dev_cal_summary.json",
        "b2_dev_summary.json",
    ]:
        data = json.loads((RESULTS_DIR / fname).read_text(encoding="utf-8"))
        assert set(data["included_splits"]) == ALLOWED_DEV_CAL_SPLITS
        assert SEALED_SPLITS.issubset(set(data["excluded_sealed_splits"]))
        assert "data_raw/PlantDoc" not in json.dumps(data)


def test_synthetic_records_split_integrity(synthetic_records):
    """Controlla allineamento 1-a-1, disegno appaiato/singolo e separazione PV-cal-prob/conformal."""
    model_records, _ = synthetic_records
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)

    assert len(model_records) == len(audit_df) == 13750
    assert audit_df["case_id"].is_unique
    for rec, row in zip(model_records, audit_df.itertuples(index=False)):
        assert rec["case_id"] == row.case_id
        assert rec["base_image_id"] == row.base_image_id
        assert rec["split"] == row.split

    assert (audit_df.groupby("base_image_id")["split"].nunique() == 1).all()

    cal_prob_ids = set(audit_df[audit_df["split"] == "PV-cal-prob"]["base_image_id"])
    cal_conf_ids = set(audit_df[audit_df["split"] == "PV-cal-conformal"]["base_image_id"])
    assert cal_prob_ids.isdisjoint(cal_conf_ids), "Sovrapposizione tra PV-cal-prob e PV-cal-conformal!"

    for sp in CFG["split_protocol"]["paired_splits"]:
        sub = audit_df[audit_df["split"] == sp]
        assert (sub.groupby("base_image_id").size() == 2).all(), f"Split appaiato {sp} incompleto!"
        assert (sub.groupby("base_image_id")["is_discordant"].sum() == 1).all()

    for sp in CFG["split_protocol"]["single_balanced_splits"]:
        sub = audit_df[audit_df["split"] == sp]
        assert (sub.groupby("base_image_id").size() == 1).all(), f"Split singolo {sp} non valido!"


def test_llm_subsets_integrity():
    """Controlla ID opachi, dimensioni, bilanciamento, split corretto e annidamento di llm_subsets.json."""
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    subsets = json.loads((MANIFEST_DIR / "llm_subsets.json").read_text(encoding="utf-8"))
    by_cid = audit_df.set_index("case_id")

    for name, cids in subsets.items():
        assert all(OPAQUE_CASE_ID_RE.match(c) for c in cids), f"ID non opaco in {name}!"

    pilot = by_cid.loc[subsets["pilot_pv_dev"]]
    assert len(pilot) == 50 and set(pilot["split"].unique()) == {"PV-dev"}
    assert pilot["base_image_id"].nunique() == 50
    assert (pilot["is_discordant"] == 0).sum() == 25 and (pilot["is_discordant"] == 1).sum() == 25

    cal = by_cid.loc[subsets["cal_prob_llm"]]
    assert len(cal) == 80 and set(cal["split"].unique()) == {"PV-cal-prob"}
    assert cal["base_image_id"].nunique() == 80
    assert (cal["is_discordant"] == 0).sum() == 40
    assert (cal["scenario"] == "discordant_weather").sum() == 20
    assert (cal["scenario"] == "discordant_note").sum() == 20

    for key_ord, key_red, expected_split in [
        ("test_id_llm_ordinary", "test_id_llm_reduced", "PV-test-ID"),
        ("ext_llm_ordinary", "ext_llm_reduced", "PlantDoc-ext"),
    ]:
        ord_ids, red_ids = set(subsets[key_ord]), set(subsets[key_red])
        assert len(ord_ids) == 160 and len(red_ids) == 120
        assert red_ids.issubset(ord_ids)
        sub_ord = by_cid.loc[list(ord_ids)]
        assert set(sub_ord["split"].unique()) == {expected_split}
        assert (sub_ord["is_discordant"] == 0).sum() == 80
        assert (sub_ord["is_discordant"] == 1).sum() == 80


def test_dev_cal_artifacts_validity_and_test_seal():
    """Verifica validità probabilistica degli artefatti versionati e sigillo dei test."""
    # 1. Nessun file pre-revisione rimasto in cache/
    for stale in ["vision_predictions.npz", "b2_predictions.npz", "mobilenetv3_features.npz"]:
        assert not (CACHE_DIR / stale).exists(), f"File pre-revisione trovato in cache/: {stale}"

    # 2. Nessun .npz in results/artifacts/ o cache/ può contenere PV-test-ID o PlantDoc-ext
    npz_files = list(ARTIFACTS_DIR.glob("*.npz"))
    if CACHE_DIR.exists():
        npz_files += list(CACHE_DIR.glob("*.npz"))
    assert len(npz_files) > 0

    for npz_path in npz_files:
        data = np.load(npz_path, allow_pickle=False)
        if "split" in data.files:
            found = set(data["split"].astype(str).tolist())
            assert found.isdisjoint(SEALED_SPLITS), f"SIGILLO VIOLATO in {npz_path.name}: {found}"
            assert found.issubset(ALLOWED_DEV_CAL_SPLITS), f"Split imprevisti in {npz_path.name}: {found}"

    # 3. Validità numerica vision_dev_cal_logits.npz (5.436 immagini dev/cal)
    vis = np.load(ARTIFACTS_DIR / "vision_dev_cal_logits.npz", allow_pickle=False)
    assert len(vis["base_image_id"]) == 5436
    for key in ["probs_b0_primary", "probs_b1_primary"]:
        p = vis[key]
        assert p.shape == (5436, 4) and np.isfinite(p).all()
        assert np.all((p >= 0.0) & (p <= 1.0))
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)

    # 4. Validità numerica b2_dev_cal_predictions.npz (10.176 record dev/cal allineati ad audit)
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    audit_dev_cal = audit_df[audit_df["split"].isin(ALLOWED_DEV_CAL_SPLITS)].reset_index(drop=True)
    b2 = np.load(ARTIFACTS_DIR / "b2_dev_cal_predictions.npz", allow_pickle=False)

    assert len(b2["case_id"]) == len(audit_dev_cal) == 10176
    assert np.array_equal(b2["case_id"].astype(str), audit_dev_cal["case_id"].to_numpy(dtype=str))

    p_Y, p_m = b2["p_Y"], b2["p_mismatch"]
    assert p_Y.shape == (10176, 4) and p_m.shape == (10176,)
    assert np.isfinite(p_Y).all() and np.isfinite(p_m).all()
    assert np.all((p_Y >= 0.0) & (p_Y <= 1.0)) and np.all((p_m >= 0.0) & (p_m <= 1.0))
    assert np.allclose(p_Y.sum(axis=1), 1.0, atol=1e-5)