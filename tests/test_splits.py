import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "data_manifests"
CACHE_DIR = ROOT / "cache"
CONFIG_PATH = ROOT / "configs" / "generator_config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


def test_manifest_integrity_and_no_leakage():
    """Controlla che manifest.csv non abbia duplicati o foglie condivise tra split."""
    df = pd.read_csv(MANIFEST_DIR / "manifest.csv", keep_default_na=False)
    assert len(df) > 0, "manifest.csv è vuoto!"

    # 1. ID immagine e hash SHA-256 unici su tutto il dataset (zero duplicati esatti)
    assert df["base_image_id"].is_unique, "Trovati base_image_id duplicati nel manifest!"
    assert df["sha256"].is_unique, "Trovati hash SHA-256 duplicati nel manifest!"

    # 2. Nessuna foglia (leaf_id) di PlantVillage finisce in due split diversi
    pv_df = df[df["dataset"] == "PlantVillage"]
    assert (pv_df["leaf_id"] != "").all(), "Alcune righe di PlantVillage non hanno leaf_id!"
    leaf_splits = pv_df.groupby("leaf_id")["split"].nunique()
    assert (leaf_splits == 1).all(), "ERRORE LEAKAGE: trovato leaf_id condiviso tra più split!"

    # 3. Tutti e 5 gli split di PlantVillage esistono e contengono tutte e 4 le classi
    expected_pv_splits = {"PV-fit", "PV-dev", "PV-cal-prob", "PV-cal-conformal", "PV-test-ID"}
    assert set(pv_df["split"].unique()) == expected_pv_splits
    for sp in expected_pv_splits:
        assert pv_df[pv_df["split"] == sp]["canonical_label"].nunique() == 4, (
            f"Manca una classe nello split {sp}!"
        )

    # 4. PlantDoc sigillato al 100% in PlantDoc-ext con almeno 20 immagini per classe
    pd_df = df[df["dataset"] == "PlantDoc"]
    assert set(pd_df["split"].unique()) == {"PlantDoc-ext"}, (
        "ERRORE LEAKAGE: immagini PlantDoc presenti in split di sviluppo/calibrazione!"
    )
    class_counts_pd = pd_df["canonical_label"].value_counts()
    assert len(class_counts_pd) == 4
    assert (class_counts_pd >= 20).all(), "Meno di 20 immagini in una classe PlantDoc!"


def test_synthetic_records_split_integrity():
    """Controlla allineamento 1-a-1, disegno appaiato/singolo e zero sovrapposizioni."""
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    with open(CACHE_DIR / "synthetic_model_records.jsonl", "r", encoding="utf-8") as f:
        model_records = [json.loads(line) for line in f]

    # 1. Corrispondenza esatta tra file per i modelli e registro di controllo
    assert len(model_records) == len(audit_df)
    assert audit_df["case_id"].is_unique, "Trovati case_id duplicati!"
    for rec, row in zip(model_records, audit_df.itertuples(index=False)):
        assert rec["case_id"] == row.case_id
        assert rec["base_image_id"] == row.base_image_id
        assert rec["split"] == row.split

    # 2. Ogni immagine e ogni foglia restano confinate in un solo split
    assert (audit_df.groupby("base_image_id")["split"].nunique() == 1).all()
    pv_audit = audit_df[audit_df["dataset"] == "PlantVillage"]
    assert (pv_audit.groupby("leaf_id")["split"].nunique() == 1).all()

    # 3. Separazione rigida tra PV-cal-prob e PV-cal-conformal (garanzia Conformal Prediction)
    cal_prob_ids = set(audit_df[audit_df["split"] == "PV-cal-prob"]["base_image_id"])
    cal_conf_ids = set(audit_df[audit_df["split"] == "PV-cal-conformal"]["base_image_id"])
    assert cal_prob_ids.isdisjoint(cal_conf_ids), "Sovrapposizione tra PV-cal-prob e PV-cal-conformal!"

    # 4. Verifica struttura coppie appaiate vs variante singola per ciascuno split
    paired_splits = set(CFG["split_protocol"]["paired_splits"])
    single_splits = set(CFG["split_protocol"]["single_balanced_splits"])

    for sp in paired_splits:
        sub = audit_df[audit_df["split"] == sp]
        counts_per_img = sub.groupby("base_image_id").size()
        assert (counts_per_img == 2).all(), f"Split appaiato {sp} ha immagini senza coppia!"
        disc_sums = sub.groupby("base_image_id")["is_discordant"].sum()
        assert (disc_sums == 1).all(), f"Split appaiato {sp} ha coppie non bilanciate (D=0 + D=1)!"

    for sp in single_splits:
        sub = audit_df[audit_df["split"] == sp]
        counts_per_img = sub.groupby("base_image_id").size()
        assert (counts_per_img == 1).all(), f"Split singolo {sp} ha più di 1 variante per immagine!"


def test_llm_subsets_integrity():
    """Controlla dimensioni, bilanciamento, split corretto e annidamento dei sottoinsiemi LLM."""
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    with open(MANIFEST_DIR / "llm_subsets.json", "r", encoding="utf-8") as f:
        subsets = json.load(f)

    by_cid = audit_df.set_index("case_id")

    # Pilota PV-dev: 50 immagini distinte (25 coerenti + 25 discordanti)
    pilot = by_cid.loc[subsets["pilot_pv_dev"]]
    assert len(pilot) == 50
    assert set(pilot["split"].unique()) == {"PV-dev"}
    assert pilot["base_image_id"].nunique() == 50
    assert (pilot["is_discordant"] == 0).sum() == 25
    assert (pilot["is_discordant"] == 1).sum() == 25

    # Calibrazione lambda su PV-cal-prob: 80 casi (40 coh + 20 meteo + 20 nota)
    cal = by_cid.loc[subsets["cal_prob_llm"]]
    assert len(cal) == 80
    assert set(cal["split"].unique()) == {"PV-cal-prob"}
    assert cal["base_image_id"].nunique() == 80
    assert (cal["is_discordant"] == 0).sum() == 40
    assert (cal["scenario"] == "discordant_weather").sum() == 20
    assert (cal["scenario"] == "discordant_note").sum() == 20

    # Test interno ed esterno: ordinario (160) e ridotto (120) strettamente annidato
    for key_ord, key_red, expected_split in [
        ("test_id_llm_ordinary", "test_id_llm_reduced", "PV-test-ID"),
        ("ext_llm_ordinary", "ext_llm_reduced", "PlantDoc-ext"),
    ]:
        ord_ids = set(subsets[key_ord])
        red_ids = set(subsets[key_red])
        assert len(ord_ids) == 160 and len(red_ids) == 120
        assert red_ids.issubset(ord_ids), f"{key_red} non è annidato dentro {key_ord}!"

        sub_ord = by_cid.loc[list(ord_ids)]
        assert set(sub_ord["split"].unique()) == {expected_split}
        assert (sub_ord["is_discordant"] == 0).sum() == 80
        assert (sub_ord["is_discordant"] == 1).sum() == 80


def test_b2_predictions_cache_validity():
    """Controlla che le predizioni salvate di B2 siano allineate e probabilità valide."""
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    b2 = np.load(CACHE_DIR / "b2_predictions.npz", allow_pickle=False)

    assert len(b2["case_id"]) == len(audit_df)
    assert np.array_equal(b2["case_id"].astype(str), audit_df["case_id"].to_numpy(dtype=str))

    p_Y = b2["p_Y"]
    p_m = b2["p_mismatch"]
    assert p_Y.shape == (len(audit_df), 4)
    assert np.isfinite(p_Y).all() and np.isfinite(p_m).all()
    assert np.all((p_Y >= 0.0) & (p_Y <= 1.0))
    assert np.all((p_m >= 0.0) & (p_m <= 1.0))
    assert np.allclose(p_Y.sum(axis=1), 1.0, atol=1e-5), "Le probabilità p_Y di B2 non sommano a 1!"