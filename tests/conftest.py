import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "generator_config.yaml"
CACHE_DIR = ROOT / "cache"
MANIFEST_DIR = ROOT / "data_manifests"


def _derive_seed(master_seed: int, *keys: Any) -> int:
    payload = "|".join([str(master_seed)] + [str(k) for k in keys]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], byteorder="big", signed=False)


def _cap_first(sentence: str) -> str:
    return sentence[0].upper() + sentence[1:] if sentence else sentence


def _sample_truncated_normal(
    rng: np.random.Generator, mean: float, std: float, vmin: float, vmax: float
) -> float:
    while True:
        x = float(rng.normal(mean, std))
        if vmin <= x <= vmax:
            return x


def _sample_weather(
    profile_class: str, rng: np.random.Generator, cfg: Dict[str, Any]
) -> Tuple[Dict[str, Optional[float]], Dict[str, int]]:
    w_cfg = cfg["weather"]
    samp = w_cfg["sampling"]
    prof = w_cfg["profiles"][profile_class]

    sensors: Dict[str, Optional[float]] = {}
    sensor_missing: Dict[str, int] = {}
    for var_name, v_spec in w_cfg["variables"].items():
        vmin, vmax = float(v_spec["min"]), float(v_spec["max"])
        span = vmax - vmin
        decimals = int(v_spec["decimals"])

        if rng.random() < float(samp["truncated_normal_weight"]):
            raw_val = _sample_truncated_normal(
                rng, float(prof[var_name]["mean"]), float(prof[var_name]["std"]), vmin, vmax
            )
        else:
            raw_val = float(rng.uniform(vmin, vmax))

        noise_std = float(samp["gaussian_noise_std_fraction"]) * span
        noisy_val = round(float(np.clip(raw_val + rng.normal(0.0, noise_std), vmin, vmax)), decimals)

        if rng.random() < float(samp["missing_rate"]):
            sensors[var_name] = None
            sensor_missing[f"{var_name}_missing"] = 1
        else:
            sensors[var_name] = noisy_val
            sensor_missing[f"{var_name}_missing"] = 0
    return sensors, sensor_missing


def _build_text_from_clauses(clauses: List[str]) -> str:
    n = len(clauses)
    if n == 2:
        return f"{_cap_first(clauses[0])}, and {clauses[1]}."
    if n == 3:
        return f"{_cap_first(clauses[0])}, and {clauses[1]}. {_cap_first(clauses[2])}."
    return f"{_cap_first(clauses[0])}; {clauses[1]}. {_cap_first(clauses[2])}; {clauses[3]}."


def _sample_note(
    profile_class: str, rng: np.random.Generator, cfg: Dict[str, Any]
) -> Tuple[Dict[str, Optional[str]], str]:
    n_cfg = cfg["notes"]
    attr_names = n_cfg["attribute_names"]
    low_init, high_init = n_cfg["initial_attributes_range"]
    min_final = int(n_cfg["min_final_attributes"])
    min_words, max_words = n_cfg["word_count_range"]

    k_init = int(rng.integers(low_init, high_init + 1))
    selected_attrs = rng.choice(attr_names, size=k_init, replace=False).tolist()

    if rng.random() < float(n_cfg["omission_rate"]) and len(selected_attrs) > min_final:
        selected_attrs.pop(int(rng.integers(0, len(selected_attrs))))

    sampled_pairs: List[Tuple[str, str, str]] = []
    for attr in selected_attrs:
        spec = n_cfg["attribute_probabilities"][attr]
        chosen_val = str(rng.choice(spec["values"], p=spec[profile_class]))
        clause_options = n_cfg["verbalization_clauses"][attr][chosen_val]
        chosen_clause = str(clause_options[int(rng.integers(0, len(clause_options)))])
        sampled_pairs.append((attr, chosen_val, chosen_clause))

    text = _build_text_from_clauses([c for _, _, c in sampled_pairs])
    while len(text.split()) > max_words and len(sampled_pairs) > min_final:
        sampled_pairs.pop()
        text = _build_text_from_clauses([c for _, _, c in sampled_pairs])

    if len(text.split()) < min_words:
        fillers = n_cfg["neutral_fillers"]
        text = f"{text} {fillers[int(rng.integers(0, len(fillers)))]}"

    note_attributes: Dict[str, Optional[str]] = {a: None for a in attr_names}
    for attr, val, _ in sampled_pairs:
        note_attributes[attr] = val
    return note_attributes, text


def _regenerate_model_records_from_audit(cfg: Dict[str, Any]) -> Tuple[List[dict], List[dict]]:
    """Rigenera deterministicamente i record sintetici da data_manifests/ in un clone pulito."""
    audit_df = pd.read_csv(MANIFEST_DIR / "synthetic_audit_records.csv", keep_default_na=False)
    conf_pairs = cfg["confounding_pairs"]

    main_records: List[dict] = []
    coh_by_base_id: Dict[str, dict] = {}

    for row in audit_df.itertuples(index=False):
        y_true = row.true_class
        y_conf = conf_pairs[y_true]
        scen = row.scenario
        if scen == "coherent":
            w_prof, n_prof = y_true, y_true
        elif scen == "discordant_weather":
            w_prof, n_prof = y_conf, y_true
        else:
            w_prof, n_prof = y_true, y_conf

        seed = int(row.seed)
        sensors, sensor_missing = _sample_weather(
            w_prof, np.random.default_rng(_derive_seed(seed, "weather")), cfg
        )
        note_attributes, field_note = _sample_note(
            n_prof, np.random.default_rng(_derive_seed(seed, "note")), cfg
        )
        rec = {
            "case_id": row.case_id,
            "base_image_id": row.base_image_id,
            "split": row.split,
            "sensors": sensors,
            "sensor_missing": sensor_missing,
            "note_attributes": note_attributes,
            "field_note": field_note,
        }
        main_records.append(rec)
        if scen == "coherent":
            coh_by_base_id[row.base_image_id] = rec

    main_records.sort(key=lambda r: r["case_id"])

    swap_audit = pd.read_csv(MANIFEST_DIR / "synthetic_intra_class_swap_audit.csv", keep_default_na=False)
    swap_records: List[dict] = []
    for row in swap_audit.itertuples(index=False):
        t_mod = coh_by_base_id[row.base_image_id]
        d_mod = coh_by_base_id[row.donor_base_image_id]
        src = row.swapped_source
        swap_records.append({
            "case_id": row.case_id,
            "base_image_id": row.base_image_id,
            "split": "PV-dev",
            "sensors": d_mod["sensors"] if src == "weather" else t_mod["sensors"],
            "sensor_missing": d_mod["sensor_missing"] if src == "weather" else t_mod["sensor_missing"],
            "note_attributes": d_mod["note_attributes"] if src == "note" else t_mod["note_attributes"],
            "field_note": d_mod["field_note"] if src == "note" else t_mod["field_note"],
        })
    swap_records.sort(key=lambda r: r["case_id"])
    return main_records, swap_records


@pytest.fixture(scope="session")
def synthetic_records() -> Tuple[List[dict], List[dict]]:
    """
    Carica i record sintetici da cache/ se presenti; su un clone pulito senza cache/
    li rigenera deterministicamente da data_manifests/ + configs/generator_config.yaml.
    """
    main_path = CACHE_DIR / "synthetic_model_records.jsonl"
    swap_path = CACHE_DIR / "synthetic_intra_class_swap_model.jsonl"

    if main_path.exists() and swap_path.exists():
        with open(main_path, "r", encoding="utf-8") as f:
            main_records = [json.loads(line) for line in f]
        with open(swap_path, "r", encoding="utf-8") as f:
            swap_records = [json.loads(line) for line in f]
        return main_records, swap_records

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return _regenerate_model_records_from_audit(cfg)