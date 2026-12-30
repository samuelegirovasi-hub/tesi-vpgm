# Un approccio neuro-simbolico per la diagnosi fitopatologica tramite LLM locali e Reti Bayesiane Verbalizzate (vPGM)

Repository del progetto di tesi magistrale in *Data Science per le Strategie Aziendali* (Università della Calabria, A.A. 2026/2027) — **Samuele Girovasi**.

## Scopo del progetto

Il repository implementa la pipeline sperimentale riproducibile per valutare l'integrazione multimodale di:
1. **evidenza visiva** ($V$) estratta da un classificatore leggero su CPU (`MobileNetV3-Small` congelata + testa lineare `B0` e calibrazione *Temperature Scaling* `B1`);
2. **dati meteorologici simulati** ($S$: temperatura, umidità relativa, ore di bagnatura fogliare, con valori mancanti espliciti);
3. **note agronomiche testuali** ($N$: descrizioni controllate in inglese di sintomi osservabili, senza nomi di patologie).

Le **Fasi 1–4** (oggetto della revisione corrente) coprono controllo qualità, split privi di leakage fogliare, modulo visivo `B0`/`B1`, generatore contestuale deterministico `v1.1.0`, baseline statistica `B2` e suite di test automatici. I test set finali (`PV-test-ID` e `PlantDoc-ext`) restano rigorosamente sigillati fino alla Fase 6; nessuna inferenza LLM (Fase 5) è stata eseguita prima dell'approvazione della presente revisione.

---

## Provenienza dei dati (`data_raw/`, esclusa da Git)

I dataset grezzi non sono versionati in Git per dimensione e licenza e vanno collocati in `data_raw/`:

### 1. PlantVillage (fonte ufficiale)
* **URL:** `https://huggingface.co/datasets/mohanty/PlantVillage`
* **Commit SHA:** `9e97599868962bd0079b8db4b7f1efa9185fa1e7`
* **Licenza:** `CC-BY-SA-3.0`
* **Data di accesso:** `2026-12-22T17:37:01Z`
* **Script di download e metadati:** `src/download_plantvillage_official.py`, `data_manifests/plantvillage_provenance.json`
* **File ufficiali utilizzati (con SHA-256 verificato):**
  * `data_raw/PlantVillage_official/<Tomato___*>` (`6.807` immagini RGB estratte sulle 4 classi $\rightarrow$ `6.799` dopo deduplicazione esatta)
  * `data_raw/PlantVillage_official_meta/color_train.txt` (`sha256: c43e0205...`)
  * `data_raw/PlantVillage_official_meta/color_test.txt` (`sha256: 7a7257dc...`)
  * `data_raw/PlantVillage_official_meta/leaf-map.json` (`sha256: 3b4b2536...`)
  * `data_raw/PlantVillage_official_meta/plant_village.py` (`sha256: 872c207c...`)

### 2. PlantDoc (benchmark esterno in campo)
* **Riferimento:** Singh et al. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection*, CODS-COMAD 2020 — repository `https://github.com/pratikkayal/PlantDoc-Dataset`
* **Licenza:** `CC-BY-4.0`
* **Data di accesso:** `2026-11-20` (verifica conflitti e QC completata il `2026-12-22`)
* **Struttura attesa:** `data_raw/PlantDoc/{train,test}/<Tomato ...>` (`449` immagini grezze nelle 4 classi $\rightarrow$ `424` primarie pulite + `12` esclusioni manuali tracciate in `data_manifests/manual_qc_exclusions.csv`, `0` conflitti di etichetta).

---

## Struttura del repository

```text
tesi-vpgm/
├── configs/
│   ├── vision_config.yaml               # Configurazione B0/B1, semi [42,123,456], primary_seed=42
│   ├── generator_config.yaml            # Generatore contestuale v1.1.0 (85/15)
│   └── generator_config_v1.0.0.yaml     # Versione storica v1.0.0 della proposta (70/30) + changelog
├── data_manifests/
│   ├── manifest.csv                     # 7.235 righe (7.223 primarie), ID opachi img_<sha256[:12]>
│   ├── label_map.json                   # Mappa canonica delle 4 classi
│   ├── plantvillage_provenance.json     # URL, commit, licenza, data accesso e SHA-256 metadati
│   ├── excluded_files.csv               # 21 esclusioni automatiche (duplicati/conflitti)
│   ├── manual_qc_exclusions.csv         # 12 esclusioni manuali PlantDoc documentate
│   ├── near_duplicates_flagged.csv      # Cluster pHash globali (Hamming <= 6)
│   ├── cross_split_phash_groups.csv     # Audit dei 42 gruppi pHash cross-split
│   ├── qc_summary.json                  # Riepilogo Fase 1 con commit e SHA-256 manifest
│   ├── synthetic_audit_records.csv      # Registro audit separato (con intervention_is_noop)
│   ├── synthetic_intra_class_swap_audit.csv
│   └── llm_subsets.json                 # Sottoinsiemi LLM pre-registrati (ID opachi)
├── results/
│   ├── artifacts/                       # Piccoli artefatti versionati SOLO dev/cal (NO test!)
│   │   ├── b0_linear_weights.npz
│   │   ├── vision_dev_cal_logits.npz
│   │   ├── b2_model_params.npz
│   │   └── b2_dev_cal_predictions.npz
│   ├── figures/                         # Diagrammi di affidabilità (B0/B1/B2 su PV-dev e PV-cal-prob)
│   ├── feature_extraction_meta.json
│   ├── b0_b1_dev_cal_summary.json
│   ├── gate3_contamination_audit.json
│   ├── noop_interventions_summary.json
│   ├── blind_notes_key.csv
│   └── b2_dev_summary.json
├── src/
│   ├── download_plantvillage_official.py
│   ├── metrics.py                       # Metriche centralizzate, TS, bootstrap a grappoli, grafici
│   ├── 01_setup_e_qc.ipynb              # Fase 1: QC, split ufficiale PlantVillage, pulizia PlantDoc
│   ├── 02_modulo_visivo_b0_b1.ipynb     # Fase 2: embedding dev/cal, B0 (3 semi), B1 (TS)
│   ├── 03_generatore_sintetico.ipynb    # Fase 3: generatore S/N, ID opachi, no-op, Cancello 3
│   └── 04_baseline_b2.ipynb             # Fase 4: B2, confronti omogenei, IC 95%, ablazioni, swap
├── tests/
│   ├── conftest.py                      # Fixture per rigenerazione record sintetici da clone pulito
│   ├── test_metrics.py                  # 9 test unitari su casi sintetici noti per src/metrics.py
│   ├── test_splits.py                   # 6 test (ricalcolo leaf-map.json, PlantDoc 424+12, sigillo)
│   └── test_contamination.py            # 6 test (ID opachi, regex, ricalcolo Cancello 3, swap)
├── PROTOCOL_DEVIATIONS.md               # Registro scostamenti dalla proposta v1.1
├── requirements.txt                     # Dipendenze Python bloccate
└── reproduce.sh                         # Script di riproduzione a stadi (Fasi 1–4 + test)
```

---

## Installazione e riproduzione

### 1. Creazione ambiente
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Esecuzione dei test da clone pulito (senza `cache/` né `data_raw/`)
```bash
python -m pytest -v
```
* Se `cache/` è assente, `tests/conftest.py` rigenera deterministicamente i `13.750 + 50` record sintetici in memoria a partire da `data_manifests/` e `configs/generator_config.yaml`.
* Se `data_raw/` è assente, `test_official_leaf_map_zero_leakage_recomputed` viene saltato con motivazione esplicita (`pytest.skip`), mentre tutti gli altri `20` test (inclusi `test_metrics.py` e il ricalcolo reale delle logistiche del Cancello 3) vengono eseguiti normalmente. Con `data_raw/` presente passano **`21/21` test**.

### 3. Riproduzione completa a stadi (con `data_raw/` presente)
```bash
# Esegue in sequenza: qc -> vision -> generator -> b2 -> test (Fasi 1–4)
bash reproduce.sh all

# Oppure singoli stadi:
bash reproduce.sh qc         # Notebook 01: controllo qualità e split
bash reproduce.sh vision     # Notebook 02: MobileNetV3 (solo dev/cal) + B0/B1
bash reproduce.sh generator  # Notebook 03: generatore sintetico S/N + Cancello 3
bash reproduce.sh b2         # Notebook 04: baseline B2, IC 95%, sensibilità e swap
bash reproduce.sh test       # Suite pytest completa (21 test)
```
Lo stadio `final_eval` (valutazione sui set sigillati `PV-test-ID` e `PlantDoc-ext`) è separato e bloccato fino al congelamento della Fase 5/6.

---

## Hardware di riferimento e tempi attesi (CPU-only)

Tutti gli esperimenti delle Fasi 1–4 sono stati eseguiti localmente **senza GPU**:
* **CPU:** AMD Ryzen 7 5700U with Radeon Graphics (8 core / 16 thread)
* **RAM:** 16 GB (`15,4 GB` utilizzabili)
* **OS / Runtime:** Windows 11, Python `3.15.2`

| Stadio | Script / Notebook | Tempo atteso su CPU |
| :--- | :--- | :---: |
| `qc` | `src/01_setup_e_qc.ipynb` | ~30 s |
| `vision` | `src/02_modulo_visivo_b0_b1.ipynb` (`5.436` embedding + 3 semi + bootstrap) | ~75 s (`57,9 s` estrazione) |
| `generator` | `src/03_generatore_sintetico.ipynb` (`13.750` record + Cancello 3) | ~20 s |
| `b2` | `src/04_baseline_b2.ipynb` (grid search + bootstrap `2.000` repliche + ablazioni) | ~15 s |
| `test` | `python -m pytest -v` (`21` test con `cache/` presente) | ~14 s |
| **Totale `all`** | **Intera pipeline Fasi 1–4 + collaudo** | **~2,5 – 3 minuti** |