# Registro delle Deviazioni dal Protocollo (`PROTOCOL_DEVIATIONS.md`)

Questo documento traccia in modo cronologico e verificabile ogni scostamento rispetto alla **proposta di tesi v1.1**, indicando data, motivazione tecnica, impatto e stato di risoluzione.

---

## Tabella riepilogativa

| ID | Data | Ambito | Sintesi dello scostamento | Stato |
| :--- | :--- | :--- | :--- | :--- |
| **DEV-01** | 2026-11-20 → 2026-12-22 | Dataset PlantVillage | Uso iniziale di una copia Kaggle priva di `leaf-map.json` e split ufficiale 80/20 | **Risolto** (sostituito con fonte ufficiale `mohanty/PlantVillage`) |
| **DEV-02** | 2026-11-22 → 2026-12-22 | Dataset PlantDoc-ext | Esclusione manuale di 12 slide non fotografiche + rimozione automatica di 11 immagini con conflitto di etichetta (`424` primarie) | **Documentato e tracciato** (`manual_qc_exclusions.csv`) |
| **DEV-03** | 2026-11-21 | Modulo visivo (`B0`) | Assenza di *data augmentation* in addestramento (estrazione deterministica 1× da backbone congelata) | **Attivo** (scelta architetturale su CPU) |
| **DEV-04** | 2026-12-03 | Generatore sintetico (`v1.0.0` → `v1.1.0`) | Riduzione varianze meteo e quota uniforme (`70/30` → `85/15`) per superare il Cancello 3 | **Tracciato e congelato** (`generator_config_v1.0.0.yaml` archiviata) |
| **DEV-05** | 2026-12-14 | Fusione `vPGM` (`B4b`) | Aggiunta della variante diagnostica in Python `B4b` non prevista nella proposta originaria | **Dichiarata esplorativa** (esterna al protocollo primario) |

---

## Dettaglio delle singole deviazioni

### DEV-01 — Copia iniziale di PlantVillage e leakage fogliare *(Risolto il 2026-12-22)*
* **Quanto previsto dalla proposta:** utilizzo del repository ufficiale PlantVillage con partizione ufficiale 80/20 e separazione per foglia fisica.
* **Scostamento iniziale (2026-11-20):** nella prima esecuzione (tag `pre-revisione-fasi-1-4`, commit `d254f0d`) era stata impiegata una copia scaricata da Kaggle (`Tomato_*`) priva di `leaf-map.json` e di `splits/color_train.txt` / `color_test.txt`; l'euristica `pHash + prefisso UUID` produceva il 98,9% di singoletti, causando leakage di foglia tra `PV-fit` e gli altri split.
* **Intervento correttivo (2026-12-22):** scaricato il dataset ufficiale da `https://huggingface.co/datasets/mohanty/PlantVillage` (commit `9e97599868962bd0079b8db4b7f1efa9185fa1e7`, licenza `cc-by-sa-3.0`, provenienza in `data_manifests/plantvillage_provenance.json`). Adottato `color_test.txt` come `PV-test-ID` (`1.363` immagini), ricostruito `leaf_id` con la regola di `plant_village.py` (`0` foglie di `leaf-map.json` condivise tra split, verificato dal test non tautologico `test_official_leaf_map_zero_leakage_recomputed`), confinate le `1.236` immagini `unmatched` del train in `PV-fit` (`0` `unmatched` in `PV-dev`, `PV-cal-prob`, `PV-cal-conformal`).
* **Limite residuo documentato:** nello split ufficiale `color_test.txt` (mantenuto intatto senza selezioni post hoc) ricadono `305` immagini `unmatched` e `24` gruppi `filename_leaf_day`; l'audit globale `pHash` (`data_manifests/cross_split_phash_groups.csv`) conferma `0` duplicati reali cross-split (distanza $\le 2$).

### DEV-02 — Pulizia di `PlantDoc-ext` ed esclusioni manuali *(2026-11-22 / 2026-12-22)*
* **Quanto previsto dalla proposta:** impiego del benchmark esterno PlantDoc nelle 4 classi del pomodoro come test set sigillato.
* **Scostamenti applicati:**
  1. **12 esclusioni manuali (2026-11-22):** `12` file non fotografici (slide di lezioni universitarie con testo sovraimpresso o collage multi-foto) sono stati identificati da Samuele Girovasi tramite ispezione visiva delle sole immagini grezze, **senza consultare alcuna predizione dei modelli**. Tutti i 12 file sono censiti in `data_manifests/manual_qc_exclusions.csv` e conservati in `data_manifests/manifest.csv` con `manual_qc_excluded=True` e `in_primary_set=False`, permettendo di riportare in Fase 6 anche la sensibilità che li include.
  2. **11 esclusioni automatiche per conflitto di etichetta (2026-12-22):** aggiunta nel Notebook `01` la regola deterministica che esclude l'intero gruppo in caso di duplicati esatti (`SHA-256`) o percettivamente identici (`pHash` distanza `0`) con etichette discordanti (`5` coppie `pHash=0` + copia superstite del duplicato tra classi). Il set primario conta esattamente **`424` immagini** (`98` bacterial spot, `78` early blight, `110` late blight, `138` Septoria), con `0` conflitti residui e nessuna predizione salvata fino alla Fase 6.

### DEV-03 — Assenza di *data augmentation* nel modulo visivo `B0` *(2026-11-21)*
* **Quanto previsto dalla proposta:** possibilità di addestramento con leggere trasformazioni visive.
* **Scostamento:** `MobileNetV3-Small` (pesi `IMAGENET1K_V1`) è utilizzata come estrattore congelato in un unico passaggio deterministico (`224×224`, trasformazioni standard di ImageNet), seguito da un classificatore lineare `Linear(576, 4)` L2-regolarizzato (`weight_decay = 1e-4`) con pesi inversamente proporzionali alla frequenza di classe (rapporto di sbilanciamento `2,17 > 1,5`).
* **Motivazione:** garantire tempi di esecuzione compatibili con CPU (`~58 s` per `5.436` immagini su Ryzen 7 5700U), piena riproducibilità delle rappresentazioni salvate in cache e un modulo visivo compatto che renda leggibile il confronto con la fusione multimodale.

### DEV-04 — Taratura del generatore sintetico (`v1.0.0` → `v1.1.0`) *(2026-12-03)*
* **Quanto previsto dalla proposta (`v1.0.0`):** profili meteo con deviazioni standard più ampie e miscela `70%` normale troncata / `30%` uniforme sul dominio fisico.
* **Scostamento:** con i parametri `v1.0.0`, il modulo unimodale Solo Meteo al Cancello 3 otteneva `Macro-F1 = 0,3145`, sotto la soglia minima `0,40` (segnale ambientale troppo disperso). Nella versione `v1.1.0` sono state ristrette le $\sigma$ dei profili meteo e portata la miscela a **`85%` normale troncata / `15%` uniforme** (rumore gaussiano `3%`, missing `10%`), portando Solo Meteo dentro la fascia target `[0,40; 0,80]`.
* **Tracciabilità:** la configurazione originale è archiviata in `configs/generator_config_v1.0.0.yaml` con changelog esplicito. Dopo la ricostruzione degli split ufficiali (2026-12-22), `v1.1.0` **non è stata ritarata**: il Cancello 3 sul nuovo `PV-dev` passa sia in modalità standard (`0,4825` meteo, `0,6162` nota) sia `balanced` (`0,6003` meteo, `0,6287` nota).
* **Nota sugli interventi nulli (`intervention_is_noop`):** la condivisione del seme base tra varianti `D=0` e `D=1` produce il `10,59%` di interventi nulli (`1,25%` meteo, `19,91%` nota, `30,44%` sulle note della coppia *Bacterial spot / Septoria*). Come da indicazione del relatore, il generatore non è stato modificato; il flag è registrato solo nell'audit e affiancato da un'analisi di sensibilità dedicata.

### DEV-05 — Variante diagnostica `B4b` *(2026-12-14)*
* **Quanto previsto dalla proposta:** confronto tra `B0`, `B1`, `B2`, `B3` (LLM diretto), `B4` (`vPGM`) e `B5` (`BayesVPGM`).
* **Scostamento:** aggiunta di una variante calcolata a posteriori in Python (`B4b`) che applica esattamente la formula di fusione ai punteggi $Z_{\text{env}}$, $Z_{\text{note}}$ e $\hat{D}$ emessi da `B4`, combinando $P_{\text{coerente}}$ con $V$ tramite peso $\hat{D}$.
* **Statuto metodologico:** `B4b` è dichiarata esplicitamente **analisi diagnostica esplorativa** (sia nella bozza di tesi §2.6 sia nella relazione) per separare errori di conoscenza agronomica da errori aritmetici dell'LLM, riconoscendone il limite strutturale (con $\hat{D}$ elevato ripiega sul solo $V$, scartando anche la fonte contestuale rimasta coerente).

---

### Nota integrativa sull'infrastruttura LLM (Fase 5 in attesa di approvazione)
Nel repository sono presenti tre file preparatori di infrastruttura locale (`src/llm_client.py`, `src/register_llm_runtime.py`, `results/llm_runtime_manifest.json`) creati prima del blocco della Fase 5. **Nessuna inferenza LLM è stata eseguita** su alcun dataset (`PV-dev`, `PV-cal-prob`, `PV-test-ID` o `PlantDoc-ext`); lo studio pilota partirà solo dopo l'approvazione formale della revisione Fasi 1–4.