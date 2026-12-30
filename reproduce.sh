#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# reproduce.sh â€” Riproduzione a stadi della pipeline tesi-vpgm (Fasi 1-4)
# Uso:
#   bash reproduce.sh [all | qc | vision | generator | b2 | test | final_eval]
# ==============================================================================

STAGE="${1:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"

run_notebook() {
    local nb_path="$1"
    echo "------------------------------------------------------------------"
    echo ">> Esecuzione notebook: ${nb_path}"
    echo "------------------------------------------------------------------"
    if command -v jupyter >/dev/null 2>&1; then
        jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "${nb_path}"
    else
        "${PYTHON_BIN}" -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "${nb_path}"
    fi
}

require_raw_data() {
    if [[ ! -d "data_raw/PlantVillage_official" ]] || [[ ! -d "data_raw/PlantVillage_official_meta" ]] || [[ ! -d "data_raw/PlantDoc" ]]; then
        echo "ERRORE: cartelle dati grezzi mancanti in data_raw/."
        echo "Attese: data_raw/PlantVillage_official, data_raw/PlantVillage_official_meta, data_raw/PlantDoc."
        echo "Per scaricare PlantVillage ufficiale: ${PYTHON_BIN} src/download_plantvillage_official.py"
        exit 1
    fi
}

stage_qc() {
    require_raw_data
    run_notebook "src/01_setup_e_qc.ipynb"
}

stage_vision() {
    require_raw_data
    run_notebook "src/02_modulo_visivo_b0_b1.ipynb"
}

stage_generator() {
    run_notebook "src/03_generatore_sintetico.ipynb"
}

stage_b2() {
    run_notebook "src/04_baseline_b2.ipynb"
}

stage_test() {
    echo "------------------------------------------------------------------"
    echo ">> Esecuzione suite di test automatici (pytest)"
    echo "------------------------------------------------------------------"
    "${PYTHON_BIN}" -m pytest -v
}

stage_final_eval() {
    echo "=================================================================="
    echo "STADIO BLOCCATO (SIGILLO TEST): final_eval"
    echo "La valutazione sui set sigillati PV-test-ID e PlantDoc-ext e'"
    echo "riservata alla Fase 6, solo dopo approvazione della revisione"
    echo "Fasi 1-4 e congelamento del modulo LLM (Fase 5)."
    echo "=================================================================="
    exit 1
}

case "${STAGE}" in
    qc)
        stage_qc
        ;;
    vision)
        stage_vision
        ;;
    generator)
        stage_generator
        ;;
    b2)
        stage_b2
        ;;
    test)
        stage_test
        ;;
    all)
        stage_qc
        stage_vision
        stage_generator
        stage_b2
        stage_test
        echo "Pipeline Fasi 1-4 e suite pytest completate con successo."
        ;;
    final_eval)
        stage_final_eval
        ;;
    *)
        echo "Stadio sconosciuto: '${STAGE}'"
        echo "Uso: bash reproduce.sh [all | qc | vision | generator | b2 | test | final_eval]"
        exit 1
        ;;
esac