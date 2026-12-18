#!/bin/bash
# Experiment chains of the study (the modes below are the ones that were actually run). Set PY to the Python of the
# environment with the dependencies. GPU and CPU chains can run in parallel:
#   ./run_newds_baselines.sh gpu      (GPU)
#   ./run_newds_baselines.sh cpu      (CPU-only environment)
# "newds_<model>"    = already-evaluated MRL model, only the 2 new datasets (multieurlex_pt, reuters21578)
# "baseline_<model>" = no-MRL baseline, all 7 datasets
# Each job is skipped if its summary CSV already exists, so the script can be re-launched after a crash.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-python}   # interpreter of the environment with the dependencies (override with PY=/path/to/python)

OLD5=recognasumm_train,hatebr,reddit_toxicity,offcombr2,offcombr3
NEW2=multieurlex_pt,reuters21578
ALL7=$OLD5,$NEW2
P1024=16,32,48,64,96,128,192,256,384,512,768,1024
P768=16,32,48,64,96,128,192,256,384,512,768
P2560=$P1024,1536,2048,2560

# tag model precisions maxdim (all 15 models; pairs first, then by cost)
SPECS15=(
  "qwen0_6b Qwen/Qwen3-Embedding-0.6B $P1024 1024"
  "qwen0_6b_raw Qwen/Qwen3-0.6B $P1024 1024"
  "nomic nomic-ai/nomic-embed-text-v1.5 $P768 768"
  "nomic_v1 nomic-ai/nomic-embed-text-v1 $P768 768"
  "snowflake Snowflake/snowflake-arctic-embed-m-v1.5 $P768 768"
  "snowflake_m Snowflake/snowflake-arctic-embed-m $P768 768"
  "granite ibm-granite/granite-embedding-311m-multilingual-r2 $P768 768"
  "me5_base intfloat/multilingual-e5-base $P768 768"
  "mxbai mixedbread-ai/mxbai-embed-large-v1 $P1024 1024"
  "jina jinaai/jina-embeddings-v3 $P1024 1024"
  "bge_m3 BAAI/bge-m3 $P1024 1024"
  "me5_large intfloat/multilingual-e5-large $P1024 1024"
  "bge_large_en BAAI/bge-large-en-v1.5 $P1024 1024"
  "qwen4b Qwen/Qwen3-Embedding-4B $P2560 2560"
  "qwen4b_raw Qwen/Qwen3-4B $P2560 2560"
)
PAIR_TAGS="qwen0_6b qwen0_6b_raw qwen4b qwen4b_raw nomic nomic_v1 snowflake snowflake_m"
# Verbatim from QwenLM/Qwen3-Embedding evaluation/task_prompts.json (SIB200ClusteringS2S).
QWEN_INSTRUCTION="Identify the category of documents"

# run_spec <out-prefix> <datasets> <spec> [extra args...]; skipped if the summary CSV exists
run_spec () {
  local prefix="$1" datasets="$2" spec="$3"; shift 3
  local tag model precisions maxdim
  read -r tag model precisions maxdim <<< "$spec"
  local out="resultados/precision_experiment_${prefix}_${tag}"
  [ -f "$out/precision_experiment_summary_by_precision.csv" ] && { echo "=== skip ${prefix} $tag ==="; return; }
  echo "=== start ${prefix} $tag ($(date)) ==="
  $PY precision_experiment.py --model-name "$model" --datasets "$datasets" --max-embedding-dim "$maxdim" \
    --precisions "$precisions" --output-dir "$out" "$@" > "$out.log" 2>&1
  echo "=== end ${prefix} $tag exit=$? ($(date)) ==="
}

mode_maxdocs () {  # B: 1000 docs per sample, all 15 models (the 7 done before are skipped)
  for spec in "${SPECS15[@]}"; do run_spec "maxdocs${MAX_DOCS:-1000}" "$ALL7" "$spec" --max-docs "${MAX_DOCS:-1000}"; done
}
mode_maxdocsfixedk () {  # B2: k = 10 with 1000 docs, the 8 pair models, embeddings from the B cache
  for spec in "${SPECS15[@]}"; do
    [[ " $PAIR_TAGS " == *" ${spec%% *} "* ]] || continue
    run_spec "maxdocs1000_fixedk10" "$ALL7" "$spec" --max-docs 1000 --fixed-k 10
  done
}
mode_noticia () {  # A: full news text in RecognaSumm, k by silhouette, then k = 10 from the cache
  for spec in "${SPECS15[@]}"; do
    run_spec noticia recognasumm_train "$spec" --text-field recognasumm_train=Noticia
  done
  for spec in "${SPECS15[@]}"; do
    run_spec noticia_fixedk10 recognasumm_train "$spec" --text-field recognasumm_train=Noticia --fixed-k 10
  done
}
mode_instr () {  # C: Qwen3-Embedding with a clustering instruction (new cache key)
  run_spec instr "$ALL7" "${SPECS15[0]}" --instruction "$QWEN_INSTRUCTION"
  run_spec instr "$ALL7" "${SPECS15[13]}" --instruction "$QWEN_INSTRUCTION"
  run_spec instr_fixedk10 "$ALL7" "${SPECS15[0]}" --instruction "$QWEN_INSTRUCTION" --fixed-k 10
  run_spec instr_fixedk10 "$ALL7" "${SPECS15[13]}" --instruction "$QWEN_INSTRUCTION" --fixed-k 10
}

run_job () {
  local py="$1" tag="$2" model="$3" datasets="$4" precisions="$5" maxdim="${6:-}"
  local out="resultados/precision_experiment_${tag}"
  if [ -f "$out/precision_experiment_summary_by_precision.csv" ]; then
    echo "=== skip $tag (done) ==="; return
  fi
  echo "=== start $tag ($(date)) ==="
  local extra=()
  [ -n "$maxdim" ] && extra=(--max-embedding-dim "$maxdim")
  $py precision_experiment.py --model-name "$model" --datasets "$datasets" "${extra[@]}" \
    --precisions "$precisions" --output-dir "$out" > "resultados/precision_experiment_${tag}.log" 2>&1
  echo "=== end $tag exit=$? ($(date)) ==="
}

case "${1:-}" in
  gpu)
    run_job $PY newds_qwen4b      Qwen/Qwen3-Embedding-4B   $NEW2 $P2560 2560
    run_job $PY newds_qwen0_6b    Qwen/Qwen3-Embedding-0.6B $NEW2 $P1024 1024
    run_job $PY baseline_qwen4b_raw    Qwen/Qwen3-4B   $ALL7 $P2560
    run_job $PY baseline_qwen0_6b_raw  Qwen/Qwen3-0.6B $ALL7 $P1024
    run_job $PY baseline_bge_m3        BAAI/bge-m3     $ALL7 $P1024
    run_job $PY baseline_me5_large     intfloat/multilingual-e5-large $ALL7 $P1024
    ;;
  cpu)
    export OMP_NUM_THREADS=10
    run_job $PY newds_nomic       nomic-ai/nomic-embed-text-v1.5 $NEW2 $P768
    run_job $PY newds_snowflake   Snowflake/snowflake-arctic-embed-m-v1.5 $NEW2 $P768
    run_job $PY newds_granite     ibm-granite/granite-embedding-311m-multilingual-r2 $NEW2 $P768
    run_job $PY newds_mxbai       mixedbread-ai/mxbai-embed-large-v1 $NEW2 $P1024
    run_job $PY newds_jina        jinaai/jina-embeddings-v3 $NEW2 $P1024
    run_job $PY baseline_nomic_v1      nomic-ai/nomic-embed-text-v1 $ALL7 $P768
    run_job $PY baseline_snowflake_m   Snowflake/snowflake-arctic-embed-m $ALL7 $P768
    run_job $PY baseline_me5_base      intfloat/multilingual-e5-base $ALL7 $P768
    run_job $PY baseline_bge_large_en  BAAI/bge-large-en-v1.5 $ALL7 $P1024
    ;;
  gpu2)  # small baselines moved to the GPU after the gpu chain finished (much faster than CPU)
    run_job $PY baseline_nomic_v1      nomic-ai/nomic-embed-text-v1 $ALL7 $P768
    run_job $PY baseline_snowflake_m   Snowflake/snowflake-arctic-embed-m $ALL7 $P768
    run_job $PY baseline_me5_base      intfloat/multilingual-e5-base $ALL7 $P768
    run_job $PY baseline_bge_large_en  BAAI/bge-large-en-v1.5 $ALL7 $P1024
    ;;
  fixedk)  # re-evaluate the 2 multi-label datasets with k fixed for every model (embeddings come from the disk cache)
    K=${FIXED_K:-10}
    run_job_k () {
      local tag="$1" model="$2" precisions="$3" maxdim="${4:-}"
      local out="resultados/precision_experiment_fixedk${K}_${tag}"
      [ -f "$out/precision_experiment_summary_by_precision.csv" ] && { echo "=== skip fixedk$K $tag ==="; return; }
      local extra=(); [ -n "$maxdim" ] && extra=(--max-embedding-dim "$maxdim")
      echo "=== start fixedk$K $tag ($(date)) ==="
      $PY precision_experiment.py --model-name "$model" --datasets $NEW2 --fixed-k "$K" "${extra[@]}" \
        --precisions "$precisions" --output-dir "$out" > "$out.log" 2>&1
      echo "=== end fixedk$K $tag exit=$? ($(date)) ==="
    }
    run_job_k qwen0_6b   Qwen/Qwen3-Embedding-0.6B $P1024 1024
    run_job_k qwen4b     Qwen/Qwen3-Embedding-4B   $P2560 2560
    run_job_k jina       jinaai/jina-embeddings-v3 $P1024
    run_job_k nomic      nomic-ai/nomic-embed-text-v1.5 $P768
    run_job_k granite    ibm-granite/granite-embedding-311m-multilingual-r2 $P768
    run_job_k snowflake  Snowflake/snowflake-arctic-embed-m-v1.5 $P768
    run_job_k mxbai      mixedbread-ai/mxbai-embed-large-v1 $P1024
    run_job_k qwen4b_raw    Qwen/Qwen3-4B   $P2560
    run_job_k qwen0_6b_raw  Qwen/Qwen3-0.6B $P1024
    run_job_k bge_m3        BAAI/bge-m3     $P1024
    run_job_k me5_large     intfloat/multilingual-e5-large $P1024
    run_job_k nomic_v1      nomic-ai/nomic-embed-text-v1 $P768
    run_job_k snowflake_m   Snowflake/snowflake-arctic-embed-m $P768
    run_job_k me5_base      intfloat/multilingual-e5-base $P768
    run_job_k bge_large_en  BAAI/bge-large-en-v1.5 $P1024
    ;;
  renorm)  # Qwen-Embedding with truncate-then-renormalize (same convention as the other models), embeddings from cache
    for spec in "qwen0_6b Qwen/Qwen3-Embedding-0.6B $P1024 1024" "qwen4b Qwen/Qwen3-Embedding-4B $P2560 2560"; do
      read -r tag model precisions maxdim <<< "$spec"
      out="resultados/precision_experiment_renorm_${tag}"
      [ -f "$out/precision_experiment_summary_by_precision.csv" ] && { echo "=== skip renorm $tag ==="; continue; }
      echo "=== start renorm $tag ($(date)) ==="
      $PY precision_experiment.py --model-name "$model" --datasets $ALL7 --renormalize --max-embedding-dim "$maxdim" \
        --precisions "$precisions" --output-dir "$out" > "$out.log" 2>&1
      echo "=== end renorm $tag exit=$? ($(date)) ==="
    done
    ;;
  maxdocs)  # sample-size sensitivity: 1000 docs per sample (new embeddings, GPU)
    mode_maxdocs
    ;;
  maxdocsfixedk) mode_maxdocsfixedk ;;
  noticia) mode_noticia ;;
  instr) mode_instr ;;
  extra)  # complementary experiments: 1000 docs, full news text, Qwen instruction, then k = 10 with 1000 docs
    mode_maxdocs; mode_noticia; mode_instr; mode_maxdocsfixedk
    ;;
  maxdocs_legacy)  # the original 7-model 1000-doc chain (kept for reference)
    N=${MAX_DOCS:-1000}
    for spec in \
      "qwen0_6b Qwen/Qwen3-Embedding-0.6B $P1024 1024 --renormalize" \
      "nomic nomic-ai/nomic-embed-text-v1.5 $P768 768" \
      "nomic_v1 nomic-ai/nomic-embed-text-v1 $P768 768" \
      "granite ibm-granite/granite-embedding-311m-multilingual-r2 $P768 768" \
      "me5_base intfloat/multilingual-e5-base $P768 768" \
      "qwen0_6b_raw Qwen/Qwen3-0.6B $P1024 1024" \
      "qwen4b Qwen/Qwen3-Embedding-4B $P2560 2560 --renormalize"; do
      read -r tag model precisions maxdim flag <<< "$spec"
      out="resultados/precision_experiment_maxdocs${N}_${tag}"
      [ -f "$out/precision_experiment_summary_by_precision.csv" ] && { echo "=== skip maxdocs$N $tag ==="; continue; }
      echo "=== start maxdocs$N $tag ($(date)) ==="
      $PY precision_experiment.py --model-name "$model" --datasets $ALL7 --max-docs "$N" --max-embedding-dim "$maxdim" $flag \
        --precisions "$precisions" --output-dir "$out" > "$out.log" 2>&1
      echo "=== end maxdocs$N $tag exit=$? ($(date)) ==="
    done
    ;;
  fixedkall)  # fixed k on all 7 datasets for every model, for each k in K_LIST (embeddings from the disk cache)
    for K in ${K_LIST:-5 10 20}; do
      for spec in \
        "qwen0_6b Qwen/Qwen3-Embedding-0.6B $P1024 1024 --renormalize" \
        "qwen4b Qwen/Qwen3-Embedding-4B $P2560 2560 --renormalize" \
        "jina jinaai/jina-embeddings-v3 $P1024 1024" \
        "nomic nomic-ai/nomic-embed-text-v1.5 $P768 768" \
        "granite ibm-granite/granite-embedding-311m-multilingual-r2 $P768 768" \
        "snowflake Snowflake/snowflake-arctic-embed-m-v1.5 $P768 768" \
        "mxbai mixedbread-ai/mxbai-embed-large-v1 $P1024 1024" \
        "qwen4b_raw Qwen/Qwen3-4B $P2560 2560" \
        "qwen0_6b_raw Qwen/Qwen3-0.6B $P1024 1024" \
        "bge_m3 BAAI/bge-m3 $P1024 1024" \
        "me5_large intfloat/multilingual-e5-large $P1024 1024" \
        "nomic_v1 nomic-ai/nomic-embed-text-v1 $P768 768" \
        "snowflake_m Snowflake/snowflake-arctic-embed-m $P768 768" \
        "me5_base intfloat/multilingual-e5-base $P768 768" \
        "bge_large_en BAAI/bge-large-en-v1.5 $P1024 1024"; do
        read -r tag model precisions maxdim flag <<< "$spec"
        out="resultados/precision_experiment_fixedk${K}all_${tag}"
        [ -f "$out/precision_experiment_summary_by_precision.csv" ] && { echo "=== skip fixedk${K}all $tag ==="; continue; }
        echo "=== start fixedk${K}all $tag ($(date)) ==="
        $PY precision_experiment.py --model-name "$model" --datasets $ALL7 --fixed-k "$K" --max-embedding-dim "$maxdim" $flag \
          --precisions "$precisions" --output-dir "$out" > "$out.log" 2>&1
        echo "=== end fixedk${K}all $tag exit=$? ($(date)) ==="
      done
    done
    ;;
  *) echo "usage: $0 gpu|gpu2|cpu|fixedk|fixedkall|renorm|maxdocs|maxdocsfixedk|noticia|instr|extra"; exit 1 ;;
esac
echo "=== chain ${1} ALL DONE ($(date)) ==="
