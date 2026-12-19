#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SPARK_HOME=${SPARK_HOME:-/root/spark}
SPARK_SUBMIT=${SPARK_SUBMIT:-${SPARK_HOME}/bin/spark-submit}
HDFS_BASE=${HDFS_BASE:-hdfs://master:9000/data/stackoverflow}
RUN_BASE=${RUN_BASE:-${HDFS_BASE}/spark_dedup_v2}
INPUT=${INPUT:-${HDFS_BASE}/oracle_database_questions.json}

MASTER=${MASTER:-yarn}
SPARK_YARN_JARS=${SPARK_YARN_JARS:-local:/root/spark/jars/*}
PYSPARK_PYTHON=${PYSPARK_PYTHON:-/usr/bin/python3}

NUM_EXECUTORS=${NUM_EXECUTORS:-2}
EXECUTOR_CORES=${EXECUTOR_CORES:-1}
EXECUTOR_MEMORY=${EXECUTOR_MEMORY:-4g}
DRIVER_MEMORY=${DRIVER_MEMORY:-4g}
SHUFFLE_PARTITIONS=${SHUFFLE_PARTITIONS:-200}
SPARK_LOCAL_DIR=${SPARK_LOCAL_DIR:-/tmp/spark_local}

TFIDF_PARTITIONS=${TFIDF_PARTITIONS:-200}
NUM_FEATURES=${NUM_FEATURES:-262144}
LIMIT=${LIMIT:-}

LSH_DISTANCE_THRESHOLD=${LSH_DISTANCE_THRESHOLD:-0.75}
LSH_MIN_SIMILARITY=${LSH_MIN_SIMILARITY:-0.72}
LSH_BUCKET_LENGTH=${LSH_BUCKET_LENGTH:-1.4}
LSH_HASH_TABLES=${LSH_HASH_TABLES:-4}
LSH_TOP_K=${LSH_TOP_K:-30}
LSH_PARTITIONS=${LSH_PARTITIONS:-${SHUFFLE_PARTITIONS}}
LSH_RANK_MODE=${LSH_RANK_MODE:-src}
LSH_JOIN_MODE=${LSH_JOIN_MODE:-bounded}
LSH_MAX_BUCKET_SIZE=${LSH_MAX_BUCKET_SIZE:-80}
LSH_BUCKET_WINDOW_SIZE=${LSH_BUCKET_WINDOW_SIZE:-2}

CC_MAX_ITER=${CC_MAX_ITER:-20}
CC_PARTITIONS=${CC_PARTITIONS:-${SHUFFLE_PARTITIONS}}
CC_CHECKPOINT_DIR=${CC_CHECKPOINT_DIR:-hdfs://master:9000/tmp/spark_dedup_cc_checkpoint}
LOG_LEVEL=${LOG_LEVEL:-WARN}

LOCAL_RESULT_DIR=${LOCAL_RESULT_DIR:-${PROJECT_ROOT}/local-results}
LOG_DIR=${LOG_DIR:-${LOCAL_RESULT_DIR}/logs}
mkdir -p "${LOG_DIR}" "${LOCAL_RESULT_DIR}" "${SPARK_LOCAL_DIR}"
LOG_FILE=${LOG_FILE:-${LOG_DIR}/spark_dedup_v2_$(date +%Y%m%d_%H%M%S).log}

exec > >(tee -a "${LOG_FILE}") 2>&1

fail() {
  echo "[run_full_pipeline] ERROR: $*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "missing command: $1"
}

verify_hdfs_input() {
  local path=$1
  require_command hdfs
  timeout 120 hdfs dfs -test -e "${path}" || fail "HDFS input not found or did not respond: ${path}"
}

require_command hdfs
[[ -x "${SPARK_SUBMIT}" ]] || fail "spark-submit not found: ${SPARK_SUBMIT}"
[[ -x "${PYSPARK_PYTHON}" ]] || fail "python executable not found: ${PYSPARK_PYTHON}"
verify_hdfs_input "${INPUT}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

COMMON_SPARK_OPTS=(
  --master "${MASTER}"
  --driver-memory "${DRIVER_MEMORY}"
  --executor-memory "${EXECUTOR_MEMORY}"
  --conf "spark.executor.cores=${EXECUTOR_CORES}"
  --conf "spark.executor.memoryOverhead=1g"
  --conf "spark.sql.shuffle.partitions=${SHUFFLE_PARTITIONS}"
  --conf "spark.network.timeout=300s"
  --conf "spark.executor.heartbeatInterval=30s"
  --conf "spark.local.dir=${SPARK_LOCAL_DIR}"
  --conf "spark.yarn.jars=${SPARK_YARN_JARS}"
  --conf "spark.pyspark.python=${PYSPARK_PYTHON}"
  --conf "spark.pyspark.driver.python=${PYSPARK_PYTHON}"
  --conf "spark.executorEnv.PYSPARK_PYTHON=${PYSPARK_PYTHON}"
)

if [[ "${MASTER}" == yarn* ]]; then
  COMMON_SPARK_OPTS+=(--num-executors "${NUM_EXECUTORS}")
fi

CLEANED=${CLEANED:-${RUN_BASE}/cleaned_json}
VECTORS=${VECTORS:-${RUN_BASE}/tfidf_vectors}
EDGES=${EDGES:-${RUN_BASE}/lsh_edges}
CLUSTERS=${CLUSTERS:-${RUN_BASE}/clusters}
SAMPLES_LOCAL=${SAMPLES_LOCAL:-${LOCAL_RESULT_DIR}/spark_dedup_v2_cluster_samples.jsonl}

echo "[run_full_pipeline] project=${PROJECT_ROOT}"
echo "[run_full_pipeline] input=${INPUT}"
echo "[run_full_pipeline] run_base=${RUN_BASE}"
echo "[run_full_pipeline] log=${LOG_FILE}"
echo "[run_full_pipeline] resources executors=${NUM_EXECUTORS} cores=${EXECUTOR_CORES} executor_memory=${EXECUTOR_MEMORY} driver_memory=${DRIVER_MEMORY}"
echo "[run_full_pipeline] lsh distance=${LSH_DISTANCE_THRESHOLD} min_similarity=${LSH_MIN_SIMILARITY} top_k=${LSH_TOP_K} rank_mode=${LSH_RANK_MODE} join_mode=${LSH_JOIN_MODE} max_bucket_size=${LSH_MAX_BUCKET_SIZE} bucket_window_size=${LSH_BUCKET_WINDOW_SIZE} partitions=${LSH_PARTITIONS}"
echo "[run_full_pipeline] cc max_iter=${CC_MAX_ITER} partitions=${CC_PARTITIONS} checkpoint_dir=${CC_CHECKPOINT_DIR}"

echo
echo "[1/5] Clean questions"
"${SPARK_SUBMIT}" "${COMMON_SPARK_OPTS[@]}" \
  "${PROJECT_ROOT}/pipeline/clean_questions.py" \
  --input "${INPUT}" \
  --output "${CLEANED}" \
  --log-level "${LOG_LEVEL}"

echo
echo "[2/5] Generate distributed TF-IDF vectors"
TFIDF_ARGS=(
  --input "${CLEANED}"
  --output "${VECTORS}"
  --num-features "${NUM_FEATURES}"
  --partitions "${TFIDF_PARTITIONS}"
  --log-level "${LOG_LEVEL}"
)
if [[ -n "${LIMIT}" ]]; then
  TFIDF_ARGS+=(--limit "${LIMIT}")
fi
"${SPARK_SUBMIT}" "${COMMON_SPARK_OPTS[@]}" \
  "${PROJECT_ROOT}/pipeline/generate_tfidf.py" \
  "${TFIDF_ARGS[@]}"

echo
echo "[3/5] Build LSH candidate duplicate edges"
LSH_SPARK_OPTS=("${COMMON_SPARK_OPTS[@]}" --conf "spark.sql.adaptive.enabled=false")
"${SPARK_SUBMIT}" "${LSH_SPARK_OPTS[@]}" \
  "${PROJECT_ROOT}/pipeline/lsh_edges.py" \
  --input "${VECTORS}" \
  --output "${EDGES}" \
  --distance-threshold "${LSH_DISTANCE_THRESHOLD}" \
  --min-similarity "${LSH_MIN_SIMILARITY}" \
  --bucket-length "${LSH_BUCKET_LENGTH}" \
  --num-hash-tables "${LSH_HASH_TABLES}" \
  --top-k "${LSH_TOP_K}" \
  --partitions "${LSH_PARTITIONS}" \
  --rank-mode "${LSH_RANK_MODE}" \
  --join-mode "${LSH_JOIN_MODE}" \
  --max-bucket-size "${LSH_MAX_BUCKET_SIZE}" \
  --bucket-window-size "${LSH_BUCKET_WINDOW_SIZE}" \
  --log-level "${LOG_LEVEL}"

echo
echo "[4/5] Run Spark connected components"
CC_SPARK_OPTS=("${COMMON_SPARK_OPTS[@]}" --conf "spark.sql.adaptive.enabled=false")
"${SPARK_SUBMIT}" "${CC_SPARK_OPTS[@]}" \
  "${PROJECT_ROOT}/pipeline/connected_components.py" \
  --vectors "${VECTORS}" \
  --edges "${EDGES}" \
  --output "${CLUSTERS}" \
  --max-iter "${CC_MAX_ITER}" \
  --checkpoint-dir "${CC_CHECKPOINT_DIR}" \
  --partitions "${CC_PARTITIONS}" \
  --log-level "${LOG_LEVEL}"

echo
echo "[5/5] Export readable cluster samples"
"${SPARK_SUBMIT}" "${COMMON_SPARK_OPTS[@]}" \
  "${PROJECT_ROOT}/pipeline/export_cluster_samples.py" \
  --input "${CLUSTERS}/cluster_summary" \
  --output "${SAMPLES_LOCAL}" \
  --min-size 2 \
  --limit 100 \
  --log-level "${LOG_LEVEL}"

echo
echo "[run_full_pipeline] DONE"
echo "[run_full_pipeline] HDFS outputs:"
echo "  cleaned:  ${CLEANED}"
echo "  vectors:  ${VECTORS}"
echo "  edges:    ${EDGES}"
echo "  clusters: ${CLUSTERS}"
echo "[run_full_pipeline] local samples: ${SAMPLES_LOCAL}"
