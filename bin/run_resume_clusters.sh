#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SPARK_HOME=${SPARK_HOME:-/root/spark}
SPARK_SUBMIT=${SPARK_SUBMIT:-${SPARK_HOME}/bin/spark-submit}
SPARK_YARN_JARS=${SPARK_YARN_JARS:-local:/root/spark/jars/*}
PYSPARK_PYTHON=${PYSPARK_PYTHON:-/usr/bin/python3}

MASTER=${MASTER:-yarn}
NUM_EXECUTORS=${NUM_EXECUTORS:-2}
EXECUTOR_CORES=${EXECUTOR_CORES:-1}
EXECUTOR_MEMORY=${EXECUTOR_MEMORY:-4g}
DRIVER_MEMORY=${DRIVER_MEMORY:-6g}
SHUFFLE_PARTITIONS=${SHUFFLE_PARTITIONS:-80}
SPARK_LOCAL_DIR=${SPARK_LOCAL_DIR:-/tmp/spark_local}

VECTORS=${VECTORS:-/data/stackoverflow/spark_dedup_v2/tfidf_vectors}
EDGES=${EDGES:-/data/stackoverflow/spark_dedup_v2/lsh_edges}
CLUSTERS=${CLUSTERS:-/data/stackoverflow/spark_dedup_v2/clusters}
CC_MAX_ITER=${CC_MAX_ITER:-20}
CC_PARTITIONS=${CC_PARTITIONS:-${SHUFFLE_PARTITIONS}}
CC_CHECKPOINT_DIR=${CC_CHECKPOINT_DIR:-hdfs://master:9000/tmp/spark_dedup_v2_cc_checkpoint}
LOG_LEVEL=${LOG_LEVEL:-WARN}

LOCAL_RESULT_DIR=${LOCAL_RESULT_DIR:-${PROJECT_ROOT}/local-results}
LOG_DIR=${LOG_DIR:-${LOCAL_RESULT_DIR}/logs}
SAMPLES_LOCAL=${SAMPLES_LOCAL:-${LOCAL_RESULT_DIR}/spark_dedup_v2_cluster_samples.jsonl}
mkdir -p "${LOG_DIR}" "${LOCAL_RESULT_DIR}" "${SPARK_LOCAL_DIR}"
LOG_FILE=${LOG_FILE:-${LOG_DIR}/spark_dedup_resume_clusters_$(date +%Y%m%d_%H%M%S).log}

exec > >(tee -a "${LOG_FILE}") 2>&1

fail() {
  echo "[run_resume_clusters] ERROR: $*" >&2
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
verify_hdfs_input "${VECTORS}"
verify_hdfs_input "${EDGES}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

COMMON_SPARK_OPTS=(
  --master "${MASTER}"
  --driver-memory "${DRIVER_MEMORY}"
  --executor-memory "${EXECUTOR_MEMORY}"
  --conf "spark.executor.cores=${EXECUTOR_CORES}"
  --conf "spark.executor.memoryOverhead=1g"
  --conf "spark.sql.shuffle.partitions=${SHUFFLE_PARTITIONS}"
  --conf "spark.sql.adaptive.enabled=false"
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

echo "[run_resume_clusters] project=${PROJECT_ROOT}"
echo "[run_resume_clusters] vectors=${VECTORS}"
echo "[run_resume_clusters] edges=${EDGES}"
echo "[run_resume_clusters] clusters=${CLUSTERS}"
echo "[run_resume_clusters] log=${LOG_FILE}"
echo "[run_resume_clusters] resources executors=${NUM_EXECUTORS} cores=${EXECUTOR_CORES} executor_memory=${EXECUTOR_MEMORY} driver_memory=${DRIVER_MEMORY}"
echo "[run_resume_clusters] cc max_iter=${CC_MAX_ITER} partitions=${CC_PARTITIONS} checkpoint_dir=${CC_CHECKPOINT_DIR}"

echo
echo "[4/5] Run Spark connected components"
"${SPARK_SUBMIT}" "${COMMON_SPARK_OPTS[@]}" \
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
echo "[run_resume_clusters] DONE"
echo "[run_resume_clusters] HDFS clusters: ${CLUSTERS}"
echo "[run_resume_clusters] local samples: ${SAMPLES_LOCAL}"
