#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_BASE=${RUN_BASE:-hdfs://master:9000/data/stackoverflow/spark_dedup_v2_smoke}
export LIMIT=${LIMIT:-5000}
export TFIDF_PARTITIONS=${TFIDF_PARTITIONS:-16}
export SHUFFLE_PARTITIONS=${SHUFFLE_PARTITIONS:-16}
export LSH_HASH_TABLES=${LSH_HASH_TABLES:-4}
export LSH_TOP_K=${LSH_TOP_K:-20}
export CC_MAX_ITER=${CC_MAX_ITER:-10}
export NUM_EXECUTORS=${NUM_EXECUTORS:-2}
export EXECUTOR_CORES=${EXECUTOR_CORES:-1}
export EXECUTOR_MEMORY=${EXECUTOR_MEMORY:-2g}
export DRIVER_MEMORY=${DRIVER_MEMORY:-2g}
export LOG_LEVEL=${LOG_LEVEL:-WARN}

"${SCRIPT_DIR}/run_full_pipeline.sh"
