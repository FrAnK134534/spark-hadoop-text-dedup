#!/usr/bin/env python3
"""Export Spark ML PCA 3D points for the local Streamlit visualization.

This script is intentionally narrower than export_frontend_data.py. It reads
the existing v3 TF-IDF vectors and connected-component labels, samples a bounded
set of points, fits Spark ML PCA on those vectors, and writes only
points_3d.jsonl plus a small metrics override. It is useful when the rest of the
frontend data has already been exported.
"""
import argparse
import json
import os
from datetime import datetime

from pyspark.ml.feature import PCA
from pyspark.ml.linalg import VectorUDT, Vectors
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import ArrayType, DoubleType, LongType, StringType


ERROR_PATTERN = r"(ORA-\d{4,5}|PLS-\d{4,5}|SQLSTATE[:= ]?[A-Z0-9]+)"


@F.udf(StringType())
def first_error_code(text):
    if not text:
        return "NO_CODE"
    import re

    match = re.search(ERROR_PATTERN, text, flags=re.IGNORECASE)
    if not match:
        return "NO_CODE"
    return match.group(1).upper().replace(" ", "")


@F.udf(DoubleType())
def vector_item(vec, idx):
    if vec is None:
        return None
    values = vec.toArray() if hasattr(vec, "toArray") else vec
    return float(values[int(idx)])


@F.udf(ArrayType(LongType()))
def vector_indices(vec):
    if vec is None:
        return []
    if hasattr(vec, "indices"):
        return [int(idx) for idx in vec.indices]
    return [idx for idx, value in enumerate(vec) if value != 0.0]


def make_compact_vector_udf(index_to_position, size):
    @F.udf(VectorUDT())
    def compact_vector(vec):
        if vec is None:
            return Vectors.sparse(size, [])
        values_by_pos = {}
        if hasattr(vec, "indices"):
            iterator = zip(vec.indices, vec.values)
        else:
            iterator = enumerate(vec)
        for raw_idx, raw_value in iterator:
            pos = index_to_position.get(int(raw_idx))
            if pos is not None and raw_value != 0.0:
                values_by_pos[pos] = float(raw_value)
        return Vectors.sparse(size, sorted(values_by_pos.items()))

    return compact_vector


def log(message):
    print("[export_spark_pca_points] {}".format(message), flush=True)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as outfile:
        json.dump(data, outfile, ensure_ascii=False, indent=2, sort_keys=True)
        outfile.write("\n")


def write_jsonl(path, dataframe):
    with open(path, "w", encoding="utf-8") as outfile:
        for line in dataframe.toJSON().toLocalIterator():
            outfile.write(line)
            outfile.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Export Spark PCA points for the frontend demo.")
    parser.add_argument("--vectors", required=True, help="HDFS Parquet TF-IDF vectors path.")
    parser.add_argument("--clusters", required=True, help="HDFS clusters base path.")
    parser.add_argument("--output-local", required=True, help="Local directory on master for exported JSON/JSONL.")
    parser.add_argument("--max-points", type=int, default=12000)
    parser.add_argument(
        "--pca-features",
        type=int,
        default=512,
        help="Number of frequent non-zero TF-IDF feature dimensions kept before Spark PCA.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partitions", type=int, default=40)
    parser.add_argument("--log-level", default="WARN")
    args = parser.parse_args()

    os.makedirs(args.output_local, exist_ok=True)

    spark = SparkSession.builder.appName("OpsTextSparkPCAExport").getOrCreate()
    spark.sparkContext.setLogLevel(args.log_level)
    if args.partitions > 0:
        spark.conf.set("spark.sql.shuffle.partitions", str(args.partitions))

    log("reading labels and cluster summary")
    clusters_path = args.clusters.rstrip("/")
    labels = spark.read.json(clusters_path + "/labels").select(
        F.col("question_id").cast("string").alias("question_id"),
        F.col("cluster_id").cast("string").alias("cluster_id"),
    )
    summary = (
        spark.read.json(clusters_path + "/cluster_summary")
        .select(
            F.col("cluster_id").cast("string").alias("cluster_id"),
            F.col("cluster_size").cast("long").alias("cluster_size"),
            F.col("representative_title"),
            F.col("member_question_ids"),
        )
        .withColumn("error_code", first_error_code(F.col("representative_title")))
    )

    duplicate_ids = (
        summary.filter(F.col("cluster_size") > 1)
        .select(F.explode("member_question_ids").alias("question_id"))
        .select(F.col("question_id").cast("string").alias("question_id"))
        .distinct()
    )
    log("selecting duplicate members and singleton sample")
    duplicate_count = duplicate_ids.count()
    remaining = max(args.max_points - duplicate_count, 0)

    if remaining > 0:
        singleton_sample = (
            labels.select("question_id")
            .join(duplicate_ids, "question_id", "left_anti")
            .orderBy(F.rand(args.seed))
            .limit(remaining)
        )
        selected_ids = duplicate_ids.unionByName(singleton_sample).distinct()
    else:
        selected_ids = duplicate_ids.orderBy(F.rand(args.seed)).limit(args.max_points)

    log("reading TF-IDF vectors")
    vectors = spark.read.parquet(args.vectors).select(
        F.col("question_id").cast("string").alias("question_id"),
        F.col("title_clean").alias("title"),
        F.col("features"),
    )
    cluster_meta = summary.select("cluster_id", "cluster_size", "error_code")
    selected = (
        vectors.join(selected_ids, "question_id")
        .join(labels, "question_id", "left")
        .join(cluster_meta, "cluster_id", "left")
        .withColumn("title", F.coalesce(F.col("title"), F.lit("")))
        .withColumn("cluster_id", F.coalesce(F.col("cluster_id"), F.col("question_id")))
        .withColumn("cluster_size", F.coalesce(F.col("cluster_size"), F.lit(1)).cast("long"))
        .withColumn("error_code", F.coalesce(F.col("error_code"), first_error_code(F.col("title"))))
        .select("question_id", "title", "cluster_id", "cluster_size", "error_code", "features")
        .repartition(args.partitions if args.partitions > 0 else 1)
        .cache()
    )
    sampled_points = selected.count()
    log("selected {} points, duplicate members {}, singleton sample {}".format(sampled_points, duplicate_count, remaining))
    if sampled_points < 3:
        raise RuntimeError("Need at least 3 points for PCA, got {}".format(sampled_points))

    log("selecting top {} sparse feature dimensions before PCA".format(args.pca_features))
    top_features = (
        selected.select(F.explode(vector_indices(F.col("features"))).alias("feature_idx"))
        .groupBy("feature_idx")
        .count()
        .orderBy(F.desc("count"), F.col("feature_idx"))
        .limit(args.pca_features)
        .collect()
    )
    selected_feature_indices = [int(row["feature_idx"]) for row in top_features]
    if len(selected_feature_indices) < 3:
        raise RuntimeError("Need at least 3 selected feature dimensions for PCA, got {}".format(len(selected_feature_indices)))
    index_to_position = {feature_idx: pos for pos, feature_idx in enumerate(selected_feature_indices)}
    compact_vector = make_compact_vector_udf(index_to_position, len(selected_feature_indices))

    compact_selected = selected.withColumn("compact_features", compact_vector(F.col("features"))).cache()
    compact_count = compact_selected.count()
    log("built compact {}-dimensional vectors for {} points".format(len(selected_feature_indices), compact_count))

    log("fitting Spark ML PCA")
    pca_model = PCA(k=3, inputCol="compact_features", outputCol="pca_features").fit(compact_selected)
    points = (
        pca_model.transform(compact_selected)
        .withColumn("x", vector_item(F.col("pca_features"), F.lit(0)))
        .withColumn("y", vector_item(F.col("pca_features"), F.lit(1)))
        .withColumn("z", vector_item(F.col("pca_features"), F.lit(2)))
        .select("question_id", "title", "cluster_id", "cluster_size", "error_code", "x", "y", "z")
        .orderBy(F.desc("cluster_size"), F.col("question_id"))
    )
    write_jsonl(os.path.join(args.output_local, "points_3d.jsonl"), points)
    log("wrote points_3d.jsonl")

    metrics = {
        "exported_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "vectors_path": args.vectors,
        "clusters_path": args.clusters,
        "projection_method": "spark_pca",
        "projection_note": "Coordinates are Spark ML PCA 3D projection after keeping frequent non-zero TF-IDF dimensions from sampled v3 results.",
        "sampled_points": int(sampled_points),
        "max_points_requested": int(args.max_points),
        "pca_input_features": int(len(selected_feature_indices)),
    }
    write_json(os.path.join(args.output_local, "pca_metrics.json"), metrics)

    compact_selected.unpersist()
    selected.unpersist()
    print("[export_spark_pca_points] wrote {}".format(args.output_local))
    spark.stop()


if __name__ == "__main__":
    main()
