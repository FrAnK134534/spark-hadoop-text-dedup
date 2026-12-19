#!/usr/bin/env python3
"""Export lightweight frontend data from Spark/Hadoop dedup results.

This script runs on the cluster master with spark-submit. It reads the v3 HDFS
outputs, samples a bounded set of rows for PCA visualization, and writes local
JSON/JSONL files that can be copied to a laptop for Streamlit presentation.
"""
import argparse
import json
import os
from datetime import datetime

from pyspark.ml.feature import PCA
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, StringType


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
    parser = argparse.ArgumentParser(description="Export local frontend data for the Spark dedup demo.")
    parser.add_argument("--vectors", required=True, help="HDFS Parquet TF-IDF vectors path.")
    parser.add_argument("--clusters", required=True, help="HDFS clusters base path.")
    parser.add_argument("--edges", required=True, help="HDFS Parquet LSH edges path.")
    parser.add_argument("--output-local", required=True, help="Local directory on master for exported JSON/JSONL.")
    parser.add_argument("--max-points", type=int, default=12000, help="Maximum rows for PCA 3D visualization.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="WARN")
    args = parser.parse_args()

    os.makedirs(args.output_local, exist_ok=True)

    spark = SparkSession.builder.appName("OpsTextFrontendExport").getOrCreate()
    spark.sparkContext.setLogLevel(args.log_level)

    vectors = spark.read.parquet(args.vectors).select(
        F.col("question_id").cast("string").alias("question_id"),
        F.col("title_clean"),
        F.col("features"),
    )
    labels = spark.read.json(args.clusters.rstrip("/") + "/labels").select(
        F.col("question_id").cast("string").alias("question_id"),
        F.col("cluster_id").cast("string").alias("cluster_id"),
        F.col("title_clean").alias("label_title"),
    )
    edges = spark.read.parquet(args.edges).select(
        F.col("src").cast("string").alias("src"),
        F.col("dst").cast("string").alias("dst"),
        F.col("src_title"),
        F.col("dst_title"),
        F.col("distance").cast("double").alias("distance"),
        F.col("similarity").cast("double").alias("similarity"),
    )

    summary_raw = spark.read.json(args.clusters.rstrip("/") + "/cluster_summary")
    summary = (
        summary_raw.select(
            F.col("cluster_id").cast("string").alias("cluster_id"),
            F.col("cluster_size").cast("long").alias("cluster_size"),
            F.col("representative_question_id").cast("string").alias("representative_question_id"),
            F.col("representative_title"),
            F.col("member_question_ids"),
            F.col("sample_titles"),
        )
        .withColumn("error_code", first_error_code(F.col("representative_title")))
        .orderBy(F.desc("cluster_size"), F.col("cluster_id"))
    )

    total_questions = labels.count()
    edge_count = edges.count()
    summary_count = summary.count()
    non_singleton = summary.filter(F.col("cluster_size") > 1)
    non_singleton_clusters = non_singleton.count()
    duplicate_questions = non_singleton.agg(F.coalesce(F.sum("cluster_size"), F.lit(0)).alias("n")).first()["n"]
    max_cluster_size = summary.agg(F.coalesce(F.max("cluster_size"), F.lit(0)).alias("m")).first()["m"]

    write_jsonl(os.path.join(args.output_local, "cluster_summary_all.jsonl"), summary)
    write_jsonl(os.path.join(args.output_local, "cluster_samples.jsonl"), non_singleton.limit(100))
    write_jsonl(
        os.path.join(args.output_local, "edges.jsonl"),
        edges.orderBy(F.desc("similarity"), F.col("src"), F.col("dst")),
    )

    duplicate_ids = non_singleton.select(F.explode("member_question_ids").cast("string").alias("question_id")).distinct()
    duplicate_id_count = duplicate_ids.count()
    remaining = max(args.max_points - duplicate_id_count, 0)
    all_ids = labels.select("question_id").distinct()

    if remaining > 0:
        singleton_sample = (
            all_ids.join(duplicate_ids, "question_id", "left_anti")
            .orderBy(F.rand(args.seed))
            .limit(remaining)
        )
        selected_ids = duplicate_ids.unionByName(singleton_sample).distinct()
    else:
        selected_ids = duplicate_ids.orderBy(F.rand(args.seed)).limit(args.max_points)

    selected = (
        vectors.join(selected_ids, "question_id")
        .join(labels.select("question_id", "cluster_id"), "question_id", "left")
        .join(summary.select("cluster_id", "cluster_size", "error_code"), "cluster_id", "left")
        .withColumn("title", F.coalesce(F.col("title_clean"), F.lit("")))
        .withColumn("cluster_size", F.coalesce(F.col("cluster_size"), F.lit(1)).cast("long"))
        .withColumn("error_code", F.coalesce(F.col("error_code"), first_error_code(F.col("title"))))
        .select("question_id", "title", "cluster_id", "cluster_size", "error_code", "features")
        .cache()
    )
    sampled_points = selected.count()

    if sampled_points >= 3:
        pca_model = PCA(k=3, inputCol="features", outputCol="pca_features").fit(selected)
        points = (
            pca_model.transform(selected)
            .withColumn("x", vector_item(F.col("pca_features"), F.lit(0)))
            .withColumn("y", vector_item(F.col("pca_features"), F.lit(1)))
            .withColumn("z", vector_item(F.col("pca_features"), F.lit(2)))
            .select("question_id", "title", "cluster_id", "cluster_size", "error_code", "x", "y", "z")
            .orderBy(F.desc("cluster_size"), F.col("question_id"))
        )
    else:
        points = selected.withColumn("x", F.lit(0.0)).withColumn("y", F.lit(0.0)).withColumn("z", F.lit(0.0)).select(
            "question_id", "title", "cluster_id", "cluster_size", "error_code", "x", "y", "z"
        )
    write_jsonl(os.path.join(args.output_local, "points_3d.jsonl"), points)

    metrics = {
        "exported_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "vectors_path": args.vectors,
        "clusters_path": args.clusters,
        "edges_path": args.edges,
        "total_questions": int(total_questions),
        "edge_count": int(edge_count),
        "summary_count": int(summary_count),
        "non_singleton_clusters": int(non_singleton_clusters),
        "duplicate_questions": int(duplicate_questions or 0),
        "max_cluster_size": int(max_cluster_size or 0),
        "sampled_points": int(sampled_points),
        "max_points_requested": int(args.max_points),
    }
    write_json(os.path.join(args.output_local, "metrics.json"), metrics)

    selected.unpersist()
    print("[export_frontend_data] wrote {}".format(args.output_local))
    spark.stop()


if __name__ == "__main__":
    main()
