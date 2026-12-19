#!/usr/bin/env python3
"""Pure Spark connected components by iterative minimum-label propagation."""
import argparse

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F


def main():
    parser = argparse.ArgumentParser(description="Cluster duplicate-question graph with Spark DataFrames.")
    parser.add_argument("--vectors", required=True, help="Parquet vectors path, used to include isolated nodes.")
    parser.add_argument("--edges", required=True, help="Parquet edges path with src/dst/similarity.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--checkpoint-dir", default="hdfs://master:9000/tmp/spark_dedup_cc_checkpoint")
    parser.add_argument("--partitions", type=int, default=80)
    parser.add_argument("--log-level", default="WARN")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("OpsTextConnectedComponents").getOrCreate()
    spark.sparkContext.setLogLevel(args.log_level)
    spark.sparkContext.setCheckpointDir(args.checkpoint_dir)
    if args.partitions > 0:
        spark.conf.set("spark.sql.shuffle.partitions", str(args.partitions))

    storage = StorageLevel.MEMORY_AND_DISK

    vertices = spark.read.parquet(args.vectors).select(
        F.col("question_id").cast("string").alias("id"),
        F.col("title_clean"),
    ).dropDuplicates(["id"])
    if args.partitions > 0:
        vertices = vertices.repartition(args.partitions, "id")
    vertices = vertices.persist(storage)

    raw_edges = spark.read.parquet(args.edges).select(
        F.col("src").cast("string").alias("src"),
        F.col("dst").cast("string").alias("dst"),
        F.col("similarity"),
    ).dropna(subset=["src", "dst"]).filter(F.col("src") != F.col("dst"))
    if args.partitions > 0:
        raw_edges = raw_edges.repartition(args.partitions, "src")
    raw_edges = raw_edges.persist(storage)

    edges = raw_edges.select("src", "dst").unionByName(
        raw_edges.select(F.col("dst").alias("src"), F.col("src").alias("dst"))
    ).dropDuplicates()
    if args.partitions > 0:
        edges = edges.repartition(args.partitions, "src")
    edges = edges.persist(storage)
    edges.count()

    labels = vertices.select(F.col("id"), F.col("id").alias("component"))
    if args.partitions > 0:
        labels = labels.repartition(args.partitions, "id")
    labels = labels.checkpoint(eager=True).persist(storage)

    for iteration in range(args.max_iter):
        propagated = (
            edges.join(labels.select(F.col("id").alias("src"), F.col("component")), "src")
            .select(F.col("dst").alias("id"), F.col("component"))
        )
        candidates = labels.unionByName(propagated)
        next_labels = candidates.groupBy("id").agg(F.min("component").alias("component"))
        if args.partitions > 0:
            next_labels = next_labels.repartition(args.partitions, "id")
        next_labels = next_labels.checkpoint(eager=True).persist(storage)

        changed = labels.alias("a").join(next_labels.alias("b"), "id").filter(
            F.col("a.component") != F.col("b.component")
        ).limit(1).count()
        labels.unpersist()
        labels = next_labels
        print("[connected_components] iteration={} changed={}".format(iteration + 1, bool(changed)))
        if not changed:
            break

    labels_with_titles = labels.join(vertices, labels.id == vertices.id, "left").select(
        labels.id.alias("question_id"),
        F.col("title_clean"),
        F.col("component").alias("cluster_id"),
    )

    cluster_summary = (
        labels_with_titles.groupBy("cluster_id")
        .agg(
            F.count("*").alias("cluster_size"),
            F.first("question_id").alias("representative_question_id"),
            F.first("title_clean").alias("representative_title"),
            F.collect_list("question_id").alias("member_question_ids"),
            F.collect_list("title_clean").alias("sample_titles"),
        )
        .orderBy(F.desc("cluster_size"))
    )

    base = args.output.rstrip("/")
    labels_with_titles.write.mode("overwrite").json(base + "/labels")
    raw_edges.write.mode("overwrite").json(base + "/edges")
    cluster_summary.write.mode("overwrite").json(base + "/cluster_summary")
    print("[connected_components] wrote {}".format(base))
    vertices.unpersist()
    raw_edges.unpersist()
    edges.unpersist()
    labels.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
