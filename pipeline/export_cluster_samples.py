#!/usr/bin/env python3
"""Export readable duplicate cluster samples from Spark JSON output."""
import argparse
import json

from pyspark.sql import SparkSession, functions as F


def main():
    parser = argparse.ArgumentParser(description="Export cluster samples as JSONL.")
    parser.add_argument("--input", required=True, help="cluster_summary JSON dir")
    parser.add_argument("--output", required=True, help="single JSONL output path")
    parser.add_argument("--min-size", type=int, default=2)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--log-level", default="WARN")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("OpsTextExportClusterSamples").getOrCreate()
    spark.sparkContext.setLogLevel(args.log_level)
    rows = (
        spark.read.json(args.input)
        .filter(F.col("cluster_size") >= F.lit(args.min_size))
        .orderBy(F.desc("cluster_size"))
        .limit(args.limit)
        .toJSON()
        .collect()
    )
    with open(args.output, "w", encoding="utf-8") as out:
        for row in rows:
            obj = json.loads(row)
            if "sample_titles" in obj:
                obj["sample_titles"] = obj["sample_titles"][:10]
            if "member_question_ids" in obj:
                obj["member_question_ids"] = obj["member_question_ids"][:50]
            out.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print("[export_cluster_samples] wrote {}".format(args.output))
    spark.stop()


if __name__ == "__main__":
    main()
