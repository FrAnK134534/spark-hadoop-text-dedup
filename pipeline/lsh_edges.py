#!/usr/bin/env python3
"""Build candidate duplicate edges with Spark BucketedRandomProjectionLSH.

Input vectors are expected to be L2-normalized. For normalized vectors:
cosine_similarity = 1 - squared_euclidean_distance / 2.
"""
import argparse

from pyspark.ml.feature import BucketedRandomProjectionLSH
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.sql.types import DoubleType, LongType


@F.udf(DoubleType())
def squared_distance(left, right):
    if left is None or right is None:
        return None
    return float(left.squared_distance(right))


@F.udf(LongType())
def first_hash_bucket(hash_vec):
    if hash_vec is None:
        return None
    values = hash_vec.toArray() if hasattr(hash_vec, "toArray") else hash_vec
    if len(values) == 0:
        return None
    return int(values[0])


def main():
    parser = argparse.ArgumentParser(description="Generate similar-question edges with Spark LSH.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--distance-threshold", type=float, default=0.75)
    parser.add_argument("--min-similarity", type=float, default=0.72)
    parser.add_argument("--bucket-length", type=float, default=1.4)
    parser.add_argument("--num-hash-tables", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--partitions", type=int, default=80)
    parser.add_argument("--join-mode", choices=("bounded", "spark"), default="bounded")
    parser.add_argument("--max-bucket-size", type=int, default=80)
    parser.add_argument(
        "--bucket-window-size",
        type=int,
        default=2,
        help="Bounded mode only. Compare each row with the next N rows in its ordered LSH bucket.",
    )
    parser.add_argument(
        "--rank-mode",
        choices=("both", "src", "dst", "none"),
        default="both",
        help="Top-k pruning mode. 'both' preserves the original bidirectional pruning; 'src' is lighter.",
    )
    parser.add_argument("--sample-fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="WARN")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("OpsTextLSHEdges").getOrCreate()
    spark.sparkContext.setLogLevel(args.log_level)
    if args.partitions and args.partitions > 0:
        spark.conf.set("spark.sql.shuffle.partitions", str(args.partitions))

    df = spark.read.parquet(args.input).select("question_id", "title_clean", "features")
    if args.sample_fraction:
        df = df.sample(False, args.sample_fraction, seed=args.seed)
    if args.partitions and args.partitions > 0:
        df = df.repartition(args.partitions, "question_id")
    df = df.cache()

    lsh = BucketedRandomProjectionLSH(
        inputCol="features",
        outputCol="hashes",
        bucketLength=args.bucket_length,
        numHashTables=args.num_hash_tables,
    )
    model = lsh.fit(df)

    if args.join_mode == "spark":
        joined = model.approxSimilarityJoin(df, df, args.distance_threshold, distCol="distance")
        pairs = joined.filter(F.col("datasetA.question_id") < F.col("datasetB.question_id")).select(
            F.col("datasetA.question_id").cast("string").alias("src"),
            F.col("datasetB.question_id").cast("string").alias("dst"),
            F.col("datasetA.title_clean").alias("src_title"),
            F.col("datasetB.title_clean").alias("dst_title"),
            F.col("distance"),
        )
        pairs = pairs.withColumn("similarity", F.lit(1.0) - (F.col("distance") * F.col("distance") / F.lit(2.0)))
    else:
        hashed = model.transform(df).select(
            F.col("question_id").cast("string").alias("question_id"),
            "title_clean",
            "features",
            "hashes",
        )
        bucketed = (
            hashed.select("question_id", "title_clean", "features", F.posexplode("hashes").alias("table_id", "hash_vec"))
            .withColumn("bucket", first_hash_bucket(F.col("hash_vec")))
            .dropna(subset=["bucket"])
            .drop("hash_vec")
        )
        if args.partitions and args.partitions > 0:
            bucketed = bucketed.repartition(args.partitions, "table_id", "bucket")

        if args.bucket_window_size and args.bucket_window_size > 0:
            w_bucket = Window.partitionBy("table_id", "bucket").orderBy(
                F.lower(F.col("title_clean")),
                F.xxhash64("question_id"),
            )
            ranked = bucketed.withColumn("bucket_rank", F.row_number().over(w_bucket))
            neighbors = ranked.select(
                F.col("table_id"),
                F.col("bucket"),
                F.col("question_id").alias("src_question_id"),
                F.col("title_clean").alias("src_title_clean"),
                F.col("features").alias("src_features"),
                F.explode(
                    F.sequence(
                        F.col("bucket_rank") + F.lit(1),
                        F.col("bucket_rank") + F.lit(args.bucket_window_size),
                    )
                ).alias("neighbor_rank"),
            )
            right = ranked.select(
                F.col("table_id"),
                F.col("bucket"),
                F.col("bucket_rank").alias("neighbor_rank"),
                F.col("question_id").alias("dst_question_id"),
                F.col("title_clean").alias("dst_title_clean"),
                F.col("features").alias("dst_features"),
            )
            candidate_pairs = (
                neighbors.join(right, ["table_id", "bucket", "neighbor_rank"])
                .select(
                    F.least("src_question_id", "dst_question_id").alias("src"),
                    F.greatest("src_question_id", "dst_question_id").alias("dst"),
                    F.when(F.col("src_question_id") <= F.col("dst_question_id"), F.col("src_title_clean"))
                    .otherwise(F.col("dst_title_clean"))
                    .alias("src_title"),
                    F.when(F.col("src_question_id") <= F.col("dst_question_id"), F.col("dst_title_clean"))
                    .otherwise(F.col("src_title_clean"))
                    .alias("dst_title"),
                    F.when(F.col("src_question_id") <= F.col("dst_question_id"), F.col("src_features"))
                    .otherwise(F.col("dst_features"))
                    .alias("src_features"),
                    F.when(F.col("src_question_id") <= F.col("dst_question_id"), F.col("dst_features"))
                    .otherwise(F.col("src_features"))
                    .alias("dst_features"),
                )
                .filter(F.col("src") != F.col("dst"))
            )
        elif args.max_bucket_size and args.max_bucket_size > 0:
            w_bucket = Window.partitionBy("table_id", "bucket").orderBy(F.xxhash64("question_id"))
            bucketed = (
                bucketed.withColumn("bucket_rank", F.row_number().over(w_bucket))
                .filter(F.col("bucket_rank") <= F.lit(args.max_bucket_size))
                .drop("bucket_rank")
            )
            a = bucketed.alias("a")
            b = bucketed.alias("b")
            candidate_pairs = (
                a.join(b, ["table_id", "bucket"])
                .filter(F.col("a.question_id") < F.col("b.question_id"))
                .select(
                    F.col("a.question_id").alias("src"),
                    F.col("b.question_id").alias("dst"),
                    F.col("a.title_clean").alias("src_title"),
                    F.col("b.title_clean").alias("dst_title"),
                    F.col("a.features").alias("src_features"),
                    F.col("b.features").alias("dst_features"),
                )
            )
        else:
            a = bucketed.alias("a")
            b = bucketed.alias("b")
            candidate_pairs = (
                a.join(b, ["table_id", "bucket"])
                .filter(F.col("a.question_id") < F.col("b.question_id"))
                .select(
                    F.col("a.question_id").alias("src"),
                    F.col("b.question_id").alias("dst"),
                    F.col("a.title_clean").alias("src_title"),
                    F.col("b.title_clean").alias("dst_title"),
                    F.col("a.features").alias("src_features"),
                    F.col("b.features").alias("dst_features"),
                )
            )

        pairs = (
            candidate_pairs
            .select(
                "src",
                "dst",
                "src_title",
                "dst_title",
                squared_distance(F.col("src_features"), F.col("dst_features")).alias("squared_distance"),
            )
            .filter(F.col("squared_distance").isNotNull())
            .filter(F.col("squared_distance") <= F.lit(args.distance_threshold * args.distance_threshold))
            .dropDuplicates(["src", "dst"])
            .withColumn("distance", F.sqrt(F.col("squared_distance")))
            .withColumn("similarity", F.lit(1.0) - (F.col("squared_distance") / F.lit(2.0)))
            .drop("squared_distance")
        )

    pairs = pairs.filter(F.col("similarity") >= F.lit(args.min_similarity))

    if args.top_k and args.top_k > 0 and args.rank_mode != "none":
        if args.rank_mode in ("both", "src"):
            w_src = Window.partitionBy("src").orderBy(F.desc("similarity"))
            pairs = pairs.withColumn("src_rank", F.row_number().over(w_src))
        if args.rank_mode in ("both", "dst"):
            w_dst = Window.partitionBy("dst").orderBy(F.desc("similarity"))
            pairs = pairs.withColumn("dst_rank", F.row_number().over(w_dst))

        if args.rank_mode == "both":
            pairs = pairs.filter((F.col("src_rank") <= args.top_k) | (F.col("dst_rank") <= args.top_k))
        elif args.rank_mode == "src":
            pairs = pairs.filter(F.col("src_rank") <= args.top_k)
        elif args.rank_mode == "dst":
            pairs = pairs.filter(F.col("dst_rank") <= args.top_k)

        drop_cols = [col for col in ("src_rank", "dst_rank") if col in pairs.columns]
        pairs = pairs.drop(*drop_cols)

    if args.partitions and args.partitions > 0:
        pairs = pairs.repartition(args.partitions)

    pairs.write.mode("overwrite").parquet(args.output)
    print("[lsh_edges] wrote {}".format(args.output))
    spark.stop()


if __name__ == "__main__":
    main()
