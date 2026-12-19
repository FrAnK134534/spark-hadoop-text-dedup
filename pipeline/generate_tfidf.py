#!/usr/bin/env python3
"""Generate distributed TF-IDF vectors for StackOverflow questions."""
import argparse

from pyspark.ml import Pipeline
from pyspark.ml.feature import HashingTF, IDF, Normalizer, RegexTokenizer, StopWordsRemover
from pyspark.sql import SparkSession, functions as F


def main():
    parser = argparse.ArgumentParser(description="Generate TF-IDF vectors with Spark ML.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-features", type=int, default=1 << 18)
    parser.add_argument("--min-token-length", type=int, default=2)
    parser.add_argument("--partitions", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-level", default="WARN")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("OpsTextGenerateTFIDF").getOrCreate()
    spark.sparkContext.setLogLevel(args.log_level)

    df = spark.read.json(args.input)
    if args.limit:
        df = df.limit(args.limit)
    df = (
        df.select(
            F.col("question_id").cast("string"),
            F.coalesce(F.col("title_clean"), F.lit("")).alias("title_clean"),
            F.coalesce(F.col("text"), F.lit("")).alias("text"),
        )
        .filter(F.length("text") > 0)
        .repartition(args.partitions)
    )

    tokenizer = RegexTokenizer(
        inputCol="text",
        outputCol="tokens",
        pattern="\\W+",
        minTokenLength=args.min_token_length,
        toLowercase=True,
    )
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
    hashing = HashingTF(inputCol="filtered_tokens", outputCol="tf", numFeatures=args.num_features, binary=False)
    idf = IDF(inputCol="tf", outputCol="tfidf", minDocFreq=2)
    normalizer = Normalizer(inputCol="tfidf", outputCol="features", p=2.0)
    pipeline = Pipeline(stages=[tokenizer, remover, hashing, idf, normalizer])

    result = pipeline.fit(df).transform(df).select("question_id", "title_clean", "text", "features")
    result.write.mode("overwrite").parquet(args.output)
    print("[generate_tfidf] wrote {}".format(args.output))
    spark.stop()


if __name__ == "__main__":
    main()
