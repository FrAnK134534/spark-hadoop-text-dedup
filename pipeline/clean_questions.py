#!/usr/bin/env python3
"""Distributed StackOverflow question cleaner.

Reads JSON array / JSONL StackOverflow question data and writes normalized JSON
records for downstream Spark ML stages.
"""
import argparse
import html
import re

from pyspark.sql import SparkSession, functions as F, types as T


TAG_RE = re.compile(r"<[^>]+>")
CODE_RE = re.compile(r"<pre><code.*?>.*?</code></pre>", re.I | re.S)
BR_RE = re.compile(r"<br\s*/?>", re.I)
BLOCK_RE = re.compile(r"</?(p|div|li|ul|ol|blockquote|h[1-6]|tr|td|th)\b[^>]*>", re.I)
WS_RE = re.compile(r"[ \t\r\f\v]+")
NL_RE = re.compile(r"\n{3,}")
ERROR_RE = re.compile(r"\b(ORA-\d{4,5}|PLS-\d{4,5}|SQLSTATE\s+[A-Z0-9]{5})\b", re.I)


def clean_html(value):
    if value is None:
        return ""
    text = str(value)
    errors = sorted(set(m.group(0).upper() for m in ERROR_RE.finditer(text)))
    text = CODE_RE.sub(" [CODE] ", text)
    text = BR_RE.sub("\n", text)
    text = BLOCK_RE.sub("\n", text)
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = WS_RE.sub(" ", text)
    text = NL_RE.sub("\n\n", text).strip()
    if errors:
        text = "{}\n\nError codes: {}".format(text, ", ".join(errors)).strip()
    return text


def pick_best_answer(answers):
    if not answers:
        return ""
    best_score = None
    best_body = ""
    for answer in answers:
        if answer is None:
            continue
        try:
            score = answer["score"] if isinstance(answer, dict) else answer.score
        except Exception:
            score = 0
        try:
            body = answer["body"] if isinstance(answer, dict) else answer.body
        except Exception:
            body = ""
        score = 0 if score is None else score
        if best_score is None or score > best_score:
            best_score = score
            best_body = body or ""
    return clean_html(best_body)


def main():
    parser = argparse.ArgumentParser(description="Clean StackOverflow JSON data with Spark.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-answer-score", type=int, default=None)
    parser.add_argument("--log-level", default="WARN")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("OpsTextCleanQuestions").getOrCreate()
    spark.sparkContext.setLogLevel(args.log_level)

    clean_udf = F.udf(clean_html, T.StringType())
    best_answer_udf = F.udf(pick_best_answer, T.StringType())

    df = spark.read.option("multiLine", "true").json(args.input)
    if "question_id" not in df.columns:
        df = spark.read.json(args.input)

    if "question_id" in df.columns:
        df = df.withColumn("question_id", F.col("question_id").cast("string"))
    elif "id" in df.columns:
        df = df.withColumn("question_id", F.col("id").cast("string"))
    else:
        df = df.withColumn("question_id", F.monotonically_increasing_id().cast("string"))

    df = df.withColumn("title_clean", clean_udf(F.col("title") if "title" in df.columns else F.lit("")))
    df = df.withColumn("body_clean", clean_udf(F.col("body") if "body" in df.columns else F.lit("")))

    if "answers" in df.columns:
        df = df.withColumn("best_answer_clean", best_answer_udf(F.col("answers")))
    elif "best_answer" in df.columns:
        df = df.withColumn("best_answer_clean", clean_udf(F.col("best_answer")))
    else:
        df = df.withColumn("best_answer_clean", F.lit(""))

    if "tags" in df.columns:
        df = df.withColumn("tags_text", F.concat_ws(" ", F.col("tags")))
    else:
        df = df.withColumn("tags_text", F.lit(""))

    if args.min_answer_score is not None and "answers" in df.columns:
        max_score = F.expr(
            "aggregate(answers, cast(null as int), "
            "(acc, x) -> case when acc is null or x.score > acc then x.score else acc end)"
        )
        df = df.withColumn("best_answer_score", max_score).filter(
            F.col("best_answer_score") >= F.lit(args.min_answer_score)
        )

    df = df.withColumn(
        "text",
        F.concat_ws(
            "\n\n",
            F.col("title_clean"),
            F.col("body_clean"),
            F.col("best_answer_clean"),
            F.col("tags_text"),
        ),
    )

    out = df.select("question_id", "title_clean", "body_clean", "best_answer_clean", "tags_text", "text")
    out.write.mode("overwrite").json(args.output)
    print("[clean_questions] wrote {}".format(args.output))
    spark.stop()


if __name__ == "__main__":
    main()
