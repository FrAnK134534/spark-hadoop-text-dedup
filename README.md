# Distributed Question Deduplication

A Spark and Hadoop pipeline for finding similar Stack Overflow questions with TF-IDF, LSH and connected components.

## Pipeline

1. Normalize question text with `pipeline/clean_questions.py`.
2. Build sparse features with `generate_tfidf.py`.
3. Retrieve candidate pairs with `lsh_edges.py` and group them using `connected_components.py`.
4. Export sample clusters and prepare the visualization data.

## Running on a cluster

The scripts assume Spark, HDFS and a YARN deployment. Set `SPARK_HOME`, `SPARK_YARN_JARS`, `INPUT`, `RUN_BASE` and `LOCAL_RESULT_DIR` for your environment. Point the output variables at a new, disposable run directory. Inspect the field mapping in the cleaning stage before providing a JSON dataset.

```bash
bash bin/run_smoke_pipeline.sh
```

The smoke wrapper defaults to 5,000 records. `bin/run_full_pipeline.sh` runs the full job. Export the resulting clusters with the scripts under `visualization/` before starting the app. Its Python dependencies are listed in `visualization/requirements.txt`. Raw posts and cluster exports are excluded.
