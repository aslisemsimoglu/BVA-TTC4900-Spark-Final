import json
import hashlib

from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw/ttc4900.parquet"
PROCESSED = ROOT / "data/processed"
METRICS = ROOT / "artifacts/metrics"
CONFIG = ROOT / "configs/dataset.json"


def distribution(frame):
    return {
        str(row["label"]): row["count"]
        for row in frame.groupBy("label").count().orderBy("label").collect()
    }


def export_jsonl(frame, path):
    digest = hashlib.sha256()

    with path.open("wb") as stream:
        for row in frame.orderBy("document_id").toLocalIterator():
            line = (
                json.dumps(
                    row.asDict(),
                    ensure_ascii=False,
                    sort_keys=True
                ) + "\n"
            ).encode("utf-8")

            stream.write(line)
            digest.update(line)

    return digest.hexdigest()


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8-sig"))

    seed = config["seed"]
    ratio = config["test_ratio"]

    spark = (
        SparkSession.builder
        .appName("TTC4900-Distributed-Data-Preparation")
        .master("local[4]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        raw = spark.read.parquet(RAW.as_uri())

        raw.printSchema()

        frame = raw.select(
            F.col("category").cast("int").alias("label"),
            F.col("text").cast("string").alias("text")
        ).cache()

        initial_records = frame.count()

        if initial_records != config["expected_records"]:
            raise ValueError("Unexpected dataset size.")

        raw_counts = distribution(frame)

        expected_counts = {
            str(i): config["expected_records_per_class"]
            for i in range(config["expected_classes"])
        }

        if raw_counts != expected_counts:
            raise ValueError("Unexpected class distribution.")

        normalized = frame.withColumn(
            "text",
            F.trim(
                F.regexp_replace(
                    F.lower(
                        F.translate("text", "Iİ", "ıi")
                    ),
                    r"(?U)\s+",
                    " "
                )
            )
        )

        valid = normalized.filter(
            F.col("text").isNotNull()
            & (F.length("text") > 0)
            & F.col("label").between(0, 6)
        ).withColumn(
            "document_id",
            F.sha2("text", 256)
        ).cache()

        valid_count = valid.count()

        groups = valid.groupBy("document_id").agg(
            F.countDistinct("label").alias("label_count")
        )

        conflicts = groups.filter(
            F.col("label_count") > 1
        ).select("document_id").cache()

        conflict_groups = conflicts.count()

        conflict_rows = valid.join(
            conflicts, "document_id", "inner"
        ).count()

        consistent = valid.join(
            conflicts, "document_id", "left_anti"
        ).cache()

        consistent_count = consistent.count()

        clean = consistent.dropDuplicates(
            ["document_id"]
        ).cache()

        clean_count = clean.count()

        duplicate_rows = consistent_count - clean_count

        class_window = Window.partitionBy("label")

        ranking_window = Window.partitionBy("label").orderBy(
            F.sha2(
                F.concat_ws(
                    ":",
                    F.col("document_id"),
                    F.lit(str(seed))
                ),
                256
            ),
            F.col("document_id")
        )

        ranked = (
            clean
            .withColumn(
                "class_size",
                F.count("*").over(class_window)
            )
            .withColumn(
                "rank",
                F.row_number().over(ranking_window)
            )
            .withColumn(
                "test_size",
                F.round(F.col("class_size") * ratio).cast("int")
            )
        )

        test = ranked.filter(
            F.col("rank") <= F.col("test_size")
        ).select(
            "document_id", "label", "text"
        ).cache()

        train = ranked.filter(
            F.col("rank") > F.col("test_size")
        ).withColumn(
            "fold",
            F.pmod(
                F.col("rank") - F.col("test_size") - 1,
                F.lit(config["cross_validation_folds"])
            ).cast("int")
        ).select(
            "document_id", "label", "text", "fold"
        ).cache()

        train_count = train.count()
        test_count = test.count()

        overlap = train.join(
            test.select("document_id"),
            "document_id",
            "inner"
        ).count()

        assert train_count + test_count == clean_count
        assert overlap == 0

        PROCESSED.mkdir(parents=True, exist_ok=True)
        METRICS.mkdir(parents=True, exist_ok=True)

        train_hash = export_jsonl(
            train, PROCESSED / "train.jsonl"
        )

        test_hash = export_jsonl(
            test, PROCESSED / "test.jsonl"
        )

        word_statistics = (
            clean.withColumn(
                "word_count",
                F.size(F.split("text", r"(?U)\s+"))
            )
            .select("word_count")
            .summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max")
            .collect()
        )

        report = {
            "dataset_id": config["dataset_id"],
            "revision": config["revision"],
            "source_sha256": config["sha256"],
            "seed": seed,
            "spark_version": spark.version,
            "spark_master": spark.sparkContext.master,
            "initial_records": initial_records,
            "valid_records": valid_count,
            "invalid_records": initial_records - valid_count,
            "conflicting_text_groups": conflict_groups,
            "conflicting_rows_removed": conflict_rows,
            "duplicate_rows_removed": duplicate_rows,
            "clean_records": clean_count,
            "train_records": train_count,
            "test_records": test_count,
            "train_test_overlap": overlap,
            "label_mapping": config["labels"],
            "raw_distribution": raw_counts,
            "clean_distribution": distribution(clean),
            "train_distribution": distribution(train),
            "test_distribution": distribution(test),
            "cross_validation_folds": config["cross_validation_folds"],
            "word_count_statistics": {
                row["summary"]: row["word_count"]
                for row in word_statistics
            },
            "train_sha256": train_hash,
            "test_sha256": test_hash
        }

        output = METRICS / "dataset_manifest.json"

        output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        print(json.dumps(report, indent=2, ensure_ascii=False))
        print("DISTRIBUTED_DATA_PREPARATION_OK")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
