from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import SparkSession

from .utils import DATA_DIR


@dataclass
class DatabaseConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "theta_fcst"
    user: str = "theta"
    password: str = "theta"
    jdbc_jar: str | None = None

    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        return cls(
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", "5432")),
            database=os.getenv("DB_NAME", "theta_fcst"),
            user=os.getenv("DB_USER", "theta"),
            password=os.getenv("DB_PASSWORD", "theta"),
            jdbc_jar=os.getenv("POSTGRES_JDBC_JAR"),
        )

    @property
    def jdbc_url(self) -> str:
        return f"jdbc:postgresql://{self.host}:{self.port}/{self.database}"


@dataclass
class SparkDatabaseLoader:
    config: DatabaseConfig
    app_name: str = "theta-fcst01-synthetic-loader"

    def create_spark(self) -> SparkSession:
        builder = SparkSession.builder.appName(self.app_name).master("local[*]")
        if self.config.jdbc_jar:
            builder = builder.config("spark.jars", self.config.jdbc_jar)
        return builder.getOrCreate()

    def write_csv(self, spark: SparkSession, csv_path: Path, table: str) -> None:
        frame = spark.read.option("header", True).option("inferSchema", True).csv(str(csv_path))
        (
            frame.write.format("jdbc")
            .option("url", self.config.jdbc_url)
            .option("dbtable", table)
            .option("user", self.config.user)
            .option("password", self.config.password)
            .option("driver", "org.postgresql.Driver")
            .mode("overwrite")
            .save()
        )

    def load_synthetic_tables(self, data_dir: Path = DATA_DIR) -> None:
        spark = self.create_spark()
        try:
            self.write_csv(spark, data_dir / "synthetic_events.csv", "synthetic_events")
            self.write_csv(spark, data_dir / "synthetic_features.csv", "synthetic_features")
        finally:
            spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    SparkDatabaseLoader(DatabaseConfig.from_env()).load_synthetic_tables(args.data_dir)
    print("loaded synthetic_events and synthetic_features")


if __name__ == "__main__":
    main()
