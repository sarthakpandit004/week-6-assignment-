"""
Spark Assignment - Week 2
Celebal Technologies Summer Internship 2025
Topics: Architecture, Lazy Evaluation, Transformations, File Formats, Optimization
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    DoubleType, DateType, LongType
)


# ─────────────────────────────────────────────
# 1. SparkSession — Entry point to Spark
# ─────────────────────────────────────────────
spark = (
    SparkSession.builder
    .appName("Celebal_Spark_Assignment")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("=" * 65)
print("  SPARK ASSIGNMENT — Celebal Technologies Internship 2025")
print("=" * 65)
print(f"\n  Spark Version : {spark.version}")
print(f"  App Name      : {spark.sparkContext.appName}")
print(f"  Master        : {spark.sparkContext.master}")


# ─────────────────────────────────────────────
# SECTION 1 — Spark Architecture Overview
# ─────────────────────────────────────────────
print("\n" + "─" * 65)
print("  SECTION 1 | Spark Architecture")
print("─" * 65)

architecture_info = """
  DRIVER PROGRAM
  ──────────────
  • Runs the main() function and hosts the SparkContext.
  • Converts user code into a DAG of stages and tasks.
  • Coordinates with the Cluster Manager to allocate resources.
  • Collects results from Executors.

  CLUSTER MANAGER
  ───────────────
  • Manages cluster resources (Standalone / YARN / Kubernetes / Mesos).
  • In local[*] mode the Driver itself acts as the Cluster Manager.
  • Launches and monitors Executor processes.

  EXECUTORS
  ─────────
  • JVM processes that run on worker nodes.
  • Execute tasks assigned by the Driver.
  • Store data in memory/disk for caching.
  • Report status back to the Driver.

  EXECUTION MODES
  ───────────────
  • local[*]   — Single machine, all cores (used here / dev/testing).
  • client     — Driver runs on the submitting machine; Executors on cluster.
  • cluster    — Driver runs inside the cluster (production workloads).
"""
print(architecture_info)


# ─────────────────────────────────────────────
# SECTION 2 — Lazy Evaluation & DAG
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 2 | Lazy Evaluation & DAG (Lineage Graph)")
print("─" * 65)

print("""
  Transformations are LAZY — Spark records the lineage but does NOT
  execute until an Action (show, count, write, collect) is triggered.

  Example lineage:
    Read CSV  →  Filter  →  Select  →  GroupBy  →  Action (show)
    [Stage 0]                          [Stage 1 — Shuffle boundary]

  Benefits:
    ✔ Spark can fuse multiple narrow transformations into one stage.
    ✔ Enables predicate pushdown (filter early, read less data).
    ✔ Catalyst optimizer rewrites the plan for efficiency.
    ✔ No redundant passes over data.
""")


# ─────────────────────────────────────────────
# SECTION 3 — Schema Definition & CSV Read
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 3 | Reading CSV with Explicit Schema")
print("─" * 65)

employee_schema = StructType([
    StructField("emp_id",            IntegerType(), nullable=False),
    StructField("name",              StringType(),  nullable=False),
    StructField("department",        StringType(),  nullable=True),
    StructField("salary",            IntegerType(), nullable=True),
    StructField("age",               IntegerType(), nullable=True),
    StructField("city",              StringType(),  nullable=True),
    StructField("joining_date",      StringType(),  nullable=True),
    StructField("performance_score", IntegerType(), nullable=True),
])

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE, "data")
OUTPUT_DIR = os.path.join(BASE, "output")

df_employees = (
    spark.read
    .option("header", "true")
    .option("mode", "DROPMALFORMED")
    .schema(employee_schema)
    .csv(os.path.join(DATA_DIR, "employees.csv"))
)

print("\n  Employee Schema (defined explicitly — avoids full scan for inference):")
df_employees.printSchema()

print("  Raw data preview (first 5 rows):")
df_employees.show(5, truncate=False)
print(f"  Total Records : {df_employees.count()}")


# ─────────────────────────────────────────────
# SECTION 4 — Selecting & Filtering Columns
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 4 | Column Selection & Row Filtering")
print("─" * 65)

# Select specific columns
df_selected = df_employees.select("emp_id", "name", "department", "salary", "city")

print("\n  Selected columns — emp_id, name, department, salary, city:")
df_selected.show(5, truncate=False)

# Filter: Engineering department with salary > 100,000
df_high_eng = (
    df_employees
    .filter(
        (F.col("department") == "Engineering") &
        (F.col("salary") > 100000)
    )
)

print("  Engineering employees with salary > ₹1,00,000:")
df_high_eng.select("name", "department", "salary", "city").show(truncate=False)
print(f"  Count: {df_high_eng.count()}")

# Filter using SQL-style string expression
df_senior = df_employees.filter("age >= 33 AND performance_score >= 85")
print("  Senior high-performers (age ≥ 33 and score ≥ 85):")
df_senior.select("name", "age", "department", "performance_score").show(truncate=False)


# ─────────────────────────────────────────────
# SECTION 5 — DataFrame Transformations
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 5 | DataFrame Transformations")
print("─" * 65)

# 5a — Rename columns
df_renamed = (
    df_employees
    .withColumnRenamed("emp_id",            "employee_id")
    .withColumnRenamed("name",              "full_name")
    .withColumnRenamed("performance_score", "perf_score")
)

print("\n  Renamed columns (emp_id → employee_id, name → full_name):")
df_renamed.select("employee_id", "full_name", "department", "perf_score").show(5, truncate=False)

# 5b — Cast data types
df_casted = df_employees.withColumn("salary", F.col("salary").cast(DoubleType()))
print("  Salary casted to DoubleType:")
df_casted.select("name", "salary").printSchema()

# 5c — Add derived columns
df_enriched = (
    df_employees
    .withColumn("salary_monthly",   (F.col("salary") / 12).cast(DoubleType()))
    .withColumn("salary_band",
        F.when(F.col("salary") < 70000,  "Band-A")
         .when(F.col("salary") < 100000, "Band-B")
         .when(F.col("salary") < 120000, "Band-C")
         .otherwise("Band-D")
    )
    .withColumn("is_senior",   F.col("age") >= 33)
    .withColumn("joining_year", F.year(F.to_date(F.col("joining_date"), "yyyy-MM-dd")))
)

print("  Enriched DataFrame with derived columns:")
df_enriched.select(
    "name", "salary", "salary_monthly", "salary_band", "is_senior", "joining_year"
).show(8, truncate=False)


# ─────────────────────────────────────────────
# SECTION 6 — Aggregations & GroupBy
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 6 | Aggregations (Wide Transformation — causes Shuffle)")
print("─" * 65)

print("""
  GroupBy is a WIDE transformation — data from all partitions must be
  shuffled across the network so records with the same key land on the
  same executor. This is the most expensive operation in Spark.

  Optimization tips:
    • Filter BEFORE groupBy to reduce shuffle volume.
    • Use reduceByKey instead of groupByKey on RDDs.
    • Enable AQE (spark.sql.adaptive.enabled=true) to auto-tune partitions.
""")

df_dept_stats = (
    df_employees
    .groupBy("department")
    .agg(
        F.count("emp_id").alias("headcount"),
        F.round(F.avg("salary"), 2).alias("avg_salary"),
        F.max("salary").alias("max_salary"),
        F.min("salary").alias("min_salary"),
        F.round(F.avg("performance_score"), 2).alias("avg_performance"),
        F.round(F.avg("age"), 1).alias("avg_age")
    )
    .orderBy("avg_salary", ascending=False)
)

print("  Department-level statistics:")
df_dept_stats.show(truncate=False)

# City-wise headcount
df_city_count = (
    df_employees
    .groupBy("city")
    .agg(F.count("emp_id").alias("employees"))
    .orderBy("employees", ascending=False)
)

print("  Employees per city:")
df_city_count.show(truncate=False)


# ─────────────────────────────────────────────
# SECTION 7 — Handling Null Values
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 7 | Null Handling")
print("─" * 65)

# Introduce nulls artificially for demonstration
from pyspark.sql.functions import when, lit

df_with_nulls = df_employees.withColumn(
    "salary",
    when(F.col("emp_id") % 7 == 0, None).otherwise(F.col("salary"))
).withColumn(
    "city",
    when(F.col("emp_id") % 9 == 0, None).otherwise(F.col("city"))
)

print("\n  Null counts per column:")
null_counts = df_with_nulls.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in df_with_nulls.columns
])
null_counts.show()

# Strategy 1: Drop rows with any null
df_dropped = df_with_nulls.dropna(subset=["salary", "city"])
print(f"  Rows after dropna (salary, city): {df_dropped.count()} / {df_with_nulls.count()}")

# Strategy 2: Fill nulls with defaults
df_filled = df_with_nulls.fillna({
    "salary": int(df_employees.agg(F.avg("salary")).collect()[0][0]),
    "city":   "Unknown"
})

print("  Filled null salary with mean, null city with 'Unknown':")
df_filled.filter(F.col("emp_id").isin(7, 14, 21, 9, 18)).select(
    "emp_id", "name", "salary", "city"
).show(truncate=False)


# ─────────────────────────────────────────────
# SECTION 8 — File Formats: CSV vs Parquet
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 8 | File Formats — CSV vs Parquet")
print("─" * 65)

print("""
  CSV
  ───
  • Row-based, plain text — human-readable.
  • No schema embedded — types must be inferred or supplied.
  • No compression by default — large on disk.
  • Full scan required even when reading a few columns.

  PARQUET
  ───────
  • Columnar storage — reads only required columns (huge I/O saving).
  • Schema embedded — no inference cost on read.
  • Built-in Snappy/GZIP compression — 3-10× smaller than CSV.
  • Supports predicate pushdown — filters applied at file level.
  • Best choice for analytical / OLAP workloads.
""")

parquet_path = os.path.join(OUTPUT_DIR, "employees_parquet")
csv_path     = os.path.join(OUTPUT_DIR, "employees_csv")

# Write Parquet
df_enriched.write.mode("overwrite").parquet(parquet_path)

# Write CSV
df_enriched.write.mode("overwrite").option("header", "true").csv(csv_path)

# Read back and compare sizes
import subprocess

def dir_size_kb(path):
    result = subprocess.run(["du", "-sk", path], capture_output=True, text=True)
    return int(result.stdout.split()[0]) if result.returncode == 0 else 0

csv_size     = dir_size_kb(csv_path)
parquet_size = dir_size_kb(parquet_path)

print(f"  Output sizes on disk:")
print(f"    CSV     : {csv_size} KB")
print(f"    Parquet : {parquet_size} KB")
if parquet_size > 0:
    print(f"    Parquet is ~{max(1, csv_size // parquet_size)}× more compact than CSV.")


# ─────────────────────────────────────────────
# SECTION 9 — Reading Parquet & Predicate Pushdown
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 9 | Reading Parquet with Predicate Pushdown")
print("─" * 65)

df_parquet = spark.read.parquet(parquet_path)

print("\n  Schema read from Parquet (no schema definition needed):")
df_parquet.printSchema()

# Predicate pushdown — Spark pushes filter into the file scan
df_parquet_filtered = (
    df_parquet
    .filter(F.col("department") == "Engineering")
    .select("name", "department", "salary", "salary_band", "joining_year")
)

print("  Engineering employees read from Parquet (predicate pushed down to scan):")
df_parquet_filtered.show(truncate=False)

# Show query plan to confirm pushdown
print("  Explain Plan (confirms PushedFilters):")
df_parquet_filtered.explain(mode="simple")


# ─────────────────────────────────────────────
# SECTION 10 — Joins (Shuffle Join)
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 10 | Joins & Broadcast Hint")
print("─" * 65)

df_dept = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(os.path.join(DATA_DIR, "departments.csv"))
)

print("\n  Departments table:")
df_dept.show(truncate=False)

# Broadcast the small departments table to avoid shuffle
df_joined = (
    df_employees
    .join(F.broadcast(df_dept),
          df_employees["department"] == df_dept["dept_name"],
          how="left")
    .select(
        "emp_id", "name",
        df_employees["department"],
        "salary", "budget", "dept_head"
    )
)

print("  Employees joined with Department info (broadcast join — no shuffle):")
df_joined.show(10, truncate=False)

print("""
  BROADCAST JOIN vs SORT-MERGE JOIN
  ──────────────────────────────────
  Broadcast Join  : Small table replicated to all Executors — zero shuffle.
                    Use when one side is < spark.sql.autoBroadcastJoinThreshold.
  Sort-Merge Join : Both sides sorted and merged — used for large tables.
                    Triggers a shuffle (expensive but necessary).
""")


# ─────────────────────────────────────────────
# SECTION 11 — Full Pipeline
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 11 | End-to-End Data Pipeline")
print("─" * 65)

print("""
  Pipeline:
    Read CSV  →  Clean Nulls  →  Enrich Columns
    →  Filter Active Bands  →  Join Dept  →  Aggregate  →  Write Parquet
""")

pipeline_output = os.path.join(OUTPUT_DIR, "pipeline_output")

(
    # Step 1: Read
    spark.read
    .option("header", "true")
    .schema(employee_schema)
    .csv(os.path.join(DATA_DIR, "employees.csv"))

    # Step 2: Drop nulls on key columns
    .dropna(subset=["emp_id", "salary", "department"])

    # Step 3: Enrich
    .withColumn("salary_band",
        F.when(F.col("salary") < 70000,  "Band-A")
         .when(F.col("salary") < 100000, "Band-B")
         .when(F.col("salary") < 120000, "Band-C")
         .otherwise("Band-D"))
    .withColumn("joining_year",
        F.year(F.to_date(F.col("joining_date"), "yyyy-MM-dd")))
    .withColumn("salary_monthly",
        F.round(F.col("salary") / 12, 2))

    # Step 4: Filter — remove low performers
    .filter(F.col("performance_score") >= 75)

    # Step 5: Select final columns
    .select("emp_id", "name", "department", "city",
            "salary", "salary_monthly", "salary_band",
            "age", "joining_year", "performance_score")

    # Step 6: Write Parquet (partitioned by department for faster reads)
    .write
    .mode("overwrite")
    .partitionBy("department")
    .parquet(pipeline_output)
)

print("  Pipeline complete. Reading back partitioned output:")
df_pipeline_result = spark.read.parquet(pipeline_output)
df_pipeline_result.show(10, truncate=False)
print(f"  Final record count: {df_pipeline_result.count()}")

# Partition structure
print("\n  Partitioned directory structure:")
for root, dirs, files in os.walk(pipeline_output):
    level = root.replace(pipeline_output, "").count(os.sep)
    indent = "    " + "  " * level
    folder = os.path.basename(root)
    if level < 3:
        print(f"{indent}{folder}/")


# ─────────────────────────────────────────────
# SECTION 12 — Best Practices Summary
# ─────────────────────────────────────────────
print("─" * 65)
print("  SECTION 12 | Best Practices for Large-Scale Spark Jobs")
print("─" * 65)

print("""
  ❌ AVOID collect() on large DataFrames
     ─────────────────────────────────────
     collect() pulls ALL data into Driver memory — causes OOM on big datasets.
     Use show(n) for preview, write() to persist results.

  ✔  USE show(n) / take(n) for sampling
     ──────────────────────────────────────
     show() is an action but fetches only n rows — safe for inspection.

  ✔  DEFINE schema explicitly
     ─────────────────────────
     inferSchema=True triggers an extra full scan — avoid in production.

  ✔  PREFER Parquet over CSV
     ─────────────────────────
     Columnar format + compression + predicate pushdown = massive I/O savings.

  ✔  PARTITION output by high-cardinality filter columns
     ────────────────────────────────────────────────────
     partitionBy("department") lets downstream jobs scan only relevant folders.

  ✔  BROADCAST small tables in joins
     ──────────────────────────────────
     Eliminates shuffle for the small side — major performance gain.

  ✔  FILTER early (predicate pushdown)
     ────────────────────────────────────
     Push filters before joins/aggregations to minimise data in flight.

  ✔  SET shuffle partitions appropriately
     ──────────────────────────────────────
     Default 200 is too high for small data; tune via
     spark.sql.shuffle.partitions based on data volume.

  ✔  ENABLE Adaptive Query Execution (AQE)
     ─────────────────────────────────────────
     spark.sql.adaptive.enabled=true lets Spark re-plan at runtime
     based on actual partition statistics.
""")


# ─────────────────────────────────────────────
# Done
# ─────────────────────────────────────────────
print("=" * 65)
print("  All sections complete.")
print("  Outputs saved in:", OUTPUT_DIR)
print("=" * 65)

spark.stop()
