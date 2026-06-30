from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    from_json,
    col,
    count_distinct,
    sum,
    avg,
    round
)
from pyspark.sql.types import *
from pyspark.ml import PipelineModel

spark = (
    SparkSession.builder
    .appName("Kafka_Consumer")
    .config(
        "spark.jars.packages",
        "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.2"
    )
    .getOrCreate()
)

schema = StructType([
    StructField("customer_id", StringType()),
    StructField("zip_code", IntegerType()),
    StructField("customer_city", StringType()),
    StructField("customer_state", StringType()),
    StructField("order_id", StringType()),
    StructField("order_status", StringType()),
    StructField("order_item_id", IntegerType()),
    StructField("product_id", StringType()),
    StructField("seller_id", StringType()),
    StructField("price", DoubleType()),
    StructField("payment_type", StringType()),
    StructField("payment_value", DoubleType()),
    StructField("review_score", IntegerType()),
    StructField("review_comment_title", StringType()),
    StructField("review_comment_message", StringType()),
    StructField("product_category_name", StringType())
])

model = PipelineModel.load("../ml/models/customer_segmentation")

kafka_df = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", "localhost:9092")
    .option("subscribe", "customer_orders")
    .option("startingOffsets", "latest")
    .load()
)

json_df = (
    kafka_df
    .selectExpr("CAST(value AS STRING) AS json")
    .select(from_json(col("json"), schema).alias("data"))
    .select("data.*")
)

def process_batch(batch_df, batch_id):

    if batch_df.isEmpty():
        return

    customer_features = (
        batch_df
        .groupBy("customer_id")
        .agg(
            count_distinct("order_id").alias("total_orders"),
            round(sum("payment_value"), 2).alias("total_spent"),
            round(avg("payment_value"), 2).alias("average_order_value"),
            round(avg("review_score"), 2).alias("average_review_score")
        )
    )

    predictions = model.transform(customer_features)

    final_prediction = predictions.select(
        "customer_id",
        "total_orders",
        "total_spent",
        "average_order_value",
        "average_review_score",
        "segment"
    )

    final_prediction.show(truncate=False)

    final_prediction.write \
        .mode("append") \
        .parquet("../output/customer_segments")


query = (
    json_df.writeStream
    .foreachBatch(process_batch)
    .option("checkpointLocation", "../checkpoints/customer_predictions")
    .start()
)

query.awaitTermination()