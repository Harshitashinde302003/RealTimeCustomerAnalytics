from pyspark.sql import SparkSession
from pyspark.sql.functions import countDistinct, sum, avg, round
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml import Pipeline

spark = (
    SparkSession.builder
    .appName("Customer_Segmentation")
    .getOrCreate()
)

df = spark.read.parquet("../data/processed/final_customer_analytics")

customer_df = (
    df.groupBy("customer_id")
    .agg(
        countDistinct("order_id").alias("total_orders"),
        round(sum("payment_value"), 2).alias("total_spent"),
        round(avg("payment_value"), 2).alias("average_order_value"),
        round(avg("review_score"), 2).alias("average_review_score")
    )
)

customer_df = customer_df.fillna({
    "total_orders": 0,
    "total_spent": 0.0,
    "average_order_value": 0.0,
    "average_review_score": 0.0
})

assembler = VectorAssembler(
    inputCols=[
        "total_orders",
        "total_spent",
        "average_order_value",
        "average_review_score"
    ],
    outputCol="features",
    handleInvalid="skip" 
)

scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features",
    withMean=True,
    withStd=True
)

kmeans = KMeans(
    featuresCol="scaled_features",
    predictionCol="segment",
    k=3,
    seed=42
)

pipeline = Pipeline(
    stages=[
        assembler,
        scaler,
        kmeans
    ]
)

model = pipeline.fit(customer_df)

predictions = model.transform(customer_df)

predictions.select(
    "customer_id",
    "total_orders",
    "total_spent",
    "average_order_value",
    "average_review_score",
    "segment"
).show(20, False)

evaluator = ClusteringEvaluator(
    featuresCol="scaled_features",
    predictionCol="segment",
    metricName="silhouette"
)

score = evaluator.evaluate(predictions)

print(f"Silhouette Score : {score}")

model.write().overwrite().save(
    "../ml/models/customer_segmentation"
)

predictions.write \
    .mode("overwrite") \
    .parquet("../data/predictions/customer_segments")

input("Press Enter...")