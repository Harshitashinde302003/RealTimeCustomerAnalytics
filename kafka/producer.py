from pyspark.sql import SparkSession
from kafka import KafkaProducer
import json
import time

spark = (
    SparkSession.builder
    .appName("Kafka_Producer")
    .getOrCreate()
)

df = spark.read.parquet("../data/processed/final_customer_analytics").limit(1000)

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda value: json.dumps(value).encode("utf-8")
)

topic = "customer_orders"

print("Sending records to Kafka...")

for row in df.toLocalIterator():

    message = row.asDict(recursive=True)

    producer.send(topic, value=message)

    print(f"Sent Order : {message['order_id']}")

    time.sleep(0.05)

producer.flush()
producer.close()

print("All records sent successfully.")

input("Press Enter...")