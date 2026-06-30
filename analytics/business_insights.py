from pyspark.sql import SparkSession
from pyspark.sql.functions import count, sum, avg, round

spark = (
    SparkSession.builder
    .appName("Business_Insights")
    .getOrCreate()
)

df = spark.read.parquet("../data/processed/final_customer_analytics")

# Top Selling Products
top_products = (
    df.groupBy("product_id")
    .agg(count("*").alias("total_sales"))
    .orderBy("total_sales", ascending=False)
)

top_products.show(10, truncate=False)

top_products.write \
    .mode("overwrite") \
    .parquet("../data/analytics/top_selling_products")


# Top Product Categories
top_categories = (
    df.groupBy("product_category_name")
    .agg(count("*").alias("total_orders"))
    .orderBy("total_orders", ascending=False)
)

top_categories.show(truncate=False)

top_categories.write \
    .mode("overwrite") \
    .parquet("../data/analytics/top_product_categories")


# Top Cities By Orders
top_cities = (
    df.groupBy("customer_city")
    .agg(count("*").alias("total_orders"))
    .orderBy("total_orders", ascending=False)
)

top_cities.show(10, truncate=False)

top_cities.write \
    .mode("overwrite") \
    .parquet("../data/analytics/top_cities_by_orders")


# Revenue By State
state_revenue = (
    df.groupBy("customer_state")
    .agg(round(sum("payment_value"), 2).alias("revenue"))
    .orderBy("revenue", ascending=False)
)

state_revenue.show(truncate=False)

state_revenue.write \
    .mode("overwrite") \
    .parquet("../data/analytics/state_revenue")


# Most Used Payment Methods
payment_methods = (
    df.groupBy("payment_type")
    .agg(count("*").alias("transactions"))
    .orderBy("transactions", ascending=False)
)

payment_methods.show(truncate=False)

payment_methods.write \
    .mode("overwrite") \
    .parquet("../data/analytics/payment_methods")


# Average Review Score By Category
review_score_category = (
    df.groupBy("product_category_name")
    .agg(round(avg("review_score"), 2).alias("avg_review_score"))
    .orderBy("avg_review_score", ascending=False)
)

review_score_category.show(truncate=False)

review_score_category.write \
    .mode("overwrite") \
    .parquet("../data/analytics/review_score_by_category")


# Top Sellers
top_sellers = (
    df.groupBy("seller_id")
    .agg(count("*").alias("total_sales"))
    .orderBy("total_sales", ascending=False)
)

top_sellers.show(10, truncate=False)

top_sellers.write \
    .mode("overwrite") \
    .parquet("../data/analytics/top_sellers")


# Order Status Distribution
order_status = (
    df.groupBy("order_status")
    .agg(count("*").alias("total_orders"))
    .orderBy("total_orders", ascending=False)
)

order_status.show(truncate=False)

order_status.write \
    .mode("overwrite") \
    .parquet("../data/analytics/order_status_distribution")


# Revenue By City
city_revenue = (
    df.groupBy("customer_city")
    .agg(round(sum("payment_value"), 2).alias("revenue"))
    .orderBy("revenue", ascending=False)
)

city_revenue.show(10, truncate=False)

city_revenue.write \
    .mode("overwrite") \
    .parquet("../data/analytics/city_revenue")


# Average Order Value
average_order_value = (
    df.agg(
        round(avg("payment_value"), 2).alias("average_order_value")
    )
)

average_order_value.show()

average_order_value.write \
    .mode("overwrite") \
    .parquet("../data/analytics/average_order_value")


input("Press Enter...")