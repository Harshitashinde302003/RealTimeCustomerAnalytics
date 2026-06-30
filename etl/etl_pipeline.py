from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, IntegerType, LongType, DoubleType, FloatType, ShortType
from pyspark.sql.functions import when, col, trim, lit

spark = (
    SparkSession.builder
    .appName("Real_Time_Customer_Analytics")
    .getOrCreate()
)

cust_df = spark.read.csv("../data/raw/olist_customers_dataset.csv", header=True, inferSchema=True)
geo_df = spark.read.csv("../data/raw/olist_geolocation_dataset.csv", header=True, inferSchema=True)
ord_item_df = spark.read.csv("../data/raw/olist_order_items_dataset.csv", header=True, inferSchema=True)
ord_pay_df = spark.read.csv("../data/raw/olist_order_payments_dataset.csv", header=True, inferSchema=True)
ord_rev_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .option("multiLine", True)
    .option("quote", '"')
    .option("escape", '"')
    .csv("../data/raw/olist_order_reviews_dataset.csv")
)
ord_df = (
    spark.read.option("header", True).option("inferSchema", True).option("multiLine", True).option("quote", '"').option("escape", '"').csv("../data/raw/olist_orders_dataset.csv")
)
prod_df = spark.read.csv("../data/raw/olist_products_dataset.csv", header=True, inferSchema=True)
sell_df = spark.read.csv("../data/raw/olist_sellers_dataset.csv", header=True, inferSchema=True)
prod_cat_df = spark.read.csv("../data/raw/product_category_name_translation.csv", header=True, inferSchema=True)

tables = {
    "Customers": (
        cust_df,
        ["customer_id", "customer_unique_id"]
    ),
    "Geolocation": (
        geo_df,
        ["geolocation_zip_code_prefix"]
    ),
    "Order Items": (
        ord_item_df,
        ["order_id", "order_item_id"]
    ),
    "Order Payments": (
        ord_pay_df,
        ["order_id", "payment_sequential"]
    ),
    "Order Reviews": (
        ord_rev_df,
        ["review_id"]
    ),
    "Orders":(
        ord_df,
        ["order_id"]
    ),
    "Products": (
        prod_df,
        ["product_id"]
    ),
    "Sellers": (
        sell_df,
        ["seller_id"]
    ),
    "Product Category": (
        prod_cat_df,
        ["product_category_name"]
    )
}

drop_config = {
    "Customers": [
        "customer_unique_id"
    ],
    "Geolocation": [],
    "Order Items": [
        "shipping_limit_date", "freight_value"
    ],
    "Order Payments": [],
    "Order Reviews": [
        "review_creation_date", "review_answer_timestamp"
    ],
    "Orders": [
        "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"
    ],
    "Products": [
        "product_name_lenght", "product_description_lenght", "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"
    ],
    "Sellers": [],
    "Product Category": []
}

def remove_duplicates(df, subset_cols):
    duplicate_df = (
        df.groupBy(*subset_cols)
        .count()
        .filter("count > 1")
    )

    if len(duplicate_df.take(1)) == 0:
        return df

    return df.dropDuplicates(subset_cols)

def handle_nulls(df):
    for field in df.schema.fields:
        if isinstance(field.dataType, StringType):
            df = df.withColumn(
                field.name,
                when(col(field.name) == "", None)
                .otherwise(col(field.name))
            )

    string_cols = [
        field.name
        for field in df.schema.fields
        if isinstance(field.dataType, StringType)
    ]

    numeric_cols = [
        field.name
        for field in df.schema.fields
        if isinstance(
            field.dataType,
            (IntegerType, LongType, DoubleType, FloatType, ShortType)
        )
    ]

    if string_cols:
        df = df.fillna("Default", subset=string_cols)

    if numeric_cols:
        df = df.fillna(0, subset=numeric_cols)

    return df

def trim_string_columns(df):

    string_columns = [
        field.name
        for field in df.schema.fields
        if isinstance(field.dataType, StringType)
    ]

    for column in string_columns:
        df = df.withColumn(column, trim(col(column)))

    return df

def drop_columns(df, columns_to_drop):

    existing_columns = [
        column
        for column in columns_to_drop
        if column in df.columns
    ]

    if existing_columns:
        df = df.drop(*existing_columns)

    return df

clean_tables = {}

for table_name, (df, subset_cols) in tables.items():
    df = remove_duplicates(df, subset_cols)
    df = handle_nulls(df)
    df = trim_string_columns(df)

    if table_name in drop_config:
        df = drop_columns(df, drop_config[table_name])

    clean_tables[table_name] = df

cust_df = clean_tables["Customers"]
geo_df = clean_tables["Geolocation"]
ord_df = clean_tables["Orders"]
ord_item_df = clean_tables["Order Items"]
ord_pay_df = clean_tables["Order Payments"]
ord_rev_df = clean_tables["Order Reviews"]
prod_df = clean_tables["Products"]
sell_df = clean_tables["Sellers"]
prod_cat_df = clean_tables["Product Category"]

cust_df.createOrReplaceTempView("customers")
geo_df.createOrReplaceTempView("geolocation")
ord_df.createOrReplaceTempView("orders")
ord_item_df.createOrReplaceTempView("order_items")
ord_pay_df.createOrReplaceTempView("order_payments")
ord_rev_df.createOrReplaceTempView("order_reviews")
prod_df.createOrReplaceTempView("products")
sell_df.createOrReplaceTempView("sellers")
prod_cat_df.createOrReplaceTempView("product_category")

final_df = spark.sql("""
SELECT
    c.customer_id,
    c.customer_zip_code_prefix as zip_code,
    c.customer_city,
    c.customer_state,
    o.order_id,
    o.order_status,
    oi.order_item_id,
    oi.product_id,
    oi.seller_id,
    oi.price,
    op.payment_type,
    op.payment_value,
    r.review_score,
    r.review_comment_title,
    r.review_comment_message,
    p.product_category_name   
FROM orders o

LEFT JOIN customers c
ON o.customer_id = c.customer_id

LEFT JOIN order_items oi
ON o.order_id = oi.order_id

LEFT JOIN order_payments op
ON o.order_id = op.order_id

LEFT JOIN order_reviews r
ON o.order_id = r.order_id

LEFT JOIN products p
ON oi.product_id = p.product_id
""")

final_df = (
    final_df
    .withColumn(
        "review_comment_title",
        when(
            col("review_comment_title") == "Default",
            col("product_category_name")
        ).otherwise(col("review_comment_title"))
    )
    .withColumn(
        "review_comment_message",
        when(
            (col("review_comment_message") == "Default") & (col("review_score") == 5),
            lit("Excellent")
        )
        .when(
            (col("review_comment_message") == "Default") & (col("review_score") == 4),
            lit("Very Good")
        )
        .when(
            (col("review_comment_message") == "Default") & (col("review_score") == 3),
            lit("Good")
        )
        .when(
            (col("review_comment_message") == "Default") & (col("review_score") == 2),
            lit("Average")
        )
        .when(
            (col("review_comment_message") == "Default") & (col("review_score") == 1),
            lit("Poor")
        )
        .when(
            (col("review_comment_message") == "Default") & (col("review_score") == 0),
            lit("Very Poor")
        )
        .otherwise(col("review_comment_message"))
    )
)

final_df.show()
final_df.write \
    .mode("overwrite") \
    .parquet("../data/processed/final_customer_analytics")
