import polars as pl

PATH = "data/raw/freshretail_train.parquet"

# 1. Hourly profile (6:00 to 21:59) from days with no stockout
totals = (
    pl.scan_parquet(PATH)
    .filter(pl.col("stock_hour6_22_cnt") == 0)
    .select([pl.col("hours_sale").list.get(h).sum().alias(str(h)) for h in range(6, 22)])
    .collect()
    .row(0)
)
profile = [t / sum(totals) for t in totals]

# 2. Share of a normal day's demand that was in stock
available = pl.sum_horizontal(
    [s * (1 - pl.col("hours_stock_status").list.get(6 + i)) for i, s in enumerate(profile)]
)

# 3. Scale sales up, or leave empty if too little was in stock
df = (
    pl.read_parquet(PATH, columns=[
        "store_id", "product_id", "dt", "sale_amount",
        "stock_hour6_22_cnt", "hours_stock_status",
        "discount", "holiday_flag", "activity_flag",
    ])
    .with_columns(available.alias("available"))
    .with_columns(
        pl.when(pl.col("available") >= 0.3)
        .then(pl.col("sale_amount") / pl.col("available"))
        .alias("demand")
    )
    .drop("hours_stock_status")
)

df.write_parquet("data/processed/fresh_demand.parquet")

print(df.height)
print(df["demand"].null_count() / df.height)
print(df.filter(pl.col("demand").is_not_null())
        .select(pl.col("sale_amount").mean(), pl.col("demand").mean()))