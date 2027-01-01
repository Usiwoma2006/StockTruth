import polars as pl
from pipeline.simulator import simulate, total_cost

PATH = "data/raw/freshretail_train.parquet"

# Hourly sales profile, from fully stocked days
totals = (
    pl.scan_parquet(PATH)
    .filter(pl.col("stock_hour6_22_cnt") == 0)
    .select([pl.col("hours_sale").list.get(h).sum().alias(str(h)) for h in range(6, 22)])
    .collect()
    .row(0)
)
profile = [t / sum(totals) for t in totals]

# Pick the best-selling product-store pair
top = (
    pl.scan_parquet(PATH)
    .group_by("store_id", "product_id")
    .agg(pl.col("sale_amount").sum())
    .sort("sale_amount", descending=True)
    .head(1)
    .collect()
)

# Correct its demand for stockouts
available = pl.sum_horizontal(
    [share * (1 - pl.col("hours_stock_status").list.get(6 + i))
     for i, share in enumerate(profile)]
)
series = (
    pl.scan_parquet(PATH)
    .filter((pl.col("store_id") == top["store_id"][0]) &
            (pl.col("product_id") == top["product_id"][0]))
    .sort("dt")
    .with_columns(available.alias("available"))
    .with_columns(
        pl.when(pl.col("available") >= 0.3)
        .then(pl.col("sale_amount") / pl.col("available"))
        .alias("demand")
    )
    .collect()
)
demand = series["demand"].fill_null(series["demand"].mean()).to_list()

# Scale the settings to this product's average daily demand
m = sum(demand) / len(demand)
history = simulate(demand, start_stock=3 * m, lead_time=2,
                   reorder_point=3 * m, order_qty=3 * m)

print("days:", len(demand), "average demand:", round(m, 2))
print(total_cost(history, holding_cost=1, stockout_cost=5, order_cost=5 * m))