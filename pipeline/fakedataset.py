import numpy as np
import polars as pl

df = pl.read_parquet("data/raw/freshretail_train.parquet", columns=[
    "store_id", "product_id", "dt", "sale_amount", "hours_sale",
    "stock_hour6_22_cnt", "hours_stock_status",
    "discount", "holiday_flag", "activity_flag"])

full = df.filter(pl.col("stock_hour6_22_cnt") == 0)  # truth is known here

totals = full.select([pl.col("hours_sale").list.get(h).sum().alias(str(h))
                      for h in range(6, 22)]).row(0)
profile = [t / sum(totals) for t in totals]

# Borrow real stockout patterns and paste them onto 40% of full days
pattern = df.filter(pl.col("stock_hour6_22_cnt") > 0)["hours_stock_status"].sample(
    n=full.height, with_replacement=True, seed=1)
chosen = np.random.default_rng(1).random(full.height) < 0.4
full = full.with_columns(pattern.alias("fake"), pl.Series("chosen", chosen))

hidden = [(pl.col("chosen") & (pl.col("fake").list.get(h) == 1)) for h in range(6, 22)]
lost = pl.sum_horizontal(
    [pl.col("hours_sale").list.get(h) * m for h, m in zip(range(6, 22), hidden)])
total = pl.col("hours_sale").list.sum()

out = (
    full.with_columns(
        pl.col("sale_amount").alias("truth"),
        (1 - pl.sum_horizontal([s * m for s, m in zip(profile, hidden)])).alias("available"),
        pl.when(total > 0).then(pl.col("sale_amount") * (1 - lost / total))
        .otherwise(pl.col("sale_amount")).alias("sale_amount"),
    )
    .with_columns(
        pl.when(pl.col("available") >= 0.3)
        .then(pl.col("sale_amount") / pl.col("available")).alias("demand"))
    .drop("hours_sale", "hours_stock_status", "fake")
)
out.write_parquet("data/processed/fresh_fake.parquet")

ok = out.filter(pl.col("demand").is_not_null())
print("sales / truth:", ok["sale_amount"].sum() / ok["truth"].sum())
print("demand / truth:", ok["demand"].sum() / ok["truth"].sum())