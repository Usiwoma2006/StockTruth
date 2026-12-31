from datetime import timedelta
import polars as pl

HORIZON = 28

df = pl.read_parquet("data/processed/sales_CA_1.parquet")

# 1. Hide the last 28 days
cutoff = df["date"].max() - timedelta(days=HORIZON)
train = df.filter(pl.col("date") <= cutoff)
test = df.filter(pl.col("date") > cutoff)

# 2. Take the last known week
last_week = train.filter(
    pl.col("date") > cutoff - timedelta(days=7)
).select(
    "item_id",
    pl.col("date").dt.weekday().alias("weekday"),
    pl.col("units").alias("forecast"),
)

# 3. Copy it onto the matching weekdays
result = test.with_columns(
    pl.col("date").dt.weekday().alias("weekday")
).join(last_week, on=["item_id", "weekday"], how="left")

# 4. Score it on listed products only
error = result.filter(~pl.col("not_listed")).select(
    (pl.col("forecast") - pl.col("units")).abs().mean().alias("mae"),
    (pl.col("forecast") - pl.col("units")).mean().alias("bias"),
)
print(error)

# Typical daily sales
print(result.filter(~pl.col("not_listed"))["units"].mean())

# 5. Moving average of the last 28 known days
avg = (
    train.filter(
        (pl.col("date") > cutoff - timedelta(days=28))
        & ~pl.col("not_listed")
    )
    .group_by("item_id")
    .agg(pl.col("units").mean().alias("forecast"))
)

ma = test.join(avg, on="item_id", how="left")

print(ma.filter(~pl.col("not_listed")).select(
    (pl.col("forecast") - pl.col("units")).abs().mean().alias("mae"),
    (pl.col("forecast") - pl.col("units")).mean().alias("bias"),
))