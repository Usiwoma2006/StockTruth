import polars as pl

df = pl.read_parquet(
    "data/raw/freshretail_train.parquet",
    columns=["sale_amount", "stock_hour6_22_cnt", "hours_stock_status"],
)

print(df.head(3))
print(df["hours_stock_status"][0].to_list())

summary = (
    df.group_by("stock_hour6_22_cnt")
    .agg(pl.len().alias("rows"), pl.col("sale_amount").mean().alias("avg_sales"))
    .sort("stock_hour6_22_cnt")
)
with pl.Config(tbl_rows=20):
    print(summary)

check = df.head(100_000).with_columns(
    pl.col("hours_stock_status").list.slice(6, 16).list.sum().alias("my_count")
)
print((check["my_count"] == check["stock_hour6_22_cnt"]).mean())

full = (
    pl.scan_parquet("data/raw/freshretail_train.parquet")
    .filter(pl.col("stock_hour6_22_cnt") == 0)
    .select([pl.col("hours_sale").list.get(h).sum().alias(str(h)) for h in range(24)])
    .collect()
)
totals = full.row(0)
day_total = sum(totals[6:22])
profile = [t / day_total for t in totals[6:22]]

for hour, share in zip(range(6, 22), profile):
    print(hour, round(share, 3))
available = pl.sum_horizontal(
    [share * (1 - pl.col("hours_stock_status").list.get(6 + i)) for i, share in enumerate(profile)]
)

est = df.head(100_000).with_columns(available.alias("available")).with_columns(
    pl.when(pl.col("available") >= 0.3)
    .then(pl.col("sale_amount") / pl.col("available"))
    .alias("est_demand")
)

print(est.select(
    pl.col("sale_amount").filter(pl.col("est_demand").is_not_null()).mean().alias("recorded"),
    pl.col("est_demand").mean().alias("estimated"),
    pl.col("est_demand").is_null().mean().alias("unknown_share"),
))
import numpy as np

raw = pl.read_parquet(
    "data/raw/freshretail_train.parquet",
    columns=["hours_sale", "hours_stock_status", "stock_hour6_22_cnt"],
).head(200_000)

full_days = raw.filter(pl.col("stock_hour6_22_cnt") == 0)
out_days = raw.filter(pl.col("stock_hour6_22_cnt") > 0)
n = min(full_days.height, out_days.height)

sales = np.array(full_days["hours_sale"].head(n).to_list())[:, 6:22]
gaps = np.array(out_days["hours_stock_status"].head(n).to_list())[:, 6:22]
np.random.default_rng(42).shuffle(gaps)

true = sales.sum(axis=1)
seen = (sales * (1 - gaps)).sum(axis=1)
avail = ((1 - gaps) * np.array(profile)).sum(axis=1)
keep = avail >= 0.3

for name, guess in [("raw", seen[keep]), ("corrected", seen[keep] / avail[keep])]:
    print(name, "total ratio:", round(guess.sum() / true[keep].sum(), 3),
          "MAE:", round(np.abs(guess - true[keep]).mean(), 3))