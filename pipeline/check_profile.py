import polars as pl

df = pl.read_parquet("data/raw/freshretail_train.parquet",
                     columns=["dt", "hours_sale", "stock_hour6_22_cnt"])
test_start = df["dt"].unique().sort()[-28]  # first day of the 4 test weeks

def profile(frame):
    full = frame.filter(pl.col("stock_hour6_22_cnt") == 0)
    totals = [full["hours_sale"].list.get(h).sum() for h in range(6, 22)]
    return [t / sum(totals) for t in totals]

gaps = [abs(a - b) for a, b in zip(profile(df), profile(df.filter(pl.col("dt") < test_start)))]
print("biggest hourly gap:", max(gaps))