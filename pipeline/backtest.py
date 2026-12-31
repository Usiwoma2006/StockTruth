from datetime import timedelta
import polars as pl

df = pl.read_parquet("data/processed/sales_CA_1.parquet")

def seasonal_naive(train, test, cutoff):
    last_week = train.filter(
        pl.col("date") > cutoff - timedelta(days=7)
    ).select("item_id", pl.col("date").dt.weekday().alias("weekday"),
             pl.col("units").alias("forecast"))
    return test.with_columns(
        pl.col("date").dt.weekday().alias("weekday")
    ).join(last_week, on=["item_id", "weekday"], how="left")

def moving_average(train, test, cutoff):
    avg = (
        train.filter((pl.col("date") > cutoff - timedelta(days=28))
                     & ~pl.col("not_listed"))
        .group_by("item_id")
        .agg(pl.col("units").mean().alias("forecast"))
    )
    return test.join(avg, on="item_id", how="left")

for window in range(3):
    end = df["date"].max() - timedelta(days=28 * window)
    cutoff = end - timedelta(days=28)
    train = df.filter(pl.col("date") <= cutoff)
    test = df.filter((pl.col("date") > cutoff) & (pl.col("date") <= end))

    for model in (seasonal_naive, moving_average):
        result = model(train, test, cutoff).filter(~pl.col("not_listed"))
        error = result["forecast"].fill_null(0) - result["units"]
        print(window, model.__name__,
              "MAE", round(error.abs().mean(), 3),
              "RMSE", round((error ** 2).mean() ** 0.5, 3))