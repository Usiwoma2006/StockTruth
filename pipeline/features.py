import polars as pl
from datetime import timedelta

def add_features(df: pl.DataFrame) -> pl.DataFrame:
    # Hide zeros from weeks when the product wasn't listed
    sales = pl.when(~pl.col("not_listed")).then(pl.col("units"))
    past = sales.shift(28)

    return df.sort("item_id", "date").with_columns(
        past.over("item_id").alias("lag_28"),
        past.rolling_mean(7, min_samples=1).over("item_id").alias("mean_7"),
        past.rolling_mean(28, min_samples=1).over("item_id").alias("mean_28"),
        pl.col("date").dt.weekday().alias("weekday"),
        pl.col("date").dt.month().alias("month"),
    )


def rows_for_cutoff(df: pl.DataFrame, cutoff, horizon: int = 28) -> pl.DataFrame:
    sales = pl.when(~pl.col("not_listed")).then(pl.col("units"))

    # One row per product, using only sales up to the cutoff
    recent = (
        df.filter(pl.col("date") <= cutoff)
        .group_by("item_id")
        .agg(
            sales.filter(pl.col("date") > cutoff - timedelta(days=7))
            .mean().alias("recent_7"),
            sales.filter(pl.col("date") > cutoff - timedelta(days=28))
            .mean().alias("recent_28"),
        )
    )

    # The days we want to predict
    future = df.filter(
        (pl.col("date") > cutoff)
        & (pl.col("date") <= cutoff + timedelta(days=horizon))
    )

    return future.join(recent, on="item_id", how="left").with_columns(
        (pl.col("date") - cutoff).dt.total_days().alias("days_ahead")
    )

def training_rows(df: pl.DataFrame, test_cutoff, n_cutoffs: int = 12) -> pl.DataFrame:
    frames = [
        rows_for_cutoff(df, test_cutoff - timedelta(days=28 * i))
        for i in range(1, n_cutoffs + 1)
    ]
    return pl.concat(frames).filter(~pl.col("not_listed"))

if __name__ == "__main__":
    df = add_features(pl.read_parquet("data/processed/sales_CA_1.parquet"))
    test_cutoff = df["date"].max() - timedelta(days=28)
    train = training_rows(df, test_cutoff)
    print(test_cutoff, train["date"].min(), train["date"].max(), train.height)