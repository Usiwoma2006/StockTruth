from datetime import timedelta
import polars as pl

KEYS = ["store_id", "product_id"]

def load():
    return pl.read_parquet("data/processed/fresh_demand.parquet").with_columns(
        pl.col("dt").cast(pl.String).str.to_date()
    )

def make_rows(df, target, cutoff):
    # What we know on the cutoff day
    history = (
        df.filter((pl.col("dt") <= cutoff) & (pl.col("dt") > cutoff - timedelta(days=28)))
        .group_by(KEYS)
        .agg(
            pl.col(target).filter(pl.col("dt") > cutoff - timedelta(days=7)).mean().alias("recent_7"),
            pl.col(target).mean().alias("recent_28"),
        )
    )
    # The 7 days we want to forecast
    future = df.filter(
        (pl.col("dt") > cutoff) & (pl.col("dt") <= cutoff + timedelta(days=7))
    )
    return future.join(history, on=KEYS, how="left").with_columns(
        (pl.col("dt") - pl.lit(cutoff)).dt.total_days().alias("days_ahead"),
        pl.col("dt").dt.weekday().alias("weekday"),
    )