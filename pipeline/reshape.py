from pathlib import Path
import polars as pl
from pipeline.load import load_sales, load_calendar, load_prices

OUT = Path("data/processed")


def reshape_sales(sales: pl.DataFrame) -> pl.DataFrame:
    days = [c for c in sales.columns if c.startswith("d_")]

    return (
        sales
        .with_columns(pl.col("item_id", "store_id").cast(pl.Categorical))
        .unpivot(
            on=days,
            index=["item_id", "store_id"],
            variable_name="d",
            value_name="units",
        )
        .with_columns(pl.col("units").cast(pl.Int16))
    )

def add_dates(long: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    result = long.join(
        calendar.select("d", "date", "wm_yr_wk"),
        on="d",
        how="left",
    )

    if result.height != long.height:
        raise ValueError("join changed the row count")
    if result["date"].null_count() > 0:
        raise ValueError("some days have no date")

    return result.drop("d")

def add_prices(long: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    prices = prices.with_columns(
        pl.col("store_id", "item_id").cast(pl.Categorical)
    )

    result = long.join(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )

    if result.height != long.height:
        raise ValueError("join changed the row count")

    result = result.with_columns(
        pl.col("sell_price").is_null().alias("not_listed")
    )

    if result.filter(pl.col("not_listed") & (pl.col("units") > 0)).height > 0:
        raise ValueError("units sold without a price")

    return result

if __name__ == "__main__":
    long = reshape_sales(load_sales())
    long = add_dates(long, load_calendar())
    long = add_prices(long, load_prices())

    OUT.mkdir(parents=True, exist_ok=True)
    long.write_parquet(OUT / "sales_CA_1.parquet")
    print(long.shape)
    print(long.head())