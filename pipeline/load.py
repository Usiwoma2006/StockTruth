from pathlib import Path
import polars as pl

RAW = Path("data/raw")

def load_calendar() -> pl.DataFrame:
    df = pl.read_csv(RAW / "calendar.csv", try_parse_dates=True)

    if df["d"].n_unique() != df.height:
        raise ValueError("calendar: duplicate day IDs")

    if df["date"].n_unique() != df.height:
        raise ValueError("calendar: duplicate dates")

    expected = (df["date"].max() - df["date"].min()).days + 1
    if expected != df.height:
        raise ValueError("calendar: missing dates")

    return df

def load_prices() -> pl.DataFrame:
    df = pl.read_csv(RAW / "sell_prices.csv")
    keys = ["store_id", "item_id", "wm_yr_wk"]

    if df.null_count().sum_horizontal().item() > 0:
        raise ValueError("prices: missing values")

    if df.select(keys).is_duplicated().any():
        raise ValueError("prices: duplicate keys")

    if (df["sell_price"] <= 0).any():
        raise ValueError("prices: zero or negative price")

    return df

def load_sales(store: str = "CA_1") -> pl.DataFrame:
    df = (
        pl.scan_csv(RAW / "sales_train_evaluation.csv")
        .filter(pl.col("store_id") == store)
        .collect()
    )
    days = [c for c in df.columns if c.startswith("d_")]

    if df.height == 0:
        raise ValueError(f"sales: no rows for store {store}")

    if df["item_id"].is_duplicated().any():
        raise ValueError("sales: duplicate items")

    if not all(df[c].dtype.is_integer() for c in days):
        raise ValueError("sales: non-integer units")

    if df.select(days).null_count().sum_horizontal().item() > 0:
        raise ValueError("sales: missing units")

    if df.select(pl.min_horizontal(days).min()).item() < 0:
        raise ValueError("sales: negative units")

    return df

if __name__ == "__main__":
    calendar = load_calendar()
    prices = load_prices()
    sales = load_sales()
    print(prices.shape)
    print(sales.shape)
    print(calendar.shape)
    print(calendar.head())