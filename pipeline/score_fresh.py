import polars as pl

df = pl.read_parquet("data/processed/fresh_predictions.parquet")

# Only fully stocked days: here, sales = true demand
stocked = df.filter(pl.col("stock_hour6_22_cnt") == 0)
print("rows:", stocked.height, "of", df.height)

for name in ["sale_amount", "demand"]:
    error = stocked[f"pred_{name}"] - stocked["sale_amount"]
    print(name,
          "MAE:", round(error.abs().mean(), 3),
          "bias:", round(error.mean(), 3),
          "total ratio:", round(stocked[f"pred_{name}"].sum() / stocked["sale_amount"].sum(), 3))