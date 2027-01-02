from datetime import timedelta
import lightgbm as lgb
import polars as pl
from pipeline.fresh_features import load, make_rows
FEATURES = ["recent_7", "recent_28", "days_ahead", "weekday",
            "discount", "holiday_flag", "activity_flag"]

def to_x(frame):
    return frame.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()

df = load()
dates = df["dt"].unique().sort()
start = dates[59]    # last "past" day; testing begins the next day

# Train only on what was known by the start day
train = pl.concat(
    [make_rows(df, "demand", start - timedelta(days=7 * i)) for i in range(1, 8)]
).filter(pl.col("demand").is_not_null())

model = lgb.train(
    {"objective": "tweedie", "learning_rate": 0.05,
     "num_leaves": 63, "verbosity": -1},
    lgb.Dataset(to_x(train), label=train["demand"].to_numpy()),
    num_boost_round=300,
)

# Forecast the test days one week at a time
blocks = []
cutoff = start
while cutoff < dates[-1]:
    rows = make_rows(df, "demand", cutoff)
    blocks.append(rows.select("store_id", "product_id", "dt").with_columns(
        pl.Series("forecast", model.predict(to_x(rows)))
    ))
    cutoff += timedelta(days=7)

out = pl.concat(blocks)
out.write_parquet("data/processed/sim_forecasts.parquet")
print(out.height, out["dt"].min(), out["dt"].max())