from datetime import timedelta
import lightgbm as lgb
import polars as pl
from pipeline.features import add_features, rows_for_cutoff, training_rows

FEATURES = ["lag_28", "mean_7", "mean_28", "weekday", "month", "sell_price",
            "recent_7", "recent_28", "days_ahead"]

def to_x(frame):
    return frame.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()

df = add_features(pl.read_parquet("data/processed/sales_CA_1.parquet"))

for window in range(3):
    end = df["date"].max() - timedelta(days=28 * window)
    cutoff = end - timedelta(days=28)
    train = training_rows(df, cutoff)
    test = rows_for_cutoff(df, cutoff).filter(~pl.col("not_listed"))

    data = lgb.Dataset(to_x(train), label=train["units"].to_numpy(),
                       feature_name=FEATURES)
    model = lgb.train(
        {"objective": "tweedie", "learning_rate": 0.05,
         "num_leaves": 63, "verbosity": -1},
        data,
        num_boost_round=300,
    )

    error = pl.Series(model.predict(to_x(test))) - test["units"]
    print(window, "MAE", round(error.abs().mean(), 3),
          "bias", round(error.mean(), 3))
    print(window, "RMSE", round((error ** 2).mean() ** 0.5, 3))