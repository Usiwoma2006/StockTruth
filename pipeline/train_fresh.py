from datetime import timedelta
import lightgbm as lgb
import polars as pl
from pipeline.fresh_features import load, make_rows

FEATURES = ["recent_7", "recent_28", "days_ahead", "weekday",
            "discount", "holiday_flag", "activity_flag"]

def to_x(frame):
    return frame.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()

df = load()
cutoff = df["dt"].max() - timedelta(days=7)  # last 7 days are the test
results = None

for target in ["sale_amount", "demand"]:
    # 8 earlier weeks of training examples
    train = pl.concat(
        [make_rows(df, target, cutoff - timedelta(days=7 * i)) for i in range(1, 9)]
    ).filter(pl.col(target).is_not_null())

    model = lgb.train(
        {"objective": "tweedie", "learning_rate": 0.05,
         "num_leaves": 63, "verbosity": -1},
        lgb.Dataset(to_x(train), label=train[target].to_numpy()),
        num_boost_round=300,
    )

    test = make_rows(df, target, cutoff).sort("store_id", "product_id", "dt")
    if results is None:
        results = test.select("store_id", "product_id", "dt",
                              "sale_amount", "stock_hour6_22_cnt")
    results = results.with_columns(
        pl.Series(f"pred_{target}", model.predict(to_x(test)))
    )
    print("done:", target)

results.write_parquet("data/processed/fresh_predictions.parquet")