from datetime import timedelta
import lightgbm as lgb
import polars as pl
from pipeline.fresh_features import load, make_rows

FEATURES = ["recent_7", "recent_28", "days_ahead", "weekday",
            "discount", "holiday_flag", "activity_flag"]

def to_x(frame):
    return frame.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()

def score(name, pred, truth):
    error = pred - truth
    print(f"  {name:12} MAE {error.abs().mean():.3f}  "
          f"bias {error.mean():+.3f}  ratio {pred.sum() / truth.sum():.3f}")

df = load()
last = df["dt"].max()

for week in range(1, 5):  # test the last 4 weeks, one at a time
    cutoff = last - timedelta(days=7 * week)
    test = make_rows(df, "demand", cutoff).filter(pl.col("stock_hour6_22_cnt") == 0)
    # Baseline: average demand of the last 7 days (or 28 if those are empty)
    test = test.with_columns(
        pl.coalesce("recent_7", "recent_28").alias("baseline")
    ).filter(pl.col("baseline").is_not_null()).sort("store_id", "product_id", "dt")
    truth = test["sale_amount"]
    print("test week after", cutoff)
    score("baseline", test["baseline"], truth)

    for target in ["sale_amount", "demand"]:
        train = pl.concat(
            [make_rows(df, target, cutoff - timedelta(days=7 * i)) for i in range(1, 7)]
        ).filter(pl.col(target).is_not_null())
        model = lgb.train(
            {"objective": "tweedie", "learning_rate": 0.05,
             "num_leaves": 63, "verbosity": -1},
            lgb.Dataset(to_x(train), label=train[target].to_numpy()),
            num_boost_round=300,
        )
        # Each model gets history built from its own column
        rows = make_rows(df, target, cutoff).join(
            test.select("store_id", "product_id", "dt"),
            on=["store_id", "product_id", "dt"], how="semi",
        ).sort("store_id", "product_id", "dt")
        score(target, pl.Series(model.predict(to_x(rows))), truth)