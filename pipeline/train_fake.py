from datetime import timedelta
import lightgbm as lgb
import polars as pl
from pipeline.fresh_features import make_rows
FEATURES = ["recent_7", "recent_28", "days_ahead", "weekday",
            "discount", "holiday_flag", "activity_flag"]

def to_x(frame):
    return frame.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()

def score(name, pred, truth):
    error = pred - truth
    print(f"  {name:12} MAE {error.abs().mean():.3f}  "
          f"bias {error.mean():+.3f}  ratio {pred.sum() / truth.sum():.3f}")

df = pl.read_parquet("data/processed/fresh_fake.parquet").with_columns(
    pl.col("dt").cast(pl.String).str.to_date())
print(df.select(pl.col("sale_amount", "demand").min()))
df = df.with_columns(pl.col("sale_amount", "demand").clip(lower_bound=0))
last = df["dt"].max()

for week in range(1, 5):
    cutoff = last - timedelta(days=7 * week)
    print("test week after", cutoff)
    for target in ["truth", "sale_amount", "demand"]:
        train = pl.concat(
            [make_rows(df, target, cutoff - timedelta(days=7 * i)) for i in range(1, 7)]
        ).filter(pl.col(target).is_not_null())
        model = lgb.train(
            {"objective": "tweedie", "learning_rate": 0.05,
             "num_leaves": 63, "verbosity": -1},
            lgb.Dataset(to_x(train), label=train[target].to_numpy()),
            num_boost_round=300)
        test = make_rows(df, target, cutoff).sort("store_id", "product_id", "dt")
        score(target, pl.Series(model.predict(to_x(test))), test["truth"])