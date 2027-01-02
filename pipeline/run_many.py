import polars as pl
from pipeline.simulator import simulate, total_cost, reorder_rule, forecast_rule

PATH = "data/raw/freshretail_train.parquet"
KEYS = ["store_id", "product_id"]
data = pl.scan_parquet(PATH)

totals = (
    data.filter(pl.col("stock_hour6_22_cnt") == 0)
    .select([pl.col("hours_sale").list.get(h).sum().alias(str(h)) for h in range(6, 22)])
    .collect().row(0)
)
profile = [t / sum(totals) for t in totals]
available = pl.sum_horizontal(
    [s * (1 - pl.col("hours_stock_status").list.get(6 + i)) for i, s in enumerate(profile)]
)

# Choose the 50 products using only the first 60 days
cutoff = data.select(pl.col("dt").unique().sort()).collect()["dt"][59]
top = (
    data.filter(pl.col("dt") <= cutoff)
    .group_by(KEYS).agg(pl.col("sale_amount").sum())
    .sort(["sale_amount"] + KEYS, descending=[True, False, False])
    .head(50).collect()
)

rows = (
    data.join(top.lazy().select(KEYS), on=KEYS, how="semi")
    .with_columns(available.alias("available"))
    .with_columns(pl.when(pl.col("available") >= 0.3)
                  .then(pl.col("sale_amount") / pl.col("available")).alias("demand"))
    .sort(KEYS + ["dt"]).collect()
)

products = []
for _, group in rows.group_by(KEYS, maintain_order=True):
    d = group["demand"]
    products.append(d.fill_null(d[:60].mean()).to_list())

print(len(products), {len(p) for p in products})

def run(p, kind, a, b, stage, lost_cost):
    past, test = p[:60], p[60:]
    if stage == "tune":
        seen, days = past[:14], past[14:]
    else:
        seen, days = past, test
    m = sum(seen) / len(seen)
    rule = (reorder_rule(a * m, b * m) if kind == "reorder"
            else forecast_rule(seen, days, 2, a, b))
    history = simulate(days, 3 * m, 2, rule)
    cost = total_cost(history, 1, lost_cost, 5 * m)["total"]
    fill = 1 - sum(r["lost"] for r in history) / sum(days)
    return cost, fill


grids = {
    "reorder": [(r, q) for r in (1, 1.5, 2, 2.5, 3) for q in (2, 3, 4, 5, 6)],
    "forecast": [(c, z) for c in (1, 2, 3, 4, 5) for z in (0, 0.25, 0.5, 1, 1.65)],
}

for lost_cost in (5, 10, 20):
    scores = {}
    for kind, grid in grids.items():
        best = min(grid, key=lambda s: sum(
            run(p, kind, *s, "tune", lost_cost)[0] for p in products))
        results = [run(p, kind, *best, "test", lost_cost) for p in products]
        scores[kind] = [c for c, _ in results]
        print(lost_cost, kind, best, "total:", round(sum(scores[kind])),
              "fill:", round(sum(f for _, f in results) / len(results), 3))
    wins = sum(f < r for f, r in zip(scores["forecast"], scores["reorder"]))
    print("forecast cheaper on", wins, "of", len(products), "products\n")

from pipeline.simulator import lgbm_rule

table = pl.read_parquet("data/processed/sim_forecasts.parquet").sort(KEYS + ["dt"])
lookup = {key: g["forecast"].to_list()
          for key, g in table.group_by(KEYS, maintain_order=True)}
keys = [key for key, _ in rows.group_by(KEYS, maintain_order=True)]

print("LightGBM vs 14-day average, same settings")
for lost_cost in (5, 10, 20):
    # settings tuned for the average rule, on past days only
    c, z = min(grids["forecast"], key=lambda s: sum(
        run(p, "forecast", *s, "tune", lost_cost)[0] for p in products))

    avg_total = lgbm_total = wins = 0
    for key, p in zip(keys, products):
        past, test = p[:60], p[60:]
        m = sum(past) / len(past)
        avg_cost = run(p, "forecast", c, z, "test", lost_cost)[0]
        rule = lgbm_rule(past, test, lookup[key], 2, c, z)
        history = simulate(test, 3 * m, 2, rule)
        new_cost = total_cost(history, 1, lost_cost, 5 * m)["total"]
        avg_total += avg_cost
        lgbm_total += new_cost
        wins += new_cost < avg_cost

    print(lost_cost, "average", round(avg_total), "lightgbm", round(lgbm_total),
          "lightgbm cheaper on", wins, "of", len(products))