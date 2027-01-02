import random
import polars as pl

PATH = "data/raw/freshretail_train.parquet"
KEYS = ["store_id", "product_id"]
data = pl.scan_parquet(PATH)
full = data.filter(pl.col("stock_hour6_22_cnt") == 0)   # never out of stock

totals = (full.select([pl.col("hours_sale").list.get(h).sum().alias(str(h))
                       for h in range(6, 22)]).collect().row(0))
profile = [t / sum(totals) for t in totals]

# Real stockout patterns to copy, and how often they happen
patterns = (data.filter(pl.col("stock_hour6_22_cnt") > 0)
            .select(pl.col("hours_stock_status").list.slice(6, 16))
            .collect().sample(100_000, seed=1).to_series().to_list())
rate = 1 - full.select(pl.len()).collect().item() / data.select(pl.len()).collect().item()

# 50 best sellers with at least 45 fully stocked days
top = (full.group_by(KEYS)
       .agg(pl.len().alias("days"), pl.col("sale_amount").sum().alias("sold"))
       .filter(pl.col("days") >= 45)
       .sort(["sold"] + KEYS, descending=[True, False, False])
       .head(50).collect())
rows = (full.join(top.lazy().select(KEYS), on=KEYS, how="semi")
        .sort(KEYS + ["dt"]).collect())

random.seed(1)
products = []
for _, group in rows.group_by(KEYS, maintain_order=True):
    truth, raw, fixed = [], [], []
    for hours in group["hours_sale"].to_list():
        sales = hours[6:22]
        out = random.choice(patterns) if random.random() < rate else [0] * 16
        seen = sum(s * (1 - o) for s, o in zip(sales, out))
        available = sum(p * (1 - o) for p, o in zip(profile, out))
        truth.append(sum(sales))
        raw.append(seen)
        fixed.append(seen / available if available >= 0.3 else None)
    known = [x for x in fixed if x is not None]
    fill = sum(known) / len(known)
    products.append((truth, raw, [fill if x is None else x for x in fixed]))

for i, name in enumerate(["truth", "raw", "corrected"]):
    print(name, round(sum(sum(p[i]) for p in products)))

from pipeline.simulator import simulate, total_cost, forecast_rule

grid = [(c, z) for c in (1, 2, 3, 4, 5) for z in (0, 0.25, 0.5, 1, 1.65)]

print("\ncost | record | total | lost sales %")
for lost_cost in (5, 10, 20):
    for i, name in enumerate(["raw", "corrected", "truth"]):
        def play(p, setting, tuning):
            truth, seen, cut = p[0], p[i], len(p[0]) * 2 // 3
            m = sum(truth[:cut]) / cut
            before, days, judge = ((seen[:14], seen[14:cut], seen[14:cut]) if tuning
                                   else (seen[:cut], seen[cut:], truth[cut:]))
            history = simulate(judge, 3 * m, 2,
                               forecast_rule(before, days, 2, *setting))
            lost = sum(r["lost"] for r in history)
            return total_cost(history, 1, lost_cost, 5 * m)["total"], lost, sum(judge)

        best = min(grid, key=lambda s: sum(play(p, s, True)[0] for p in products))
        res = [play(p, best, False) for p in products]
        print(lost_cost, name, best, round(sum(r[0] for r in res)),
              round(100 * sum(r[1] for r in res) / sum(r[2] for r in res), 2))