import polars as pl
from pipeline.simulator import simulate, total_cost, reorder_rule

PATH = "data/raw/freshretail_train.parquet"

# Hourly sales profile, from fully stocked days
totals = (
    pl.scan_parquet(PATH)
    .filter(pl.col("stock_hour6_22_cnt") == 0)
    .select([pl.col("hours_sale").list.get(h).sum().alias(str(h)) for h in range(6, 22)])
    .collect()
    .row(0)
)
profile = [t / sum(totals) for t in totals]

# Pick the best-selling product-store pair
top = (
    pl.scan_parquet(PATH)
    .group_by("store_id", "product_id")
    .agg(pl.col("sale_amount").sum())
    .sort("sale_amount", descending=True)
    .head(1)
    .collect()
)

# Correct its demand for stockouts
available = pl.sum_horizontal(
    [share * (1 - pl.col("hours_stock_status").list.get(6 + i))
     for i, share in enumerate(profile)]
)
series = (
    pl.scan_parquet(PATH)
    .filter((pl.col("store_id") == top["store_id"][0]) &
            (pl.col("product_id") == top["product_id"][0]))
    .sort("dt")
    .with_columns(available.alias("available"))
    .with_columns(
        pl.when(pl.col("available") >= 0.3)
        .then(pl.col("sale_amount") / pl.col("available"))
        .alias("demand")
    )
    .collect()
)
demand = series["demand"].fill_null(series["demand"][:60].mean()).to_list()

# Set the rule from the past, test it on later days
past, test = demand[:60], demand[60:]
m = sum(past) / len(past)

history = simulate(test, start_stock=3 * m, lead_time=2,
                   order_rule=reorder_rule(3 * m, 3 * m))

lost = sum(row["lost"] for row in history)
avg_stock = sum(row["stock"] for row in history) / len(history)

print("test days:", len(test), "past average:", round(m, 2))
print("fill rate:", round(1 - lost / sum(test), 3),
      "average stock:", round(avg_stock, 1))
print(total_cost(history, holding_cost=1, stockout_cost=5, order_cost=5 * m))

def forecast_rule(past, test, lead_time, cover_days, z):
    def rule(day, position):
        recent = (past + test[:day])[-14:]   # only days already seen
        mean = sum(recent) / len(recent)
        std = (sum((x - mean) ** 2 for x in recent) / len(recent)) ** 0.5
        safety = z * std * lead_time ** 0.5

        low = mean * lead_time + safety      # when to order
        target = low + mean * cover_days     # how high to fill
        return target - position if position <= low else 0
    return rule


history = simulate(test, start_stock=3 * m, lead_time=2,
                   order_rule=forecast_rule(past, test, 2, cover_days=3, z=1.65))

lost = sum(row["lost"] for row in history)
avg_stock = sum(row["stock"] for row in history) / len(history)
print("forecast rule fill rate:", round(1 - lost / sum(test), 3),
      "average stock:", round(avg_stock, 1))
print(total_cost(history, holding_cost=1, stockout_cost=5, order_cost=5 * m))

def cost(days, rule, start):
    history = simulate(days, start, 2, rule)
    return total_cost(history, 1, 5, 5 * m)["total"]


# Tune: days 1-14 warm up, days 15-60 score each setting
warm, tune = past[:14], past[14:]
w = sum(warm) / len(warm)

best_r = min(
    [(r, q) for r in (1, 1.5, 2, 2.5, 3) for q in (2, 3, 4, 5, 6)],
    key=lambda s: cost(tune, reorder_rule(s[0] * w, s[1] * w), 3 * w),
)
best_f = min(
    [(c, z) for c in (1, 2, 3, 4, 5) for z in (0, 0.25, 0.5, 1, 1.65)],
    key=lambda s: cost(tune, forecast_rule(warm, tune, 2, s[0], s[1]), 3 * w),
)

# Exam: run each winner once on the last 30 days
r, q = best_r
c, z = best_f
print("reorder", best_r, cost(test, reorder_rule(r * m, q * m), 3 * m))
print("forecast", best_f, cost(test, forecast_rule(past, test, 2, c, z), 3 * m))

# LightGBM forecasts for the same product
forecasts = (
    pl.read_parquet("data/processed/sim_forecasts.parquet")
    .filter((pl.col("store_id") == top["store_id"][0]) &
            (pl.col("product_id") == top["product_id"][0]))
    .sort("dt")["forecast"]
    .to_list()
)

def lgbm_rule(past, test, forecasts, lead_time, cover_days, z):
    def rule(day, position):
        week = day // 7   # latest weekly forecast we could have by today
        block = forecasts[week * 7 : week * 7 + 7]
        mean = sum(block) / len(block)

        recent = (past + test[:day])[-14:]
        avg = sum(recent) / len(recent)
        std = (sum((x - avg) ** 2 for x in recent) / len(recent)) ** 0.5
        safety = z * std * lead_time ** 0.5

        low = mean * lead_time + safety
        target = low + mean * cover_days
        return target - position if position <= low else 0
    return rule

print("\nlost-sale cost | average total | lightgbm total")
for stockout_cost in [5, 10, 20]:
    rules = [
        forecast_rule(past, test, 2, cover_days=3, z=1.65),
        lgbm_rule(past, test, forecasts, 2, cover_days=3, z=1.65),
    ]
    totals = []
    for rule in rules:
        history = simulate(test, start_stock=3 * m, lead_time=2, order_rule=rule)
        cost = total_cost(history, holding_cost=1,
                          stockout_cost=stockout_cost, order_cost=5 * m)
        totals.append(round(cost["total"], 1))
    print(stockout_cost, totals)