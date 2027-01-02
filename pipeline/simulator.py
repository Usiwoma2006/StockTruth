def reorder_rule(reorder_point, order_qty):
    def rule(day, position):
        return order_qty if position <= reorder_point else 0
    return rule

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


def simulate(demand, start_stock, lead_time, order_rule):
    stock = start_stock
    pipeline = {}  # arrival day -> quantity on the way
    history = []

    for day, wanted in enumerate(demand, start=1):
        arrived = pipeline.pop(day, 0)
        stock += arrived

        sold = min(wanted, stock)
        lost = wanted - sold
        stock -= sold

        position = stock + sum(pipeline.values())
        ordered = order_rule(day, position)
        if ordered > 0:
            pipeline[day + lead_time] = ordered

        history.append({"day": day, "arrived": arrived, "sold": sold,
                        "lost": lost, "stock": stock, "ordered": ordered})

    return history

def total_cost(history, holding_cost, stockout_cost, order_cost):
    holding = sum(row["stock"] for row in history) * holding_cost
    stockout = sum(row["lost"] for row in history) * stockout_cost
    orders = sum(1 for row in history if row["ordered"] > 0)
    ordering = orders * order_cost

    return {"holding": holding, "stockout": stockout,
            "ordering": ordering, "total": holding + stockout + ordering}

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

if __name__ == "__main__":
    history = simulate([10] * 6, start_stock=25, lead_time=3,
                       order_rule=reorder_rule(20, 30))
    print(total_cost(history, holding_cost=1, stockout_cost=5, order_cost=50))