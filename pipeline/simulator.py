def simulate(demand, start_stock, lead_time, reorder_point, order_qty):
    stock = start_stock
    pipeline = {}  # arrival day -> quantity on the way
    history = []

    for day, wanted in enumerate(demand, start=1):
        # 1. Deliveries arrive in the morning
        arrived = pipeline.pop(day, 0)
        stock += arrived

        # 2. Customers buy; we can't sell what we don't have
        sold = min(wanted, stock)
        lost = wanted - sold
        stock -= sold

        # 3. End of day: order if stock + on the way is low
        ordered = 0
        position = stock + sum(pipeline.values())
        if position <= reorder_point:
            ordered = order_qty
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


if __name__ == "__main__":
    history = simulate([10] * 6, start_stock=25, lead_time=3,
                       reorder_point=20, order_qty=30)
    print(total_cost(history, holding_cost=1, stockout_cost=5, order_cost=50))