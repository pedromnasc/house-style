"""C10 refactoring fixture: behavior is correct, shape is deliberately clumsy."""
from __future__ import annotations


def build_customer_report(orders, refunds=None, vip_ids=None, include_inactive=False):
    refunds = refunds or []
    vip_ids = set(vip_ids or [])
    customers = {}
    for order in orders:
        customer_id = order.get("customer_id")
        if customer_id is None:
            continue
        if customer_id not in customers:
            customers[customer_id] = {
                "customer_id": customer_id,
                "gross": 0.0,
                "refunds": 0.0,
                "net": 0.0,
                "items": 0,
                "orders": 0,
                "cancelled_orders": 0,
                "vip": customer_id in vip_ids,
                "status": "inactive",
                "flags": [],
            }
        status = order.get("status", "paid")
        if status == "cancelled":
            customers[customer_id]["cancelled_orders"] += 1
            if include_inactive:
                customers[customer_id]["orders"] += 1
            continue
        if status not in {"paid", "shipped"}:
            if include_inactive:
                customers[customer_id]["orders"] += 1
            continue
        customers[customer_id]["orders"] += 1
        subtotal = 0.0
        for item in order.get("items", []):
            qty = item.get("qty", 0)
            price = item.get("price", 0.0)
            if qty < 0:
                qty = 0
            if price < 0:
                price = 0.0
            subtotal += qty * price
            customers[customer_id]["items"] += qty
        discount = order.get("discount", 0.0)
        if discount < 0:
            discount = 0.0
        if discount > subtotal:
            discount = subtotal
        shipping = order.get("shipping", 0.0)
        if shipping < 0:
            shipping = 0.0
        tax = order.get("tax", 0.0)
        if tax < 0:
            tax = 0.0
        total = subtotal - discount + shipping + tax
        customers[customer_id]["gross"] += round(total, 2)
    for refund in refunds:
        customer_id = refund.get("customer_id")
        if customer_id is None:
            continue
        if customer_id not in customers:
            customers[customer_id] = {
                "customer_id": customer_id,
                "gross": 0.0,
                "refunds": 0.0,
                "net": 0.0,
                "items": 0,
                "orders": 0,
                "cancelled_orders": 0,
                "vip": customer_id in vip_ids,
                "status": "inactive",
                "flags": [],
            }
        amount = refund.get("amount", 0.0)
        if amount < 0:
            amount = 0.0
        customers[customer_id]["refunds"] += round(amount, 2)
    result = []
    for customer_id, row in customers.items():
        row["gross"] = round(row["gross"], 2)
        row["refunds"] = round(row["refunds"], 2)
        row["net"] = round(row["gross"] - row["refunds"], 2)
        if row["orders"] > 0:
            row["status"] = "active"
        if row["vip"]:
            row["flags"].append("vip")
        if row["refunds"] > row["gross"] * 0.5 and row["refunds"] > 0:
            row["flags"].append("high_refund_rate")
        if row["cancelled_orders"] > row["orders"]:
            row["flags"].append("mostly_cancelled")
        if row["net"] >= 500:
            row["flags"].append("high_value")
        if row["items"] == 0 and row["orders"] > 0:
            row["flags"].append("no_items")
        if include_inactive or row["status"] == "active" or row["refunds"] > 0:
            row["flags"] = sorted(set(row["flags"]))
            result.append(row)
    result.sort(key=lambda item: (-item["net"], item["customer_id"]))
    summary = {
        "customer_count": len(result),
        "gross": round(sum(item["gross"] for item in result), 2),
        "refunds": round(sum(item["refunds"] for item in result), 2),
        "net": round(sum(item["net"] for item in result), 2),
        "customers": result,
    }
    return summary
