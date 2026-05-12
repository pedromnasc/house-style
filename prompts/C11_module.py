"""C11 refactoring fixture: a grown checkout module with repeated policy logic."""
from __future__ import annotations

STANDARD_TAX_RATE = 0.0825
FREE_SHIPPING_THRESHOLD = 75.0
VIP_DISCOUNT = 0.12
WELCOME_DISCOUNT = 0.10
BULK_DISCOUNT = 0.08
MAX_COUPON_DISCOUNT = 0.25


def _money(value):
    return round(float(value) + 0.0000001, 2)


def normalize_sku(value):
    return str(value).strip().upper().replace(" ", "-")


def item_subtotal(item):
    qty = int(item.get("qty", 0))
    if qty < 0:
        qty = 0
    price = float(item.get("price", 0.0))
    if price < 0:
        price = 0.0
    return _money(qty * price)


def subtotal(cart):
    total = 0.0
    for item in cart:
        total += item_subtotal(item)
    return _money(total)


def count_items(cart):
    total = 0
    for item in cart:
        qty = int(item.get("qty", 0))
        if qty > 0:
            total += qty
    return total


def coupon_discount(subtotal_value, coupon):
    if not coupon:
        return 0.0
    kind = coupon.get("kind")
    amount = float(coupon.get("amount", 0.0))
    if amount < 0:
        return 0.0
    if kind == "percent":
        pct = min(amount, MAX_COUPON_DISCOUNT)
        return _money(subtotal_value * pct)
    if kind == "fixed":
        return _money(min(amount, subtotal_value))
    return 0.0


def customer_discount(subtotal_value, customer):
    if not customer:
        return 0.0
    total = 0.0
    if customer.get("is_vip"):
        total += subtotal_value * VIP_DISCOUNT
    if customer.get("is_first_order"):
        total += subtotal_value * WELCOME_DISCOUNT
    if int(customer.get("lifetime_orders", 0)) >= 25:
        total += subtotal_value * 0.05
    return _money(min(total, subtotal_value * 0.30))


def bulk_discount(cart):
    total_items = count_items(cart)
    if total_items < 10:
        return 0.0
    return _money(subtotal(cart) * BULK_DISCOUNT)


def shipping_fee(subtotal_after_discount, shipping_address):
    country = str((shipping_address or {}).get("country", "US")).upper()
    expedited = bool((shipping_address or {}).get("expedited", False))
    if subtotal_after_discount >= FREE_SHIPPING_THRESHOLD and not expedited:
        return 0.0
    if country == "US":
        return 18.0 if expedited else 7.95
    if country in {"CA", "MX"}:
        return 28.0 if expedited else 14.95
    return 48.0 if expedited else 29.95


def tax_amount(taxable_amount, shipping_address):
    country = str((shipping_address or {}).get("country", "US")).upper()
    state = str((shipping_address or {}).get("state", "")).upper()
    if country != "US":
        return 0.0
    if state in {"OR", "DE", "MT", "NH"}:
        return 0.0
    return _money(taxable_amount * STANDARD_TAX_RATE)


def validate_cart(cart):
    problems = []
    if not cart:
        problems.append("empty_cart")
    for index, item in enumerate(cart):
        if not item.get("sku"):
            problems.append(f"line_{index}_missing_sku")
        if int(item.get("qty", 0)) <= 0:
            problems.append(f"line_{index}_non_positive_qty")
        if float(item.get("price", 0.0)) < 0:
            problems.append(f"line_{index}_negative_price")
    return problems


def sku_summary(cart):
    counts = {}
    for item in cart:
        sku = normalize_sku(item.get("sku", ""))
        if not sku:
            continue
        qty = int(item.get("qty", 0))
        if qty <= 0:
            continue
        counts[sku] = counts.get(sku, 0) + qty
    return dict(sorted(counts.items()))


def calculate_invoice(cart, customer=None, coupon=None, shipping_address=None):
    problems = validate_cart(cart)
    before_discount = subtotal(cart)
    coupon_value = coupon_discount(before_discount, coupon)
    customer_value = customer_discount(before_discount, customer or {})
    bulk_value = bulk_discount(cart)
    discount_total = min(before_discount, coupon_value + customer_value + bulk_value)
    after_discount = _money(before_discount - discount_total)
    shipping = shipping_fee(after_discount, shipping_address or {})
    taxable = after_discount + shipping
    tax = tax_amount(taxable, shipping_address or {})
    total = _money(after_discount + shipping + tax)
    return {
        "subtotal": before_discount,
        "discount": _money(discount_total),
        "shipping": _money(shipping),
        "tax": _money(tax),
        "total": total,
        "item_count": count_items(cart),
        "skus": sku_summary(cart),
        "problems": problems,
    }


def format_invoice(invoice):
    lines = [
        f"Subtotal: ${invoice['subtotal']:.2f}",
        f"Discount: ${invoice['discount']:.2f}",
        f"Shipping: ${invoice['shipping']:.2f}",
        f"Tax: ${invoice['tax']:.2f}",
        f"Total: ${invoice['total']:.2f}",
    ]
    if invoice.get("problems"):
        lines.append("Problems: " + ", ".join(invoice["problems"]))
    return "\n".join(lines)


def summarize_invoices(invoices):
    total = 0.0
    tax = 0.0
    shipping = 0.0
    discounts = 0.0
    item_count = 0
    sku_counts = {}
    problem_count = 0
    for invoice in invoices:
        total += invoice.get("total", 0.0)
        tax += invoice.get("tax", 0.0)
        shipping += invoice.get("shipping", 0.0)
        discounts += invoice.get("discount", 0.0)
        item_count += invoice.get("item_count", 0)
        problem_count += len(invoice.get("problems", []))
        for sku, qty in invoice.get("skus", {}).items():
            sku_counts[sku] = sku_counts.get(sku, 0) + qty
    return {
        "invoice_count": len(invoices),
        "total": _money(total),
        "tax": _money(tax),
        "shipping": _money(shipping),
        "discount": _money(discounts),
        "item_count": item_count,
        "skus": dict(sorted(sku_counts.items())),
        "problem_count": problem_count,
    }


def checkout(cart, customer=None, coupon=None, shipping_address=None):
    invoice = calculate_invoice(cart, customer, coupon, shipping_address)
    return {
        "invoice": invoice,
        "receipt": format_invoice(invoice),
        "ok": not invoice["problems"],
    }
