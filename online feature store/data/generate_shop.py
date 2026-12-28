"""Generate the v2 synthetic retail data: catalog, customers (identity spine), order history, and sessions.

Writes (all permanent tables in ML_DEMO.STREAMING_FEATURE_STORE):
  SHOP_PRODUCTS          150 products: category, brand, price tier, kit (products bought together)
  SHOP_CUSTOMERS         known shoppers, including the named demo personas
  SHOP_ORDERS            order lines; every order is at least 35 days old, before any session
  SHOP_SESSIONS          one row per session: SESSION_ID -> CUSTOMER_ID ('ANON' when not logged in)
  SHOP_EVENTS_BACKFILL   clickstream with exactly the SHOP_EVENTS stream source columns

What the shoppers do (so a model has more to learn than "most-clicked category"):
  - Known shoppers browse their usual categories 70% of the time; otherwise a gift or new interest.
  - Products are picked by price tier and favorite brand, and often from the same kit as the last one.
  - About 12% of clicks are stray (random category, not followed up); about 35% of sessions switch intent.
  - Add-to-cart and buy always follow a view of the same product 1 ms earlier, as the storefront sends them.
"""
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (ANON_CUSTOMER, BRANDS, BRAND_CODES, CATEGORIES, CAT_CODES, PERSONAS,  # noqa: E402
                    SCHEMA_FQN, get_session)
from generate_synthetic import PRODUCT_NAMES, PRICE_RANGE, AFFINITY  # noqa: E402

RNG = np.random.default_rng(2026)
N_CUSTOMERS = 5000
N_SESSIONS = 24000
LOGGED_IN_SHARE = 0.6
STRAY_P, SHIFT_P, KIT_P, CART_P, BUY_P = 0.12, 0.35, 0.45, 0.15, 0.03
CAT_POP = np.array([1.4, 1.2, 1.1, 1.3, 0.8, 0.7, 1.0, 0.6, 0.8, 0.7])
CAT_POP = CAT_POP / CAT_POP.sum()
FIRST_NAMES = ["Sam", "Riley", "Casey", "Morgan", "Taylor", "Jamie", "Avery", "Quinn", "Drew", "Reese",
               "Skyler", "Rowan", "Emerson", "Hayden", "Parker", "Blake", "Cameron", "Dakota", "Finley", "Sage"]


def build_products() -> pd.DataFrame:
    rows = []
    for ci, (code, cat_name, color, emoji) in enumerate(CATEGORIES):
        lo, hi = PRICE_RANGE[code]
        tiers = RNG.permutation(np.repeat(np.arange(4), 4)[:15])
        for i, name in enumerate(PRODUCT_NAMES[code]):
            tier = int(tiers[i])
            price = lo + (hi - lo) * (tier + RNG.uniform(0.1, 0.9)) / 4
            brand = BRAND_CODES[int(RNG.integers(len(BRAND_CODES)))]
            rows.append({
                "PRODUCT_ID": f"{code}-{i + 1:03d}", "NAME": name, "CATEGORY": code, "CATEGORY_NAME": cat_name,
                "BRAND": brand, "BRAND_NAME": dict(BRANDS)[brand], "PRICE": round(price, 2) - 0.01,
                "PRICE_TIER": tier, "KIT": i // 5, "COLOR": color, "EMOJI": emoji,
                "POPULARITY": float(round(RNG.gamma(2.0, 50.0), 1)),
            })
    return pd.DataFrame(rows)


def product_weights(products: pd.DataFrame) -> dict:
    """P(product | category, shopper price tier, favorite brand); brand index 8 means no preference."""
    w = {}
    pop = products["POPULARITY"].to_numpy() ** 0.3
    for code in CAT_CODES:
        idx = np.where(products["CATEGORY"].to_numpy() == code)[0]
        tiers = products["PRICE_TIER"].to_numpy()[idx]
        brands = products["BRAND"].to_numpy()[idx]
        for t in range(4):
            for b in range(len(BRAND_CODES) + 1):
                v = np.exp(-1.2 * np.abs(tiers - t)) * pop[idx]
                if b < len(BRAND_CODES):
                    v = v * np.where(brands == BRAND_CODES[b], 1.8, 1.0)
                w[(code, t, b)] = (idx, v / v.sum())
    return w


def build_customers():
    prefs, tiers, brands = {}, {}, {}
    rows = []
    for p in PERSONAS:
        cid = p["CUSTOMER_ID"]
        prefs[cid] = np.array([p["PREFS"].get(c, 0.0) for c in CAT_CODES])
        tiers[cid] = p["PRICE_TIER"]
        brands[cid] = BRAND_CODES.index(p["BRAND"])
        rows.append({"CUSTOMER_ID": cid, "FIRST_NAME": p["FIRST_NAME"], "LOYALTY_TIER": p["LOYALTY"],
                     "SIGNUP_DATE": (datetime(2022, 3, 1) + timedelta(days=int(RNG.integers(0, 400)))).date()})
    for i in range(N_CUSTOMERS):
        cid = f"C-{i + 1:05d}"
        k = int(RNG.choice([1, 2, 3], p=[0.3, 0.45, 0.25]))
        v = np.zeros(len(CAT_CODES))
        chosen = RNG.choice(len(CAT_CODES), size=k, replace=False, p=CAT_POP)
        v[chosen] = RNG.dirichlet(np.ones(k) * 2.0)
        prefs[cid] = v
        tiers[cid] = int(RNG.choice(4, p=[0.25, 0.35, 0.25, 0.15]))
        brands[cid] = int(RNG.integers(len(BRAND_CODES))) if RNG.random() < 0.6 else len(BRAND_CODES)
        rows.append({"CUSTOMER_ID": cid, "FIRST_NAME": FIRST_NAMES[i % len(FIRST_NAMES)], "LOYALTY_TIER": 0,
                     "SIGNUP_DATE": (datetime(2021, 1, 1) + timedelta(days=int(RNG.integers(0, 1400)))).date()})
    return pd.DataFrame(rows), prefs, tiers, brands


def pick(weights, products, cat, tier, brand):
    idx, p = weights[(cat, tier, brand)]
    return int(RNG.choice(idx, p=p))


def build_orders(customers, prefs, tiers, brands, products, weights, history_end):
    rows = []
    persona_ids = {p["CUSTOMER_ID"] for p in PERSONAS}
    for cid in customers["CUSTOMER_ID"]:
        n_orders = int(RNG.integers(18, 26)) if cid in persona_ids else int(np.clip(RNG.geometric(0.18), 1, 40))
        for o in range(n_orders):
            ts = history_end - timedelta(days=float(RNG.uniform(0, 700)))
            oid = f"O-{uuid.uuid4().hex[:10]}"
            for _ in range(int(RNG.choice([1, 2, 3], p=[0.55, 0.3, 0.15]))):
                cat = CAT_CODES[int(RNG.choice(len(CAT_CODES), p=prefs[cid]))] if RNG.random() < 0.85 \
                    else CAT_CODES[int(RNG.choice(len(CAT_CODES), p=CAT_POP))]
                pi = pick(weights, products, cat, tiers[cid], brands[cid])
                prod = products.iloc[pi]
                ret_p = 0.15 if cat == "APPL" else 0.06
                rows.append({"ORDER_ID": oid, "CUSTOMER_ID": cid, "ORDER_TS": ts, "PRODUCT_ID": prod.PRODUCT_ID,
                             "CATEGORY": cat, "BRAND": prod.BRAND, "PRICE": float(prod.PRICE),
                             "PRICE_TIER": int(prod.PRICE_TIER), "RETURNED": bool(RNG.random() < ret_p)})
    orders = pd.DataFrame(rows)
    # Loyalty tier from lifetime spend for non-persona customers.
    spend = orders.groupby("CUSTOMER_ID")["PRICE"].sum()
    q = spend.quantile([0.5, 0.8, 0.95]).to_numpy()
    tier = pd.Series(np.searchsorted(q, spend.to_numpy()), index=spend.index)
    customers["LOYALTY_TIER"] = [
        c["LOYALTY_TIER"] if c["CUSTOMER_ID"] in persona_ids else int(tier.get(c["CUSTOMER_ID"], 0))
        for _, c in customers.iterrows()]
    return orders


def build_sessions(customers, prefs, tiers, brands, products, weights, start, end):
    cats = products["CATEGORY"].to_numpy()
    kits = products["KIT"].to_numpy()
    pids = products["PRODUCT_ID"].to_numpy()
    prices = products["PRICE"].to_numpy()
    cust_ids = customers["CUSTOMER_ID"].to_numpy()
    sess_rows, ev = [], {k: [] for k in ("SESSION_ID", "EVENT_TS", "EVENT_TYPE", "PRODUCT_ID", "CATEGORY", "PRICE")}
    span = (end - start).total_seconds() - 3600
    for _ in range(N_SESSIONS):
        sid = "S-" + uuid.uuid4().hex[:12]
        if RNG.random() < LOGGED_IN_SHARE:
            cid = str(cust_ids[int(RNG.integers(len(cust_ids)))])
            pref, tier, brand = prefs[cid], tiers[cid], brands[cid]
        else:
            cid = ANON_CUSTOMER
            k = int(RNG.choice([1, 2], p=[0.6, 0.4]))
            pref = np.zeros(len(CAT_CODES))
            pref[RNG.choice(len(CAT_CODES), size=k, replace=False, p=CAT_POP)] = 1.0 / k
            tier = int(RNG.choice(4, p=[0.25, 0.35, 0.25, 0.15]))
            brand = len(BRAND_CODES)
        intent = CAT_CODES[int(RNG.choice(len(CAT_CODES), p=pref))] if RNG.random() < 0.7 \
            else CAT_CODES[int(RNG.choice(len(CAT_CODES), p=CAT_POP))]
        n = int(np.clip(RNG.negative_binomial(3, 0.2), 3, 30))
        shift_at = int(RNG.integers(3, n - 1)) if (n > 5 and RNG.random() < SHIFT_P) else None
        r = RNG.random()
        second = AFFINITY[intent][int(RNG.integers(2))] if r < 0.5 else (
            CAT_CODES[int(RNG.choice(len(CAT_CODES), p=pref))] if r < 0.75
            else CAT_CODES[int(RNG.choice(len(CAT_CODES), p=CAT_POP))])
        t = start + timedelta(seconds=float(RNG.uniform(0, span)))
        sess_rows.append({"SESSION_ID": sid, "CUSTOMER_ID": cid, "START_TS": t})
        last = None
        for k in range(n):
            current = second if (shift_at is not None and k >= shift_at) else intent
            stray = RNG.random() < STRAY_P
            if stray:
                cat = CAT_CODES[int(RNG.choice(len(CAT_CODES), p=CAT_POP))]
                pi = int(RNG.choice(np.where(cats == cat)[0]))
            else:
                cat = current
                same_kit = np.where((cats == cat) & (kits == kits[last]) & (np.arange(len(pids)) != last))[0] \
                    if last is not None and cats[last] == cat else np.array([], dtype=int)
                pi = int(RNG.choice(same_kit)) if len(same_kit) and RNG.random() < KIT_P \
                    else pick(weights, products, cat, tier, brand)
                last = pi
            types = ["view"]
            if not stray:
                u = RNG.random()
                if u < BUY_P:
                    types.append("purchase")
                elif u < BUY_P + CART_P:
                    types.append("add_to_cart")
            for j, et in enumerate(types):
                ev["SESSION_ID"].append(sid)
                ev["EVENT_TS"].append(t + timedelta(milliseconds=j))
                ev["EVENT_TYPE"].append(et)
                ev["PRODUCT_ID"].append(pids[pi])
                ev["CATEGORY"].append(cat)
                ev["PRICE"].append(float(prices[pi]))
            gap = float(RNG.gamma(2.0, 12.0)) + 2.0
            if RNG.random() < 0.06:
                gap += float(RNG.uniform(90, 360))
            t += timedelta(seconds=gap, milliseconds=int(RNG.integers(1, 999)))
    events = pd.DataFrame(ev)
    events["EVENT_TS"] = pd.to_datetime(events["EVENT_TS"])
    return pd.DataFrame(sess_rows), events


def main():
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    session_start, session_end = now - timedelta(days=28), now - timedelta(hours=1)
    history_end = session_start - timedelta(days=7)

    products = build_products()
    weights = product_weights(products)
    customers, prefs, tiers, brands = build_customers()
    orders = build_orders(customers, prefs, tiers, brands, products, weights, history_end)
    sessions, events = build_sessions(customers, prefs, tiers, brands, products, weights, session_start, session_end)
    assert orders["ORDER_TS"].max() < events["EVENT_TS"].min(), "order history must predate every session"

    print(f"products={len(products)} customers={len(customers)} order_lines={len(orders)} "
          f"sessions={len(sessions)} logged_in={float((sessions.CUSTOMER_ID != ANON_CUSTOMER).mean()):.2f} "
          f"events={len(events)} {events.EVENT_TYPE.value_counts().to_dict()}")

    session = get_session()
    ddl = {
        "SHOP_PRODUCTS": "PRODUCT_ID STRING, NAME STRING, CATEGORY STRING, CATEGORY_NAME STRING, BRAND STRING, "
                         "BRAND_NAME STRING, PRICE DOUBLE, PRICE_TIER INT, KIT INT, COLOR STRING, EMOJI STRING, "
                         "POPULARITY DOUBLE",
        "SHOP_CUSTOMERS": "CUSTOMER_ID STRING, FIRST_NAME STRING, LOYALTY_TIER INT, SIGNUP_DATE DATE",
        "SHOP_ORDERS": "ORDER_ID STRING, CUSTOMER_ID STRING, ORDER_TS TIMESTAMP_NTZ, PRODUCT_ID STRING, "
                       "CATEGORY STRING, BRAND STRING, PRICE DOUBLE, PRICE_TIER INT, RETURNED BOOLEAN",
        "SHOP_SESSIONS": "SESSION_ID STRING, CUSTOMER_ID STRING, START_TS TIMESTAMP_NTZ",
        "SHOP_EVENTS_BACKFILL": "SESSION_ID STRING, EVENT_TS TIMESTAMP_NTZ, EVENT_TYPE STRING, PRODUCT_ID STRING, "
                                "CATEGORY STRING, PRICE DOUBLE",
    }
    frames = {"SHOP_PRODUCTS": products, "SHOP_CUSTOMERS": customers, "SHOP_ORDERS": orders,
              "SHOP_SESSIONS": sessions, "SHOP_EVENTS_BACKFILL": events}
    for name, cols in ddl.items():
        session.sql(f"CREATE OR REPLACE TABLE {SCHEMA_FQN}.{name} ({cols})").collect()
        session.write_pandas(frames[name], name, overwrite=False, use_logical_type=True)
        n = session.sql(f"SELECT COUNT(*) FROM {SCHEMA_FQN}.{name}").collect()[0][0]
        print(f"  {name}: {n} rows")


if __name__ == "__main__":
    main()
