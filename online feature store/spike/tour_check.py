"""Run the guided tour's clicks through the local v2 server, the way the page does (no Snowflake login).

  .venv/bin/python spike/tour_check.py      (server_v2.py must be running on :8766)
"""
import json
import time
import uuid
from datetime import datetime, timedelta, timezone

import httpx

BASE = "http://localhost:8766"
cat = httpx.get(f"{BASE}/api/catalog").json()
by_id = {p["PRODUCT_ID"]: p for p in cat["products"]}
TOUR = [("OUTD-002", "view"), ("HOME-002", "view"), ("HOME-001", "view"), ("HOME-015", "add_to_cart")]


def events(sid, pid, kind):
    p = by_id[pid]
    now = datetime.now(timezone.utc)
    kinds = ["view"] if kind == "view" else ["view", kind]
    return [{"SESSION_ID": sid, "EVENT_TS": (now + timedelta(milliseconds=i)).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
             "EVENT_TYPE": k, "PRODUCT_ID": pid, "CATEGORY": p["CATEGORY"], "PRICE": p["PRICE"]} for i, k in enumerate(kinds)]


def summary(label, r, t_ms):
    pred = r["prediction"]
    cats = sorted(pred["category_scores"].items(), key=lambda kv: -kv[1])[:3]
    picks = [t["product_id"] for t in pred["top_products"][:6]]
    tiers = [by_id[p]["PRICE_TIER"] for p in picks]
    rt = r["features"]["tiers"]["realtime"]
    print(f"{label:<34} {t_ms:5.0f} ms  hero={pred['top_category']} "
          f"({', '.join(f'{k} {v:.0%}' for k, v in cats)})  picks={picks} avg_tier={sum(tiers) / len(tiers):.1f}"
          f"  shift={rt.get('INTENT_SHIFT')}  ship_gap={r['cart'].get('FREE_SHIP_GAP')}"
          + (f"  visible={r['visible_ms']} ms fresh={r['fresh']}" if "visible_ms" in r else ""))
    return picks


sid = "S-web-" + uuid.uuid4().hex[:8]
cart = 0.0
t0 = time.perf_counter()
r = httpx.post(f"{BASE}/api/personalize", json={"customer_id": "C-ALEX", "session_id": sid, "cart_subtotal": 0}, timeout=30).json()
summary("page load (Alex, no clicks)", r, (time.perf_counter() - t0) * 1000)
for pid, kind in TOUR:
    time.sleep(3)
    if kind != "view":
        cart += by_id[pid]["PRICE"]
    t0 = time.perf_counter()
    r = httpx.post(f"{BASE}/api/track", json={"customer_id": "C-ALEX", "session_id": sid, "cart_subtotal": cart,
                                              "events": events(sid, pid, kind)}, timeout=30).json()
    if "error" in r:
        raise SystemExit(r["error"])
    picks = summary(f"{kind} {by_id[pid]['NAME']}", r, (time.perf_counter() - t0) * 1000)
assert "HOME-015" not in picks, "carted product was recommended"
anon = httpx.post(f"{BASE}/api/personalize", json={"customer_id": "ANON", "session_id": sid, "cart_subtotal": cart}, timeout=30).json()
summary("same clicks, anonymous", anon, 0)
print("tiers returned:", {k: len(v) for k, v in r["features"]["tiers"].items()})
