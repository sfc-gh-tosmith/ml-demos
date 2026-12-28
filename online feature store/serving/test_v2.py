"""Test SHOPPER_REC_SVC over REST with only the PAT from .env (no Snowflake login).

  uv run python serving/test_v2.py <model ingress host>

Story: Alex (outdoor shopper, premium tier) starts a session, clicks one Home & Kitchen product,
then two more and adds one to the cart. Each step calls the service with only CUSTOMER_ID and
SESSION_ID. The last step also runs the same session as an anonymous shopper, and checks that
the ID-only call matches a call with every feature passed explicitly (from the Query API).
"""
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import CAT_CODES, REC_FG, SHOP_STREAM, V2_VERSION, load_env  # noqa: E402

sys.path.insert(0, str(ROOT / "model"))
from ranker_features import USER_COLUMNS  # noqa: E402

load_env()
eps = json.loads((ROOT / "storefront" / ".endpoints.json").read_text())["endpoints"]
model_url = "https://" + sys.argv[1].replace("https://", "") if len(sys.argv) > 1 else eps.get("rec_model")
headers = {"Authorization": f'Snowflake Token="{os.environ["SNOWFLAKE_PAT"]}"', "Content-Type": "application/json"}
http = httpx.Client(headers=headers, timeout=60.0)
products = {p["PRODUCT_ID"]: p for p in json.loads((ROOT / "storefront" / ".endpoints.json").read_text())
            .get("shop_products", [])}


def predict(cid, sid, extra=None):
    cols, row = ["CUSTOMER_ID", "SESSION_ID"], [cid, sid]
    for k, v in (extra or {}).items():
        cols.append(k)
        row.append(v)
    t0 = time.perf_counter()
    r = http.post(f"{model_url}/predict", json={"dataframe_split": {"index": [0], "columns": cols, "data": [row]}})
    ms = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        raise SystemExit(f"predict HTTP {r.status_code}: {r.text[:600]}")
    out = r.json()["data"][0][1]
    return out, ms


def show(label, out, ms):
    cats = dict(x.split(":") for x in out["CATEGORY_SCORES"].split("|"))
    top3 = sorted(cats.items(), key=lambda kv: -float(kv[1]))[:3]
    prods = [x.split(":")[0] for x in out["TOP_PRODUCTS"].split("|")][:6]
    print(f"{label:<44} {ms:5.0f} ms  top={out['TOP_CATEGORY']}  "
          f"{', '.join(f'{k} {float(v):.0%}' for k, v in top3)}  picks={prods}")
    return prods


def ingest(sid, clicks):
    """clicks: (event_type, product_id, price); stamped at send time like the storefront does."""
    base = datetime.now(timezone.utc)
    recs = [{"SESSION_ID": sid, "EVENT_TS": (base + timedelta(milliseconds=i)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
             "EVENT_TYPE": et, "PRODUCT_ID": pid, "CATEGORY": pid.split("-")[0], "PRICE": price}
            for i, (et, pid, price) in enumerate(clicks)]
    r = http.post(f"{eps['ingest']}/api/v1/ingest", json={"records": {SHOP_STREAM: recs}})
    if r.status_code not in (200, 503):
        raise SystemExit(f"ingest HTTP {r.status_code}: {r.text[:400]}")
    time.sleep(0.4)


def query_group(cid, sid):
    r = http.post(f"{eps['query']}/api/v1/query", json={
        "name": REC_FG, "version": V2_VERSION, "object_type": "feature_group",
        "metadata_options": {"include_names": True},
        "request_rows": [{"entity": {"CUSTOMER_ID": cid, "SESSION_ID": sid}}]})
    r.raise_for_status()
    body = r.json()
    names = [f["name"] for f in body["metadata"]["features"]]
    return dict(zip(names, body["results"][0]["features"]))


sid = "S-test-" + uuid.uuid4().hex[:8]
predict("C-ALEX", sid)  # warm the connection
show("Alex, no clicks yet", *predict("C-ALEX", sid))

ingest(sid, [("view", "OUTD-002", 192.45)])
time.sleep(2)
ingest(sid, [("view", "OUTD-003", 235.88)])
show("Alex + 2 Outdoor clicks (sleeping bag, poles)", *predict("C-ALEX", sid))

time.sleep(2)
ingest(sid, [("view", "HOME-002", 254.99)])
show("... + 1 stray Home click (chef's knife)", *predict("C-ALEX", sid))

for clicks in ([("view", "HOME-001", 200.64)], [("view", "HOME-015", 277.77), ("add_to_cart", "HOME-015", 277.77)]):
    time.sleep(2)
    ingest(sid, clicks)
picks = show("... + 2 more Home clicks, spice rack in cart", *predict("C-ALEX", sid))
assert "HOME-015" not in picks, "carted product should not be recommended"
show("same session, anonymous shopper", *predict("ANON", sid))

feats = query_group("C-ALEX", sid)
explicit = {k: feats.get(k) for k in USER_COLUMNS}
by_ids, _ = predict("C-ALEX", sid)
full, _ = predict("C-ALEX", sid, explicit)
same = by_ids["TOP_PRODUCTS"] == full["TOP_PRODUCTS"]
print(f"\nID-only call matches all-features call: {same}")
if not same:
    print("  ids :", by_ids["TOP_PRODUCTS"][:120])
    print("  full:", full["TOP_PRODUCTS"][:120])

lat = []
for _ in range(10):
    lat.append(predict("C-ALEX", sid)[1])
lat.sort()
print(f"predict latency from this laptop: p50={lat[5]:.0f} ms  max={lat[-1]:.0f} ms")
print("features seen by the model (non-empty):",
      {k: v for k, v in explicit.items() if v not in (None, 0, 0.0, "") and not k.startswith("H_")})
