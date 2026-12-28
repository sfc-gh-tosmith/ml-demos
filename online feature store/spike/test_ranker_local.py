"""Local check of ranker_features and the training-point logic on generated data (no Snowflake)."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "data"), str(ROOT / "model"), str(ROOT / "feature_store")]
import generate_shop as g  # noqa: E402
import ranker_features as rf  # noqa: E402
import train_v2 as t  # noqa: E402

products = g.build_products()
weights = g.product_weights(products)
customers, prefs, tiers, brands = g.build_customers()
g.N_SESSIONS = 300
start = datetime(2026, 12, 1)
sessions, events = g.build_sessions(customers, prefs, tiers, brands, products, weights, start, start + timedelta(days=2))
spine = t.build_spine(events, sessions, np.random.default_rng(1))
print("spine", spine.shape, spine.KIND.value_counts().to_dict())
# every warm point: next view strictly after TS, previous view before TS
v = events[events.EVENT_TYPE == "view"]
bad = 0
for _, r in spine[spine.KIND == "warm"].head(200).iterrows():
    ts = v[v.SESSION_ID == r.SESSION_ID].EVENT_TS
    before, after = ts[ts < r.TS], ts[ts >= r.TS]
    nxt = v[(v.SESSION_ID == r.SESSION_ID) & (v.EVENT_TS >= r.TS)].PRODUCT_ID.head(5).tolist()
    bad += (len(before) == 0) or ("|".join(nxt) != r.LABEL_PIDS)
print("warm label/boundary mismatches:", bad)

cat = rf.Catalog(products)
users = pd.DataFrame([
    {**{f"H_{c}": (0.7 if c == "OUTD" else 0.03) for c in rf.CATS}, "HIST_TOP_CAT": "OUTD", "FAV_BRAND": "SM",
     "HIST_PRICE_TIER": 3.0, "HAS_HISTORY": 1.0, "V_HOME_30M": 3.0, "V_HOME_5M": 3.0, "C_HOME_30M": 1.0,
     "EVENTS_30M": 4.0, "SESS_TOP_CAT": "HOME", "RECENT_PIDS_STR": "HOME-001|HOME-002", "CART_PIDS_STR": "HOME-002",
     "BOUGHT_PIDS_STR": ""},
    {"HIST_TOP_CAT": None, "FAV_BRAND": None, "RECENT_PIDS_STR": "", "CART_PIDS_STR": "", "BOUGHT_PIDS_STR": ""},
])
X, uidx, pidx, blocked = rf.build(users, cat)
print("X", X.shape, "features", len(rf.FEATURES), "blocked", int(blocked.sum()))
assert X.shape[1] == len(rf.FEATURES)
out = rf.rank(users, cat, lambda X: X[:, rf.FEATURES.index("P_SESS_SHARE")] + 0.01 * X[:, 1])
print(out.to_string())
assert "HOME-002" not in out.iloc[0].TOP_PRODUCTS
print("ok")
