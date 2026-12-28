"""Candidate features for the product ranker. Used in training and inside the deployed model,
so both score products from the same code. numpy / pandas only.

Input: one row per request with the SHOPPER_REC_FG columns. Output: one row per (request, product).
"""
import numpy as np
import pandas as pd

CATS = ["ELEC", "OUTD", "HOME", "APPL", "BEAU", "TOYS", "SPRT", "BOOK", "PETS", "GRDN"]
BRAND_CODES = ["NW", "AC", "BL", "SM", "CB", "FW", "KS", "LM"]
AFFINITY = {"OUTD": ["SPRT", "APPL"], "SPRT": ["OUTD", "APPL"], "HOME": ["GRDN", "BOOK"], "GRDN": ["HOME", "OUTD"],
            "ELEC": ["TOYS", "BOOK"], "TOYS": ["ELEC", "BOOK"], "APPL": ["BEAU", "SPRT"], "BEAU": ["APPL", "HOME"],
            "BOOK": ["HOME", "TOYS"], "PETS": ["HOME", "OUTD"]}

# Columns the model reads from the feature group (the model signature, besides the two keys).
USER_COLUMNS = (
    [f"H_{c}" for c in CATS]
    + ["LOYALTY_TIER", "HIST_ORDERS", "HIST_AOV", "HIST_PRICE_TIER", "HIST_TOP_CAT", "FAV_BRAND"]
    + [f"V_{c}_5M" for c in CATS] + [f"V_{c}_30M" for c in CATS] + [f"C_{c}_30M" for c in CATS]
    + ["EVENTS_5M", "EVENTS_30M", "CARTS_30M", "AVG_PRICE_30M"]
    + ["SESS_TOP_CAT", "SESS_TOP_SHARE", "HISTORY_MATCH", "INTENT_SHIFT", "PRICE_VS_HIST", "HAS_HISTORY",
       "RECENT_PIDS_STR", "CART_PIDS_STR", "BOUGHT_PIDS_STR"]
)
STRING_COLUMNS = ["HIST_TOP_CAT", "FAV_BRAND", "SESS_TOP_CAT", "RECENT_PIDS_STR", "CART_PIDS_STR", "BOUGHT_PIDS_STR"]

FEATURES = [
    "P_TIER", "P_POP_LOG", "P_CAT", "P_HIST_SHARE", "P_IS_HIST_TOP", "P_V5", "P_V30", "P_C30", "P_SESS_SHARE",
    "P_IS_SESS_TOP", "P_AFFINITY_SESS_TOP", "P_LAST_SAME_CAT", "P_LAST_SAME_KIT", "P_KIT_IN_RECENT",
    "P_IN_RECENT", "P_BRAND_FAV", "P_BRAND_IN_RECENT", "P_TIER_DIFF_HIST", "P_TIER_DIFF_SESS",
    "U_EVENTS_5M", "U_EVENTS_30M", "U_CARTS_30M", "U_HAS_HISTORY", "U_INTENT_SHIFT", "U_HISTORY_MATCH",
    "U_SESS_TOP_SHARE", "U_LOYALTY", "U_HIST_ORDERS", "U_PRICE_VS_HIST",
]


class Catalog:
    def __init__(self, products: pd.DataFrame):
        p = products.reset_index(drop=True)
        self.pids = p["PRODUCT_ID"].to_numpy()
        self.index = {pid: i for i, pid in enumerate(self.pids)}
        self.cat = np.array([CATS.index(c) for c in p["CATEGORY"]])
        self.kit = p["KIT"].to_numpy().astype(int)
        self.catkit = self.cat * 3 + self.kit
        self.tier = p["PRICE_TIER"].to_numpy().astype(float)
        self.brand = np.array([BRAND_CODES.index(b) for b in p["BRAND"]])
        self.pop_log = np.log1p(p["POPULARITY"].to_numpy().astype(float))
        self.n = len(p)
        aff = np.zeros((len(CATS), len(CATS)))
        for a, bs in AFFINITY.items():
            for b in bs:
                aff[CATS.index(a), CATS.index(b)] = 1.0
        self.aff = aff


def _num(users, col):
    return pd.to_numeric(users[col], errors="coerce").to_numpy(dtype="float64") if col in users else \
        np.full(len(users), np.nan)


def _ids(users, col, catalog):
    out = []
    for v in (users[col] if col in users else [None] * len(users)):
        s = v if isinstance(v, str) else ""
        out.append([catalog.index[x] for x in s.split("|") if x in catalog.index])
    return out


def _cat_index(users, col):
    vals = users[col] if col in users else [None] * len(users)
    return np.array([CATS.index(v) if isinstance(v, str) and v in CATS else -1 for v in vals])


def build(users: pd.DataFrame, catalog: Catalog):
    """Return (X, uidx, pidx, blocked) for every (request row, product) pair.

    blocked marks products already in the cart or bought this session; they're never recommended.
    """
    u = users.reset_index(drop=True)
    m, P = len(u), catalog.n
    uidx = np.repeat(np.arange(m), P)
    pidx = np.tile(np.arange(P), m)
    pc = catalog.cat[pidx]

    def mat(prefix, suffix=""):
        return np.nan_to_num(np.column_stack([_num(u, f"{prefix}{c}{suffix}") for c in CATS]))

    H, V5, V30, C30 = mat("H_"), mat("V_", "_5M"), mat("V_", "_30M"), mat("C_", "_30M")
    eng = V30 + 3.0 * C30
    tot = eng.sum(axis=1)
    share = eng / np.where(tot > 0, tot, 1.0)[:, None]
    has_hist = _num(u, "HAS_HISTORY")
    has_hist = np.where(np.isnan(has_hist), ~np.isnan(_num(u, "H_ELEC")), has_hist).astype(float)

    recent = _ids(u, "RECENT_PIDS_STR", catalog)
    cart = _ids(u, "CART_PIDS_STR", catalog)
    bought = _ids(u, "BOUGHT_PIDS_STR", catalog)
    in_recent = np.zeros((m, P))
    blocked = np.zeros((m, P), dtype=bool)
    kit_count = np.zeros((m, len(CATS) * 3))
    brand_count = np.zeros((m, len(BRAND_CODES)))
    last = np.full(m, -1)
    sess_tier = np.full(m, np.nan)
    for i in range(m):
        r = recent[i]
        if r:
            in_recent[i, r] = 1.0
            np.add.at(kit_count[i], catalog.catkit[r], 1.0)
            np.add.at(brand_count[i], catalog.brand[r], 1.0)
            last[i] = r[-1]  # last_distinct_n lists are oldest first
            sess_tier[i] = catalog.tier[r].mean()
        blocked[i, cart[i] + bought[i]] = True

    hist_top = _cat_index(u, "HIST_TOP_CAT")
    sess_top = _cat_index(u, "SESS_TOP_CAT")
    fav = np.array([BRAND_CODES.index(v) if isinstance(v, str) and v in BRAND_CODES else -1
                    for v in (u["FAV_BRAND"] if "FAV_BRAND" in u else [None] * m)])
    last_u = last[uidx]
    has_last = last_u >= 0
    hist_tier = _num(u, "HIST_PRICE_TIER")

    X = np.column_stack([
        catalog.tier[pidx], catalog.pop_log[pidx], pc.astype(float),
        np.where(has_hist[uidx] > 0, H[uidx, pc], np.nan),
        (hist_top[uidx] == pc).astype(float),
        V5[uidx, pc], V30[uidx, pc], C30[uidx, pc], share[uidx, pc],
        (sess_top[uidx] == pc).astype(float),
        np.where(sess_top[uidx] >= 0, catalog.aff[np.maximum(sess_top[uidx], 0), pc], 0.0),
        np.where(has_last, catalog.cat[np.maximum(last_u, 0)] == pc, False).astype(float),
        np.where(has_last, catalog.catkit[np.maximum(last_u, 0)] == catalog.catkit[pidx], False).astype(float),
        kit_count[uidx, catalog.catkit[pidx]] - in_recent[uidx, pidx],
        in_recent[uidx, pidx],
        (fav[uidx] == catalog.brand[pidx]).astype(float),
        brand_count[uidx, catalog.brand[pidx]],
        np.abs(catalog.tier[pidx] - hist_tier[uidx]),
        np.abs(catalog.tier[pidx] - sess_tier[uidx]),
        np.nan_to_num(_num(u, "EVENTS_5M"))[uidx], np.nan_to_num(_num(u, "EVENTS_30M"))[uidx],
        np.nan_to_num(_num(u, "CARTS_30M"))[uidx], has_hist[uidx],
        np.nan_to_num(_num(u, "INTENT_SHIFT"))[uidx], _num(u, "HISTORY_MATCH")[uidx],
        np.nan_to_num(_num(u, "SESS_TOP_SHARE"))[uidx], _num(u, "LOYALTY_TIER")[uidx],
        _num(u, "HIST_ORDERS")[uidx], _num(u, "PRICE_VS_HIST")[uidx],
    ]).astype("float32")
    return X, uidx, pidx, blocked.reshape(-1)


def rank(users: pd.DataFrame, catalog: Catalog, predict, top_k: int = 12) -> pd.DataFrame:
    """Score every product for each request row; return the top products and per-category interest."""
    X, uidx, pidx, blocked = build(users, catalog)
    m = len(users)
    scores = np.asarray(predict(X), dtype="float64").reshape(m, catalog.n)
    scores[blocked.reshape(m, catalog.n)] = -1.0
    rows = []
    for i in range(m):
        s = scores[i]
        order = np.argsort(-s)[:top_k]
        cat_score = np.zeros(len(CATS))
        for c in range(len(CATS)):
            vals = np.sort(s[(catalog.cat == c) & (s >= 0)])[::-1][:3]
            cat_score[c] = vals.mean() if len(vals) else 0.0
        cat_score = cat_score / cat_score.sum() if cat_score.sum() > 0 else np.full(len(CATS), 1.0 / len(CATS))
        rows.append({
            "TOP_PRODUCTS": "|".join(f"{catalog.pids[j]}:{s[j]:.4f}" for j in order),
            "CATEGORY_SCORES": "|".join(f"{CATS[c]}:{cat_score[c]:.4f}" for c in range(len(CATS))),
            "TOP_CATEGORY": CATS[int(cat_score.argmax())],
        })
    return pd.DataFrame(rows)
