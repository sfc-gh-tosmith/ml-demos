"""Functions the v2 feature views run inside Snowflake.

Each must follow the feature store's function rules: one top-level def, pandas / numpy / re
only, no lambdas, no module-level constants (the category list is inlined in each).
"""
import pandas as pd


def shop_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """SHOP_EVENTS -> per-event numeric columns for SESSION_STREAM_FV (runs at ingest and on backfill)."""
    import numpy as np

    cats = ["ELEC", "OUTD", "HOME", "APPL", "BEAU", "TOYS", "SPRT", "BOOK", "PETS", "GRDN"]
    etype = df["EVENT_TYPE"].astype(str).str.lower()
    is_view = (etype == "view").to_numpy()
    is_cart = etype.isin(["add_to_cart", "purchase"]).to_numpy()
    cat = df["CATEGORY"].astype(str).str.upper().to_numpy()
    # Live ingest passes Python datetimes, backfill passes pandas timestamps.
    ts = pd.to_datetime(df["EVENT_TS"], utc=True).dt.tz_localize(None)
    price = df["PRICE"].astype("float64")
    cols = {
        "SESSION_ID": df["SESSION_ID"],
        "EVENT_TS": ts,
        "PRODUCT_ID": df["PRODUCT_ID"],
        "CART_PID": df["PRODUCT_ID"].where(etype == "add_to_cart", None),
        "BUY_PID": df["PRODUCT_ID"].where(etype == "purchase", None),
        "EVT": np.ones(len(df), dtype="float64"),
        "IS_CART": is_cart.astype("float64"),
        "PRICE": price,
        "EPOCH": (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().astype("float64"),
    }
    for c in cats:
        cols["V_" + c] = ((cat == c) & is_view).astype("float64")
        cols["C_" + c] = ((cat == c) & is_cart).astype("float64")
    return pd.DataFrame(cols)


def session_vs_history(c360: pd.DataFrame, sess: pd.DataFrame) -> pd.DataFrame:
    """SESSION_SHIFT_RTFV: compare the live session with the shopper's history, at read time.

    Rows are aligned by position (row i of each frame is the same request). Missing history
    (anonymous shopper) or a brand-new session arrives as NaN / None.
    """
    import re

    import numpy as np

    cats = ["ELEC", "OUTD", "HOME", "APPL", "BEAU", "TOYS", "SPRT", "BOOK", "PETS", "GRDN"]
    n = len(sess)
    hist = np.column_stack([c360["H_" + c].astype("float64").to_numpy() for c in cats])
    has_hist = ~np.isnan(hist).all(axis=1)
    hist = np.nan_to_num(hist)
    v30 = np.nan_to_num(np.column_stack([sess["V_" + c + "_30M"].astype("float64").to_numpy() for c in cats]))
    c30 = np.nan_to_num(np.column_stack([sess["C_" + c + "_30M"].astype("float64").to_numpy() for c in cats]))
    v5 = np.nan_to_num(np.column_stack([sess["V_" + c + "_5M"].astype("float64").to_numpy() for c in cats]))
    eng = v30 + 3.0 * c30
    tot = eng.sum(axis=1)
    share = eng / np.where(tot > 0, tot, 1.0)[:, None]
    tot5 = v5.sum(axis=1)
    share5 = v5 / np.where(tot5 > 0, tot5, 1.0)[:, None]
    top_idx = eng.argmax(axis=1)
    sess_top = np.where(tot > 0, np.array(cats, dtype=object)[top_idx], "")
    match = np.where((tot > 0) & has_hist, (share * hist).sum(axis=1), np.nan)
    shift = np.where((tot5 > 0) & has_hist, np.clip((share5 - hist).max(axis=1), 0.0, 1.0), 0.0)
    hist_price = c360["HIST_ITEM_PRICE"].astype("float64").to_numpy()
    sess_price = sess["AVG_PRICE_30M"].astype("float64").to_numpy()
    ok = ~np.isnan(hist_price) & ~np.isnan(sess_price) & (np.nan_to_num(hist_price) > 0)
    price_ratio = np.where(ok, np.nan_to_num(sess_price) / np.where(ok, hist_price, 1.0), np.nan)

    # Online reads return lists; offline reads return the list as a JSON string. Nested defs and
    # lambdas aren't allowed here, so the conversion is written out per column.
    id_cols = {}
    for src, dst in (("RECENT_PIDS", "RECENT_PIDS_STR"), ("CART_PIDS", "CART_PIDS_STR"),
                     ("BOUGHT_PIDS", "BOUGHT_PIDS_STR")):
        vals = []
        for v in list(sess[src]):
            if isinstance(v, str):
                vals.append("|".join(re.findall(r'"([^"]+)"', v)))
            elif isinstance(v, (list, tuple, np.ndarray)):
                vals.append("|".join(str(x) for x in v))
            else:
                vals.append("")
        id_cols[dst] = pd.Series(vals[:n], dtype="object")

    return pd.DataFrame({
        "SESS_TOP_CAT": pd.Series(sess_top, dtype="object").astype(str),
        "SESS_TOP_SHARE": pd.Series(np.where(tot > 0, share.max(axis=1), 0.0), dtype="float64"),
        "HISTORY_MATCH": pd.Series(match, dtype="float64"),
        "INTENT_SHIFT": pd.Series(shift, dtype="float64"),
        "PRICE_VS_HIST": pd.Series(price_ratio, dtype="float64"),
        "HAS_HISTORY": pd.Series(has_hist.astype("float64"), dtype="float64"),
        **id_cols,
    })


def cart_context(request: pd.DataFrame, sess: pd.DataFrame) -> pd.DataFrame:
    """CART_CONTEXT_RTFV: free-shipping gap from the cart subtotal the app sends with the request."""
    import numpy as np

    subtotal = request["CART_SUBTOTAL"].astype("float64").fillna(0.0).reset_index(drop=True)
    carts = sess["CARTS_30M"].astype("float64").fillna(0.0).reset_index(drop=True)
    gap = np.clip(75.0 - subtotal.to_numpy(), 0.0, None)
    return pd.DataFrame({
        "FREE_SHIP_GAP": pd.Series(gap, dtype="float64"),
        "FREE_SHIP_UNLOCKED": pd.Series((gap == 0).astype("float64"), dtype="float64"),
        "CART_ADDS_30M": pd.Series(carts.to_numpy(), dtype="float64"),
    })


def weather_context(request: pd.DataFrame, c360: pd.DataFrame) -> pd.DataFrame:
    """WEATHER_CONTEXT_RTFV: classify live local weather and match it with the shopper's C360 profile."""
    import numpy as np

    temp = request["TEMP_F"].astype("float64").fillna(65.0).reset_index(drop=True).to_numpy()
    precip = request["PRECIP_MM"].astype("float64").fillna(0.0).reset_index(drop=True).to_numpy()
    wcode = request["WEATHER_CODE"].astype("float64").fillna(0.0).reset_index(drop=True).to_numpy()
    tier = c360["HIST_PRICE_TIER"].astype("float64").fillna(1.5).reset_index(drop=True).to_numpy()
    h_outd = c360["H_OUTD"].astype("float64").fillna(0.0).reset_index(drop=True).to_numpy()
    h_home = c360["H_HOME"].astype("float64").fillna(0.0).reset_index(drop=True).to_numpy()

    is_wet = (precip > 0.2) | ((wcode >= 51) & (wcode <= 67)) | ((wcode >= 80) & (wcode <= 99))
    is_snow = ((wcode >= 71) & (wcode <= 77)) | (wcode == 85) | (wcode == 86) | (temp <= 34.0)
    is_cold = (temp <= 48.0) & (~is_snow)
    is_hot = (temp >= 76.0) & (~is_wet)

    buckets = np.where(is_snow, "snow_freezing",
              np.where(is_wet, "rainy",
              np.where(is_cold, "cold",
              np.where(is_hot, "warm_sunny", "mild"))))

    # Weather-specific curated product candidates matched to catalog SKUs
    sku_lists = []
    for b in buckets:
        if b == "snow_freezing":
            sku_lists.append("OUTD-002|APPL-010|APPL-004|APPL-015|APPL-009|HOME-012|HOME-005|OUTD-014|BEAU-003|PETS-015")
        elif b == "rainy":
            sku_lists.append("OUTD-013|APPL-005|PETS-011|APPL-006|HOME-003|HOME-012|BOOK-001|TOYS-002|OUTD-005|HOME-005")
        elif b == "cold":
            sku_lists.append("APPL-010|APPL-004|APPL-014|APPL-009|APPL-015|OUTD-002|HOME-012|HOME-003|BEAU-006|OUTD-004")
        elif b == "warm_sunny":
            sku_lists.append("BEAU-004|APPL-012|APPL-013|APPL-001|OUTD-006|OUTD-012|OUTD-007|SPRT-013|SPRT-012|GRDN-003")
        else:
            sku_lists.append("APPL-002|APPL-011|OUTD-010|OUTD-003|SPRT-007|GRDN-001|GRDN-014|PETS-004|APPL-001|OUTD-001")

    indoor_bias = np.where(is_wet | is_snow, 0.7 + 0.3 * h_home, 0.25 + 0.3 * h_home)
    outdoor_ready = np.where((~is_wet) & (~is_snow) & (temp >= 45.0), 0.7 + 0.3 * h_outd, 0.2 + 0.3 * h_outd)
    return pd.DataFrame({
        "WEATHER_BUCKET": pd.Series(buckets, dtype="object").astype(str),
        "WEATHER_SKUS": pd.Series(sku_lists, dtype="object").astype(str),
        "TARGET_PRICE_TIER": pd.Series(np.round(tier, 2), dtype="float64"),
        "INDOOR_BIAS": pd.Series(np.round(indoor_bias, 2), dtype="float64"),
        "OUTDOOR_READY": pd.Series(np.round(outdoor_ready, 2), dtype="float64"),
    })
