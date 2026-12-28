"""Stream transformation for WEB_EVENTS.

Runs on every ingested batch and on the backfill, so it follows the stream
transformation rules: one top-level function, pandas/numpy only, no
module-level constants (the category list is inlined).
"""
import pandas as pd


def session_event_features(df: pd.DataFrame) -> pd.DataFrame:
    import numpy as np

    cats = ["ELEC", "OUTD", "HOME", "APPL", "BEAU", "TOYS", "SPRT", "BOOK", "PETS", "GRDN"]
    etype = df["EVENT_TYPE"].astype(str).str.lower()
    weight = np.where(etype == "purchase", 5.0, np.where(etype == "add_to_cart", 3.0, 1.0))
    cat = df["CATEGORY"].astype(str).str.upper()

    cols = {
        "SESSION_ID": df["SESSION_ID"],
        "EVENT_TS": df["EVENT_TS"],
        "EVT": np.ones(len(df), dtype="float64"),
        "CART": (etype == "add_to_cart").astype("float64").to_numpy(),
        "PRICE": df["PRICE"].astype("float64"),
    }
    for c in cats:
        cols["W_" + c] = np.where(cat == c, weight, 0.0)
    return pd.DataFrame(cols)
