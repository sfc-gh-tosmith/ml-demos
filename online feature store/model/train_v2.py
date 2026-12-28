"""Train and register SHOPPER_REC_MODEL. Runs inside Snowflake as a stored procedure (see train_v2.sql).

1. Training points come from the historical sessions. Each point's time is a minute boundary, and the
   shopper's next event comes after it. Offline features use only complete 1-minute tiles, so at a
   boundary they include every earlier event and nothing later, the same as the live store.
   Cold-start points (before a session's first click) are included too.
2. Batch + stream features come from generate_training_set. The real-time features come from the same
   session_vs_history function the SESSION_SHIFT_RTFV view runs online. SDK 2.10/2.11 can't build
   them through the feature group when the real-time view reads a tiled stream view.
3. LightGBM scores (shopper, product) pairs. Label: the product is viewed in the shopper's next 5 clicks.
4. Ranking metrics on held-out sessions vs. three baselines, by segment, saved to SHOP_MODEL_EVAL.
5. A CustomModel wraps the booster, the catalog, and ranker_features, so the service returns a ranked
   product list from one feature-group lookup.
"""
import os
import sys

import numpy as np
import pandas as pd

DB, SCHEMA, WH = "ML_DEMO", "STREAMING_FEATURE_STORE", "ML_DEMO_WH"
FQN = f"{DB}.{SCHEMA}"
HORIZON = 5
MAX_POINTS_PER_SESSION = 3
NEGATIVES = 30
TOP_K = 6
SEED = 7


def _import_dir():
    return sys._xoptions.get("snowflake_import_directory", os.path.dirname(os.path.abspath(__file__)))


sys.path.insert(0, _import_dir())
import ranker_features as rf  # noqa: E402
from transforms_v2 import session_vs_history  # noqa: E402


def build_spine(events: pd.DataFrame, sessions: pd.DataFrame, rng) -> pd.DataFrame:
    views = events[events["EVENT_TYPE"] == "view"].sort_values(["SESSION_ID", "EVENT_TS"])
    cust = dict(zip(sessions["SESSION_ID"], sessions["CUSTOMER_ID"]))
    rows = []
    for sid, g in views.groupby("SESSION_ID", sort=False):
        ts = g["EVENT_TS"].to_numpy()
        pids = g["PRODUCT_ID"].to_numpy()
        n = len(g)
        # Cold start: the minute boundary at or before the first click.
        b0 = pd.Timestamp(ts[0]).floor("min")
        rows.append((sid, cust[sid], b0, "|".join(pids[:HORIZON]), "cold"))
        candidates = []
        for k in range(n - 1):
            b = pd.Timestamp(ts[k]).ceil("min")
            if pd.Timestamp(ts[k + 1]) >= b and n - (k + 1) >= 2:
                candidates.append((k, b))
        if not candidates:
            continue
        pick = rng.choice(len(candidates), size=min(MAX_POINTS_PER_SESSION, len(candidates)), replace=False)
        for j in pick:
            k, b = candidates[j]
            rows.append((sid, cust[sid], b, "|".join(pids[k + 1:k + 1 + HORIZON]), "warm"))
    spine = pd.DataFrame(rows, columns=["SESSION_ID", "CUSTOMER_ID", "TS", "LABEL_PIDS", "KIND"])
    return spine.drop_duplicates(["SESSION_ID", "TS"]).reset_index(drop=True)


def add_realtime(train: pd.DataFrame) -> pd.DataFrame:
    hist = train[[f"H_{c}" for c in rf.CATS] + ["HIST_ITEM_PRICE"]].reset_index(drop=True)
    sess_cols = ([f"V_{c}_5M" for c in rf.CATS] + [f"V_{c}_30M" for c in rf.CATS] + [f"C_{c}_30M" for c in rf.CATS]
                 + ["AVG_PRICE_30M", "RECENT_PIDS", "CART_PIDS", "BOUGHT_PIDS"])
    rt = session_vs_history(hist, train[sess_cols].reset_index(drop=True))
    out = pd.concat([train.reset_index(drop=True), rt], axis=1)
    return out.drop(columns=["RECENT_PIDS", "CART_PIDS", "BOUGHT_PIDS"])


def positives(users, catalog):
    return [[catalog.index[p] for p in s.split("|") if p in catalog.index] for s in users["LABEL_PIDS"]]


def sample_pairs(users, catalog, rng, chunk=1500):
    Xs, ys = [], []
    for start in range(0, len(users), chunk):
        u = users.iloc[start:start + chunk].reset_index(drop=True)
        X, uidx, pidx, blocked = rf.build(u, catalog)
        pos = positives(u, catalog)
        y = np.zeros(len(u) * catalog.n, dtype=np.int8)
        keep = np.zeros(len(u) * catalog.n, dtype=bool)
        for i, ps in enumerate(pos):
            base = i * catalog.n
            y[[base + p for p in ps]] = 1
            keep[[base + p for p in ps]] = True
            neg = rng.choice(catalog.n, size=NEGATIVES, replace=False)
            keep[[base + p for p in neg if p not in ps]] = True
        keep &= ~blocked
        Xs.append(X[keep])
        ys.append(y[keep])
    return np.vstack(Xs), np.concatenate(ys)


def full_scores(users, catalog, predict, chunk=1000):
    out = []
    for start in range(0, len(users), chunk):
        u = users.iloc[start:start + chunk].reset_index(drop=True)
        X, _, _, blocked = rf.build(u, catalog)
        s = np.asarray(predict(X), dtype="float64")
        s[blocked] = -np.inf
        out.append(s.reshape(len(u), catalog.n))
    return np.vstack(out)


def baseline_scores(users, catalog, kind):
    m = len(users)
    pop = np.tile(catalog.pop_log / catalog.pop_log.max(), (m, 1))
    if kind == "popularity":
        return pop
    col = "HIST_TOP_CAT" if kind == "history_top_category" else "SESS_TOP_CAT"
    top = rf._cat_index(users, col)
    if kind == "history_top_category":
        # Shoppers with no history fall back to popularity.
        pass
    boost = (catalog.cat[None, :] == top[:, None]).astype(float)
    return pop + 10.0 * boost


def metrics(scores, pos_lists, top_k=TOP_K):
    hits, ndcg = [], []
    for s, ps in zip(scores, pos_lists):
        if not ps:
            continue
        top = np.argsort(-s)[:top_k]
        ps_set = set(ps)
        rel = [1.0 if j in ps_set else 0.0 for j in top]
        hits.append(1.0 if any(rel) else 0.0)
        dcg = sum(r / np.log2(i + 2) for i, r in enumerate(rel))
        ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(ps_set), top_k)))
        ndcg.append(dcg / ideal)
    return float(np.mean(hits)), float(np.mean(ndcg)), len(hits)


def segments(users, catalog):
    """cold: no clicks yet. stray: last click is outside the session's main category.
    shift: the next clicks' main category differs from the session's. steady: everything else."""
    seg = []
    sess_top = rf._cat_index(users, "SESS_TOP_CAT")
    recent = rf._ids(users, "RECENT_PIDS_STR", catalog)
    for i, (ev, lab) in enumerate(zip(pd.to_numeric(users["EVENTS_30M"]).fillna(0), users["LABEL_PIDS"])):
        if ev == 0:
            seg.append("cold")
            continue
        lab_cats = [catalog.cat[catalog.index[p]] for p in lab.split("|") if p in catalog.index]
        main = np.bincount(lab_cats, minlength=len(rf.CATS)).argmax() if lab_cats else -1
        last_cat = catalog.cat[recent[i][-1]] if recent[i] else -1
        if main != sess_top[i]:
            seg.append("shift")
        elif last_cat != sess_top[i]:
            seg.append("stray")
        else:
            seg.append("steady")
    return np.array(seg)


def main(session):
    import lightgbm as lgb
    from snowflake.ml.feature_store import FeatureStore
    from snowflake.ml.model import custom_model
    from snowflake.ml.registry import Registry

    session.sql("ALTER SESSION SET TIMEZONE = 'UTC'").collect()
    rng = np.random.default_rng(SEED)
    log = []

    products = session.table(f"{FQN}.SHOP_PRODUCTS").to_pandas()
    catalog = rf.Catalog(products)
    events = session.table(f"{FQN}.SHOP_EVENTS_BACKFILL").to_pandas()
    sessions = session.table(f"{FQN}.SHOP_SESSIONS").to_pandas()
    spine = build_spine(events, sessions, rng)
    log.append(f"spine={len(spine)} warm={int((spine.KIND == 'warm').sum())} cold={int((spine.KIND == 'cold').sum())}")

    session.write_pandas(spine, "SHOP_TRAINING_SPINE", database=DB, schema=SCHEMA, auto_create_table=True,
                         overwrite=True, use_logical_type=True)
    fs = FeatureStore(session=session, database=DB, name=SCHEMA, default_warehouse=WH)
    c360 = fs.get_feature_view("CUSTOMER_C360_FV", "V1")
    sess_fv = fs.get_feature_view("SESSION_STREAM_FV", "V1")
    train = fs.generate_training_set(
        session.table(f"{FQN}.SHOP_TRAINING_SPINE"), features=[c360, sess_fv], spine_timestamp_col="TS",
        spine_label_cols=["LABEL_PIDS", "KIND"], join_method="cte").to_pandas()
    users = add_realtime(train)

    # Coverage: warm points must see their earlier clicks, cold points must see none.
    warm = users["KIND"] == "warm"
    warm_cov = float((pd.to_numeric(users.loc[warm, "EVENTS_30M"]).fillna(0) > 0).mean())
    cold_leak = float((pd.to_numeric(users.loc[~warm, "EVENTS_30M"]).fillna(0) > 0).mean())
    hist_cov = float(users.loc[users["CUSTOMER_ID"] != "ANON", "H_ELEC"].notna().mean())
    log.append(f"coverage: warm_with_clicks={warm_cov:.3f} cold_with_clicks={cold_leak:.3f} known_with_history={hist_cov:.3f}")
    if warm_cov < 0.95 or cold_leak > 0.01 or hist_cov < 0.95:
        raise RuntimeError("feature coverage check failed: " + log[-1])

    # Split by session so no session is in both sets.
    sids = users["SESSION_ID"].unique()
    test_sids = set(rng.choice(sids, size=int(0.2 * len(sids)), replace=False))
    is_test = users["SESSION_ID"].isin(test_sids).to_numpy()
    tr, te = users[~is_test].reset_index(drop=True), users[is_test].reset_index(drop=True)

    Xtr, ytr = sample_pairs(tr, catalog, rng)
    log.append(f"train pairs={len(ytr)} positive_rate={ytr.mean():.3f}")
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
              "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "verbose": -1, "seed": SEED}
    booster = lgb.train(params, lgb.Dataset(Xtr, label=ytr, feature_name=rf.FEATURES), num_boost_round=400)

    def predict(X):
        return booster.predict(X)

    pos_te = positives(te, catalog)
    seg = segments(te, catalog)
    scores = {"model": full_scores(te, catalog, predict)}
    for b in ("popularity", "history_top_category", "session_top_category"):
        scores[b] = baseline_scores(te, catalog, b)
    eval_rows = []
    for name, s in scores.items():
        for sg in ["all", "cold", "steady", "stray", "shift"]:
            mask = np.ones(len(te), dtype=bool) if sg == "all" else (seg == sg)
            hit, ndcg, n = metrics(s[mask], [p for p, k in zip(pos_te, mask) if k])
            eval_rows.append({"METHOD": name, "SEGMENT": sg, "HIT_AT_6": hit, "NDCG_AT_6": ndcg, "N": n})
    ev = pd.DataFrame(eval_rows)
    session.write_pandas(ev, "SHOP_MODEL_EVAL", database=DB, schema=SCHEMA, auto_create_table=True,
                         overwrite=True)
    imp = sorted(zip(rf.FEATURES, booster.feature_importance("gain")), key=lambda x: -x[1])[:10]
    log.append("top features: " + ", ".join(f"{k}={v:.0f}" for k, v in imp))

    # ---- register ----
    model_dir = "/tmp/shopper_rec"
    os.makedirs(model_dir, exist_ok=True)
    booster.save_model(f"{model_dir}/booster.txt")
    products.to_csv(f"{model_dir}/products.csv", index=False)

    class ShopperRecModel(custom_model.CustomModel):
        def __init__(self, context: custom_model.ModelContext) -> None:
            super().__init__(context)
            import lightgbm as lgb_
            import ranker_features as rf_
            self._rf = rf_
            self._booster = lgb_.Booster(model_file=self.context.path("booster"))
            self._catalog = rf_.Catalog(pd.read_csv(self.context.path("products")))

        @custom_model.inference_api
        def predict(self, input_df: pd.DataFrame) -> pd.DataFrame:
            df = input_df.copy()
            for c in self._rf.STRING_COLUMNS:
                if c in df:
                    df[c] = df[c].where(df[c].notna(), "")
            return self._rf.rank(df, self._catalog, self._booster.predict, top_k=12)

    ctx = custom_model.ModelContext(booster=f"{model_dir}/booster.txt", products=f"{model_dir}/products.csv")
    rec = ShopperRecModel(ctx)
    sample = users[["CUSTOMER_ID", "SESSION_ID"] + rf.USER_COLUMNS].head(50).copy()
    for c in rf.STRING_COLUMNS:
        sample[c] = sample[c].where(sample[c].notna(), "").astype(str)
    for c in sample.columns:
        if c not in rf.STRING_COLUMNS + ["CUSTOMER_ID", "SESSION_ID"]:
            sample[c] = pd.to_numeric(sample[c], errors="coerce").astype("float64")
    local = rec.predict(sample.head(3))
    log.append("local predict ok: " + local.iloc[0]["TOP_PRODUCTS"][:80])

    reg = Registry(session=session, database_name=DB, schema_name=SCHEMA)
    try:
        reg.get_model("SHOPPER_REC_MODEL").delete_version("V1")
    except Exception:
        pass
    allm = ev[ev.SEGMENT == "all"].set_index("METHOD")
    mv = reg.log_model(
        rec, model_name="SHOPPER_REC_MODEL", version_name="V1", sample_input_data=sample,
        code_paths=[os.path.join(_import_dir(), "ranker_features.py")],
        conda_dependencies=["lightgbm", "pandas", "numpy"], target_platforms=["SNOWPARK_CONTAINER_SERVICES"],
        metrics={"hit_at_6": allm.loc["model", "HIT_AT_6"], "ndcg_at_6": allm.loc["model", "NDCG_AT_6"],
                 "baseline_session_top_hit_at_6": allm.loc["session_top_category", "HIT_AT_6"]},
        comment="Ranks 150 products from SHOPPER_REC_FG features (Customer 360 + live session + session vs. history)",
    )
    log.append("registered SHOPPER_REC_MODEL V1: " + str([f["name"] for f in mv.show_functions()]))
    return "\n".join(log)
