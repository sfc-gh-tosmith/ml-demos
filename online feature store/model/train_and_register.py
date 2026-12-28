"""Build a point-in-time training set from SESSION_INTENT_FV, train LightGBM, register the model.

Label: the category the shopper engages with most (view=1, cart=3, purchase=5)
over their next 5 events. Class index = position in common.CAT_CODES.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CAT_CODES, EVENT_WEIGHTS, FV_NAME, FV_VERSION, MODEL_NAME, MODEL_VERSION,  # noqa: E402
                    SCHEMA_FQN, get_feature_store, get_session)

from snowflake.ml.registry import Registry  # noqa: E402

RNG = np.random.default_rng(7)
HORIZON = 5

session = get_session()
fs = get_feature_store(session)
fv = fs.get_feature_view(FV_NAME, FV_VERSION)

# ---- spine + labels (computed locally from the historical events) ----
ev = session.table(f"{SCHEMA_FQN}.WEB_EVENTS_BACKFILL").to_pandas()
ev = ev.sort_values(["SESSION_ID", "EVENT_TS"]).reset_index(drop=True)
ev["W"] = ev["EVENT_TYPE"].map(EVENT_WEIGHTS).astype(float)
cat_idx = {c: i for i, c in enumerate(CAT_CODES)}

spine_rows = []
for sid, g in ev.groupby("SESSION_ID", sort=False):
    n = len(g)
    candidates = list(range(1, n - HORIZON))
    if not candidates:
        continue
    for k in RNG.choice(candidates, size=min(3, len(candidates)), replace=False):
        fut = g.iloc[k + 1:k + 1 + HORIZON]
        label = fut.groupby("CATEGORY")["W"].sum().idxmax()
        spine_rows.append((sid, g["EVENT_TS"].iloc[k], cat_idx[label], k + 1))
spine = pd.DataFrame(spine_rows, columns=["SESSION_ID", "TS", "LABEL", "N_SEEN"])
print(f"spine rows: {len(spine)}  label distribution: {spine.LABEL.value_counts().sort_index().to_dict()}")

session.write_pandas(spine, "TRAINING_SPINE", auto_create_table=True, overwrite=True, use_logical_type=True)
spine_df = session.table(f"{SCHEMA_FQN}.TRAINING_SPINE")

# ---- point-in-time features from the same FV that serves online ----
train_sdf = fs.generate_training_set(
    spine_df,
    features=[fv],
    spine_timestamp_col="TS",
    spine_label_cols=["LABEL"],
    join_method="cte",
)
df = train_sdf.to_pandas()
feature_cols = [c for c in df.columns if c not in ("SESSION_ID", "TS", "LABEL", "N_SEEN")]
print(f"training set: {df.shape}, features={len(feature_cols)}")
X = df[feature_cols].astype("float64")
y = df["LABEL"].astype(int)

# split by session so no session appears in both sets
sessions = df["SESSION_ID"].unique()
test_sessions = set(RNG.choice(sessions, size=int(0.2 * len(sessions)), replace=False))
is_test = df["SESSION_ID"].isin(test_sessions).to_numpy()

model = lgb.LGBMClassifier(objective="multiclass", n_estimators=300, learning_rate=0.05, num_leaves=31,
                           min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           verbose=-1)
model.fit(X[~is_test], y[~is_test])
proba = model.predict_proba(X[is_test])
yt = y[is_test].to_numpy()
top1 = (proba.argmax(1) == yt).mean()
top3 = np.mean([yt[i] in np.argsort(-proba[i])[:3] for i in range(len(yt))])

w30 = X[is_test][[f"W_{c}_30M" for c in CAT_CODES]].fillna(0).to_numpy()
base_top1 = (w30.argmax(1) == yt).mean()
base_top3 = np.mean([yt[i] in np.argsort(-w30[i])[:3] for i in range(len(yt))])
print(f"LightGBM  top1={top1:.3f} top3={top3:.3f}")
print(f"Baseline  top1={base_top1:.3f} top3={base_top3:.3f}  (most-engaged category in last 30 min)")

# ---- register ----
reg = Registry(session=session, database_name=SCHEMA_FQN.split(".")[0], schema_name=SCHEMA_FQN.split(".")[1])
try:
    reg.get_model(MODEL_NAME).delete_version(MODEL_VERSION)
except Exception:
    pass
mv = reg.log_model(
    model,
    model_name=MODEL_NAME,
    version_name=MODEL_VERSION,
    sample_input_data=X.head(20),
    target_platforms=["SNOWPARK_CONTAINER_SERVICES"],
    conda_dependencies=["lightgbm"],
    metrics={"top1": float(top1), "top3": float(top3), "baseline_top1": float(base_top1),
             "baseline_top3": float(base_top3), "classes": ",".join(CAT_CODES)},
    comment="Next-category shopping intent from streaming session features. Class i = CAT_CODES[i].",
)
print(mv.show_functions())
