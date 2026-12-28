"""Throwaway check of the v2 feature-store paths before building on them (all objects are SPK_*).

Checks:
  1. last_distinct_n on a stream FV online, including a column that is NULL on most events
  2. a real-time FV with entities (CUSTOMER, SHOP_SESSION), no RequestSource, reading a list
  3. a feature group read for a known customer, an unknown customer, and a brand-new session
  4. generate_training_set with that feature group (real-time compute_fn in the warehouse)
Deletes everything it created at the end unless --keep is passed.
"""
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SCHEMA_FQN, get_feature_store, get_session  # noqa: E402

from snowflake.ml.feature_store import (Entity, Feature, FeatureAggregationMethod, FeatureGroup,  # noqa: E402
                                        FeatureView, OnlineConfig, OnlineStoreType, RealtimeConfig,
                                        StreamConfig, StreamSource)
from snowflake.snowpark.types import (DoubleType, StringType, StructField, StructType,  # noqa: E402
                                      TimestampTimeZone, TimestampType)


def spk_transform(df: pd.DataFrame) -> pd.DataFrame:
    import numpy as np

    etype = df["EVENT_TYPE"].astype(str).str.lower()
    ts = pd.to_datetime(df["EVENT_TS"], utc=True).dt.tz_localize(None)
    return pd.DataFrame({
        "SESSION_ID": df["SESSION_ID"],
        "EVENT_TS": ts,
        "PRODUCT_ID": df["PRODUCT_ID"],
        "CART_PID": df["PRODUCT_ID"].where(etype == "add_to_cart", None),
        "IS_VIEW": (etype == "view").astype("float64"),
        "PRICE": df["PRICE"].astype("float64"),
        "EVT_TS_NUM": ((ts - pd.Timestamp("1970-01-01")).dt.total_seconds()).astype("float64"),
    })


def spk_shift(cust_df: pd.DataFrame, sess_df: pd.DataFrame) -> pd.DataFrame:
    hist = cust_df["HIST_AOV"].fillna(0.0).reset_index(drop=True)
    price = sess_df["AVG_PRICE_30M"].fillna(0.0).reset_index(drop=True)
    recent = list(sess_df["RECENT_PIDS"].reset_index(drop=True))
    kind = [type(v).__name__ for v in recent]
    n = [float(len(v)) if isinstance(v, (list, tuple)) else (-1.0 if v is None else -2.0) for v in recent]
    return pd.DataFrame({
        "PRICE_VS_HIST": (price / hist.where(hist > 0, 1.0)).astype("float64"),
        "RECENT_KIND": pd.Series(kind, dtype="object").astype(str),
        "RECENT_N": pd.Series(n, dtype="float64"),
    })


def wait_ready(session, name):
    for _ in range(40):
        rows = session.sql(f"SHOW ONLINE FEATURE TABLES LIKE '{name}%' IN SCHEMA {SCHEMA_FQN}").collect()
        st = rows[0]["setup_status"] if rows else None
        if st == "SETUP_FAILED":
            raise RuntimeError(rows[0]["setup_error_msg"])
        if st == "SETUP_READY":
            return
        time.sleep(10)
    raise TimeoutError(name)


session = get_session()
fs = get_feature_store(session)
assert fs.get_online_service_status().status.upper() == "RUNNING"
now = datetime.now(timezone.utc).replace(tzinfo=None)

# ---- source tables ----
session.create_dataframe(
    [["C-1", 180.0, now - timedelta(days=2)], ["C-2", 40.0, now - timedelta(days=2)]],
    schema=["CUSTOMER_ID", "HIST_AOV", "AS_OF"]).write.save_as_table(f"{SCHEMA_FQN}.SPK_CUST", mode="overwrite")
session.sql(f"""CREATE OR REPLACE TABLE {SCHEMA_FQN}.SPK_EVENTS_BF (SESSION_ID STRING, EVENT_TS TIMESTAMP_NTZ,
    EVENT_TYPE STRING, PRODUCT_ID STRING, CATEGORY STRING, PRICE DOUBLE)""").collect()
bf = pd.DataFrame({"SESSION_ID": ["S-old"] * 3,
                   "EVENT_TS": pd.to_datetime([now - timedelta(minutes=m) for m in (50, 49, 48)]),
                   "EVENT_TYPE": ["view", "add_to_cart", "view"], "PRODUCT_ID": ["A-1", "A-1", "A-2"],
                   "CATEGORY": ["OUTD"] * 3, "PRICE": [10.0, 10.0, 20.0]})
session.write_pandas(bf, "SPK_EVENTS_BF", overwrite=False, use_logical_type=True)

# ---- entities, stream source, feature views ----
customer = Entity(name="CUSTOMER", join_keys=["CUSTOMER_ID"], desc="Known shopper (identity spine)")
shop_session = Entity(name="SHOP_SESSION", join_keys=["SESSION_ID"], desc="Storefront browsing session")
fs.register_entity(customer)
fs.register_entity(shop_session)

src = StreamSource(name="SPK_EVENTS", schema=StructType([
    StructField("SESSION_ID", StringType()), StructField("EVENT_TS", TimestampType(TimestampTimeZone.NTZ)),
    StructField("EVENT_TYPE", StringType()), StructField("PRODUCT_ID", StringType()),
    StructField("CATEGORY", StringType()), StructField("PRICE", DoubleType())]))
if "SPK_EVENTS" not in [r["NAME"] for r in fs.list_stream_sources().collect()]:
    fs.register_stream_source(src)

pg = OnlineConfig(enable=True, target_lag="1 minute", store_type=OnlineStoreType.POSTGRES)
cust_fv = fs.register_feature_view(FeatureView(
    name="SPK_CUST_FV", entities=[customer], feature_df=session.table(f"{SCHEMA_FQN}.SPK_CUST"),
    timestamp_col="AS_OF", refresh_freq="1 minute", online_config=pg), version="V1", overwrite=True)

sess_fv = fs.register_feature_view(FeatureView(
    name="SPK_SESS_FV", entities=[shop_session], timestamp_col="EVENT_TS",
    stream_config=StreamConfig(stream_source="SPK_EVENTS", transformation_fn=spk_transform,
                               backfill_df=session.table(f"{SCHEMA_FQN}.SPK_EVENTS_BF")),
    features=[Feature.last_distinct_n("PRODUCT_ID", "30m", n=10).alias("RECENT_PIDS"),
              Feature.last_distinct_n("CART_PID", "30m", n=10).alias("CART_PIDS"),
              Feature.sum("IS_VIEW", "30m").alias("VIEWS_30M"),
              Feature.avg("PRICE", "30m").alias("AVG_PRICE_30M"),
              Feature.max("EVT_TS_NUM", "30m").alias("LAST_EVENT_EPOCH")],
    feature_granularity="1m", refresh_freq="1 minute",
    feature_aggregation_method=FeatureAggregationMethod.CONTINUOUS), version="V1", overwrite=True)
wait_ready(session, "SPK_CUST_FV")
wait_ready(session, "SPK_SESS_FV")

rt_fv = fs.register_feature_view(FeatureView(
    name="SPK_RT_FV", entities=[customer, shop_session],
    realtime_config=RealtimeConfig(
        compute_fn=spk_shift,
        sources=[cust_fv.slice(["HIST_AOV"]), sess_fv.slice(["AVG_PRICE_30M", "RECENT_PIDS"])],
        output_schema=StructType([StructField("PRICE_VS_HIST", DoubleType()),
                                  StructField("RECENT_KIND", StringType()),
                                  StructField("RECENT_N", DoubleType())]))), version="V1", overwrite=True)
print("registered real-time FV")

for v in [r for r in fs.list_feature_groups().collect() if r["NAME"] == "SPK_FG"]:
    fs.delete_feature_group("SPK_FG", v["VERSION"])
fg = fs.register_feature_group(FeatureGroup(name="SPK_FG", features=[cust_fv, sess_fv, rt_fv], auto_prefix=False),
                               "V1")
print("feature group columns:", fg.output_columns)

# ---- live events: view, cart, view (two distinct products) ----
sid = "S-spk-" + uuid.uuid4().hex[:6]
t = datetime.now(timezone.utc)
recs = [{"SESSION_ID": sid, "EVENT_TS": (t - timedelta(seconds=30 - 5 * i)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
         "EVENT_TYPE": et, "PRODUCT_ID": p, "CATEGORY": "OUTD", "PRICE": pr}
        for i, (et, p, pr) in enumerate([("view", "A-1", 100.0), ("add_to_cart", "A-1", 100.0), ("view", "A-2", 50.0)])]
fs.stream_ingest("SPK_EVENTS", [{**r, "EVENT_TS": datetime.fromisoformat(r["EVENT_TS"].replace("Z", ""))} for r in recs])
time.sleep(2)

pd.set_option("display.width", 220)
print("\n== stream FV online ==")
print(fs.read_feature_view(sess_fv, keys=[[sid], ["S-never"]], store_type="online").T)
print("\n== feature group online: known+live, unknown customer+live, known+new session ==")
out = fs.read_feature_group(fg, keys=[["C-1", sid], ["C-404", sid], ["C-2", "S-never"]])
print(out.T)
for c in ("RECENT_PIDS", "CART_PIDS"):
    print(c, [type(v).__name__ for v in out[c]], list(out[c]))

# ---- offline training set: batch + stream through the SDK, real-time fn applied locally ----
# generate_training_set(feature_group=...) fails for a real-time FV whose upstream is tiled
# (SDK 2.10.0 joins the raw tile table), so training applies the same compute_fn to the result.
spine = session.create_dataframe(
    [["C-1", "S-old", now - timedelta(minutes=40), 1], ["C-2", "S-old", now - timedelta(minutes=46), 0]],
    schema=["CUSTOMER_ID", "SESSION_ID", "TS", "LABEL"])
train = fs.generate_training_set(spine, features=[cust_fv, sess_fv], spine_timestamp_col="TS",
                                 spine_label_cols=["LABEL"], join_method="cte").to_pandas()
print("\n== offline training set (batch + stream) ==")
print(train.T)
print("RECENT_PIDS offline types:", [type(v).__name__ for v in train["RECENT_PIDS"]], list(train["RECENT_PIDS"]))
print(spk_shift(train[["HIST_AOV"]], train[["AVG_PRICE_30M", "RECENT_PIDS"]]))

if "--keep" not in sys.argv:
    fs.delete_feature_group("SPK_FG", "V1")
    for name in ("SPK_RT_FV", "SPK_SESS_FV", "SPK_CUST_FV"):
        fs.delete_feature_view(name, "V1")
    fs.delete_stream_source("SPK_EVENTS")
    for t_ in ("SPK_CUST", "SPK_EVENTS_BF"):
        session.sql(f"DROP TABLE IF EXISTS {SCHEMA_FQN}.{t_}").collect()
    print("\ncleaned up SPK_* objects (entities CUSTOMER and SHOP_SESSION are kept for v2)")
