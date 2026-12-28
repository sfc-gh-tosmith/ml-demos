"""Register the SESSION entity, WEB_EVENTS stream source, and SESSION_INTENT_FV (V1).

Requires a RUNNING online service in the schema (setup/02_create_online_service.py).
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CAT_CODES, ENTITY, FV_NAME, FV_VERSION, JOIN_KEY, SCHEMA_FQN, STREAM_SOURCE,  # noqa: E402
                    get_feature_store, get_session)
from transforms import session_event_features  # noqa: E402

from snowflake.ml.feature_store import (Entity, Feature, FeatureAggregationMethod, FeatureView,  # noqa: E402
                                        StoreType, StreamConfig, StreamSource)
from snowflake.snowpark.types import (DoubleType, StringType, StructField, StructType,  # noqa: E402
                                      TimestampTimeZone, TimestampType)

session = get_session()
fs = get_feature_store(session)
status = fs.get_online_service_status()
assert status.status.upper() == "RUNNING", f"online service is {status.status}"

# Quick local check of the transform before registering
sample = pd.DataFrame({
    "SESSION_ID": ["S-test", "S-test"], "EVENT_TS": pd.to_datetime(["2026-12-01 10:00", "2026-12-01 10:01"]),
    "EVENT_TYPE": ["view", "add_to_cart"], "PRODUCT_ID": ["OUTD-001", "OUTD-002"],
    "CATEGORY": ["OUTD", "OUTD"], "PRICE": [99.0, 25.0],
})
print(session_event_features(sample)[["SESSION_ID", "EVT", "CART", "W_OUTD", "W_ELEC"]])

session_entity = Entity(name=ENTITY, join_keys=[JOIN_KEY], desc="Anonymous storefront browsing session")
fs.register_entity(session_entity)

web_events = StreamSource(
    name=STREAM_SOURCE,
    schema=StructType([
        StructField("SESSION_ID", StringType()),
        StructField("EVENT_TS", TimestampType(TimestampTimeZone.NTZ)),
        StructField("EVENT_TYPE", StringType()),
        StructField("PRODUCT_ID", StringType()),
        StructField("CATEGORY", StringType()),
        StructField("PRICE", DoubleType()),
    ]),
    desc="Storefront clickstream: view / add_to_cart / purchase",
)
if STREAM_SOURCE not in [r["NAME"] for r in fs.list_stream_sources().collect()]:
    fs.register_stream_source(web_events)

features = []
for c in CAT_CODES:
    features.append(Feature.sum(f"W_{c}", "5m").alias(f"W_{c}_5M"))
    features.append(Feature.sum(f"W_{c}", "30m").alias(f"W_{c}_30M"))
features += [
    Feature.sum("EVT", "5m").alias("EVENTS_5M"),
    Feature.sum("EVT", "30m").alias("EVENTS_30M"),
    Feature.sum("CART", "30m").alias("CARTS_30M"),
    Feature.avg("PRICE", "30m").alias("AVG_PRICE_30M"),
]

fv = FeatureView(
    name=FV_NAME,
    entities=[session_entity],
    timestamp_col="EVENT_TS",
    stream_config=StreamConfig(
        stream_source=STREAM_SOURCE,
        transformation_fn=session_event_features,
        backfill_df=session.table(f"{SCHEMA_FQN}.WEB_EVENTS_BACKFILL"),
    ),
    features=features,
    feature_granularity="1m",
    refresh_freq="1 minute",
    feature_aggregation_method=FeatureAggregationMethod.CONTINUOUS,
    desc="Per-session category engagement over 5m / 30m windows, updated on every event",
)
t0 = time.time()
registered = fs.register_feature_view(fv, version=FV_VERSION, overwrite=True)
print(f"registered {FV_NAME}/{FV_VERSION} in {time.time() - t0:.0f}s; status={registered.status}")

for _ in range(40):
    rows = session.sql(f"SHOW ONLINE FEATURE TABLES LIKE '{FV_NAME}%' IN SCHEMA {SCHEMA_FQN}").collect()
    st = rows[0]["setup_status"] if rows else None
    print("online table setup_status:", st)
    if st in ("SETUP_READY", "SETUP_FAILED"):
        if st == "SETUP_FAILED":
            raise RuntimeError(rows[0]["setup_error_msg"])
        break
    time.sleep(15)

registered = fs.get_feature_view(FV_NAME, FV_VERSION)
keys = [[r[0]] for r in session.sql(
    f"SELECT SESSION_ID FROM {SCHEMA_FQN}.WEB_EVENTS_BACKFILL GROUP BY 1 ORDER BY MAX(EVENT_TS) DESC LIMIT 3").collect()]
print(fs.read_feature_view(registered, keys=keys, store_type=StoreType.ONLINE).T)
