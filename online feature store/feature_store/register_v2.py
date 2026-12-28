"""Register the v2 feature store objects: three feature tiers bundled in one feature group.

  CUSTOMER_C360_FV     batch, keyed by CUSTOMER_ID: the identity spine / order history
  SESSION_STREAM_FV    stream, keyed by SESSION_ID: live clicks, 5m / 30m windows, updated per event
  SESSION_SHIFT_RTFV   real-time, keyed by both: session vs. history, computed at read time
  CART_CONTEXT_RTFV    real-time with a request input (cart subtotal); read by the app, not the model
  SHOPPER_REC_FG       the batch + stream + SESSION_SHIFT_RTFV features the ranking model uses

register_all() runs locally (python feature_store/register_v2.py) or inside Snowflake from the
RESTART_DEMO procedure (serving/restart_v2.py). Requires a RUNNING online service. Re-running
replaces the objects and backfills again.
"""
import os
import sys
import time

_here = sys._xoptions.get("snowflake_import_directory") or os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from common import (CART_RTFV, CAT_CODES, C360_FV, CUSTOMER_ENTITY, CUSTOMER_KEY, JOIN_KEY, REC_FG,  # noqa: E402
                    SCHEMA_FQN, SESSION_FV, SHIFT_RTFV, SHOP_SESSION_ENTITY, SHOP_STREAM, V2_VERSION, WEATHER_RTFV)
from transforms_v2 import cart_context, session_vs_history, shop_event_features, weather_context  # noqa: E402


def wait_ready(session, name, log):
    for _ in range(60):
        rows = session.sql(f"SHOW ONLINE FEATURE TABLES LIKE '{name}$%' IN SCHEMA {SCHEMA_FQN}").collect()
        st = rows[0]["setup_status"] if rows else None
        if st == "SETUP_FAILED":
            raise RuntimeError(f"{name}: {rows[0]['setup_error_msg']}")
        if st == "SETUP_READY":
            log(f"  {name}: SETUP_READY")
            return
        time.sleep(10)
    raise TimeoutError(name)


def register_all(session, fs, log=print):
    from snowflake.ml.feature_store import (Entity, Feature, FeatureAggregationMethod, FeatureGroup, FeatureView,
                                            OnlineConfig, OnlineStoreType, RealtimeConfig, RequestSource,
                                            StreamConfig, StreamSource)
    from snowflake.snowpark.types import (DoubleType, StringType, StructField, StructType, TimestampTimeZone,
                                          TimestampType)

    # ---- clear previous v2 registrations (group first, then real-time views, then their sources) ----
    for r in fs.list_feature_groups().collect():
        if r["NAME"] == REC_FG:
            fs.delete_feature_group(REC_FG, r["VERSION"])
    existing = {(r["NAME"], r["VERSION"]) for r in fs.list_feature_views().collect()}
    for name in (SHIFT_RTFV, CART_RTFV, WEATHER_RTFV, SESSION_FV, C360_FV):
        if (name, V2_VERSION) in existing:
            fs.delete_feature_view(name, V2_VERSION)
            log(f"deleted {name}")

    customer = Entity(name=CUSTOMER_ENTITY, join_keys=[CUSTOMER_KEY], desc="Known shopper (identity spine)")
    shop_session = Entity(name=SHOP_SESSION_ENTITY, join_keys=[JOIN_KEY], desc="Storefront browsing session")
    fs.register_entity(customer)
    fs.register_entity(shop_session)

    # ---- tier 1: batch Customer 360 from order history ----
    shares = ",\n  ".join(f"AVG(IFF(o.CATEGORY = '{c}', 1, 0))::DOUBLE AS H_{c}" for c in CAT_CODES)
    c360_df = session.sql(f"""
    SELECT
      c.CUSTOMER_ID,
      MAX(o.ORDER_TS) AS AS_OF,
      ANY_VALUE(c.FIRST_NAME) AS FIRST_NAME,
      ANY_VALUE(c.LOYALTY_TIER)::DOUBLE AS LOYALTY_TIER,
      COUNT(DISTINCT o.ORDER_ID)::DOUBLE AS HIST_ORDERS,
      SUM(o.PRICE) AS HIST_SPEND,
      SUM(o.PRICE) / COUNT(DISTINCT o.ORDER_ID) AS HIST_AOV,
      AVG(o.PRICE) AS HIST_ITEM_PRICE,
      AVG(o.PRICE_TIER)::DOUBLE AS HIST_PRICE_TIER,
      AVG(IFF(o.RETURNED, 1, 0))::DOUBLE AS RETURN_RATE,
      MODE(o.CATEGORY) AS HIST_TOP_CAT,
      MODE(o.BRAND) AS FAV_BRAND,
      {shares}
    FROM {SCHEMA_FQN}.SHOP_CUSTOMERS c
    JOIN {SCHEMA_FQN}.SHOP_ORDERS o ON o.CUSTOMER_ID = c.CUSTOMER_ID
    GROUP BY c.CUSTOMER_ID""")
    c360_fv = fs.register_feature_view(FeatureView(
        name=C360_FV, entities=[customer], feature_df=c360_df, timestamp_col="AS_OF", refresh_freq="1 day",
        online_config=OnlineConfig(enable=True, target_lag="1 minute", store_type=OnlineStoreType.POSTGRES),
        desc="Customer 360 from order history: loyalty, spend, price tier, favorite brand, category mix",
    ), version=V2_VERSION)
    log(f"registered {C360_FV}")

    # ---- tier 2: stream features from live clicks ----
    if SHOP_STREAM not in [r["NAME"] for r in fs.list_stream_sources().collect()]:
        fs.register_stream_source(StreamSource(name=SHOP_STREAM, schema=StructType([
            StructField("SESSION_ID", StringType()), StructField("EVENT_TS", TimestampType(TimestampTimeZone.NTZ)),
            StructField("EVENT_TYPE", StringType()), StructField("PRODUCT_ID", StringType()),
            StructField("CATEGORY", StringType()), StructField("PRICE", DoubleType())]),
            desc="Storefront clickstream for v2: view / add_to_cart / purchase"))
    features = []
    for c in CAT_CODES:
        features += [Feature.sum(f"V_{c}", "5m").alias(f"V_{c}_5M"), Feature.sum(f"V_{c}", "30m").alias(f"V_{c}_30M"),
                     Feature.sum(f"C_{c}", "30m").alias(f"C_{c}_30M")]
    features += [
        Feature.sum("EVT", "5m").alias("EVENTS_5M"),
        Feature.sum("EVT", "30m").alias("EVENTS_30M"),
        Feature.sum("IS_CART", "30m").alias("CARTS_30M"),
        Feature.avg("PRICE", "30m").alias("AVG_PRICE_30M"),
        Feature.max("EPOCH", "30m").alias("LAST_EVENT_EPOCH"),
        Feature.last_distinct_n("PRODUCT_ID", "30m", n=10).alias("RECENT_PIDS"),
        Feature.last_distinct_n("CART_PID", "30m", n=20).alias("CART_PIDS"),
        Feature.last_distinct_n("BUY_PID", "30m", n=20).alias("BOUGHT_PIDS"),
    ]
    t0 = time.time()
    sess_fv = fs.register_feature_view(FeatureView(
        name=SESSION_FV, entities=[shop_session], timestamp_col="EVENT_TS",
        stream_config=StreamConfig(stream_source=SHOP_STREAM, transformation_fn=shop_event_features,
                                   backfill_df=session.table(f"{SCHEMA_FQN}.SHOP_EVENTS_BACKFILL")),
        features=features, feature_granularity="1m", refresh_freq="1 minute",
        feature_aggregation_method=FeatureAggregationMethod.CONTINUOUS,
        desc="Live session behavior: views and carts per category (5m / 30m), price, recent and carted products",
    ), version=V2_VERSION)
    log(f"registered {SESSION_FV} with backfill in {time.time() - t0:.0f}s")
    wait_ready(session, C360_FV, log)
    wait_ready(session, SESSION_FV, log)

    # ---- tier 3: real-time features computed at read time ----
    hist_cols = [f"H_{c}" for c in CAT_CODES] + ["HIST_ITEM_PRICE"]
    sess_cols = ([f"V_{c}_5M" for c in CAT_CODES] + [f"V_{c}_30M" for c in CAT_CODES]
                 + [f"C_{c}_30M" for c in CAT_CODES] + ["AVG_PRICE_30M", "RECENT_PIDS", "CART_PIDS", "BOUGHT_PIDS"])
    shift_fv = fs.register_feature_view(FeatureView(
        name=SHIFT_RTFV, entities=[customer, shop_session],
        realtime_config=RealtimeConfig(
            compute_fn=session_vs_history, sources=[c360_fv.slice(hist_cols), sess_fv.slice(sess_cols)],
            output_schema=StructType([
                StructField("SESS_TOP_CAT", StringType()), StructField("SESS_TOP_SHARE", DoubleType()),
                StructField("HISTORY_MATCH", DoubleType()), StructField("INTENT_SHIFT", DoubleType()),
                StructField("PRICE_VS_HIST", DoubleType()), StructField("HAS_HISTORY", DoubleType()),
                StructField("RECENT_PIDS_STR", StringType()), StructField("CART_PIDS_STR", StringType()),
                StructField("BOUGHT_PIDS_STR", StringType())])),
        desc="Session vs. history at read time: intent shift, history match, price vs. usual",
    ), version=V2_VERSION)
    fs.register_feature_view(FeatureView(
        name=CART_RTFV, entities=[shop_session],
        realtime_config=RealtimeConfig(
            compute_fn=cart_context,
            sources=[RequestSource(schema=StructType([StructField("CART_SUBTOTAL", DoubleType())])),
                     sess_fv.slice(["CARTS_30M"])],
            output_schema=StructType([StructField("FREE_SHIP_GAP", DoubleType()),
                                      StructField("FREE_SHIP_UNLOCKED", DoubleType()),
                                      StructField("CART_ADDS_30M", DoubleType())])),
        desc="Free-shipping gap from the cart subtotal sent with the request",
    ), version=V2_VERSION)
    fs.register_feature_view(FeatureView(
        name=WEATHER_RTFV, entities=[customer],
        realtime_config=RealtimeConfig(
            compute_fn=weather_context,
            sources=[RequestSource(schema=StructType([
                        StructField("TEMP_F", DoubleType()),
                        StructField("PRECIP_MM", DoubleType()),
                        StructField("WEATHER_CODE", DoubleType())])),
                     c360_fv.slice(["HIST_PRICE_TIER", "H_OUTD", "H_HOME"])],
            output_schema=StructType([
                StructField("WEATHER_BUCKET", StringType()),
                StructField("WEATHER_SKUS", StringType()),
                StructField("TARGET_PRICE_TIER", DoubleType()),
                StructField("INDOOR_BIAS", DoubleType()),
                StructField("OUTDOOR_READY", DoubleType())])),
        desc="Live local weather matched with the shopper's Customer 360 profile",
    ), version=V2_VERSION)
    log(f"registered {SHIFT_RTFV}, {CART_RTFV}, {WEATHER_RTFV}")

    # ---- the model's feature contract: everything except the raw product lists ----
    stream_cols = [str(n).strip('"') for n in sess_fv.feature_names
                   if str(n).strip('"') not in ("RECENT_PIDS", "CART_PIDS", "BOUGHT_PIDS")]
    fg = fs.register_feature_group(FeatureGroup(
        name=REC_FG, features=[c360_fv, sess_fv.slice(stream_cols), shift_fv], auto_prefix=False,
        desc="Features for SHOPPER_REC_MODEL: Customer 360 + live session + session vs. history",
    ), V2_VERSION)
    log(f"registered {REC_FG}: {len(fg.output_columns)} columns")
    for name in (SHIFT_RTFV, CART_RTFV, WEATHER_RTFV, REC_FG):
        wait_ready(session, name, log)
    return fg


def register_weather_only(session):
    """Register only WEATHER_CONTEXT_RTFV without rebuilding the other feature views."""
    from snowflake.ml.feature_store import FeatureStore, FeatureView, RealtimeConfig, RequestSource
    from snowflake.snowpark.types import DoubleType, StringType, StructField, StructType

    db, schema = SCHEMA_FQN.split(".")
    fs = FeatureStore(session=session, database=db, name=schema, default_warehouse="ML_DEMO_WH")
    customer = fs.get_entity(CUSTOMER_ENTITY)
    c360_fv = fs.get_feature_view(C360_FV, V2_VERSION)
    existing = {(r["NAME"], r["VERSION"]) for r in fs.list_feature_views().collect()}
    if (WEATHER_RTFV, V2_VERSION) in existing:
        fs.delete_feature_view(WEATHER_RTFV, V2_VERSION)
    fs.register_feature_view(FeatureView(
        name=WEATHER_RTFV, entities=[customer],
        realtime_config=RealtimeConfig(
            compute_fn=weather_context,
            sources=[RequestSource(schema=StructType([
                        StructField("TEMP_F", DoubleType()),
                        StructField("PRECIP_MM", DoubleType()),
                        StructField("WEATHER_CODE", DoubleType())])),
                     c360_fv.slice(["HIST_PRICE_TIER", "H_OUTD", "H_HOME"])],
            output_schema=StructType([
                StructField("WEATHER_BUCKET", StringType()),
                StructField("WEATHER_SKUS", StringType()),
                StructField("TARGET_PRICE_TIER", DoubleType()),
                StructField("INDOOR_BIAS", DoubleType()),
                StructField("OUTDOOR_READY", DoubleType())])),
        desc="Live local weather matched with the shopper's Customer 360 profile",
    ), version=V2_VERSION)
    lines = []
    wait_ready(session, WEATHER_RTFV, lines.append)
    return "; ".join(lines)


if __name__ == "__main__":
    import pandas as pd

    from common import get_feature_store, get_session

    session = get_session()
    fs = get_feature_store(session)
    assert fs.get_online_service_status().status.upper() == "RUNNING", "online service is not running"
    fg = register_all(session, fs)
    # Online reads need the PAT (loaded from .env by get_session).
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(fs.read_feature_group(fg, keys=[["C-ALEX", "S-brand-new"], ["ANON", "S-brand-new"]]).T.to_string())
