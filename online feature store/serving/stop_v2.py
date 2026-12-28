"""STOP_DEMO: stop the demo's always-on billing. Runs inside Snowflake; the STOP_DEMO_NIGHTLY task calls it.

Snowflake drops the online service only after every online feature view in the schema is deleted,
so this deletes the v2 feature group and views, v1's SESSION_INTENT_FV, and their stream sources,
then drops the online service and suspends the model services. Tables, the trained models, and the
code stay. RESTART_DEMO recreates v2. v1 needs its own scripts (setup/02 + feature_store/
register_feature_store.py) to come back. Safe to run when the demo is already stopped.
"""
DB, SCHEMA, WH = "ML_DEMO", "STREAMING_FEATURE_STORE", "ML_DEMO_WH"
GROUPS = ["SHOPPER_REC_FG"]
VIEWS = ["SESSION_SHIFT_RTFV", "CART_CONTEXT_RTFV", "WEATHER_CONTEXT_RTFV", "SESSION_STREAM_FV", "CUSTOMER_C360_FV", "SESSION_INTENT_FV"]
STREAMS = ["SHOP_EVENTS", "WEB_EVENTS"]
SERVICES = ["SHOPPER_REC_SVC", "SESSION_INTENT_SVC"]


def main(session):
    from snowflake.ml.feature_store import FeatureStore

    log = []
    fs = FeatureStore(session=session, database=DB, name=SCHEMA, default_warehouse=WH)
    for svc in SERVICES:
        try:
            session.sql(f"ALTER SERVICE IF EXISTS {DB}.{SCHEMA}.{svc} SUSPEND").collect()
            log.append(f"suspended {svc}")
        except Exception as e:
            log.append(f"{svc}: {str(e)[:120]}")
    for r in fs.list_feature_groups().collect():
        if r["NAME"] in GROUPS:
            fs.delete_feature_group(r["NAME"], r["VERSION"])
            log.append(f"deleted group {r['NAME']}")
    views = [(r["NAME"], r["VERSION"]) for r in fs.list_feature_views().collect()]
    for name in VIEWS:  # real-time views before their sources
        for n, v in views:
            if n == name:
                fs.delete_feature_view(n, v)
                log.append(f"deleted {n}/{v}")
    existing = [r["NAME"] for r in fs.list_stream_sources().collect()]
    for name in STREAMS:
        if name in existing:
            fs.delete_stream_source(name)
            log.append(f"deleted stream source {name}")
    if fs.get_online_service_status().status.upper() != "NOT_FOUND":
        fs.drop_online_service()
        log.append("dropped online service")
    else:
        log.append("online service already gone")
    return "; ".join(log)
