"""RESTART_DEMO: bring the v2 demo back after the end-of-day stop. Runs inside Snowflake.

  CALL ML_DEMO.STREAMING_FEATURE_STORE.RESTART_DEMO();     (Snowsight, or ask CoCo)
  then:  uv run python storefront/server_v2.py --refresh   (picks up the new endpoint URLs)

Steps: create the XS online service if it's gone and wait for RUNNING (about 5-10 min), re-register
the feature views and group (the online tables don't survive a dropped service), then redeploy
SHOPPER_REC_SVC (about 7 min). Takes about 15-20 minutes in total.
"""
import time

DB, SCHEMA, WH = "ML_DEMO", "STREAMING_FEATURE_STORE", "ML_DEMO_WH"
PRODUCER_ROLE, CONSUMER_ROLE = "SFV_DEMO_ADMIN", "SFV_DEMO_APP"


def main(session):
    from snowflake.ml.feature_store import FeatureStore

    import deploy_v2
    import register_v2

    lines = []

    def log(msg):
        lines.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    session.sql("ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = 7200").collect()
    fs = FeatureStore(session=session, database=DB, name=SCHEMA, default_warehouse=WH)
    status = fs.get_online_service_status().status.upper()
    log(f"online service: {status}")
    if status == "NOT_FOUND":
        fs.create_online_service(PRODUCER_ROLE, CONSUMER_ROLE, size="XS")
        log("creating XS online service")
    t0 = time.time()
    while status != "RUNNING":
        if time.time() - t0 > 40 * 60:
            raise TimeoutError("online service not RUNNING after 40 minutes")
        time.sleep(30)
        status = fs.get_online_service_status().status.upper()
    log(f"online service RUNNING after {time.time() - t0:.0f}s")

    fs = FeatureStore(session=session, database=DB, name=SCHEMA, default_warehouse=WH)
    register_v2.register_all(session, fs, log)
    log("deploying SHOPPER_REC_SVC")
    log(deploy_v2.main(session))
    session.sql(f"ALTER TASK IF EXISTS {DB}.{SCHEMA}.STOP_DEMO_TONIGHT SUSPEND").collect()
    log("done. Run: uv run python storefront/server_v2.py --refresh")
    return "\n".join(lines)
