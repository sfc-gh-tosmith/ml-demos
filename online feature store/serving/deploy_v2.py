"""Deploy SHOPPER_REC_MODEL/V1 as SHOPPER_REC_SVC with automatic feature lookup from SHOPPER_REC_FG.

Runs inside Snowflake as a stored procedure, so no local login is needed:
  CREATE OR REPLACE PROCEDURE ML_DEMO.STREAMING_FEATURE_STORE.DEPLOY_SHOPPER_REC() ... HANDLER = 'deploy_v2.main'
  CALL ML_DEMO.STREAMING_FEATURE_STORE.DEPLOY_SHOPPER_REC();
The app then sends only CUSTOMER_ID and SESSION_ID; the service fetches the other columns itself.
"""
DB, SCHEMA, WH = "ML_DEMO", "STREAMING_FEATURE_STORE", "ML_DEMO_WH"
POOL, SERVICE, APP_ROLE = "SFV_DEMO_POOL", "SHOPPER_REC_SVC", "SFV_DEMO_ADMIN"


def main(session):
    from snowflake.ml.feature_store import FeatureStore
    from snowflake.ml.registry import Registry

    fs = FeatureStore(session=session, database=DB, name=SCHEMA, default_warehouse=WH)
    fg = fs.get_feature_group("SHOPPER_REC_FG", "V1")
    mv = Registry(session=session, database_name=DB, schema_name=SCHEMA).get_model("SHOPPER_REC_MODEL").version("V1")
    session.sql(f"DROP SERVICE IF EXISTS {DB}.{SCHEMA}.{SERVICE}").collect()
    mv.create_service(
        service_name=f"{DB}.{SCHEMA}.{SERVICE}",
        service_compute_pool=POOL,
        ingress_enabled=True,
        max_instances=1,
        feature_sources_per_function={"predict": [fg]},
    )
    session.sql(f"GRANT SERVICE ROLE {DB}.{SCHEMA}.{SERVICE}!ALL_ENDPOINTS_USAGE TO ROLE {APP_ROLE}").collect()
    eps = session.sql(f"SHOW ENDPOINTS IN SERVICE {DB}.{SCHEMA}.{SERVICE}").collect()
    return "; ".join(f"{r['name']}: {r['ingress_url']}" for r in eps)
