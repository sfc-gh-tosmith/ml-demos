-- Tear down the streaming FV personalization demo (run as SYSADMIN).
-- Stops all billing: online service, model service, compute pool.
-- Prefer `uv run python teardown.py`, which drops the online service through the SDK first.
USE ROLE SYSADMIN;

DROP SERVICE IF EXISTS ML_DEMO.STREAMING_FEATURE_STORE.SESSION_INTENT_SVC;
ALTER COMPUTE POOL IF EXISTS SFV_DEMO_POOL STOP ALL;
DROP COMPUTE POOL IF EXISTS SFV_DEMO_POOL;

-- Full removal (also drops the feature store, data, and model). The online service
-- must be dropped first (teardown.py --all does both).
-- DROP SCHEMA IF EXISTS ML_DEMO.STREAMING_FEATURE_STORE;

-- ACCOUNTADMIN-owned leftovers from the first setup attempt:
-- DROP WAREHOUSE IF EXISTS SFV_DEMO_WH;
-- DROP USER IF EXISTS SFV_DEMO_SVC;
-- DROP ROLE IF EXISTS SFV_DEMO_APP;
-- DROP ROLE IF EXISTS SFV_DEMO_ADMIN;
