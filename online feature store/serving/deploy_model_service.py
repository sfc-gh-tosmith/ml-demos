"""Deploy SESSION_INTENT_MODEL/V1 to SPCS with automatic online feature lookup."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (COMPUTE_POOL, FV_NAME, FV_VERSION, MODEL_NAME, MODEL_VERSION, PRODUCER_ROLE,  # noqa: E402
                    SCHEMA_FQN, SERVICE_NAME, get_feature_store, get_session)

from snowflake.ml.registry import Registry  # noqa: E402

session = get_session()
session.sql(f"""
    CREATE COMPUTE POOL IF NOT EXISTS {COMPUTE_POOL}
      MIN_NODES = 1 MAX_NODES = 1 INSTANCE_FAMILY = CPU_X64_XS
      AUTO_RESUME = TRUE AUTO_SUSPEND_SECS = 600
      COMMENT = 'Streaming FV demo: session intent model service'""").collect()

fs = get_feature_store(session)
fv = fs.get_feature_view(FV_NAME, FV_VERSION)
print("feature view online config:", fv.online_config)

db, schema = SCHEMA_FQN.split(".")
reg = Registry(session=session, database_name=db, schema_name=schema)
mv = reg.get_model(MODEL_NAME).version(MODEL_VERSION)
fn = [f["name"] for f in mv.show_functions()]
print("model functions:", fn)
predict_fn = "PREDICT_PROBA" if "PREDICT_PROBA" in fn else fn[0]

mv.create_service(
    service_name=f"{SCHEMA_FQN}.{SERVICE_NAME}",
    service_compute_pool=COMPUTE_POOL,
    ingress_enabled=True,
    max_instances=1,
    feature_sources_per_function={predict_fn.lower(): [fv]},
)
# Let the storefront's PAT (role SFV_DEMO_ADMIN) call the endpoint.
session.sql(f"GRANT SERVICE ROLE {SCHEMA_FQN}.{SERVICE_NAME}!ALL_ENDPOINTS_USAGE TO ROLE {PRODUCER_ROLE}").collect()
for r in session.sql(f"SHOW ENDPOINTS IN SERVICE {SCHEMA_FQN}.{SERVICE_NAME}").collect():
    print(r["name"], r["ingress_url"])
