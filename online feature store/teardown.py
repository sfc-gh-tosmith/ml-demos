"""Stop or restart the demo from the laptop, using the PAT in .env (no browser login).

  uv run python teardown.py            stop now: runs the STOP_DEMO_NIGHTLY task (same as 7 PM ET), about 1 min
  uv run python teardown.py --restart  bring v2 back: runs the RESTART_DEMO_NOW task, about 15 min
  uv run python teardown.py --status   online service status and the latest task runs

The tasks run as SYSADMIN; the PAT's role (SFV_DEMO_ADMIN) may only trigger and monitor them.
From Snowsight you can also call the procedures directly:
  CALL ML_DEMO.STREAMING_FEATURE_STORE.STOP_DEMO();
  CALL ML_DEMO.STREAMING_FEATURE_STORE.RESTART_DEMO();
Afterwards: uv run python storefront/server_v2.py --refresh  (endpoint URLs change on restart)
"""
import json
import os
import sys
import time

import httpx

from common import DATABASE, FS_SCHEMA, SCHEMA_FQN, WAREHOUSE, load_env

ACCOUNT_HOST = "https://sfsenorthamerica-tsmith-aws1.snowflakecomputing.com"


def run(statement, timeout=120):
    r = httpx.post(f"{ACCOUNT_HOST}/api/v2/statements", timeout=timeout, json={
        "statement": statement, "warehouse": WAREHOUSE, "role": "SFV_DEMO_ADMIN", "database": DATABASE,
        "schema": FS_SCHEMA, "timeout": timeout},
        headers={"Authorization": f"Bearer {os.environ['SNOWFLAKE_PAT']}",
                 "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
                 "Content-Type": "application/json", "Accept": "application/json"})
    if r.status_code >= 400:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:400]}")
    return r.json().get("data", [])


def status():
    s = json.loads(run(f"SELECT SYSTEM$GET_FEATURE_STORE_ONLINE_SERVICE_STATUS('{SCHEMA_FQN}')")[0][0])
    print("online service:", s.get("status"))
    for row in run(f"""SELECT NAME, STATE, SCHEDULED_TIME, COMPLETED_TIME, LEFT(COALESCE(ERROR_MESSAGE, RETURN_VALUE, ''), 160)
                       FROM TABLE({DATABASE}.INFORMATION_SCHEMA.TASK_HISTORY(RESULT_LIMIT => 10))
                       WHERE NAME IN ('STOP_DEMO_NIGHTLY', 'RESTART_DEMO_NOW') ORDER BY SCHEDULED_TIME DESC LIMIT 4"""):
        print("  ", " | ".join(str(x) for x in row))


load_env()
if "--status" in sys.argv:
    status()
elif "--restart" in sys.argv:
    run(f"EXECUTE TASK {SCHEMA_FQN}.RESTART_DEMO_NOW")
    print("Restart started in Snowflake (about 15 minutes). Check with: uv run python teardown.py --status")
    print("When it shows SUCCEEDED: uv run python storefront/server_v2.py --refresh")
else:
    run(f"EXECUTE TASK {SCHEMA_FQN}.STOP_DEMO_NIGHTLY")
    print("Stop started in Snowflake.")
    time.sleep(60)
    status()
