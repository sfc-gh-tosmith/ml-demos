"""Call the model service with only a SESSION_ID; the service looks up features itself.

Ingests a fresh 'camping' session first so there is something to predict on.
"""
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CAT_CODES, SCHEMA_FQN, SERVICE_NAME, STREAM_SOURCE, get_feature_store, get_session  # noqa: E402
from snowflake.ml.feature_store import online_service  # noqa: E402

session = get_session()
url = "https://" + next(r["ingress_url"] for r in session.sql(f"SHOW ENDPOINTS IN SERVICE {SCHEMA_FQN}.{SERVICE_NAME}").collect()
                       if r["name"] == "inference")
ingest_url = online_service.endpoint_url(get_feature_store(session).get_online_service_status(), "ingest")
session.close()

headers = {"Authorization": f'Snowflake Token="{os.environ["SNOWFLAKE_PAT"]}"', "Content-Type": "application/json"}
client = httpx.Client(headers=headers, timeout=60.0)

sid = "S-test-" + uuid.uuid4().hex[:8]
now = datetime.now(timezone.utc)
events = [{"SESSION_ID": sid, "EVENT_TS": (now - timedelta(seconds=60 - 6 * i)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
           "EVENT_TYPE": et, "PRODUCT_ID": f"{cat}-00{i % 9 + 1}", "CATEGORY": cat, "PRICE": 50.0}
          for i, (et, cat) in enumerate([("view", "ELEC"), ("view", "OUTD"), ("view", "OUTD"),
                                         ("add_to_cart", "OUTD"), ("view", "OUTD")])]
r = client.post(f"{ingest_url}/api/v1/ingest", json={"records": {STREAM_SOURCE: events}})
print("ingest HTTP", r.status_code)

payload = {"dataframe_split": {"index": [0], "columns": ["SESSION_ID"], "data": [[sid]]}}
lat = []
for i in range(6):
    t0 = time.perf_counter()
    resp = client.post(f"{url}/predict-proba", json=payload)
    lat.append((time.perf_counter() - t0) * 1000)
    if i == 0:
        print("HTTP", resp.status_code)
        print(resp.text[:900])
resp.raise_for_status()
row = resp.json()["data"][0][1]
probs = sorted(((CAT_CODES[i], row[f"output_feature_{i}"]) for i in range(len(CAT_CODES))), key=lambda x: -x[1])
print("top-3:", [(c, round(p, 3)) for c, p in probs[:3]])
print("latency ms (first is cold):", [round(x) for x in lat])
