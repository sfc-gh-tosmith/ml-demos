"""Smoke test the online service over REST with the service user's PAT.

Ingests a short synthetic session into WEB_EVENTS, then polls the Query API for
SESSION_INTENT_FV until the new events show up. Reports ingest latency, query
latency, and ingest-to-readable lag.
"""
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FV_NAME, FV_VERSION, STREAM_SOURCE, get_feature_store, get_session  # noqa: E402
from snowflake.ml.feature_store import online_service  # noqa: E402

session = get_session()
fs = get_feature_store(session)
status = fs.get_online_service_status()
ingest_url = online_service.endpoint_url(status, "ingest")
query_url = online_service.endpoint_url(status, "query")
session.close()

headers = {"Authorization": f'Snowflake Token="{os.environ["SNOWFLAKE_PAT"]}"',
           "Content-Type": "application/json"}
client = httpx.Client(http2=False, timeout=30.0, headers=headers)

sid = "S-smoke-" + uuid.uuid4().hex[:8]
now = datetime.now(timezone.utc)
records = [
    {"SESSION_ID": sid, "EVENT_TS": (now - timedelta(seconds=30 - i * 5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
     "EVENT_TYPE": et, "PRODUCT_ID": pid, "CATEGORY": "OUTD", "PRICE": price}
    for i, (et, pid, price) in enumerate([("view", "OUTD-001", 189.0), ("view", "OUTD-004", 59.0),
                                          ("add_to_cart", "OUTD-001", 189.0)])
]

query_body = {"name": FV_NAME, "version": FV_VERSION, "object_type": "feature_view",
              "metadata_options": {"include_names": True},
              "request_rows": [{"entity": {"SESSION_ID": sid}}]}

# warm up both connections
client.post(f"{query_url}/api/v1/query", json=query_body)

t0 = time.perf_counter()
r = client.post(f"{ingest_url}/api/v1/ingest", json={"records": {STREAM_SOURCE: records}})
ingest_ms = (time.perf_counter() - t0) * 1000
print(f"ingest HTTP {r.status_code} in {ingest_ms:.0f} ms")
print(json.dumps(r.json(), indent=1)[:800])
if r.status_code >= 400:
    print("ingest reported an error; checking whether the online write landed anyway")

lag_start = time.perf_counter()
for attempt in range(40):
    t1 = time.perf_counter()
    q = client.post(f"{query_url}/api/v1/query", json=query_body)
    q_ms = (time.perf_counter() - t1) * 1000
    q.raise_for_status()
    body = q.json()
    names = [f["name"] for f in body["metadata"]["features"]]
    vals = dict(zip(names, body["results"][0]["features"]))
    if vals.get("EVENTS_5M"):
        lag_ms = (time.perf_counter() - lag_start) * 1000 + ingest_ms
        print(f"readable after ~{lag_ms:.0f} ms (attempt {attempt + 1}); query {q_ms:.0f} ms")
        print({k: v for k, v in vals.items() if v not in (None, 0, 0.0)})
        break
    time.sleep(0.1)
else:
    print("features not visible after polling; last response:", json.dumps(body)[:600])

lat = []
for _ in range(20):
    t1 = time.perf_counter()
    client.post(f"{query_url}/api/v1/query", json=query_body).raise_for_status()
    lat.append((time.perf_counter() - t1) * 1000)
lat.sort()
print(f"query latency from laptop: p50={lat[10]:.0f} ms  p90={lat[18]:.0f} ms")
