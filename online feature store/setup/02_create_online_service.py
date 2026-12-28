"""Create the XS online service for the feature store schema and wait for RUNNING."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CONSUMER_ROLE, PRODUCER_ROLE, get_feature_store, get_session  # noqa: E402

session = get_session()
session.sql("ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = 3600").collect()
fs = get_feature_store(session, create=True)

status = fs.get_online_service_status()
print("initial status:", status.status)
if status.status.upper() == "NOT_FOUND":
    print(fs.create_online_service(PRODUCER_ROLE, CONSUMER_ROLE, size="XS"))

t0 = time.time()
while True:
    status = fs.get_online_service_status()
    state = status.status.upper()
    print(f"[{int(time.time() - t0)}s] {state} {status.message or ''}", flush=True)
    if state == "RUNNING":
        break
    if time.time() - t0 > 40 * 60:
        raise TimeoutError("online service not RUNNING after 40 min")
    time.sleep(30)
print("size:", status.size)
print("endpoints:", status.endpoints)
