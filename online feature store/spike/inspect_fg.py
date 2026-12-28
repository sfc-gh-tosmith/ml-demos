"""Print what the Query API returns for a feature group row (PAT only, no login).

  .venv/bin/python spike/inspect_fg.py <CUSTOMER_ID> <SESSION_ID>
"""
import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import REC_FG, SESSION_FV, V2_VERSION, load_env  # noqa: E402

load_env()
eps = json.loads((ROOT / "storefront" / ".endpoints.json").read_text())["endpoints"]
h = {"Authorization": f'Snowflake Token="{os.environ["SNOWFLAKE_PAT"]}"', "Content-Type": "application/json"}
cid, sid = sys.argv[1], sys.argv[2]
for name, otype, entity in ((SESSION_FV, "feature_view", {"SESSION_ID": sid}),
                            (REC_FG, "feature_group", {"CUSTOMER_ID": cid, "SESSION_ID": sid})):
    r = httpx.post(f"{eps['query']}/api/v1/query", headers=h, timeout=30, json={
        "name": name, "version": V2_VERSION, "object_type": otype,
        "metadata_options": {"include_names": True, "include_serving_status": True},
        "request_rows": [{"entity": entity}]})
    print(name, r.status_code)
    b = r.json()
    names = [f["name"] for f in b["metadata"]["features"]]
    for n, v, s in zip(names, b["results"][0]["features"], b["results"][0].get("status", [])):
        if v not in (None, 0, 0.0, "") or "PIDS" in n:
            print(f"  {n:<20} {s:<12} {v}")
