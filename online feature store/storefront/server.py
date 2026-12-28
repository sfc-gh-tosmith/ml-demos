"""Northwind Supply Co. storefront: local demo server.

  uv run python storefront/server.py      ->  http://localhost:8765

Routes
  GET  /                 single-page storefront (storefront/static/index.html)
  GET  /api/catalog      products + categories (loaded once from Snowflake)
  POST /api/events       forward a batch of clickstream events to the Ingest API
  POST /api/personalize  Query API (feature snapshot) + model service (prediction), in parallel

All Snowflake REST calls use the SFV_DEMO_SVC PAT from .env and pooled keep-alive clients.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_store"))
from common import (CATEGORIES, CAT_CODES, FV_NAME, FV_VERSION, SCHEMA_FQN, SERVICE_NAME,  # noqa: E402
                    STREAM_SOURCE, get_feature_store, get_session)
from transforms import session_event_features  # noqa: E402  (same function the stream FV runs)

STATIC = Path(__file__).resolve().parent / "static"
PORT = int(os.environ.get("PORT", "8765"))
CACHE = ROOT / "storefront" / ".endpoints.json"


def bootstrap():
    """Look up catalog and endpoint URLs once; cache endpoints so restarts are fast."""
    from snowflake.ml.feature_store import online_service

    session = get_session()
    products = [r.as_dict() for r in session.table(f"{SCHEMA_FQN}.PRODUCTS").collect()]
    fs = get_feature_store(session)
    st = fs.get_online_service_status()
    eps = {"ingest": online_service.endpoint_url(st, "ingest"), "query": online_service.endpoint_url(st, "query")}
    rows = session.sql(f"SHOW ENDPOINTS IN SERVICE {SCHEMA_FQN}.{SERVICE_NAME}").collect()
    eps["model"] = "https://" + next(r["ingress_url"] for r in rows if r["name"] == "inference")
    session.close()
    CACHE.write_text(json.dumps({"endpoints": eps, "products": products}))
    return eps, products


if CACHE.exists() and "--refresh" not in sys.argv:
    _c = json.loads(CACHE.read_text())
    ENDPOINTS, PRODUCTS = _c["endpoints"], _c["products"]
    from common import load_env
    load_env()
else:
    ENDPOINTS, PRODUCTS = bootstrap()

HEADERS = {"Authorization": f'Snowflake Token="{os.environ["SNOWFLAKE_PAT"]}"',
           "Content-Type": "application/json"}
ingest_client = httpx.Client(base_url=ENDPOINTS["ingest"], headers=HEADERS, timeout=15.0)
query_client = httpx.Client(base_url=ENDPOINTS["query"], headers=HEADERS, timeout=15.0)
model_client = httpx.Client(base_url=ENDPOINTS["model"], headers=HEADERS, timeout=30.0)
pool = ThreadPoolExecutor(max_workers=16)
ACKS = {}           # ticket -> ingest result, for acks that arrive after the page has updated
KEEP_WARM_SECS = 15  # idle connections through the SPCS proxy get slow after ~20 s
VISIBLE_TIMEOUT = 1.0


def keep_warm():
    """Ping all three endpoints so a demo pause never costs a cold TLS handshake or a cold container."""
    import threading

    def loop():
        while True:
            for fn in (lambda: ingest_client.post("/api/v1/ingest", json={"records": {STREAM_SOURCE: []}, "dry_run": True}),
                       lambda: do_query("S-keepwarm"),
                       lambda: do_predict("S-keepwarm")):
                try:
                    fn()
                except Exception:
                    pass
            time.sleep(KEEP_WARM_SECS)
    threading.Thread(target=loop, daemon=True).start()


def ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def do_ingest(events):
    t0 = time.perf_counter()
    r = ingest_client.post("/api/v1/ingest", json={"records": {STREAM_SOURCE: events[:50]}})
    elapsed = ms(t0)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text}
    src = body.get("sources", {}).get(STREAM_SOURCE, {})
    fv_results = src.get("feature_views", {}).get("results", [])
    online_ok = r.status_code == 200 or (
        src.get("records", {}).get("failed", 1) == 0
        and all(fr.get("status") == "success" or fr.get("error", {}).get("store") == "offline" for fr in fv_results))
    warnings = [fr["error"]["message"][:160] for fr in fv_results if fr.get("error")]
    return {"http_status": r.status_code, "ingest_ms": elapsed, "records": len(events[:50]),
            "online_written": online_ok, "warnings": warnings,
            "endpoint": ENDPOINTS["ingest"].split("//")[-1] + "/api/v1/ingest",
            "transformed": transform_preview(events[:50])}


def transform_preview(events):
    """Run the stream FV's transformation_fn locally so the walkthrough can show its output row."""
    df = pd.DataFrame(events)
    df["EVENT_TS"] = pd.to_datetime(df["EVENT_TS"])
    out = session_event_features(df)
    rows = []
    for rec in out.to_dict(orient="records"):
        rows.append({k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in rec.items()
                     if k in ("SESSION_ID", "EVENT_TS") or v})
    return rows


def do_query(session_id):
    t0 = time.perf_counter()
    r = query_client.post("/api/v1/query", json={
        "name": FV_NAME, "version": FV_VERSION, "object_type": "feature_view",
        "metadata_options": {"include_names": True}, "include_diagnostics": True,
        "request_rows": [{"entity": {"SESSION_ID": session_id}}]})
    elapsed = ms(t0)
    r.raise_for_status()
    body = r.json()
    names = [f["name"] for f in body["metadata"]["features"]]
    vals = dict(zip(names, body["results"][0]["features"]))
    vals.pop("SESSION_ID", None)
    full = {k: (v or 0) for k, v in vals.items()}
    nonzero = {k: v for k, v in full.items() if v}
    return {"query_ms": elapsed, "features": nonzero, "all_features": full, "server": body.get("diagnostics"),
            "endpoint": ENDPOINTS["query"].split("//")[-1] + "/api/v1/query"}


def do_predict(session_id):
    t0 = time.perf_counter()
    r = model_client.post("/predict-proba", json={
        "dataframe_split": {"index": [0], "columns": ["SESSION_ID"], "data": [[session_id]]}})
    elapsed = ms(t0)
    r.raise_for_status()
    row = r.json()["data"][0][1]
    probs = [float(row[f"output_feature_{i}"]) for i in range(len(CAT_CODES))]
    ranked = sorted(zip(CAT_CODES, probs), key=lambda x: -x[1])
    return {"model_ms": elapsed, "probs": dict(zip(CAT_CODES, probs)),
            "top3": [{"category": c, "p": round(p, 4)} for c, p in ranked[:3]],
            "endpoint": ENDPOINTS["model"].split("//")[-1] + "/predict-proba",
            "request": {"dataframe_split": {"columns": ["SESSION_ID"], "data": [[session_id]]}}}


def do_track(events, expected_events):
    """One click: ingest, read features as soon as they are visible online, then predict.

    The Ingest API acks only after both the online write and the offline (training) copy finish;
    the online write is usually readable well before that, so we don't make the page wait for the ack.
    """
    import uuid

    for e in events:
        e["PRICE"] = float(e["PRICE"])
    sid = events[0]["SESSION_ID"]
    t0 = time.perf_counter()
    ticket = uuid.uuid4().hex

    def ingest_and_store():
        res = do_ingest(events)
        res["ack_ms"] = ms(t0)
        ACKS[ticket] = res
        return res

    f_ing = pool.submit(ingest_and_store)
    polls, snap = 0, None
    while time.perf_counter() - t0 < VISIBLE_TIMEOUT:
        snap = do_query(sid)
        polls += 1
        if (snap["all_features"].get("EVENTS_30M") or 0) >= expected_events:
            break
        if f_ing.done() and f_ing.result()["http_status"] >= 400:
            break
    visible_ms = ms(t0)
    pred = do_predict(sid)
    out = {"snapshot": snap, "prediction": pred, "visible_ms": visible_ms, "polls": polls,
           "fresh": (snap["all_features"].get("EVENTS_30M") or 0) >= expected_events,
           "server_total_ms": ms(t0), "ticket": ticket}
    out["ingest"] = f_ing.result() if f_ing.done() else {"pending": True, "endpoint": ENDPOINTS["ingest"].split("//")[-1] + "/api/v1/ingest",
                                                          "transformed": transform_preview(events)}
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path == "/api/catalog":
            cats = [{"code": c, "name": n, "color": col, "emoji": e} for c, n, col, e in CATEGORIES]
            return self._json(200, {"products": PRODUCTS, "categories": cats})
        if self.path in ("/", "/index.html"):
            data = (STATIC / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = self._body()
            if self.path == "/api/events":
                events = body.get("events", [])
                for e in events:  # coerce to the stream source schema
                    e["PRICE"] = float(e["PRICE"])
                return self._json(200, do_ingest(events))
            if self.path == "/api/personalize":
                sid = body["session_id"]
                t0 = time.perf_counter()
                fq, fp = pool.submit(do_query, sid), pool.submit(do_predict, sid)
                out = {"snapshot": fq.result(), "prediction": fp.result()}
                out["server_total_ms"] = ms(t0)
                return self._json(200, out)
            if self.path == "/api/track":
                return self._json(200, do_track(body["events"], int(body.get("expected_events", 0))))
            if self.path == "/api/ack":
                return self._json(200, ACKS.get(body.get("ticket"), {"pending": True}))
            self._json(404, {"error": "not found"})
        except httpx.HTTPStatusError as e:
            self._json(502, {"error": f"upstream {e.response.status_code}: {e.response.text[:300]}"})
        except Exception as e:  # surface errors in the log panel
            self._json(500, {"error": f"{type(e).__name__}: {e}"[:400]})


if __name__ == "__main__":
    keep_warm()
    print(f"Northwind storefront on http://localhost:{PORT}  (model: {ENDPOINTS['model']})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
