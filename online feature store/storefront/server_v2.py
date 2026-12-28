"""Northwind Supply Co. v2 storefront server: three-tier product recommendations.

  uv run python storefront/server_v2.py                  ->  http://localhost:8766
  uv run python storefront/server_v2.py --refresh        re-read catalog and endpoint URLs
  uv run python storefront/server_v2.py --no-keep-warm   don't ping the endpoints in the background

Every Snowflake call uses the SFV_DEMO_SVC PAT from .env (SQL API for the catalog, REST for the
feature store and the model), so starting the server never opens a browser login.

Routes
  GET  /                 single-page storefront (static/shop.html)
  GET  /api/catalog      products, categories, brands, demo shoppers
  POST /api/track        ingest clicks -> wait until visible online -> predict + read features
  POST /api/personalize  predict + read features without new clicks (page load, sign-in)
  POST /api/ack          the full ingest acknowledgement, when the page asks for it later
"""
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import (ANON_CUSTOMER, BRANDS, CART_RTFV, CATEGORIES, C360_FV, DATABASE, FREE_SHIP_THRESHOLD,  # noqa: E402
                    FS_SCHEMA, PERSONAS, REC_FG, REC_SERVICE, SCHEMA_FQN, SESSION_FV, SHIFT_RTFV, SHOP_STREAM,
                    TIER_NAMES, V2_VERSION, WAREHOUSE, WEATHER_RTFV, load_env)

STATIC = Path(__file__).resolve().parent / "static"
PORT = int(os.environ.get("PORT", "8766"))
CACHE = Path(__file__).resolve().parent / ".endpoints_v2.json"
ACCOUNT_HOST = "https://sfsenorthamerica-tsmith-aws1.snowflakecomputing.com"
APP_ROLE = "SFV_DEMO_ADMIN"
TIER_OF = {C360_FV: "batch", SESSION_FV: "stream", SHIFT_RTFV: "realtime"}
VISIBLE_TIMEOUT = 1.5
POLL_PAUSE = 0.025
KEEP_WARM_SECS = 15

load_env()
PAT = os.environ["SNOWFLAKE_PAT"]
HEADERS = {"Authorization": f'Snowflake Token="{PAT}"', "Content-Type": "application/json"}


def sql_api(statement: str):
    """Run one statement through the SQL API with the PAT and return its rows."""
    r = httpx.post(f"{ACCOUNT_HOST}/api/v2/statements", timeout=60, json={
        "statement": statement, "warehouse": WAREHOUSE, "role": APP_ROLE,
        "database": DATABASE, "schema": FS_SCHEMA},
        headers={"Authorization": f"Bearer {PAT}", "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
                 "Content-Type": "application/json", "Accept": "application/json"})
    r.raise_for_status()
    body = r.json()
    cols = [c["name"] for c in body["resultSetMetaData"]["rowType"]]
    return [dict(zip(cols, row)) for row in body["data"]]


def bootstrap():
    products = sql_api(f"SELECT * FROM {SCHEMA_FQN}.SHOP_PRODUCTS ORDER BY PRODUCT_ID")
    for p in products:
        for k in ("PRICE", "POPULARITY"):
            p[k] = float(p[k])
        for k in ("PRICE_TIER", "KIT"):
            p[k] = int(p[k])
    status = json.loads(sql_api(
        f"SELECT SYSTEM$GET_FEATURE_STORE_ONLINE_SERVICE_STATUS('{SCHEMA_FQN}') AS S")[0]["S"])
    if status.get("status") != "RUNNING":
        raise SystemExit(f"Online service is {status.get('status')}. Run restart_demo.py first.")
    eps = {e["name"]: e["url"] for e in status["endpoints"]}
    rows = sql_api(f"SHOW ENDPOINTS IN SERVICE {SCHEMA_FQN}.{REC_SERVICE}")
    eps["model"] = "https://" + next(r["ingress_url"] for r in rows if r["name"] == "inference")
    CACHE.write_text(json.dumps({"endpoints": eps, "products": products}))
    return eps, products


if CACHE.exists() and "--refresh" not in sys.argv:
    _c = json.loads(CACHE.read_text())
    ENDPOINTS, PRODUCTS = _c["endpoints"], _c["products"]
else:
    ENDPOINTS, PRODUCTS = bootstrap()

ingest_client = httpx.Client(base_url=ENDPOINTS["ingest"], headers=HEADERS, timeout=15.0)
query_client = httpx.Client(base_url=ENDPOINTS["query"], headers=HEADERS, timeout=15.0)
model_client = httpx.Client(base_url=ENDPOINTS["model"], headers=HEADERS, timeout=30.0)
pool = ThreadPoolExecutor(max_workers=24)
ACKS = {}  # ticket -> ingest result; removed once the page has read it
ACKS_LOCK = threading.Lock()
WEATHER_CACHE = {}  # (lat2, lon2) -> (expires, payload)
WMO_LABELS = {
    0: "Clear", 1: "Mostly Clear", 2: "Partly Cloudy", 3: "Overcast",
    45: "Foggy", 48: "Freezing Fog", 51: "Light Drizzle", 53: "Drizzle", 55: "Heavy Drizzle",
    61: "Light Rain", 63: "Rain", 65: "Heavy Rain", 66: "Freezing Rain", 67: "Freezing Rain",
    71: "Light Snow", 73: "Snow", 75: "Heavy Snow", 77: "Snow Grains",
    80: "Rain Showers", 81: "Rain Showers", 82: "Heavy Showers", 85: "Snow Showers", 86: "Snow Showers",
    95: "Thunderstorm", 96: "Thunderstorm", 99: "Severe Storm",
}
CITY_PRESETS = [
    {"id": "auto", "label": "My Current Location"},
    {"id": "seattle", "label": "Seattle, WA", "city": "Seattle, WA", "lat": 47.6062, "lon": -122.3321},
    {"id": "denver", "label": "Denver, CO", "city": "Denver, CO", "lat": 39.7392, "lon": -104.9903},
    {"id": "miami", "label": "Miami, FL", "city": "Miami, FL", "lat": 25.7617, "lon": -80.1918},
    {"id": "boston", "label": "Boston, MA", "city": "Boston, MA", "lat": 42.3601, "lon": -71.0589},
    {"id": "phoenix", "label": "Phoenix, AZ", "city": "Phoenix, AZ", "lat": 33.4484, "lon": -112.0740},
]


def ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def host(url):
    return url.split("//")[-1]


# ---------------------------------------------------------------------------
# Snowflake calls
# ---------------------------------------------------------------------------
def do_ingest(events):
    t0 = time.perf_counter()
    r = ingest_client.post("/api/v1/ingest", json={"records": {SHOP_STREAM: events[:50]}})
    elapsed = ms(t0)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text}
    src = body.get("sources", {}).get(SHOP_STREAM, {})
    fv_results = src.get("feature_views", {}).get("results", [])
    # A 503 whose only error is the offline (training) copy still wrote the online store.
    online_ok = r.status_code == 200 or (
        src.get("records", {}).get("failed", 1) == 0
        and all(fr.get("status") == "success" or fr.get("error", {}).get("store") == "offline" for fr in fv_results))
    warnings = [fr["error"]["message"][:160] for fr in fv_results if fr.get("error")]
    return {"http_status": r.status_code, "ingest_ms": elapsed, "records": len(events[:50]),
            "online_written": online_ok, "warnings": warnings,
            "endpoint": host(ENDPOINTS["ingest"]) + "/api/v1/ingest"}


def last_event_epoch(session_id):
    r = query_client.post("/api/v1/query", json={
        "name": SESSION_FV, "version": V2_VERSION, "object_type": "feature_view",
        "features": ["LAST_EVENT_EPOCH"], "request_rows": [{"entity": {"SESSION_ID": session_id}}]})
    r.raise_for_status()
    v = r.json()["results"][0]["features"][0]
    return float(v) if v is not None else 0.0


def read_features(customer_id, session_id):
    """The feature group row the model sees, split by tier for the inspector."""
    t0 = time.perf_counter()
    r = query_client.post("/api/v1/query", json={
        "name": REC_FG, "version": V2_VERSION, "object_type": "feature_group",
        "metadata_options": {"include_names": True}, "include_diagnostics": True,
        "request_rows": [{"entity": {"CUSTOMER_ID": customer_id, "SESSION_ID": session_id}}]})
    elapsed = ms(t0)
    r.raise_for_status()
    body = r.json()
    tiers = {"batch": {}, "stream": {}, "realtime": {}}
    for meta, val in zip(body["metadata"]["features"], body["results"][0]["features"]):
        tiers[TIER_OF.get(str(meta.get("feature_view", "")).strip('"').upper(), "stream")][meta["name"]] = val
    return {"query_ms": elapsed, "tiers": tiers, "server": body.get("diagnostics"),
            "endpoint": host(ENDPOINTS["query"]) + "/api/v1/query"}


def read_cart_context(session_id, cart_subtotal):
    r = query_client.post("/api/v1/query", json={
        "name": CART_RTFV, "version": V2_VERSION, "object_type": "feature_view",
        "metadata_options": {"include_names": True},
        "request_rows": [{"entity": {"SESSION_ID": session_id},
                          "request_context": {"CART_SUBTOTAL": float(cart_subtotal or 0.0)}}]})
    r.raise_for_status()
    body = r.json()
    return dict(zip([f["name"] for f in body["metadata"]["features"]], body["results"][0]["features"]))


def fetch_weather(lat=None, lon=None, city=None):
    """Look up current weather via Open-Meteo (with IP geolocation fallback if lat/lon omitted)."""
    source = "browser"
    if lat is None or lon is None:
        source = "ip"
        try:
            g = httpx.get("https://ipwho.is/", timeout=5.0).json()
            if g.get("success") and g.get("latitude") is not None:
                lat, lon = float(g["latitude"]), float(g["longitude"])
                city = city or f"{g.get('city', 'Local')}, {g.get('region_code') or g.get('region') or ''}".strip(", ")
        except Exception:
            pass
    if lat is None or lon is None:
        lat, lon, city, source = 42.3601, -71.0589, "Boston, MA", "default"
    key = (round(float(lat), 2), round(float(lon), 2))
    cached = WEATHER_CACHE.get(key)
    if cached and cached[0] > time.time():
        out = dict(cached[1])
        if city:
            out["city"] = city
        return out
    if not city:
        try:
            rg = httpx.get(
                f"https://api.bigdatacloud.net/data/reverse-geocode-client?latitude={lat}&longitude={lon}&localityLanguage=en",
                timeout=4.0,
            ).json()
            loc = rg.get("city") or rg.get("locality") or rg.get("principalSubdivision") or "Your Area"
            reg = rg.get("principalSubdivisionCode", "").split("-")[-1]
            city = f"{loc}, {reg}" if reg and reg not in loc else loc
        except Exception:
            city = "Your Area"
    r = httpx.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": lat, "longitude": lon, "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
                "current": "temperature_2m,precipitation,weather_code,wind_speed_10m"},
        timeout=6.0,
    )
    r.raise_for_status()
    cur = r.json().get("current", {})
    wcode = int(cur.get("weather_code", 0) or 0)
    out = {
        "city": city, "lat": round(float(lat), 4), "lon": round(float(lon), 4), "source": source,
        "temp_f": round(float(cur.get("temperature_2m", 65.0)), 1),
        "precip_mm": round(float(cur.get("precipitation", 0.0)), 2),
        "wind_mph": round(float(cur.get("wind_speed_10m", 0.0)), 1),
        "weather_code": wcode,
        "condition": WMO_LABELS.get(wcode, "Clear"),
    }
    WEATHER_CACHE[key] = (time.time() + 600, out)
    return out


def read_weather_context(customer_id, weather):
    t0 = time.perf_counter()
    r = query_client.post("/api/v1/query", json={
        "name": WEATHER_RTFV, "version": V2_VERSION, "object_type": "feature_view",
        "metadata_options": {"include_names": True},
        "request_rows": [{"entity": {"CUSTOMER_ID": customer_id},
                          "request_context": {
                              "TEMP_F": float(weather.get("temp_f", 65.0)),
                              "PRECIP_MM": float(weather.get("precip_mm", 0.0)),
                              "WEATHER_CODE": float(weather.get("weather_code", 0.0)),
                          }}]})
    elapsed = ms(t0)
    r.raise_for_status()
    body = r.json()
    feats = dict(zip([f["name"] for f in body["metadata"]["features"]], body["results"][0]["features"]))
    feats["query_ms"] = elapsed
    return feats


def do_predict(customer_id, session_id):
    payload = {"dataframe_split": {"index": [0], "columns": ["CUSTOMER_ID", "SESSION_ID"],
                                   "data": [[customer_id, session_id]]}}
    t0 = time.perf_counter()
    r = model_client.post("/predict", json=payload)
    elapsed = ms(t0)
    r.raise_for_status()
    out = r.json()["data"][0][1]
    top = [{"product_id": x.split(":")[0], "score": float(x.split(":")[1])} for x in out["TOP_PRODUCTS"].split("|")]
    cats = {x.split(":")[0]: float(x.split(":")[1]) for x in out["CATEGORY_SCORES"].split("|")}
    return {"model_ms": elapsed, "top_products": top, "category_scores": cats, "top_category": out["TOP_CATEGORY"],
            "endpoint": host(ENDPOINTS["model"]) + "/predict", "request": payload}


def personalize(customer_id, session_id, cart_subtotal, t0=None, weather=None):
    t0 = t0 or time.perf_counter()
    f_pred = pool.submit(do_predict, customer_id, session_id)
    f_feat = pool.submit(read_features, customer_id, session_id)
    f_cart = pool.submit(read_cart_context, session_id, cart_subtotal)
    f_wx = pool.submit(read_weather_context, customer_id, weather) if weather else None
    out = {"prediction": f_pred.result(), "features": f_feat.result()}
    try:
        out["cart"] = f_cart.result()
    except Exception as e:  # the banner is optional; never block a page update on it
        out["cart"] = {"error": str(e)[:200]}
    if f_wx:
        try:
            out["weather_features"] = f_wx.result()
        except Exception as e:
            out["weather_features"] = {"error": str(e)[:200]}
    out["server_total_ms"] = ms(t0)
    return out


def do_track(customer_id, session_id, events, cart_subtotal, weather=None):
    """One click: ingest, wait until the newest event is visible online, then predict.

    The ingest acknowledgement also waits for the offline (training) copy, so the page doesn't
    wait for it; /api/ack returns it afterwards.
    """
    for e in events:
        e["PRICE"] = float(e["PRICE"])
    newest = max(datetime.fromisoformat(e["EVENT_TS"].replace("Z", "+00:00")).timestamp() for e in events)
    t0 = time.perf_counter()
    ticket = uuid.uuid4().hex

    def ingest_and_store():
        res = do_ingest(events)
        res["ack_ms"] = ms(t0)
        with ACKS_LOCK:
            ACKS[ticket] = res
        return res

    f_ing = pool.submit(ingest_and_store)
    polls, fresh = 0, False
    while time.perf_counter() - t0 < VISIBLE_TIMEOUT:
        polls += 1
        if last_event_epoch(session_id) >= newest - 0.002:
            fresh = True
            break
        if f_ing.done() and not f_ing.result()["online_written"]:
            break
        time.sleep(POLL_PAUSE)
    visible_ms = ms(t0)
    out = personalize(customer_id, session_id, cart_subtotal, t0, weather=weather)
    out.update({"visible_ms": visible_ms, "polls": polls, "fresh": fresh, "ticket": ticket})
    if f_ing.done():
        out["ingest"] = f_ing.result()
        with ACKS_LOCK:
            ACKS.pop(ticket, None)
    else:
        out["ingest"] = {"pending": True, "endpoint": host(ENDPOINTS["ingest"]) + "/api/v1/ingest"}
    return out


def keep_warm():
    """Ping the endpoints so a pause in the demo doesn't cost a cold connection. Disable with --no-keep-warm."""
    def loop():
        while True:
            for fn in (lambda: ingest_client.post("/api/v1/ingest", json={"records": {SHOP_STREAM: []}, "dry_run": True}),
                       lambda: last_event_epoch("S-keepwarm"),
                       lambda: do_predict(ANON_CUSTOMER, "S-keepwarm")):
                try:
                    fn()
                except Exception:
                    pass
            time.sleep(KEEP_WARM_SECS)
    threading.Thread(target=loop, daemon=True).start()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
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
        parsed = urlparse(self.path)
        if parsed.path == "/api/catalog":
            return self._json(200, {
                "products": PRODUCTS,
                "categories": [{"code": c, "name": n, "color": col, "emoji": e} for c, n, col, e in CATEGORIES],
                "brands": dict(BRANDS), "tiers": TIER_NAMES, "free_ship_threshold": FREE_SHIP_THRESHOLD,
                "personas": [{k: p[k] for k in ("CUSTOMER_ID", "FIRST_NAME", "BLURB")} for p in PERSONAS],
                "cities": CITY_PRESETS, "anon": ANON_CUSTOMER})
        if parsed.path == "/api/weather":
            qs = parse_qs(parsed.query)
            lat = float(qs["lat"][0]) if "lat" in qs else None
            lon = float(qs["lon"][0]) if "lon" in qs else None
            city = qs["city"][0] if "city" in qs else None
            try:
                return self._json(200, fetch_weather(lat, lon, city))
            except Exception as e:
                return self._json(502, {"error": f"{type(e).__name__}: {e}"[:300]})
        if parsed.path in ("/", "/index.html", "/shop.html"):
            data = (STATIC / "shop.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            b = self._body()
            cid = b.get("customer_id") or ANON_CUSTOMER
            wx = b.get("weather")
            if self.path == "/api/track":
                return self._json(200, do_track(cid, b["session_id"], b["events"], b.get("cart_subtotal", 0.0), weather=wx))
            if self.path == "/api/personalize":
                return self._json(200, personalize(cid, b["session_id"], b.get("cart_subtotal", 0.0), weather=wx))
            if self.path == "/api/ack":
                with ACKS_LOCK:
                    res = ACKS.pop(b.get("ticket"), None)
                return self._json(200, res or {"pending": True})
            self._json(404, {"error": "not found"})
        except httpx.HTTPStatusError as e:
            self._json(502, {"error": f"upstream {e.response.status_code}: {e.response.text[:300]}"})
        except Exception as e:  # surface errors in the inspector
            self._json(500, {"error": f"{type(e).__name__}: {e}"[:400]})


if __name__ == "__main__":
    if "--no-keep-warm" not in sys.argv:
        keep_warm()
    print(f"Northwind v2 storefront on http://localhost:{PORT}  (model: {ENDPOINTS['model']})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
