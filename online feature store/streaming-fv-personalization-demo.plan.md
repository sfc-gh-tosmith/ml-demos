---
name: "streaming-fv-personalization-demo"
created: "2026-12-01T12:50:27.702Z"
status: pending
---

# Plan: Streaming Feature View Website Personalization Demo

## Decisions locked in

- **Account:** `se_demo_account` → `SFSENORTHAMERICA-TSMITH_AWS1` (AWS us-east-1). Nothing is created in Snowhouse. All Snowflake work uses `snow ... -c se_demo_account` or Python sessions pinned to that connection. (The SQL tool ignored the connection override earlier, so I won't rely on it.)
- **Data:** synthetic sessions with hidden shopper intents. No Kaggle download.
- **Inference:** Model Registry → SPCS inference service with `feature_sources_per_function`, so the app sends only `SESSION_ID`.
- **Storefront:** general merchandise with a fictional brand (working name "Northwind Supply Co."). No customer names on any object.
- **Location:** `/Users/tosmith/Documents/ml_local/Streaming Feature View Demo Application/`

## Architecture

```
Browser storefront ──events (batched ≤10)──► SAR app API route /api/events
                                              └─► Online Feature Store INGEST REST  → StreamSource WEB_EVENTS
                                                                                       → Stream FV SESSION_INTENT_FV (continuous windowed aggs)
Browser (debounced ~800ms) ──────────────────► SAR app API route /api/personalize
                                              ├─► Online Feature Store QUERY REST   (feature snapshot for the log panel)
                                              └─► SPCS model service /predict(SESSION_ID) → auto feature lookup → LightGBM
                                                    → top-3 category probabilities
Browser re-ranks hero, "Picked for you" row, and grid; the log panel shows each step with ms timings
```

## Snowflake objects (proposed names; edit in this plan if you want others)

| Object          | Name                                                   | Notes                                                                                     |
| --------------- | ------------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| Database        | `SFV_PERSONALIZATION_DEMO`                             | Schemas `RAW`, `FEATURE_STORE`, `ML`, `APP`                                               |
| Warehouse       | `SFV_DEMO_WH` (XS, 60s auto-suspend)                   | Dedicated so the demo's cost is easy to track                                             |
| Roles           | `SFV_DEMO_ADMIN` (producer), `SFV_DEMO_APP` (consumer) | Granted to SYSADMIN; follows the Feature Store access-control script                      |
| Service user    | `SFV_DEMO_SVC` (TYPE=SERVICE, key-pair)                | Identity the app uses for the ingest/query/model REST calls                               |
| Secret          | `APP.SFV_SVC_KEY`                                      | Private key (or PAT) mounted into the SAR app                                             |
| Online service  | Feature Store online service, size **XS**              | Runs continuously; dropped by the teardown script                                         |
| Entity          | `SESSION` (join key `SESSION_ID`)                      |                                                                                           |
| Stream source   | `WEB_EVENTS`                                           | `SESSION_ID, EVENT_TS (NTZ), EVENT_TYPE, PRODUCT_ID, CATEGORY, PRICE`                     |
| Stream FV       | `SESSION_INTENT_FV` / `V1`                             | Name and version within the 46-character Postgres limit; online feature columns ≤30 chars |
| Model           | `ML.SESSION_INTENT_MODEL` / `V1`                       | LightGBM multiclass over about 10 categories                                              |
| Compute pool    | `SFV_DEMO_POOL` (CPU\_X64\_XS, 1 node, auto-suspend)   | Model service                                                                             |
| Model service   | `SESSION_INTENT_SVC`                                   | Ingress enabled                                                                           |
| SAR app         | `northwind-storefront`                                 | Uses the template's default compute unless you say otherwise                              |
| (If needed) EAI | `SFV_DEMO_EGRESS_EAI`                                  | Only if internal endpoints aren't reachable from the app                                  |

Assumption: SYSADMIN can create these, with ACCOUNTADMIN used only for grants that need it (the service user, the compute pool privilege, and the EAI). I'll stop and tell you if a grant is blocked.

## Feature design (the stream FV)

`transformation_fn` (pandas, module-level) turns each event into numeric columns: a per-category engagement weight (view=1, add\_to\_cart=3, purchase=5) plus `PRICE` and an event counter. Aggregations with `feature_granularity="1 minute"` and `FeatureAggregationMethod.CONTINUOUS`:

- `Feature.sum(<CAT>_W, "5m")` and `"30m"` for each category → about 20 features (e.g. `W_ELEC_5M`, `W_OUTD_30M`)
- `Feature.count(EVT, "5m")`, `Feature.sum(CART, "30m")`, `Feature.avg(PRICE, "30m")`
- The backfill comes from the permanent table `RAW.WEB_EVENTS_BACKFILL`, which has every StreamSource column.

## Phases

### Phase 0 — Prove the risky path (go/no-go)

1. Create a project venv with `uv` (`snowflake-ml-python>=2.0`, `lightgbm`, `pandas`).
2. Run `setup/00_account_setup.sql`: database, schemas, warehouse, roles, service user with key pair, secret.
3. Create the online service (XS) and poll until `RUNNING`.
4. Register a throwaway `SMOKE_FV` on a tiny stream source. From my laptop, POST 1 record to `/api/v1/ingest` with a key-pair JWT, then read it back through the Query API. Record the ingest-to-readable lag and the query latency.
5. **Checkpoint:** report the results. If REST auth or ingest fails, I stop and show you the error before building anything else.

### Phase 1 — Synthetic catalog and sessions (`data/generate_synthetic.py`)

- Catalog: 10 categories × \~15 products, with name, price, brand, and a category color/emoji. Product art is generated SVG in the app, with no remote images.
- About 20k sessions and \~300k events. Each session draws 1–2 hidden intents, which can shift mid-session. Event types are views, add-to-carts, and purchases, with realistic timing (seconds to minutes apart). Timestamps fall in the last 30 days so the backfill windows are realistic.
- Writes `RAW.PRODUCTS` and `RAW.WEB_EVENTS_BACKFILL`.

### Phase 2 — Feature Store (`feature_store/register_feature_store.py`)

- Register the `SESSION` entity, the `WEB_EVENTS` stream source, and `SESSION_INTENT_FV` V1 with Postgres online serving. Wait for the backfill to finish, then verify online reads for sample sessions. Delete `SMOKE_FV`.

### Phase 3 — Train and register (`model/train_and_register.py`)

- Spine: points sampled within sessions (`SESSION_ID, TS`). The label is the category the shopper engages with most in their next 5 events.
- `fs.generate_training_set(..., spine_timestamp_col="TS", join_method="cte")` gives point-in-time-correct features from the same FV that serves online, so training and serving can't drift apart.
- LightGBM multiclass; report top-1 and top-3 accuracy against a "most-viewed so far" baseline.
- Log to the Model Registry with sample input. If you want, also use experiment tracking.

### Phase 4 — Model service (`serving/deploy_model_service.py`)

- Create `SFV_DEMO_POOL`, then `mv.create_service(..., ingress_enabled=True, feature_sources_per_function={"predict": [SESSION_INTENT_FV]})`.
- Test: POST only a `SESSION_ID` and confirm the response has class probabilities. Measure the latency.

### Phase 5 — Storefront app (`storefront/`, scaffolded from the SAR Next.js template)

- Pages: home (hero + "Picked for you" + grid), category, product detail, and cart. Use a cookie-based `SESSION_ID`, with a **Reset session** button.
- `/api/events`: forwards batched events to the Ingest API and returns server-side timing and the per-record status.
- `/api/personalize`: calls the Query API for the feature snapshot and the model service for a prediction in parallel, and returns both with timings.
- **Live log panel** (collapsible right drawer), one card per cycle: ① Events sent (payload summary, ingest ms, HTTP status) → ② Feature snapshot (non-zero features, query ms) → ③ Prediction (top-3 categories with probabilities, model ms) → ④ Render ("Hero switched to Outdoor; grid re-ranked", client render ms). It also shows end-to-end ms and a freshness note when the snapshot doesn't yet include the latest click.
- Product catalog loaded once from `RAW.PRODUCTS` through `querySnowflake` and cached.
- Cold start: a popularity ranking until 3 or more events have arrived.
- Secrets mounted through the manifest's `secrets:`. Add an EAI only if the internal endpoints aren't reachable.
- Run locally first, then deploy and verify through the app URL.

### Phase 6 — Demo packaging

- A `README.md` runbook: architecture, a 3-minute demo script (e.g. browse tents → watch the hero flip to Outdoor), how to rerun, and costs.
- `setup/99_teardown.sql` plus a `teardown.py` that drops the online service and suspends or drops the pool, service, and app.
- Stretch goal, if time allows: an **Auto-shopper** button that replays a scripted persona, so the shift happens hands-free on stage.

## Folder layout

```
Streaming Feature View Demo Application/
  README.md
  pyproject.toml
  setup/00_account_setup.sql, 99_teardown.sql
  spike/smoke_ingest_query.py
  data/generate_synthetic.py
  feature_store/register_feature_store.py, transforms.py
  model/train_and_register.py
  serving/deploy_model_service.py, test_predict.py
  storefront/   (SAR Next.js app)
  teardown.py
```

## Risks and how I'll handle them

- **REST auth from inside SAR** (key-pair JWT vs PAT; whether internal URLs work): proved in Phase 0 from my laptop. In Phase 5 the app tries INTERNAL first and falls back to the public URL plus an EAI.
- **Preview features** (stream FV and Online Feature Store): pin the SDK version; documented workarounds for a failed backfill or stuck sync (`overwrite=True` re-register, recreate the online service).
- **Freshness gap:** a predict debounce plus an honest freshness indicator in the panel.
- **Cost:** XS sizes and auto-suspend everywhere, a teardown script, and I'll leave the online service running only with your OK.
