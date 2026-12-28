# Real-Time Product Recommendations: Batch + Stream + Real-Time Features (v2)

A fictional storefront (Northwind Supply Co.) that ranks 150 products for each shopper on every click.
One Snowflake **feature group** combines three kinds of features, and a model service in Snowflake
ranks products from nothing but `CUSTOMER_ID` and `SESSION_ID`:

| Tier | Feature view | Keyed by | What it holds | Freshness |
|---|---|---|---|---|
| Batch | `CUSTOMER_C360_FV` | `CUSTOMER_ID` | Customer 360 from order history: loyalty, spend, usual price tier, favorite brand, category mix | daily refresh, synced online every minute |
| Stream | `SESSION_STREAM_FV` | `SESSION_ID` | Views and cart adds per category (5 / 30 min), average price, recent / carted / bought products | every click, continuous aggregation |
| Real-time | `SESSION_SHIFT_RTFV` | both | Session vs. history: intent shift, history match, price vs. usual | computed per request |
| Real-time (app only) | `CART_CONTEXT_RTFV` | `SESSION_ID` | Free-shipping gap from the cart subtotal the page sends | computed per request |

Everything is in **`ML_DEMO.STREAMING_FEATURE_STORE`** in `se_demo_account` (SFSENORTHAMERICA-TSMITH_AWS1).
v1 (session-only category prediction, `storefront/server.py`) is kept for reference; see the end of this file.

## Architecture

```
Browser ─click─► server_v2.py /api/track ─► Ingest REST API ─► SHOP_EVENTS ─► shop_event_features ─► SESSION_STREAM_FV
                                          ◄─ poll LAST_EVENT_EPOCH until the click is visible online (~90-160 ms)
             ─► SHOPPER_REC_SVC /predict  {CUSTOMER_ID, SESSION_ID}
                   └─ looks up SHOPPER_REC_FG itself: CUSTOMER_C360_FV + SESSION_STREAM_FV + SESSION_SHIFT_RTFV
                   └─ LightGBM scores all 150 products, drops carted / bought ones, returns ranked list + category interest
             ─► Query API (feature group, for the inspector) and CART_CONTEXT_RTFV (free-shipping banner), in parallel
```

## Run the demo

```bash
cd "online feature store"
uv run python storefront/server_v2.py            # http://localhost:8766
uv run python storefront/server_v2.py --refresh  # after a restart: endpoint URLs change
```

Every call the server makes uses the `SFV_DEMO_SVC` PAT in `.env`; starting it never opens a browser login.
`--no-keep-warm` turns off the background pings (they show up as traffic in Snowsight's Online Serving tab).

### Guided walkthrough (4 clicks, about 4 minutes)

Alex is signed in: an outdoor and running shopper who buys premium.

1. **Page load.** Before any click the store is Outdoor (33%) and Sports (27%), from order history alone.
   The inspector shows the batch tier only.
2. **Sleeping bag.** Outdoor rises to ~66%. Stream features appear.
3. **Chef's knife** (one stray click). The store *holds* Outdoor (~47% vs. Home 24%). The real-time tier
   shows the session drifting from history. Point out that one click doesn't flip it.
4. **Cast iron skillet.** Now it flips to Home & Kitchen (~55%). The wedding-gift story.
5. **Spice rack, add to cart.** The spice rack leaves the picks (it's carted), premium Home items move up,
   free shipping unlocks (`CART_CONTEXT_RTFV`). The summary compares the same clicks as an anonymous shopper.

Each click: visible online in ~90-160 ms, page updated in ~170-250 ms from a laptop in us-east-1 once warm.
The first click after a restart or a long pause can take 1-2 s while the services warm up.

**Live store** mode: free browsing, a shopper switcher that keeps the session (sign in mid-session and the
history joins in), and an Auto-shopper.

## Results (synthetic data, held-out sessions)

Hit@6 = one of the top 6 picks is viewed in the shopper's next 5 clicks.

| Segment | Points | Model | Session's top category | History's top category | Popularity |
|---|---|---|---|---|---|
| All | 16,397 | **0.708** | 0.571 | 0.331 | 0.179 |
| Before the first click | 4,800 | **0.416** | 0.189 | 0.362 | 0.189 |
| Steady | 8,568 | **0.912** | 0.862 | 0.338 | 0.173 |
| Last click was stray | 794 | 0.811 | **0.854** | 0.359 | 0.189 |
| Intent shift | 2,235 | **0.513** | 0.176 | 0.228 | 0.181 |

The model gains most where history and live behavior have to be combined (before the first click, after a
shift). After a stray click a simple "session's top category" rule gets slightly more hits in the top 6,
though the model orders them better (NDCG 0.36 vs. 0.33). This is synthetic data: the generator was built
so price tier, brand, and product kits matter, so these numbers show the architecture works, not what a
customer would see. Full table: `SHOP_MODEL_EVAL`.

## Cost: stops every night at 7 PM ET

The online service bills about 18 credits a day while it exists (XS). The task **`STOP_DEMO_NIGHTLY`**
runs `CALL STOP_DEMO()` every day at 7 PM ET. Snowflake only drops the online service after every online
feature view in the schema is deleted, so the stop deletes the v2 feature group and views, v1's
`SESSION_INTENT_FV`, and both stream sources, drops the online service, and suspends the model services.
Tables, models, and code stay.

```bash
uv run python teardown.py --restart   # bring v2 back (~15 min, runs in Snowflake); then server_v2.py --refresh
uv run python teardown.py --status    # online service status and the latest stop / restart runs
uv run python teardown.py             # stop now
```

Or in Snowsight: `CALL ML_DEMO.STREAMING_FEATURE_STORE.RESTART_DEMO();` / `CALL ...STOP_DEMO();`.
To turn the nightly stop off: `ALTER TASK ML_DEMO.STREAMING_FEATURE_STORE.STOP_DEMO_NIGHTLY SUSPEND;`

The full stop-then-restart cycle was tested on 2026-12-28 (restart took 13 minutes).
`teardown.py` triggers the tasks with the PAT; that trigger path itself wasn't exercised, only the procedures.

## Snowflake objects (v2)

| Object | Name |
|---|---|
| Tables | `SHOP_PRODUCTS` (150), `SHOP_CUSTOMERS` (5,003 incl. personas Alex / Priya / Jordan), `SHOP_ORDERS` (44k lines), `SHOP_SESSIONS` (24k), `SHOP_EVENTS_BACKFILL` (332k), `SHOP_TRAINING_SPINE`, `SHOP_MODEL_EVAL` |
| Entities | `CUSTOMER` (`CUSTOMER_ID`), `SHOP_SESSION` (`SESSION_ID`) |
| Stream source | `SHOP_EVENTS` |
| Feature views / group | see the table at the top; `SHOPPER_REC_FG` / `V1` (64 columns) |
| Model / service | `SHOPPER_REC_MODEL` / `V1` (CustomModel: LightGBM + catalog), `SHOPPER_REC_SVC` on `SFV_DEMO_POOL` |
| Procedures | `TRAIN_SHOPPER_REC`, `DEPLOY_SHOPPER_REC`, `RESTART_DEMO`, `STOP_DEMO` (code on stage `SHOP_CODE`) |
| Tasks | `STOP_DEMO_NIGHTLY` (7 PM ET daily), `RESTART_DEMO_NOW` (on demand) |

## Rebuild from scratch

Training, deploy, stop, and restart run inside Snowflake as stored procedures, so none of them needs a
local Snowflake login. Upload changed code to the stage first (`PUT file://... @ML_DEMO.STREAMING_FEATURE_STORE.SHOP_CODE
AUTO_COMPRESS=FALSE OVERWRITE=TRUE` for `common.py`, `feature_store/transforms_v2.py`, `feature_store/register_v2.py`,
`model/ranker_features.py`, `model/train_v2.py`, `serving/deploy_v2.py`, `serving/restart_v2.py`, `serving/stop_v2.py`).

1. Data: `PYTHONPATH=data uv run python data/generate_shop.py` (local Python login; writes the `SHOP_*` tables)
2. Features + online service + model service: `CALL RESTART_DEMO();`
3. Train + register: `CALL TRAIN_SHOPPER_REC();` (procedure DDL in `model/train_v2.sql`), then `CALL DEPLOY_SHOPPER_REC();`

## Implementation notes and known limits

- **Training uses minute boundaries.** Offline features only include complete 1-minute tiles, so each
  training point's time is a minute boundary and the next click comes after it. Then offline features
  include every earlier click and nothing later, the same as the live store. Coverage is checked at
  train time (warm points with clicks: 100%; cold points with clicks: 0%).
- **Real-time features in training** are produced by calling the same `session_vs_history` function the
  real-time view runs. `generate_training_set(feature_group=...)` fails in snowflake-ml-python 2.10/2.11
  when a real-time view reads a tiled stream view (it joins the raw tile table).
- **Live ingest passes Python datetimes** to the stream transform (backfill passes pandas timestamps);
  `shop_event_features` normalizes both.
- **Freshness** is checked against the newest click's timestamp (`LAST_EVENT_EPOCH`), not a 30-minute event
  count, so it stays correct across pauses.
- **Synthetic data**; see Results. The catalog ships inside the model version, so catalog changes mean a new
  model version.
- **One click can flip the store when it's the session's only click.** In the training data a first click
  is usually the real intent, so the guided story starts with an on-pattern click first.

---

## v1 (reference)

Session-only category prediction: `SESSION_INTENT_FV` (stream), `SESSION_INTENT_MODEL`, `SESSION_INTENT_SVC`,
`storefront/server.py` on port 8765. Backed up unchanged in `../online feature store v1/`. The nightly stop
deletes `SESSION_INTENT_FV` and the `WEB_EVENTS` source, so v1 needs `feature_store/register_feature_store.py`
and `serving/deploy_model_service.py` (local Python login) to come back. Its README text is in the backup folder.
