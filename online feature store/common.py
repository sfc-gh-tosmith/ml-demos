"""Shared settings and helpers for the streaming FV personalization demo."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CONNECTION = os.environ.get("SNOWFLAKE_CONNECTION_NAME", "se_demo_account")
# Everything (raw tables, feature store, model, service) lives in one schema.
DATABASE = "ML_DEMO"
FS_SCHEMA = "STREAMING_FEATURE_STORE"
SCHEMA_FQN = f"{DATABASE}.{FS_SCHEMA}"
RAW = SCHEMA_FQN
ML_SCHEMA = FS_SCHEMA
WAREHOUSE = "ML_DEMO_WH"
PRODUCER_ROLE = "SFV_DEMO_ADMIN"
CONSUMER_ROLE = "SFV_DEMO_APP"
COMPUTE_POOL = "SFV_DEMO_POOL"

ENTITY = "SESSION"
JOIN_KEY = "SESSION_ID"
STREAM_SOURCE = "WEB_EVENTS"
FV_NAME = "SESSION_INTENT_FV"
FV_VERSION = "V1"
MODEL_NAME = "SESSION_INTENT_MODEL"
MODEL_VERSION = "V1"
SERVICE_NAME = "SESSION_INTENT_SVC"

# Category code, display name, accent color, emoji. Codes are short so tiled
# column names stay within the 30-character Postgres limit.
CATEGORIES = [
    ("ELEC", "Electronics", "#2563eb", "🎧"),
    ("OUTD", "Outdoor", "#16a34a", "⛺"),
    ("HOME", "Home & Kitchen", "#ea580c", "🍳"),
    ("APPL", "Apparel", "#db2777", "👕"),
    ("BEAU", "Beauty", "#c026d3", "💄"),
    ("TOYS", "Toys & Games", "#facc15", "🧸"),
    ("SPRT", "Sports & Fitness", "#0891b2", "🏋️"),
    ("BOOK", "Books", "#78716c", "📚"),
    ("PETS", "Pet Supplies", "#a16207", "🐾"),
    ("GRDN", "Garden", "#65a30d", "🌱"),
]
CAT_CODES = [c[0] for c in CATEGORIES]
EVENT_WEIGHTS = {"view": 1.0, "add_to_cart": 3.0, "purchase": 5.0}

# ---- v2: three-tier product recommendations (same schema, SHOP_* / *_FV names) ----
CUSTOMER_ENTITY = "CUSTOMER"
CUSTOMER_KEY = "CUSTOMER_ID"
SHOP_SESSION_ENTITY = "SHOP_SESSION"
ANON_CUSTOMER = "ANON"                  # CUSTOMER_ID sent for shoppers who aren't logged in
SHOP_STREAM = "SHOP_EVENTS"
C360_FV = "CUSTOMER_C360_FV"
SESSION_FV = "SESSION_STREAM_FV"
SHIFT_RTFV = "SESSION_SHIFT_RTFV"
CART_RTFV = "CART_CONTEXT_RTFV"
WEATHER_RTFV = "WEATHER_CONTEXT_RTFV"
REC_FG = "SHOPPER_REC_FG"
V2_VERSION = "V1"
REC_MODEL = "SHOPPER_REC_MODEL"
REC_MODEL_VERSION = "V1"
REC_SERVICE = "SHOPPER_REC_SVC"
FREE_SHIP_THRESHOLD = 75.0

# Two-letter brand codes keep per-brand feature names short.
BRANDS = [("NW", "Northwind"), ("AC", "Alder & Co"), ("BL", "Brightline"), ("SM", "Summit"),
          ("CB", "Cobalt"), ("FW", "Fernwood"), ("KS", "Kestrel"), ("LM", "Lumen")]
BRAND_CODES = [b[0] for b in BRANDS]
TIER_NAMES = {0: "Member", 1: "Silver", 2: "Gold", 3: "Platinum"}

# Named shoppers for the storefront's shopper switcher.
PERSONAS = [
    {"CUSTOMER_ID": "C-ALEX", "FIRST_NAME": "Alex", "BLURB": "Trail runner and camper; buys premium",
     "PREFS": {"OUTD": 0.55, "SPRT": 0.3, "APPL": 0.15}, "PRICE_TIER": 3, "BRAND": "SM", "LOYALTY": 3},
    {"CUSTOMER_ID": "C-PRIYA", "FIRST_NAME": "Priya", "BLURB": "Home cook and gardener; mid-range",
     "PREFS": {"HOME": 0.5, "GRDN": 0.35, "BOOK": 0.15}, "PRICE_TIER": 2, "BRAND": "FW", "LOYALTY": 2},
    {"CUSTOMER_ID": "C-JORDAN", "FIRST_NAME": "Jordan", "BLURB": "Gadgets and games; deal hunter",
     "PREFS": {"ELEC": 0.55, "TOYS": 0.3, "BOOK": 0.15}, "PRICE_TIER": 1, "BRAND": "BL", "LOYALTY": 1},
]


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def get_session(role: str | None = None):
    from snowpark_session import create_snowpark_session

    # Create the session with the user's own login first; the PAT is only for
    # the online service, and the session helper would otherwise pick it up.
    session = create_snowpark_session(CONNECTION)
    load_env()
    if role:  # PAT-authenticated sessions are role-restricted and reject USE ROLE
        session.sql(f"USE ROLE {role}").collect()
    session.sql(f"USE WAREHOUSE {WAREHOUSE}").collect()
    session.sql(f"USE SCHEMA {SCHEMA_FQN}").collect()
    session.sql("ALTER SESSION SET TIMEZONE = 'UTC'").collect()
    return session


def get_feature_store(session, create: bool = False):
    from snowflake.ml.feature_store import CreationMode, FeatureStore
    from snowflake.ml.feature_store.online_service import OnlineServiceAccess

    return FeatureStore(
        session=session,
        database=DATABASE,
        name=FS_SCHEMA,
        default_warehouse=WAREHOUSE,
        creation_mode=CreationMode.CREATE_IF_NOT_EXIST if create else CreationMode.FAIL_IF_NOT_EXIST,
        online_service_access=OnlineServiceAccess.PUBLIC,
    )
