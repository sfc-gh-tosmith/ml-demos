"""Generate the synthetic catalog and historical web sessions.

Writes RAW.PRODUCTS and RAW.WEB_EVENTS_BACKFILL (permanent tables; the backfill
table has exactly the WEB_EVENTS stream source columns).
"""
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CATEGORIES, CAT_CODES, RAW, get_session  # noqa: E402

RNG = np.random.default_rng(42)
N_SESSIONS = 20_000
PRODUCTS_PER_CAT = 15

PRODUCT_NAMES = {
    "ELEC": ["Wireless Earbuds", "Noise-Cancel Headphones", "Smart Speaker", "4K Action Cam", "USB-C Hub",
             "Mechanical Keyboard", "Portable Charger", "Smartwatch", "Bluetooth Turntable", "Mini Projector",
             "Gaming Mouse", "E-Reader", "Webcam Pro", "Soundbar", "Drone Lite"],
    "OUTD": ["2-Person Tent", "Down Sleeping Bag", "Trekking Poles", "Camp Stove", "Headlamp",
             "Hydration Pack", "Hammock", "Water Filter", "Camp Chair", "Trail Daypack",
             "Lantern", "Cooler 45qt", "Rain Shell", "Fire Starter Kit", "Camp Cookset"],
    "HOME": ["Cast Iron Skillet", "Chef's Knife", "Pour-Over Kettle", "Stand Mixer", "Dutch Oven",
             "Air Fryer", "Linen Sheets", "Knife Block", "Espresso Grinder", "Cutting Board",
             "Glass Storage Set", "Throw Blanket", "Table Lamp", "Bath Towels", "Spice Rack"],
    "APPL": ["Merino Tee", "Denim Jacket", "Chino Pants", "Wool Beanie", "Rain Boots",
             "Hoodie", "Leather Belt", "Running Socks", "Flannel Shirt", "Puffer Vest",
             "Sneakers", "Sun Hat", "Linen Shorts", "Cardigan", "Scarf"],
    "BEAU": ["Vitamin C Serum", "Clay Mask", "Lip Balm Set", "SPF 50 Sunscreen", "Hair Oil",
             "Night Cream", "Face Roller", "Body Wash", "Eye Cream", "Toner",
             "Dry Shampoo", "Nail Kit", "Bath Bombs", "Cleansing Balm", "Perfume Mini"],
    "TOYS": ["Building Blocks", "Puzzle 1000pc", "Board Game Classic", "RC Car", "Plush Bear",
             "Science Kit", "Card Game", "Train Set", "Art Easel", "Marble Run",
             "Kite", "Dollhouse", "Magnetic Tiles", "Yo-Yo Pro", "Robot Kit"],
    "SPRT": ["Yoga Mat", "Adjustable Dumbbells", "Resistance Bands", "Foam Roller", "Jump Rope",
             "Kettlebell", "Running Belt", "Pull-Up Bar", "Tennis Racket", "Basketball",
             "Cycling Gloves", "Swim Goggles", "Water Bottle", "Gym Bag", "Ab Wheel"],
    "BOOK": ["Mystery Novel", "Cookbook", "Sci-Fi Saga", "Field Guide", "Biography",
             "Poetry Collection", "Travel Atlas", "History Epic", "Graphic Novel", "Self-Help Classic",
             "Kids Picture Book", "Fantasy Box Set", "Business Strategy", "Photography Book", "Puzzle Book"],
    "PETS": ["Dog Bed", "Cat Tree", "Chew Toys", "Leash & Harness", "Pet Fountain",
             "Grooming Brush", "Treat Pouch", "Litter Mat", "Travel Crate", "Pet Camera",
             "Dog Raincoat", "Catnip Mice", "Bowl Set", "Dental Chews", "Pet Blanket"],
    "GRDN": ["Pruning Shears", "Raised Bed Kit", "Hose Nozzle", "Seed Starter Tray", "Garden Gloves",
             "Watering Can", "Compost Bin", "Plant Food", "Trowel Set", "Bird Feeder",
             "Solar Lights", "Planter Pot", "Kneeling Pad", "Herb Kit", "Rain Barrel"],
}
BRANDS = ["Northwind", "Alder & Co", "Brightline", "Summit", "Cobalt", "Fernwood", "Kestrel", "Lumen"]
PRICE_RANGE = {"ELEC": (25, 400), "OUTD": (15, 350), "HOME": (12, 300), "APPL": (15, 180), "BEAU": (8, 90),
               "TOYS": (10, 120), "SPRT": (10, 250), "BOOK": (9, 60), "PETS": (8, 150), "GRDN": (8, 200)}

# Categories that tend to be browsed together, used for intent shifts.
AFFINITY = {"OUTD": ["SPRT", "APPL"], "SPRT": ["OUTD", "APPL"], "HOME": ["GRDN", "BOOK"], "GRDN": ["HOME", "OUTD"],
            "ELEC": ["TOYS", "BOOK"], "TOYS": ["ELEC", "BOOK"], "APPL": ["BEAU", "SPRT"], "BEAU": ["APPL", "HOME"],
            "BOOK": ["HOME", "TOYS"], "PETS": ["HOME", "OUTD"]}


def build_products() -> pd.DataFrame:
    rows = []
    for code, cat_name, color, emoji in CATEGORIES:
        lo, hi = PRICE_RANGE[code]
        for i, name in enumerate(PRODUCT_NAMES[code][:PRODUCTS_PER_CAT]):
            rows.append({
                "PRODUCT_ID": f"{code}-{i + 1:03d}",
                "NAME": name,
                "CATEGORY": code,
                "CATEGORY_NAME": cat_name,
                "BRAND": BRANDS[RNG.integers(len(BRANDS))],
                "PRICE": float(round(RNG.uniform(lo, hi), 2)) - 0.01 + 0.01 * (i % 2),
                "COLOR": color,
                "EMOJI": emoji,
                "POPULARITY": float(round(RNG.gamma(2.0, 50.0), 1)),
            })
    df = pd.DataFrame(rows)
    df["PRICE"] = df["PRICE"].round(2)
    return df


def build_events(products: pd.DataFrame) -> pd.DataFrame:
    by_cat = {c: products[products.CATEGORY == c] for c in CAT_CODES}
    cat_pop = np.array([1.4, 1.2, 1.1, 1.3, 0.8, 0.7, 1.0, 0.6, 0.8, 0.7])
    cat_pop = cat_pop / cat_pop.sum()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    start = now - timedelta(days=30)

    sess_ids, ts_list, types, pids, cats, prices = [], [], [], [], [], []
    for _ in range(N_SESSIONS):
        sid = "S-" + uuid.uuid4().hex[:12]
        intent = CAT_CODES[RNG.choice(len(CAT_CODES), p=cat_pop)]
        n_events = int(np.clip(RNG.negative_binomial(3, 0.18), 3, 45))
        shift_at = int(RNG.integers(4, n_events)) if (n_events > 6 and RNG.random() < 0.35) else None
        second = AFFINITY[intent][RNG.integers(2)] if RNG.random() < 0.7 else CAT_CODES[RNG.integers(len(CAT_CODES))]
        focus = RNG.uniform(0.55, 0.85)          # how strongly this shopper sticks to the intent
        t = start + timedelta(seconds=float(RNG.uniform(0, 30 * 86400 - 3600)))
        for k in range(n_events):
            current = second if (shift_at is not None and k >= shift_at) else intent
            cat = current if RNG.random() < focus else CAT_CODES[RNG.choice(len(CAT_CODES), p=cat_pop)]
            prod = by_cat[cat].sample(1, random_state=int(RNG.integers(1 << 31))).iloc[0]
            r = RNG.random()
            etype = "view"
            if cat == current and r < 0.14:
                etype = "add_to_cart"
            elif cat == current and r < 0.17:
                etype = "purchase"
            sess_ids.append(sid)
            ts_list.append(t)
            types.append(etype)
            pids.append(prod.PRODUCT_ID)
            cats.append(cat)
            prices.append(float(prod.PRICE))
            t += timedelta(seconds=float(RNG.gamma(2.0, 9.0)) + 1.0, milliseconds=int(RNG.integers(1, 999)))

    return pd.DataFrame({
        "SESSION_ID": sess_ids,
        "EVENT_TS": pd.to_datetime(ts_list),
        "EVENT_TYPE": types,
        "PRODUCT_ID": pids,
        "CATEGORY": cats,
        "PRICE": prices,
    })


def main():
    products = build_products()
    events = build_events(products)
    print(f"products={len(products)} sessions={events.SESSION_ID.nunique()} events={len(events)}")
    print(events.EVENT_TYPE.value_counts().to_dict())

    session = get_session()
    pass
    session.sql("""
        CREATE OR REPLACE TABLE PRODUCTS (
          PRODUCT_ID STRING, NAME STRING, CATEGORY STRING, CATEGORY_NAME STRING, BRAND STRING,
          PRICE FLOAT, COLOR STRING, EMOJI STRING, POPULARITY FLOAT)""").collect()
    session.sql("""
        CREATE OR REPLACE TABLE WEB_EVENTS_BACKFILL (
          SESSION_ID STRING, EVENT_TS TIMESTAMP_NTZ, EVENT_TYPE STRING,
          PRODUCT_ID STRING, CATEGORY STRING, PRICE FLOAT)""").collect()
    session.write_pandas(products, "PRODUCTS", overwrite=False, use_logical_type=True)
    session.write_pandas(events, "WEB_EVENTS_BACKFILL", overwrite=False, use_logical_type=True)
    print(session.sql("SELECT COUNT(*) N, COUNT(DISTINCT SESSION_ID) S, MIN(EVENT_TS), MAX(EVENT_TS) "
                      "FROM WEB_EVENTS_BACKFILL").collect())


if __name__ == "__main__":
    main()
