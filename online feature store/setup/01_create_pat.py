"""Create a PAT for SFV_DEMO_SVC and write it to .env (gitignored). The token is never printed."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snowpark_session import create_snowpark_session  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
PAT_NAME = "SFV_DEMO_PAT"

session = create_snowpark_session("se_demo_account")
session.sql("USE ROLE ACCOUNTADMIN").collect()
session.sql(f"ALTER USER SFV_DEMO_SVC REMOVE PROGRAMMATIC ACCESS TOKEN IF EXISTS {PAT_NAME}").collect()
row = session.sql(
    f"ALTER USER SFV_DEMO_SVC ADD PROGRAMMATIC ACCESS TOKEN {PAT_NAME} "
    "ROLE_RESTRICTION = 'SFV_DEMO_ADMIN' DAYS_TO_EXPIRY = 90 "
    "COMMENT = 'Streaming FV demo storefront'"
).collect()[0]
token = row["token_secret"]

lines = []
if ENV_FILE.exists():
    lines = [l for l in ENV_FILE.read_text().splitlines() if not l.startswith("SNOWFLAKE_PAT=")]
lines.append(f"SNOWFLAKE_PAT={token}")
ENV_FILE.write_text("\n".join(lines) + "\n")
os.chmod(ENV_FILE, 0o600)
print(f"PAT {PAT_NAME} created for SFV_DEMO_SVC (role SFV_DEMO_ADMIN, 90 days); saved to {ENV_FILE}")
