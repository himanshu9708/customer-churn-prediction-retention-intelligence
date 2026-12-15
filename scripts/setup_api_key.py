"""Create a local API key without displaying it or replacing an existing key."""
from pathlib import Path
import secrets

from dotenv import dotenv_values, set_key

path = Path(__file__).resolve().parents[1] / ".env"
if __name__ == "__main__":
    path.touch(mode=0o600, exist_ok=True)
    if dotenv_values(path).get("API_KEY"):
        print("Keeping the existing API key.")
    else:
        set_key(path, "API_KEY", secrets.token_urlsafe(32), quote_mode="never")
        print("Saved a new API key in .env.")
