"""
app package init.

Loads backend/.env as soon as ANYTHING under `app.*` is imported -- the
server (app.main), pytest, and standalone scripts (test_conversational_routing.py,
test_final_acceptance.py) all import app.* first, so this guarantees
GROQ_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY are available no matter which
entry point runs first. Previously this only lived in app/main.py, which the
standalone test scripts never imported -- so the key was set in .env but
never actually reached the process for those scripts.
"""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")