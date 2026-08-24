"""
Run this from backend/ with your venv active:
    python diagnose_env.py

It checks every link in the chain between ".env has the key" and
"_llm_key_available() returns True", and tells you exactly which one is broken.
"""
import os
import sys
from pathlib import Path

print("=" * 60)
print("STEP 1: Where is this script running from?")
print("=" * 60)
cwd = Path.cwd()
print(f"Current working directory: {cwd}")

print()
print("=" * 60)
print("STEP 2: Does backend/.env exist at the expected path?")
print("=" * 60)
env_path = cwd / ".env"
print(f"Expected path: {env_path}")
print(f"Exists: {env_path.exists()}")
if env_path.exists():
    print(f"Size: {env_path.stat().st_size} bytes")
    raw = env_path.read_bytes()
    print(f"First 4 bytes (hex): {raw[:4].hex()}")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or raw[:3] == b"\xef\xbb\xbf":
        print("  -> WARNING: file has a BOM / looks like UTF-16 or UTF-8-BOM encoding.")
        print("     python-dotenv can fail silently on this. Re-save as plain UTF-8.")

print()
print("=" * 60)
print("STEP 3: Is python-dotenv installed?")
print("=" * 60)
try:
    import dotenv
    try:
        version = dotenv.__version__
    except AttributeError:
        import importlib.metadata
        version = importlib.metadata.version("python-dotenv")
    print(f"python-dotenv version: {version}")
except ImportError as e:
    print(f"NOT INSTALLED: {e}")
    print("  -> run: pip install python-dotenv")
    sys.exit(1)

print()
print("=" * 60)
print("STEP 4: What keys does dotenv_values() actually parse from .env?")
print("=" * 60)
from dotenv import dotenv_values
values = dotenv_values(env_path)
if not values:
    print("  -> dotenv_values() returned EMPTY. The file exists but nothing "
          "parsed out of it -- likely an encoding issue or malformed lines "
          "(e.g. spaces around '=', or a BOM at the start of the file).")
else:
    for k, v in values.items():
        masked = (v[:4] + "..." + v[-2:]) if v and len(v) > 8 else "(short/empty value)"
        print(f"  {k} = {masked}")

print()
print("=" * 60)
print("STEP 5: Is GROQ_API_KEY in os.environ BEFORE any app import?")
print("=" * 60)
print(f"  Before load_dotenv(): {os.getenv('GROQ_API_KEY')!r}")

print()
print("=" * 60)
print("STEP 6: Manually call load_dotenv(backend/.env) and check again")
print("=" * 60)
from dotenv import load_dotenv
result = load_dotenv(env_path)
print(f"  load_dotenv() returned: {result}  (False means it found no file / nothing to load)")
print(f"  After load_dotenv():  {os.getenv('GROQ_API_KEY')!r}")

print()
print("=" * 60)
print("STEP 7: Now import app (triggers app/__init__.py's load_dotenv)")
print("=" * 60)
# Clear it first to simulate a fresh process where only app/__init__.py loads it
if "GROQ_API_KEY" in os.environ:
    del os.environ["GROQ_API_KEY"]
print(f"  Cleared from os.environ. Now: {os.getenv('GROQ_API_KEY')!r}")

import app  # noqa: E402  -- this should trigger app/__init__.py's load_dotenv(...)
print(f"  After 'import app':    {os.getenv('GROQ_API_KEY')!r}")

print()
print("=" * 60)
print("STEP 7b: What file did 'import app' actually load?")
print("=" * 60)
print(f"  app.__file__ = {app.__file__}")
init_path = Path(app.__file__)
print(f"  That file's actual content on disk:")
print("  " + "-" * 56)
content = init_path.read_text(encoding="utf-8", errors="replace")
for line in content.splitlines():
    print(f"  | {line}")
print("  " + "-" * 56)
if "load_dotenv" not in content:
    print("  -> CONFIRMED: this file does NOT contain load_dotenv() at all.")
    print("     The edit never saved to this path, or you edited a different")
    print("     app/__init__.py than the one Python is actually importing.")

print()
print("=" * 60)
print("STEP 8: What does _llm_key_available() see?")
print("=" * 60)
from app.engine.assistant_engine import _llm_key_available
print(f"  _llm_key_available() = {_llm_key_available()}")

print()
print("=" * 60)
print("DIAGNOSIS")
print("=" * 60)
if os.getenv("GROQ_API_KEY"):
    print("Key IS visible in os.environ after importing app. If step 8 still "
          "says False, something is wrong in _llm_key_available() itself -- "
          "paste this whole output back and I'll check the function directly.")
else:
    print("Key is NOT reaching os.environ even after 'import app'. This means "
          "either:")
    print("  (a) app/__init__.py on disk doesn't actually have the load_dotenv "
          "call (check step-by-step if your edit saved), or")
    print("  (b) .env isn't being parsed at all (see step 4 output above -- "
          "if it's empty, that's your answer), or")
    print("  (c) there's ANOTHER app/__init__.py being imported instead of "
          "the one you edited (e.g. a stale .pyc, or a different Python "
          "environment/site-packages shadowing 'app').")