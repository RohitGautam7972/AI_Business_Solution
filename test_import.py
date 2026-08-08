import json
import os
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client

# 1. Load .env file explicitly
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

print(f"--- DIAGNOSTICS ---")
print(f"Checking .env at: {env_path}")
print(f"SUPABASE_URL found: {bool(supabase_url)} ({supabase_url if supabase_url else 'None'})")
print(f"SUPABASE_KEY found: {bool(supabase_key)}")

# 2. Check JSON file
json_path = Path(__file__).resolve().parent / "leads.local.json"
if not json_path.exists():
    print(f"ERROR: {json_path} does not exist!")
    exit(1)

with open(json_path, "r", encoding="utf-8") as f:
    try:
        leads = json.load(f)
        print(f"Found {len(leads)} leads in {json_path.name}")
    except Exception as e:
        print(f"ERROR reading JSON: {e}")
        exit(1)

if not leads:
    print("WARNING: leads.local.json is empty!")
    exit(0)

# 3. Attempt Supabase upload
if not supabase_url or not supabase_key:
    print("ERROR: Missing Supabase credentials in .env file.")
    exit(1)

supabase = create_client(supabase_url, supabase_key)

for index, lead in enumerate(leads, 1):
    try:
        res = supabase.table("leads").insert(lead).execute()
        print(f"[{index}/{len(leads)}] Successfully inserted lead ID: {lead.get('id')}")
    except Exception as err:
        print(f"[{index}/{len(leads)}] Failed to insert lead ID {lead.get('id')}: {err}")

print("--- FINISHED ---")