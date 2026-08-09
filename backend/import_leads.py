import json
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

if not supabase_url or not supabase_key:
    raise ValueError("Missing SUPABASE_URL or SUPABASE_KEY in .env file.")

supabase = create_client(supabase_url, supabase_key)

with open("leads.local.json", "r") as f:
    local_leads = json.load(f)

for lead in local_leads:
    response = supabase.table("leads").insert(lead).execute()
    print(f"Imported lead ID: {lead['id']}")

print("All local leads successfully migrated to Supabase!")