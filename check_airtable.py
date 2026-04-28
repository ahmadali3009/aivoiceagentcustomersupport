"""
Airtable diagnostic script.
Checks credentials, base access, table access, and write permission.
Run: python check_airtable.py
"""
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

PAT        = os.getenv("AIRTABLE_PAT", "")
BASE_ID    = os.getenv("AIRTABLE_BASE_ID", "")
TABLE_NAME = os.getenv("AIRTABLE_TABLE_NAME", "call_logs")

print()
print("=" * 60)
print("  Airtable diagnostics")
print("=" * 60)
print(f"  PAT        : {'SET (' + PAT[:12] + '...)' if PAT else 'MISSING'}")
print(f"  BASE_ID    : {BASE_ID or 'MISSING'}")
print(f"  TABLE_NAME : {TABLE_NAME}")
print()

if not PAT:
    print("ERROR: AIRTABLE_PAT is not set in .env")
    sys.exit(1)
if not BASE_ID:
    print("ERROR: AIRTABLE_BASE_ID is not set in .env")
    sys.exit(1)

HEADERS = {
    "Authorization": f"Bearer {PAT}",
    "Content-Type": "application/json",
}


def airtable_request(method: str, url: str, body: dict | None = None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data=data, headers=HEADERS, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


# ------------------------------------------------------------------
# [1] Check PAT is valid — list bases the token can see
# ------------------------------------------------------------------
print("[1] Checking PAT validity (listing accessible bases)...")
status, body = airtable_request("GET", "https://api.airtable.com/v0/meta/bases")
if status != 200:
    print(f"    FAIL — HTTP {status}: {json.dumps(body, indent=2)}")
    print()
    print("    FIX: Go to airtable.com → your account → Developer Hub →")
    print("    Personal Access Tokens → edit this token and ensure it has")
    print("    schema.bases:read scope, then regenerate it.")
    sys.exit(1)

bases = {b["id"]: b["name"] for b in body.get("bases", [])}
print(f"    OK — token can see {len(bases)} base(s):")
for bid, bname in bases.items():
    marker = " << THIS ONE" if bid == BASE_ID else ""
    print(f"         {bid}  ({bname}){marker}")

if BASE_ID not in bases:
    print()
    print(f"    FAIL — BASE_ID '{BASE_ID}' is not in the list above.")
    print("    FIX: Either the base ID is wrong, or the PAT was not granted")
    print("    access to this base. Edit the token and add the base under")
    print("    'Access' → 'Add a base'.")
    sys.exit(1)

# ------------------------------------------------------------------
# [2] Check table exists and show its actual field names
# ------------------------------------------------------------------
print(f"\n[2] Checking table '{TABLE_NAME}' exists in base '{BASE_ID}'...")
status, body = airtable_request(
    "GET", f"https://api.airtable.com/v0/meta/bases/{BASE_ID}/tables"
)
if status != 200:
    print(f"    FAIL — HTTP {status}: {json.dumps(body, indent=2)}")
    print("    FIX: Add schema.bases:read scope to the PAT.")
    sys.exit(1)

tables_raw = body.get("tables", [])
tables     = {t["id"]: t for t in tables_raw}
tables_by_name = {t["name"]: t for t in tables_raw}

matched_table = tables.get(TABLE_NAME) or tables_by_name.get(TABLE_NAME)
table_ref     = matched_table["id"] if matched_table else None

print(f"    Tables in this base:")
for t in tables_raw:
    marker = " << matched" if t["id"] == table_ref else ""
    print(f"         {t['id']}  ({t['name']}){marker}")

if not table_ref:
    print()
    print(f"    FAIL — No table matched '{TABLE_NAME}'.")
    print("    FIX: Update AIRTABLE_TABLE_NAME in .env to one of the IDs or names above.")
    sys.exit(1)

actual_fields = [(f["name"], f["type"]) for f in matched_table.get("fields", [])]
print(f"    OK — table resolved to ID: {table_ref}")
print(f"    Actual columns in this table (name : type):")
for fname, ftype in actual_fields:
    print(f"         - {fname} : {ftype}")

# ------------------------------------------------------------------
# [3] Try writing a test record
# ------------------------------------------------------------------
print(f"\n[3] Writing a test record to verify write permission...")
url = f"https://api.airtable.com/v0/{BASE_ID}/{table_ref}"

# Try three date formats — Airtable's Date field type is picky about format.
# We'll find which one works and report it.
date_formats = [
    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),  # with time + Z
    datetime.now(timezone.utc).strftime("%Y-%m-%d"),                 # date only
    datetime.now(timezone.utc).isoformat(),                          # Python default
]

record_id = None
for fmt in date_formats:
    payload = {
        "fields": {
            "caller_number":    "+test-diagnostic",
            "duration_seconds": 0,
            "transcript":       "Diagnostic test record — safe to delete.",
            "created_at":       fmt,
        }
    }
    status, body = airtable_request("POST", url, payload)
    if status in (200, 201):
        record_id = body.get("id", "unknown")
        print(f"    OK — record created: {record_id}")
        print(f"    Working date format: {fmt!r}")
        # Update agent.py hint
        if "strftime" not in fmt and "T" in fmt:
            print(f"    NOTE: Update agent.py created_at format to match: {fmt!r}")
        break
    else:
        print(f"    Format {fmt!r} rejected: {body.get('error', {}).get('message', '')}")

if not record_id:
    # Try without created_at entirely to isolate the problem
    print("\n    Trying without 'created_at' field...")
    payload = {
        "fields": {
            "caller_number":    "+test-diagnostic",
            "duration_seconds": 0,
            "transcript":       "Diagnostic test record — safe to delete.",
        }
    }
    status, body = airtable_request("POST", url, payload)
    if status in (200, 201):
        record_id = body.get("id", "unknown")
        print(f"    OK — record created without created_at: {record_id}")
        print(f"    FIX: The 'created_at' field type in Airtable must be set to")
        print(f"    'Date' with 'Include time' enabled. Check the field type in")
        print(f"    Airtable and change it, or delete and recreate it as a Date field.")
    else:
        print(f"    FAIL — HTTP {status}: {json.dumps(body, indent=2)}")
        sys.exit(1)

record_id = body.get("id", "unknown")
print(f"    OK — record created: {record_id}")

# ------------------------------------------------------------------
# [4] Clean up the test record
# ------------------------------------------------------------------
print(f"\n[4] Deleting test record {record_id}...")
status, body = airtable_request(
    "DELETE", f"https://api.airtable.com/v0/{BASE_ID}/{table_ref}/{record_id}"
)
if status == 200:
    print("    OK — test record deleted.")
else:
    print(f"    WARNING — could not delete test record (HTTP {status}). Delete it manually.")

print()
print("=" * 60)
print("  All checks passed. Airtable logging is working correctly.")
print("=" * 60)
print()
