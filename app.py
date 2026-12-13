import os
import re
import gc
import json
import time
import shutil
import threading
from collections import defaultdict
from functools import lru_cache
from flask import Flask, request, render_template_string
import duckdb
from huggingface_hub import HfApi, hf_hub_download

# --- CONFIG (Render Environment Variables) ---
HF_TOKEN   = os.environ.get("HF_TOKEN")
HF_USER    = os.environ.get("HF_USER")
HF_TOKEN_2 = os.environ.get("HF_TOKEN_2")
HF_USER_2  = os.environ.get("HF_USER_2")
ADMIN_PIN  = os.environ.get("ADMIN_PIN", "").strip()
PORT       = int(os.environ.get("PORT", 10000))

app = Flask(__name__)
os.makedirs("/tmp/duck_tmp", exist_ok=True)
write_lock = threading.Lock()

# --- ONE-TIME EXTENSION INSTALL ON STARTUP ---
_boot_con = duckdb.connect(":memory:")
_boot_con.execute("INSTALL httpfs;")
_boot_con.close()
del _boot_con
gc.collect()

FIELD_LABELS = {
    "mobile": "📱 Mobile",
    "name": "👤 Name",
    "fname": "👨 Father's Name",
    "id": "🆔 ID",
    "alt": "📞 Alt Number",
    "email": "📧 Email",
    "circle": "📍 Circle",
    "address": "🏠 Address",
}

SCHEMA_COLS = ["mobile", "name", "fname", "id", "alt", "email", "circle", "address"]

def clean_number(text: str):
    digits = re.sub(r"[^0-9]", "", str(text or ""))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 10 and digits[0] in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
        return digits
    return None

def clean_text_field(key: str, val: str) -> str:
    s = str(val or "").strip()
    if s in ("", "None", "nan", "NaN", "NULL", "null"):
        return ""
    if key in ("mobile", "alt"):
        num = clean_number(s)
        return num if num else re.sub(r"[^0-9]", "", s)
    if key == "name":
        s = re.sub(r"^(MR|MRS|MS)\.?\s+", "", s, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", s).strip()
    if key == "fname":
        s = re.sub(r"^[:\s]*(S/O|D/O|W/O|C/O)[:\.\s]*", "", s, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", s).strip()
    if key in ("address", "circle"):
        s = re.sub(r"!+", ", ", s)
        s = re.sub(r"^[:,\s]+", "", s)
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"\s*,\s*", ", ", s).strip(", ")
        return s
    return re.sub(r"\s+", " ", s).strip()

def sanitize_record(raw: dict):
    m = clean_number(raw.get("mobile", ""))
    if not m:
        return None
    rec = {col: "" for col in SCHEMA_COLS}
    rec["mobile"] = m
    for col in SCHEMA_COLS:
        if col == "mobile":
            continue
        if col in raw and raw[col] is not None:
            rec[col] = clean_text_field(col, raw[col])
    return rec

def format_record(row_dict: dict) -> list:
    ordered = []
    seen = set()
    keys = [k for k in FIELD_LABELS if k in row_dict] + [k for k in row_dict if k not in FIELD_LABELS]

    for k in keys:
        if k in seen or k in ("_id", "p3", "prefix"):
            continue
        seen.add(k)
        v = row_dict.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s in ("", "None", "nan", "NaN", "NULL", "null"):
            continue
        if k.lower() in ("address", "circle"):
            s = re.sub(r"!+", ", ", s)
            s = re.sub(r"\s*,\s*", ", ", s).strip(", ")
        label = FIELD_LABELS.get(k, k.capitalize())
        ordered.append((label, s))
    return ordered

def query_parquet_low_ram(url: str, owner: str, token: str, clean_num: str):
    local_con = duckdb.connect(":memory:")
    try:
        local_con.execute("LOAD httpfs;")
        local_con.execute("SET memory_limit='150MB';")
        local_con.execute("SET temp_directory='/tmp/duck_tmp';")
        local_con.execute("SET threads=1;")
        local_con.execute("SET preserve_insertion_order=false;")
        local_con.execute("SET enable_object_cache=false;")

        if token and owner:
            local_con.execute(f"""
                CREATE SECRET hf_sec (
                    TYPE HUGGINGFACE,
                    TOKEN '{token}',
                    SCOPE 'hf://datasets/{owner}'
                );
            """)

        cur = local_con.cursor()
        cur.execute(
            f"SELECT * FROM read_parquet('{url}') WHERE mobile IN (?, ?) LIMIT 10",
            [clean_num, "91" + clean_num]
        )
        cols = [desc[0] for desc in cur.description]
        rows = cur.fetchall()
        return cols, rows
    finally:
        local_con.close()
        gc.collect()

@lru_cache(maxsize=500)
def search_mobile(clean_num: str):
    d  = clean_num[0]
    p3 = clean_num[:3]
    p2 = clean_num[:2]

    is_acc2 = d in ("1", "2", "3", "4", "5", "9")
    owner   = HF_USER_2 if is_acc2 else HF_USER
    token   = HF_TOKEN_2 if is_acc2 else HF_TOKEN
    if not owner:
        return ()

    repo = f"hf://datasets/{owner}/db-{d}0s"
    last_error = None

    for prefix in ("custom", p3, p2):
        url = f"{repo}/{prefix}.parquet"
        try:
            cols, rows = query_parquet_low_ram(url, owner, token, clean_num)
            if rows:
                return tuple(
                    tuple(format_record(dict(zip(cols, r))))
                    for r in rows
                )
            last_error = None
        except Exception as e:
            last_error = str(e)
            continue

    if last_error and ("401" in last_error or "403" in last_error):
        raise RuntimeError("Service temporarily unavailable (Auth error).")

    return ()

def add_records_to_hf(raw_records: list) -> int:
    deduped = {}
    for item in raw_records:
        if not isinstance(item, dict):
            continue
        clean_rec = sanitize_record(item)
        if clean_rec:
            deduped[clean_rec["mobile"]] = clean_rec

    if not deduped:
        raise RuntimeError("Koi valid 10-digit mobile record nahi mila.")

    by_series = defaultdict(list)
    for rec in deduped.values():
        by_series[rec["mobile"][0]].append(rec)

    work_dir = "/tmp/duck_add"

    with write_lock:
        for d, recs in by_series.items():
            is_acc2 = d in ("1", "2", "3", "4", "5", "9")
            owner   = HF_USER_2 if is_acc2 else HF_USER
            token   = HF_TOKEN_2 if is_acc2 else HF_TOKEN
            if not owner or not token:
                raise RuntimeError("Hugging Face credentials Render Environment mein set nahi hain.")

            repo_id  = f"{owner}/db-{d}0s"
            out_name = "custom.parquet"

            shutil.rmtree(work_dir, ignore_errors=True)
            os.makedirs(work_dir, exist_ok=True)
            local_con = duckdb.connect(":memory:")
            try:
                local_con.execute("SET memory_limit='120MB';")
                local_con.execute("SET threads=1;")

                api = HfApi(token=token)
                api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

                new_pq    = f"{work_dir}/new.parquet"
                merged_pq = f"{work_dir}/merged.parquet"

                col_defs = ", ".join(f"{c} VARCHAR" for c in SCHEMA_COLS)
                placeholders = ", ".join("?" for _ in SCHEMA_COLS)
                rows_vals = [[r[c] for c in SCHEMA_COLS] for r in recs]

                local_con.execute(f"CREATE TABLE new_rec ({col_defs});")
                local_con.executemany(f"INSERT INTO new_rec VALUES ({placeholders});", rows_vals)
                local_con.execute(f"COPY new_rec TO '{new_pq}' (FORMAT PARQUET, COMPRESSION 'SNAPPY');")

                if api.file_exists(repo_id=repo_id, filename=out_name, repo_type="dataset"):
                    old_pq = hf_hub_download(
                        repo_id=repo_id,
                        filename=out_name,
                        repo_type="dataset",
                        token=token,
                        local_dir=f"{work_dir}/dl"
                    )
                    local_con.execute(f"""
                        COPY (
                            SELECT * EXCLUDE (src) FROM (
                                SELECT *, 1 AS src FROM read_parquet('{old_pq}')
                                UNION ALL BY NAME
                                SELECT *, 2 AS src FROM read_parquet('{new_pq}')
                            )
                            QUALIFY ROW_NUMBER() OVER (PARTITION BY mobile ORDER BY src DESC) = 1
                        ) TO '{merged_pq}' (FORMAT PARQUET, COMPRESSION 'SNAPPY');
                    """)
                else:
                    merged_pq = new_pq

                api.upload_file(
                    path_or_fileobj=merged_pq,
                    path_in_repo=out_name,
                    repo_id=repo_id,
                    repo_type="dataset"
                )
            finally:
                local_con.close()
                shutil.rmtree(work_dir, ignore_errors=True)
                gc.collect()

        search_mobile.cache_clear()
    return len(deduped)

BASE_CSS = """
  :root {
    --bg: #0b0f19; --card: #131a2a; --border: #232f46;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #3b82f6;
    --green: #10b981; --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
  body { background: var(--bg); color: var(--text); min-height: 100vh; padding: 20px 14px 50px; }
  .container { max-width: 640px; margin: 0 auto; }
  header { text-align: center; margin-bottom: 20px; }
  header h1 { font-size: 1.6rem; font-weight: 700; }
  header p { color: var(--muted); font-size: 0.85rem; margin-top: 4px; }
  .box {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; box-shadow: 0 10px 25px rgba(0,0,0,0.35); margin-bottom: 16px;
  }
  .section-title { font-size: 0.95rem; font-weight: 600; color: #93c5fd; margin-bottom: 4px; }
  .row { display: flex; gap: 8px; }
  .stack { display: flex; flex-direction: column; gap: 11px; }
  input, textarea {
    width: 100%; background: #0b0f19; border: 1px solid var(--border); color: var(--text);
    padding: 12px 13px; border-radius: 10px; font-size: 0.96rem; outline: none;
  }
  input:focus, textarea:focus { border-color: var(--accent); }
  button {
    background: var(--accent); color: #fff; border: none; border-radius: 10px;
    padding: 12px 20px; font-size: 1rem; font-weight: 600; cursor: pointer; flex-shrink: 0;
  }
  .status { margin: 14px 0; font-size: 0.94rem; color: var(--muted); text-align: center; }
  .status.error {
    color: var(--red); background: rgba(239,68,68,0.1); padding: 12px;
    border-radius: 10px; border: 1px solid rgba(239,68,68,0.3);
  }
  .status.ok {
    color: var(--green); background: rgba(16,185,129,0.1); padding: 12px;
    border-radius: 10px; border: 1px solid rgba(16,185,129,0.3);
  }
  .results { margin-top: 16px; display: flex; flex-direction: column; gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  .card-head {
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 10px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
  }
  .badge { background: rgba(59,130,246,0.15); color: #60a5fa; font-size: 0.78rem; font-weight: 600; padding: 3px 9px; border-radius: 6px; }
  .copy-all { background: #1e293b; color: var(--text); font-size: 0.78rem; padding: 6px 10px; border-radius: 7px
