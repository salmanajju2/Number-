import os
import re
import gc
import time
import shutil
import threading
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

def clean_number(text: str):
    digits = re.sub(r"[^0-9]", "", text or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 10 and digits[0] in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
        return digits
    return None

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

    for prefix in (p3, p2):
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

def add_record_to_hf(record: dict):
    m = record["mobile"]
    d = m[0]
    p3 = m[:3]

    is_acc2 = d in ("1", "2", "3", "4", "5", "9")
    owner   = HF_USER_2 if is_acc2 else HF_USER
    token   = HF_TOKEN_2 if is_acc2 else HF_TOKEN
    if not owner or not token:
        raise RuntimeError("Hugging Face credentials Render Environment mein set nahi hain.")

    repo_id  = f"{owner}/db-{d}0s"
    out_name = f"{p3}.parquet"
    work_dir = "/tmp/duck_add"

    with write_lock:
        shutil.rmtree(work_dir, ignore_errors=True)
        os.makedirs(f"{work_dir}/spill", exist_ok=True)
        local_con = duckdb.connect(":memory:")
        try:
            local_con.execute("SET memory_limit='140MB';")
            local_con.execute(f"SET temp_directory='{work_dir}/spill';")
            local_con.execute("SET threads=1;")
            local_con.execute("SET preserve_insertion_order=false;")

            api = HfApi(token=token)
            api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

            new_pq    = f"{work_dir}/new.parquet"
            merged_pq = f"{work_dir}/merged.parquet"

            cols = list(record.keys())
            vals = [str(record[c]) for c in cols]
            col_defs = ", ".join(f"{c} VARCHAR" for c in cols)
            placeholders = ", ".join("?" for _ in cols)

            local_con.execute(f"CREATE TABLE new_rec ({col_defs});")
            local_con.execute(f"INSERT INTO new_rec VALUES ({placeholders});", vals)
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
                        SELECT * REPLACE (
                            regexp_replace(split_part(CAST(mobile AS VARCHAR), '.', 1), '[^0-9]', '', 'g') AS mobile
                        )
                        FROM read_parquet(['{old_pq}', '{new_pq}'], union_by_name=true)
                        ORDER BY mobile
                    ) TO '{merged_pq}' (FORMAT PARQUET, COMPRESSION 'SNAPPY', ROW_GROUP_SIZE 50000);
                """)
            else:
                local_con.execute(f"""
                    COPY (
                        SELECT * FROM read_parquet('{new_pq}')
                        ORDER BY mobile
                    ) TO '{merged_pq}' (FORMAT PARQUET, COMPRESSION 'SNAPPY', ROW_GROUP_SIZE 50000);
                """)

            api.upload_file(
                path_or_fileobj=merged_pq,
                path_in_repo=out_name,
                repo_id=repo_id,
                repo_type="dataset"
            )
            search_mobile.cache_clear()
        finally:
            local_con.close()
            shutil.rmtree(work_dir, ignore_errors=True)
            gc.collect()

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
    padding: 16px; box-shadow: 0 10px 25px rgba(0,0,0,0.35);
  }
  .row { display: flex; gap: 8px; }
  .stack { display: flex; flex-direction: column; gap: 11px; }
  input, textarea {
    width: 100%; background: #0b0f19; border: 1px solid var(--border); color: var(--text);
    padding: 12px 13px; border-radius: 10px; font-size: 0.98rem; outline: none;
  }
  input:focus, textarea:focus { border-color: var(--accent); }
  button {
    background: var(--accent); color: #fff; border: none; border-radius: 10px;
    padding: 12px 20px; font-size: 1rem; font-weight: 600; cursor: pointer; flex-shrink: 0;
  }
  .status { margin-top: 16px; font-size: 0.94rem; color: var(--muted); text-align: center; }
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
  .copy-all { background: #1e293b; color: var(--text); font-size: 0.78rem; padding: 6px 10px; border-radius: 7px; }
  .field {
    display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
    padding: 8px 0; border-bottom: 1px dashed rgba(35,47,70,0.6);
  }
  .field:last-child { border-bottom: none; }
  .label { color: var(--muted); font-size: 0.82rem; min-width: 105px; }
  .val { font-size: 0.92rem; word-break: break-word; flex: 1; text-align: right; }
  .copy-btn { background: transparent; border: 1px solid var(--border); color: var(--muted); font-size: 0.72rem; padding: 3px 7px; border-radius: 6px; }
  .nav-link { display: inline-block; margin-top: 14px; color: #60a5fa; font-size: 0.86rem; text-decoration: none; }
"""

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Abdul Info Web</title>
  <style>""" + BASE_CSS + """</style>
</head>
<body>
  <div class="container">
    <header>
      <h1>🔍 Abdul Info Web</h1>
      <p>Fast Mobile Number Search Portal</p>
    </header>

    <form class="box" method="POST" action="/" onsubmit="showLoading()">
      <div class="row">
        <input type="tel" name="number" value="{{ raw_input }}" placeholder="Enter 10-digit mobile number..." maxlength="15" required />
        <button type="submit" id="searchBtn">Search</button>
      </div>
    </form>

    {% if error %}
      <div class="status error">⚠️ {{ error }}</div>
    {% elif searched %}
      {% if records %}
        <div class="status">✅ {{ records|length }} record(s) found for <b>{{ clean_num }}</b> ({{ elapsed }}s)</div>
        <div class="results">
          {% for rec in records %}
            <div class="card">
              <div class="card-head">
                <span class="badge">Record #{{ loop.index }}</span>
                <button type="button" class="copy-all" data-copy="{{ rec.full_text }}" onclick="copyVal(this)">📋 Copy All</button>
              </div>
              {% for label, val in rec.fields %}
                <div class="field">
                  <span class="label">{{ label }}</span>
                  <span class="val">{{ val }}</span>
                  <button type="button" class="copy-btn" data-copy="{{ val }}" onclick="copyVal(this)">Copy</button>
                </div>
              {% endfor %}
            </div>
          {% endfor %}
        </div>
      {% else %}
        <div class="status">❌ No record found for <b>{{ clean_num }}</b> ({{ elapsed }}s)</div>
      {% endif %}
    {% endif %}
  </div>

  <script>
    function showLoading() {
      var btn = document.getElementById("searchBtn");
      if (btn) { btn.innerText = "Searching..."; btn.style.opacity = "0.7"; }
    }
    function copyVal(btn) {
      var text = btn.getAttribute("data-copy");
      if (navigator.clipboard) { navigator.clipboard.writeText(text); }
      var old = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(function() { btn.innerText = old; }, 1200);
    }
  </script>
</body>
</html>
"""

ADD_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Add Record - Abdul Info Web</title>
  <style>""" + BASE_CSS + """</style>
</head>
<body>
  <div class="container">
    <header>
      <h1>➕ Add New Record</h1>
      <p>Abdul Info Web — Admin Panel</p>
    </header>

    {% if msg %}
      <div class="status ok" style="margin-bottom:14px;">{{ msg }}</div>
    {% endif %}
    {% if error %}
      <div class="status error" style="margin-bottom:14px;">⚠️ {{ error }}</div>
    {% endif %}

    <form class="box stack" method="POST" action="/add" onsubmit="lockBtn()">
      <input type="password" name="pin" value="{{ saved_pin }}" placeholder="Admin PIN *" required />
      <input type="tel" name="mobile" placeholder="Mobile Number (10-digit) *" maxlength="15" required />
      <input type="text" name="name" placeholder="Full Name" />
      <input type="text" name="fname" placeholder="Father's Name" />
      <input type="text" name="id" placeholder="ID Number (Aadhaar / Voter / PAN)" />
      <input type="tel" name="alt" placeholder="Alt Mobile Number" maxlength="15" />
      <input type="email" name="email" placeholder="Email Address" />
      <input type="text" name="circle" placeholder="Circle / Operator (e.g. JIO UPW)" />
      <textarea name="address" rows="3" placeholder="Full Address"></textarea>
      <button type="submit" id="saveBtn">💾 Save Record</button>
    </form>

    <div style="text-align:center;">
      <a class="nav-link" href="/">← Back to Search</a>
    </div>
  </div>

  <script>
    function lockBtn() {
      var btn = document.getElementById("saveBtn");
      if (btn) { btn.innerText = "Saving to Database..."; btn.style.opacity = "0.7"; }
    }
  </script>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    raw_input = ""
    clean_num = ""
    records = []
    elapsed = 0
    error = None
    searched = False

    if request.method == "POST":
        raw_input = (request.form.get("number") or "").strip()
        clean_num = clean_number(raw_input)
        if not clean_num:
            error = "Please enter a valid 10-digit mobile number."
        else:
            searched = True
            t0 = time.time()
            try:
                raw_records = search_mobile(clean_num)
                elapsed = round(time.time() - t0, 2)
                for r in raw_records:
                    fields = list(r)
                    full_text = "\n".join(f"{lbl}: {val}" for lbl, val in fields)
                    records.append({"fields": fields, "full_text": full_text})
            except Exception as e:
                error = str(e)

    return render_template_string(
        HTML_PAGE,
        raw_input=raw_input,
        clean_num=clean_num,
        records=records,
        elapsed=elapsed,
        error=error,
        searched=searched,
    )

@app.route("/add", methods=["GET", "POST"])
def add_page():
    msg = None
    error = None
    saved_pin = ""

    if request.method == "POST":
        saved_pin = (request.form.get("pin") or "").strip()
        if not ADMIN_PIN:
            error = "Render Environment mein ADMIN_PIN set karein pehle."
        elif saved_pin != ADMIN_PIN:
            error = "Galat Admin PIN!"
        else:
            m = clean_number(request.form.get("mobile", ""))
            if not m:
                error = "Sahi 10-digit mobile number dalein."
            else:
                rec = {"mobile": m}
                for key in ("name", "fname", "id", "alt", "email", "circle", "address"):
                    val = (request.form.get(key) or "").strip()
                    if val:
                        rec[key] = val
                try:
                    t0 = time.time()
                    add_record_to_hf(rec)
                    msg = f"✅ {m} ka record successfully save ho gaya ({round(time.time() - t0, 1)}s)!"
                except Exception as e:
                    error = str(e)

    return render_template_string(ADD_PAGE, msg=msg, error=error, saved_pin=saved_pin)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
