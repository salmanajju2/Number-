import os
import re
import gc
import time
from functools import lru_cache
from flask import Flask, request, render_template_string
import duckdb

# --- CONFIG (Render Environment Variables) ---
HF_TOKEN   = os.environ.get("HF_TOKEN")
HF_USER    = os.environ.get("HF_USER")
HF_TOKEN_2 = os.environ.get("HF_TOKEN_2")
HF_USER_2  = os.environ.get("HF_USER_2")
PORT       = int(os.environ.get("PORT", 10000))

app = Flask(__name__)
os.makedirs("/tmp/duck_tmp", exist_ok=True)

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
        local_con.execute("SET memory_limit='160MB';")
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

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Abdul hacking world 🌍</title>
  <style>
    :root {
      --bg: #0b0f19;
      --card: #131a2a;
      --border: #232f46;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --red: #ef4444;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: var(--bg); color: var(--text); min-height: 100vh; padding: 20px 14px 50px; }
    .container { max-width: 640px; margin: 0 auto; }
    header { text-align: center; margin-bottom: 20px; }
    header h1 { font-size: 1.6rem; font-weight: 700; }
    header p { color: var(--muted); font-size: 0.85rem; margin-top: 4px; }

    .search-box {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 14px; box-shadow: 0 10px 25px rgba(0,0,0,0.35);
    }
    .row { display: flex; gap: 8px; }
    input {
      flex: 1; background: #0b0f19; border: 1px solid var(--border); color: var(--text);
      padding: 13px 14px; border-radius: 10px; font-size: 1.05rem; outline: none; min-width: 0;
    }
    input:focus { border-color: var(--accent); }
    button {
      background: var(--accent); color: #fff; border: none; border-radius: 10px;
      padding: 0 20px; font-size: 1rem; font-weight: 600; cursor: pointer; flex-shrink: 0;
    }

    .status { margin-top: 16px; font-size: 0.94rem; color: var(--muted); text-align: center; }
    .status.error {
      color: var(--red); background: rgba(239,68,68,0.1); padding: 12px;
      border-radius: 10px; border: 1px solid rgba(239,68,68,0.3);
    }

    .results { margin-top: 16px; display: flex; flex-direction: column; gap: 14px; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px;
    }
    .card-head {
      display: flex; justify-content: space-between; align-items: center;
      padding-bottom: 10px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
    }
    .badge {
      background: rgba(59,130,246,0.15); color: #60a5fa; font-size: 0.78rem;
      font-weight: 600; padding: 3px 9px; border-radius: 6px;
    }
    .copy-all {
      background: #1e293b; color: var(--text); font-size: 0.78rem; padding: 6px 10px; border-radius: 7px;
    }
    .field {
      display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
      padding: 8px 0; border-bottom: 1px dashed rgba(35,47,70,0.6);
    }
    .field:last-child { border-bottom: none; }
    .label { color: var(--muted); font-size: 0.82rem; min-width: 105px; }
    .val { font-size: 0.92rem; word-break: break-word; flex: 1; text-align: right; }
    .copy-btn {
      background: transparent; border: 1px solid var(--border); color: var(--muted);
      font-size: 0.72rem; padding: 3px 7px; border-radius: 6px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>🔍 Abdul Info Web</h1>
      <p>Fast Mobile Number Search Portal</p>
    </header>

    <form class="search-box" method="POST" action="/" onsubmit="showLoading()">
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
      if (btn) {
        btn.innerText = "Searching...";
        btn.style.opacity = "0.7";
      }
    }
    function copyVal(btn) {
      var text = btn.getAttribute("data-copy");
      if (navigator.clipboard) {
        navigator.clipboard.writeText(text);
      }
      var old = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(function() { btn.innerText = old; }, 1200);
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

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
