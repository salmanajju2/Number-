import os
import re
import time
from functools import lru_cache
from flask import Flask, request, jsonify, render_template_string
import duckdb

# --- CONFIG (Render Environment Variables) ---
HF_TOKEN   = os.environ.get("HF_TOKEN")
HF_USER    = os.environ.get("HF_USER")
HF_TOKEN_2 = os.environ.get("HF_TOKEN_2")
HF_USER_2  = os.environ.get("HF_USER_2")
APP_PIN    = os.environ.get("APP_PIN", "").strip()  # Optional: PIN lock lagane ke liye
PORT       = int(os.environ.get("PORT", 10000))

app = Flask(__name__)

# --- DUCKDB SETUP (Memory-Safe for Render + 2 HF Accounts) ---
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET memory_limit='350MB';")
con.execute("SET threads=2;")

if HF_TOKEN and HF_USER:
    con.execute(f"""
        CREATE OR REPLACE SECRET hf_secret_1 (
            TYPE HUGGINGFACE,
            TOKEN '{HF_TOKEN}',
            SCOPE 'hf://datasets/{HF_USER}'
        );
    """)

if HF_TOKEN_2 and HF_USER_2:
    con.execute(f"""
        CREATE OR REPLACE SECRET hf_secret_2 (
            TYPE HUGGINGFACE,
            TOKEN '{HF_TOKEN_2}',
            SCOPE 'hf://datasets/{HF_USER_2}'
        );
    """)

def clean_number(text: str):
    digits = re.sub(r"[^0-9]", "", text or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 10 and digits[0] in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
        return digits
    return None

def format_record(row_dict: dict) -> dict:
    cleaned = {}
    for k, v in row_dict.items():
        if k in ("_id", "p3", "prefix") or v is None:
            continue
        s = str(v).strip()
        if s in ("", "None", "nan", "NaN", "NULL", "null"):
            continue
        if k.lower() in ("address", "circle"):
            s = re.sub(r"!+", ", ", s)
            s = re.sub(r"\s*,\s*", ", ", s).strip(", ")
        cleaned[k] = s
    return cleaned

@lru_cache(maxsize=2000)
def search_mobile(clean_num: str):
    d  = clean_num[0]
    p3 = clean_num[:3]
    p2 = clean_num[:2]

    is_acc2 = d in ("1", "2", "3", "4", "5", "9")
    owner   = HF_USER_2 if is_acc2 else HF_USER
    if not owner:
        raise RuntimeError(f"Render Environment mein {'HF_USER_2' if is_acc2 else 'HF_USER'} set nahi hai.")

    repo = f"hf://datasets/{owner}/db-{d}0s"
    last_error = None
    cur = con.cursor()

    for prefix in (p3, p2):
        url = f"{repo}/{prefix}.parquet"
        try:
            cur.execute(
                f"SELECT * FROM read_parquet('{url}') WHERE mobile IN (?, ?) LIMIT 10",
                [clean_num, "91" + clean_num]
            )
            cols = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
            if rows:
                return tuple(
                    tuple(format_record(dict(zip(cols, r))).items())
                    for r in rows
                )
            last_error = None
        except Exception as e:
            last_error = str(e)
            continue

    if last_error:
        if "401" in last_error or "403" in last_error:
            raise RuntimeError(f"HF Token invalid/expired hai ({owner}) — Render Environment check karein.")
        if "404" in last_error:
            raise RuntimeError(f"File {p3}.parquet ({owner}/db-{d}0s) mein nahi mili.")
    return ()

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mobile Number Lookup</title>
  <style>
    :root {
      --bg: #0b0f19;
      --card: #131a2a;
      --border: #232f46;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --green: #10b981;
      --red: #ef4444;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: var(--bg); color: var(--text); min-height: 100vh; padding: 20px 14px 50px; }
    .container { max-width: 640px; margin: 0 auto; }
    header { text-align: center; margin-bottom: 22px; }
    header h1 { font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; }
    header p { color: var(--muted); font-size: 0.88rem; margin-top: 4px; }

    .search-box {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 14px; display: flex; flex-direction: column; gap: 10px;
      box-shadow: 0 10px 25px rgba(0,0,0,0.35);
    }
    .row { display: flex; gap: 8px; }
    input {
      flex: 1; background: #0b0f19; border: 1px solid var(--border); color: var(--text);
      padding: 13px 14px; border-radius: 10px; font-size: 1.05rem; outline: none;
    }
    input:focus { border-color: var(--accent); }
    button {
      background: var(--accent); color: #fff; border: none; border-radius: 10px;
      padding: 0 20px; font-size: 1rem; font-weight: 600; cursor: pointer; transition: 0.15s;
    }
    button:hover { background: var(--accent-hover); }
    button:disabled { opacity: 0.6; cursor: not-allowed; }

    .recent { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
    .chip {
      background: var(--card); border: 1px solid var(--border); color: var(--muted);
      padding: 5px 10px; border-radius: 999px; font-size: 0.8rem; cursor: pointer;
    }
    .chip:hover { color: var(--text); border-color: var(--accent); }

    .status { margin-top: 18px; font-size: 0.92rem; color: var(--muted); text-align: center; }
    .status.error { color: var(--red); background: rgba(239,68,68,0.1); padding: 12px; border-radius: 10px; border: 1px solid rgba(239,68,68,0.3); }

    .results { margin-top: 16px; display: flex; flex-direction: column; gap: 14px; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 16px; animation: fadeIn 0.2s ease;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
    .card-head {
      display: flex; justify-content: space-between; align-items: center;
      padding-bottom: 10px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
    }
    .badge { background: rgba(59,130,246,0.15); color: #60a5fa; font-size: 0.78rem; font-weight: 600; padding: 3px 9px; border-radius: 6px; }
    .copy-all {
      background: #1e293b; color: var(--text); font-size: 0.78rem; padding: 6px 10px; border-radius: 7px;
    }
    .field {
      display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
      padding: 7px 0; border-bottom: 1px dashed rgba(35,47,70,0.6);
    }
    .field:last-child { border-bottom: none; }
    .label { color: var(--muted); font-size: 0.82rem; min-width: 105px; text-transform: capitalize; }
    .val { font-size: 0.92rem; word-break: break-word; flex: 1; text-align: right; }
    .copy-btn {
      background: transparent; border: 1px solid var(--border); color: var(--muted);
      font-size: 0.72rem; padding: 3px 7px; border-radius: 6px; flex-shrink: 0;
    }
    .copy-btn:hover { color: var(--text); border-color: var(--accent); background: transparent; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>🔍 Number Lookup Portal</h1>
      <p>Fast DuckDB + Hugging Face Search (Series 10s – 90s)</p>
    </header>

    <div class="search-box">
      {% if pin_required %}
      <input type="password" id="pinInput" placeholder="Enter Access PIN" />
      {% endif %}
      <div class="row">
        <input type="tel" id="numInput" placeholder="Enter 10-digit mobile number..." maxlength="15" autofocus />
        <button id="searchBtn" onclick="doSearch()">Search</button>
      </div>
    </div>

    <div class="recent" id="recentBox"></div>
    <div class="status" id="statusBox"></div>
    <div class="results" id="resultsBox"></div>
  </div>

  <script>
    const PIN_REQUIRED = {{ 'true' if pin_required else 'false' }};
    const FIELD_LABELS = {
      mobile: "📱 Mobile", name: "👤 Name", fname: "👨 Father's Name",
      id: "🆔 ID", alt: "📞 Alt Number", email: "📧 Email",
      circle: "📍 Circle", address: "🏠 Address"
    };

    const numInput = document.getElementById("numInput");
    const pinInput = document.getElementById("pinInput");
    if (pinInput && localStorage.getItem("portal_pin")) {
      pinInput.value = localStorage.getItem("portal_pin");
    }

    numInput.addEventListener("keypress", (e) => { if (e.key === "Enter") doSearch(); });

    function esc(str) {
      return String(str).replace(/[&<>"']/g, m => ({'&':'&','<':'<','>':'>','"':'"',"'":'''}[m]));
    }

    function copyText(text, btn) {
      navigator.clipboard.writeText(text);
      const old = btn.innerText;
      btn.innerText = "Copied!";
      btn.style.color = "#10b981";
      setTimeout(() => { btn.innerText = old; btn.style.color = ""; }, 1200);
    }

    function saveRecent(num) {
      let list = JSON.parse(localStorage.getItem("recent_nums") || "[]");
      list = [num, ...list.filter(x => x !== num)].slice(0, 8);
      localStorage.setItem("recent_nums", JSON.stringify(list));
      renderRecent();
    }

    function renderRecent() {
      const list = JSON.parse(localStorage.getItem("recent_nums") || "[]");
      document.getElementById("recentBox").innerHTML = list
        .map(n => `<span class="chip" onclick="quickSearch('${n}')">${n}</span>`).join("");
    }

    function quickSearch(n) {
      numInput.value = n;
      doSearch();
    }

    async function doSearch() {
      const raw = numInput.value.trim();
      const statusBox = document.getElementById("statusBox");
      const resultsBox = document.getElementById("resultsBox");
      const btn = document.getElementById("searchBtn");

      if (!raw) return;
      if (PIN_REQUIRED && pinInput) {
        localStorage.setItem("portal_pin", pinInput.value);
      }

      btn.disabled = true;
      resultsBox.innerHTML = "";
      statusBox.className = "status";
      statusBox.innerText = "⏳ Searching database...";

      try {
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            number: raw,
            pin: pinInput ? pinInput.value : ""
          })
        });
        const data = await res.json();

        if (!res.ok || data.error) {
          statusBox.className = "status error";
          statusBox.innerText = "⚠️ " + (data.error || "Search failed");
          return;
        }

        saveRecent(data.number);
        if (!data.records || data.records.length === 0) {
          statusBox.innerText = `❌ ${data.number} ka koi record nahi mila (${data.elapsed}s).`;
          return;
        }

        statusBox.innerText = `✅ ${data.records.length} record(s) found for ${data.number} in ${data.elapsed}s`;

        data.records.forEach((rec, i) => {
          const orderedKeys = [
            ...Object.keys(FIELD_LABELS).filter(k => k in rec),
            ...Object.keys(rec).filter(k => !(k in FIELD_LABELS))
          ];
          const fullText = orderedKeys.map(k => `${FIELD_LABELS[k] || k}: ${rec[k]}`).join("\\n");

          let rowsHtml = orderedKeys.map(k => `
            <div class="field">
              <span class="label">${esc(FIELD_LABELS[k] || k)}</span>
              <span class="val">${esc(rec[k])}</span>
              <button class="copy-btn" onclick='copyText(${JSON.stringify(rec[k])}, this)'>Copy</button>
            </div>
          `).join("");

          resultsBox.innerHTML += `
            <div class="card">
              <div class="card-head">
                <span class="badge">Record #${i + 1}</span>
                <button class="copy-all" onclick='copyText(${JSON.stringify(fullText)}, this)'>📋 Copy All</button>
              </div>
              ${rowsHtml}
            </div>
          `;
        });
      } catch (err) {
        statusBox.className = "status error";
        statusBox.innerText = "⚠️ Network error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    renderRecent();
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_PAGE, pin_required=bool(APP_PIN))

@app.route("/api/search", methods=["POST"])
def api_search():
    data = request.get_json(silent=True) or {}
    if APP_PIN and str(data.get("pin", "")).strip() != APP_PIN:
        return jsonify({"error": "Galat Access PIN!"}), 401

    clean_num = clean_number(data.get("number", ""))
    if not clean_num:
        return jsonify({"error": "Sahi 10-digit mobile number dalein."}), 400

    t0 = time.time()
    try:
        raw_records = search_mobile(clean_num)
        elapsed = round(time.time() - t0, 2)
        records = [dict(r) for r in raw_records]
        return jsonify({
            "number": clean_num,
            "elapsed": elapsed,
            "records": records
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
