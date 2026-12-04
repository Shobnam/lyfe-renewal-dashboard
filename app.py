import io
import os
import re
import json
import hashlib
import smtplib
from datetime import datetime
from zoneinfo import ZoneInfo
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email import encoders

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Lyfe Renewal Intelligence",
    page_icon="📞",
    layout="wide",
)

# -----------------------------------------------------------------------------
# 1-Day Daily Storage Helpers (Same Calendar Day Only)
# -----------------------------------------------------------------------------
DAILY_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".daily_cache")
DAILY_XLSX_PATH = os.path.join(DAILY_CACHE_DIR, "latest_patients_data.xlsx")
DAILY_META_PATH = os.path.join(DAILY_CACHE_DIR, "latest_patients_data_meta.json")

DEFAULT_REASON_FORM_URL = (
    "https://lupindigitalhealth-my.sharepoint.com/:x:/r/personal/"
    "shobnambegum_lupindigitalhealth_com/_layouts/15/doc2.aspx"
    "?sourcedoc=%7B997FF36B-3963-42FF-BA20-4F9A9BA2288B%7D"
    "&file=Non-renewal%20reason%20form.xlsx&action=default&mobileredirect=true"
)


def _today_day_key():
    try:
        return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def _cleanup_if_new_day(today_key):
    ss_meta = st.session_state.get("daily_upload_meta")
    if isinstance(ss_meta, dict) and ss_meta.get("day_key") != today_key:
        st.session_state.pop("daily_upload_bytes", None)
        st.session_state.pop("daily_upload_meta", None)

    if os.path.exists(DAILY_META_PATH):
        try:
            with open(DAILY_META_PATH, "r", encoding="utf-8") as f:
                disk_meta = json.load(f)
            if disk_meta.get("day_key") != today_key:
                for path in (DAILY_XLSX_PATH, DAILY_META_PATH):
                    if os.path.exists(path):
                        os.remove(path)
        except Exception:
            pass


def save_daily_excel(file_bytes, filename):
    today_key = _today_day_key()
    _cleanup_if_new_day(today_key)
    os.makedirs(DAILY_CACHE_DIR, exist_ok=True)

    meta = {
        "day_key": today_key,
        "filename": filename,
        "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "size_bytes": len(file_bytes),
        "sha256": hashlib.sha256(file_bytes).hexdigest(),
    }

    st.session_state["daily_upload_bytes"] = file_bytes
    st.session_state["daily_upload_meta"] = meta

    with open(DAILY_XLSX_PATH, "wb") as f:
        f.write(file_bytes)
    with open(DAILY_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def load_daily_excel():
    today_key = _today_day_key()
    _cleanup_if_new_day(today_key)

    ss_bytes = st.session_state.get("daily_upload_bytes")
    ss_meta = st.session_state.get("daily_upload_meta")
    if ss_bytes and isinstance(ss_meta, dict) and ss_meta.get("day_key") == today_key:
        return ss_bytes, ss_meta

    if os.path.exists(DAILY_XLSX_PATH) and os.path.exists(DAILY_META_PATH):
        try:
            with open(DAILY_META_PATH, "r", encoding="utf-8") as f:
                disk_meta = json.load(f)
            if disk_meta.get("day_key") == today_key:
                with open(DAILY_XLSX_PATH, "rb") as f:
                    disk_bytes = f.read()
                st.session_state["daily_upload_bytes"] = disk_bytes
                st.session_state["daily_upload_meta"] = disk_meta
                return disk_bytes, disk_meta
        except Exception:
            pass

    return None, None


def clear_daily_excel():
    st.session_state.pop("daily_upload_bytes", None)
    st.session_state.pop("daily_upload_meta", None)
    for path in (DAILY_XLSX_PATH, DAILY_META_PATH):
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


def get_secret_value(key, default=""):
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip().strip('"').strip("'")
    except Exception:
        pass
    env_val = os.getenv(key, default)
    return str(env_val or "").strip().strip('"').strip("'")


# -----------------------------------------------------------------------------
# Data & Scoring Helpers
# -----------------------------------------------------------------------------
def _norm_col(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_col(df, candidates):
    if df is None or df.empty:
        return None
    norm_map = {_norm_col(c): c for c in df.columns}
    for cand in candidates:
        nc = _norm_col(cand)
        if nc in norm_map:
            return norm_map[nc]
    for cand in candidates:
        nc = _norm_col(cand)
        for k, orig in norm_map.items():
            if nc and (nc in k or k in nc):
                return orig
    return None


def is_blank(val):
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    s = str(val).strip().lower()
    return s in ("", "nan", "none", "null", "nat", "-", "na", "n/a")


def parse_num(val, default=np.nan):
    if is_blank(val):
        return default
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip().replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return default
    try:
        return float(m.group(0))
    except Exception:
        return default


def parse_dt(val):
    if is_blank(val):
        return pd.NaT
    if isinstance(val, (pd.Timestamp, datetime)):
        return pd.to_datetime(val, errors="coerce")
    try:
        return pd.to_datetime(val, errors="coerce", dayfirst=False)
    except Exception:
        return pd.NaT


def compute_fixed_manual_score(row):
    score = 0.0

    status_val = ""
    for col_name in ("Renewal Status", "Status", "renewal_status"):
        if col_name in row.index and not is_blank(row[col_name]):
            status_val = str(row[col_name]).strip().upper()
            break

    if "RENEWED" in status_val and "NON" not in status_val and "UN" not in status_val:
        return 5.0

    dte = np.nan
    for col_name in ("Days to Expiry", "Days Left", "Remaining Days", "days_to_expiry"):
        if col_name in row.index:
            dte = parse_num(row[col_name], np.nan)
            if not np.isnan(dte):
                break

    if not np.isnan(dte):
        if dte <= 0:
            score += 35.0
        elif dte <= 7:
            score += 28.0
        elif dte <= 15:
            score += 20.0
        elif dte <= 30:
            score += 12.0
        else:
            score += 5.0
    else:
        score += 15.0

    call_cols = [
        c
        for c in row.index
        if "call" in _norm_col(c) or "connect" in _norm_col(c) or "attempt" in _norm_col(c)
    ]
    for c in call_cols[:2]:
        v = parse_num(row[c], np.nan)
        if not np.isnan(v):
            if v == 0:
                score += 15.0
            elif v < 2:
                score += 8.0
            break

    text_blob = " ".join(
        str(row[c]).lower()
        for c in row.index
        if not is_blank(row[c])
        and any(k in _norm_col(c) for k in ("reason", "remark", "comment", "feedback", "escalation", "status", "risk"))
    )
    if any(w in text_blob for w in ("escalat", "cancel", "refund", "not interested", "expensive", "dissatisf", "churn", "complain")):
        score += 25.0
    elif any(w in text_blob for w in ("follow up", "followup", "busy", "call back", "callback", "later", "pending")):
        score += 10.0

    past_cols = [c for c in row.index if "past" in _norm_col(c) and ("renew" in _norm_col(c) or "count" in _norm_col(c))]
    for c in past_cols[:1]:
        v = parse_num(row[c], np.nan)
        if not np.isnan(v) and v >= 1:
            score = max(0.0, score - 8.0)

    return round(float(np.clip(score, 0.0, 100.0)), 2)


def fit_logistic_risk_probability(df):
    manual = df["_manual_score"].astype(float).values
    fallback_prob = np.clip(manual / 100.0, 0.02, 0.98)

    if len(df) < 12:
        return np.round(fallback_prob * 100.0, 2)

    feat_cols = ["manual_score"]
    num_df = pd.DataFrame(index=df.index)
    num_df["manual_score"] = manual

    for cand in ("Days to Expiry", "Past Renewal Count", "Call Attempts", "Engagement Score"):
        col = find_col(df, [cand])
        if col:
            s = df[col].apply(lambda x: parse_num(x, np.nan))
            med = float(s.median()) if s.notna().any() else 0.0
            feat_name = _norm_col(col)
            num_df[feat_name] = s.fillna(med)
            feat_cols.append(feat_name)

    X = num_df[feat_cols].fillna(0.0).values
    status_col = find_col(df, ["Renewal Status", "Status"])
    if status_col:
        st_series = df[status_col].astype(str).str.strip().str.upper()
        y = ((manual >= 55.0) | st_series.str.contains("NON|UN|CHURN|OVERDUE", regex=True)).astype(int).values
    else:
        y = (manual >= 55.0).astype(int).values

    if len(np.unique(y)) < 2:
        return np.round(fallback_prob * 100.0, 2)

    try:
        clf = LogisticRegression(max_iter=300)
        clf.fit(X, y)
        probs = clf.predict_proba(X)[:, 1] * 100.0
        return np.round(np.clip(probs, 1.0, 99.0), 2)
    except Exception:
        return np.round(fallback_prob * 100.0, 2)


def assign_50_50_lcm_hc(df):
    out = df.copy()
    n = len(out)
    if n == 0:
        out["Assigned Role"] = []
        out["Assigned Owner"] = []
        return out

    lcm_col = find_col(out, ["LCM Name", "LCM", "Lifecycle Manager", "Assigned LCM"])
    hc_col = find_col(out, ["HC Name", "HC", "Health Coach", "Assigned HC"])

    lcm_pool = [str(x).strip() for x in out[lcm_col].dropna().unique() if not is_blank(x)] if lcm_col else []
    if not lcm_pool:
        lcm_pool = ["LCM Team"]

    hc_pool = [str(x).strip() for x in out[hc_col].dropna().unique() if not is_blank(x)] if hc_col else []
    if not hc_pool:
        hc_pool = ["HC Team"]

    half = n // 2
    roles = ["LCM"] * half + ["HC"] * (n - half)

    owners = []
    lcm_idx = 0
    hc_idx = 0
    for idx, r in enumerate(roles):
        row = out.iloc[idx]
        if r == "LCM":
            row_val = str(row[lcm_col]).strip() if lcm_col and not is_blank(row[lcm_col]) else ""
            owners.append(row_val if row_val else lcm_pool[lcm_idx % len(lcm_pool)])
            lcm_idx += 1
        else:
            row_val = str(row[hc_col]).strip() if hc_col and not is_blank(row[hc_col]) else ""
            owners.append(row_val if row_val else hc_pool[hc_idx % len(hc_pool)])
            hc_idx += 1

    out["Assigned Role"] = roles
    out["Assigned Owner"] = owners
    return out


@st.cache_data(show_spinner=False)
def load_and_process_workbook(file_bytes):
    xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl")
    sheet_names = xl.sheet_names

    def pick_sheet(keywords):
        for kw in keywords:
            for s in sheet_names:
                if kw.lower() in s.lower():
                    return s
        return None

    curr_sheet = pick_sheet(["Current_Renewal_Patients", "Current Renewal", "Renewal_Patients", "Current"]) or sheet_names[0]
    hist_sheet = pick_sheet(["Historical_Renewed", "Historical", "Renewed_History"])
    reasons_sheet = pick_sheet(["Reasons", "Non-renewal", "Non Renewal", "Reason"])
    esc_wa_sheet = pick_sheet(["Escalation Whatsapp", "Escalation WhatsApp", "Whatsapp", "WhatsApp"])
    esc_mail_sheet = pick_sheet(["Escalation Mail", "Escalation Email", "Mail"])

    current_df = xl.parse(curr_sheet)
    current_df.columns = [str(c).strip() for c in current_df.columns]

    historical_df = xl.parse(hist_sheet) if hist_sheet else pd.DataFrame()
    if not historical_df.empty:
        historical_df.columns = [str(c).strip() for c in historical_df.columns]

    reasons_df = xl.parse(reasons_sheet) if reasons_sheet else pd.DataFrame()
    if not reasons_df.empty:
        reasons_df.columns = [str(c).strip() for c in reasons_df.columns]

    esc_wa_df = xl.parse(esc_wa_sheet) if esc_wa_sheet else pd.DataFrame()
    if not esc_wa_df.empty:
        esc_wa_df.columns = [str(c).strip() for c in esc_wa_df.columns]

    esc_mail_df = xl.parse(esc_mail_sheet) if esc_mail_sheet else pd.DataFrame()
    if not esc_mail_df.empty:
        esc_mail_df.columns = [str(c).strip() for c in esc_mail_df.columns]

    id_col_curr = find_col(current_df, ["Patient ID", "Client ID", "Member ID", "ID"])
    id_col_hist = find_col(historical_df, ["Patient ID", "Client ID", "Member ID", "ID"]) if not historical_df.empty else None
    date_col_hist = (
        find_col(historical_df, ["Actual Renewal Date", "Renewal Invoice Date", "Renewal Date", "Invoice Date"])
        if not historical_df.empty
        else None
    )

    past_counts_map = {}
    past_dates_map = {}
    last_renew_map = {}

    if id_col_hist:
        hist_keys = historical_df[id_col_hist].dropna().astype(str).str.strip()
        past_counts_map = hist_keys.value_counts().to_dict()

        if date_col_hist:
            tmp_h = historical_df[[id_col_hist, date_col_hist]].copy()
            tmp_h["_id"] = tmp_h[id_col_hist].astype(str).str.strip()
            tmp_h["_dt"] = tmp_h[date_col_hist].apply(parse_dt)
            tmp_h = tmp_h.dropna(subset=["_id", "_dt"]).sort_values("_dt")
            for pid, grp in tmp_h.groupby("_id"):
                dts = grp["_dt"].dt.strftime("%Y-%m-%d").unique().tolist()
                past_dates_map[pid] = ", ".join(dts)
                last_renew_map[pid] = dts[-1]

    if id_col_curr:
        curr_ids = current_df[id_col_curr].astype(str).str.strip()
        current_df["Past Renewal Count"] = curr_ids.map(lambda k: int(past_counts_map.get(k, 0)))
        current_df["Past Renewal Dates"] = curr_ids.map(lambda k: past_dates_map.get(k, ""))
        current_df["Last Past Renewal Date"] = curr_ids.map(lambda k: last_renew_map.get(k, ""))
    else:
        current_df["Past Renewal Count"] = 0
        current_df["Past Renewal Dates"] = ""
        current_df["Last Past Renewal Date"] = ""

    current_df["_manual_score"] = current_df.apply(compute_fixed_manual_score, axis=1)
    current_df["Risk Probability (%)"] = fit_logistic_risk_probability(current_df)
    current_df["Priority Score"] = np.round(
        0.55 * current_df["_manual_score"] + 0.45 * current_df["Risk Probability (%)"], 2
    )

    def risk_bucket(p):
        if p >= 65.0:
            return "High"
        if p >= 35.0:
            return "Moderate"
        return "Low"

    current_df["Risk Tier"] = current_df["Priority Score"].apply(risk_bucket)

    status_col = find_col(current_df, ["Renewal Status", "Status"])
    if status_col:
        st_upper = current_df[status_col].astype(str).str.strip().str.upper()
        renewed_mask = st_upper.str.contains("^RENEWED$", regex=True) | (
            st_upper.str.contains("RENEW", regex=True) & ~st_upper.str.contains("NON|UN|NOT|PENDING|DUE", regex=True)
        )
    else:
        renewed_mask = pd.Series(False, index=current_df.index)

    renewed_df = current_df[renewed_mask].copy()
    calling_df = current_df[~renewed_mask].copy().sort_values(by="Priority Score", ascending=False).reset_index(drop=True)
    calling_df = assign_50_50_lcm_hc(calling_df)

    nps_cols = [c for c in current_df.columns if "nps" in _norm_col(c)]
    deferred_nps_cols = nps_cols[-3:] if len(nps_cols) >= 3 else nps_cols

    return {
        "current_df": current_df,
        "historical_df": historical_df,
        "reasons_df": reasons_df,
        "esc_wa_df": esc_wa_df,
        "esc_mail_df": esc_mail_df,
        "renewed_df": renewed_df,
        "calling_df": calling_df,
        "deferred_nps_cols": deferred_nps_cols,
    }


def build_report_excel(calling_df, renewed_df, current_df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        calling_df.drop(columns=["_manual_score"], errors="ignore").to_excel(
            writer, sheet_name="Calling_List", index=False
        )
        renewed_df.drop(columns=["_manual_score"], errors="ignore").to_excel(
            writer, sheet_name="Renewed_Patients", index=False
        )
        current_df.drop(columns=["_manual_score"], errors="ignore").to_excel(
            writer, sheet_name="All_Current_Patients", index=False
        )
    buf.seek(0)
    return buf.getvalue()


def build_report_html(report_date_str, calling_df, renewed_df, high_cnt, mod_cnt, low_cnt, esc_cnt):
    lcm_cnt = int((calling_df["Assigned Role"] == "LCM").sum()) if "Assigned Role" in calling_df.columns else 0
    hc_cnt = int((calling_df["Assigned Role"] == "HC").sum()) if "Assigned Role" in calling_df.columns else 0

    owner_rows = ""
    if "Assigned Owner" in calling_df.columns and not calling_df.empty:
        top_owners = calling_df["Assigned Owner"].value_counts().head(15)
        for owner_name, cnt in top_owners.items():
            owner_rows += (
                f"<tr><td style='padding:6px 10px;border-bottom:1px solid #e5e7eb;'>{owner_name}</td>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #e5e7eb;text-align:right;font-weight:700;'>{int(cnt)}</td></tr>"
            )

    if not owner_rows:
        owner_rows = "<tr><td colspan='2' style='padding:8px 10px;color:#6b7280;'>No calling records available.</td></tr>"

    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; color: #111827; line-height: 1.5;">
        <h2 style="color: #be123c; margin-bottom: 4px;">Lyfe Renewal Intelligence Report</h2>
        <p style="color: #4b5563; margin-top: 0;">Report Date: <strong>{report_date_str}</strong></p>

        <table cellpadding="8" cellspacing="0" border="1" style="border-collapse:collapse;border-color:#d1d5db;margin:14px 0;">
            <tr style="background:#f3f4f6;">
                <th>Calling List</th>
                <th>Renewed</th>
                <th>High</th>
                <th>Moderate</th>
                <th>Low</th>
                <th>Escalation</th>
                <th>50/50 Split (LCM / HC)</th>
            </tr>
            <tr>
                <td style="text-align:center;font-weight:bold;">{len(calling_df)}</td>
                <td style="text-align:center;font-weight:bold;">{len(renewed_df)}</td>
                <td style="text-align:center;">{high_cnt}</td>
                <td style="text-align:center;">{mod_cnt}</td>
                <td style="text-align:center;">{low_cnt}</td>
                <td style="text-align:center;">{esc_cnt}</td>
                <td style="text-align:center;">{lcm_cnt} / {hc_cnt}</td>
            </tr>
        </table>

        <h3 style="margin-bottom:6px;">Caller Summary (Top 15 by ID Count)</h3>
        <table cellpadding="0" cellspacing="0" style="border-collapse:collapse;border:1px solid #e5e7eb;min-width:320px;">
            <tr style="background:#f9fafb;border-bottom:2px solid #d1d5db;">
                <th style="padding:8px 10px;text-align:left;">Assigned Owner</th>
                <th style="padding:8px 10px;text-align:right;">ID Count</th>
            </tr>
            {owner_rows}
        </table>

        <p style="margin-top:16px;font-size:13px;color:#374151;">
            Non-Renewal Reason Form: <a href="{DEFAULT_REASON_FORM_URL}">Open Non-Renewal Reason Form</a>
        </p>
    </body>
    </html>
    """


def send_report_email(
    smtp_host,
    smtp_port,
    username,
    password,
    sender,
    to_list,
    cc_list,
    bcc_list,
    subject,
    html_body,
    attachment_bytes,
    attachment_name,
):
    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = ", ".join(to_list)
    if cc_list:
        msg["Cc"] = ", ".join(cc_list)
    msg["Subject"] = subject

    msg.attach(MIMEText(html_body, "html", "utf-8"))

    part = MIMEBase("application", "vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    part.set_payload(attachment_bytes)
    encoders.encode_base64(part)
    part.add_header("Content-Disposition", f'attachment; filename="{attachment_name}"')
    msg.attach(part)

    recipients = list(dict.fromkeys(to_list + cc_list + bcc_list))
    with smtplib.SMTP(smtp_host, int(smtp_port), timeout=30) as server:
        server.ehlo()
        server.starttls()
        server.login(username, password)
        server.sendmail(sender, recipients, msg.as_string())


# -----------------------------------------------------------------------------
# Title & 1-Day Upload
# -----------------------------------------------------------------------------
st.title("Lyfe Renewal Intelligence")
st.caption("Upload today's Excel once (cached for today only) → Fixed manual score + Logistic Regression → Final renewal call list")

today_str = _today_day_key()
existing_bytes, existing_meta = load_daily_excel()

uploaded_file = st.file_uploader(
    f"Upload today's patients_data_{today_str.replace('-', '_')} Excel (saved for today only)",
    type=["xlsx"],
    accept_multiple_files=False,
)
if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    saved_meta = save_daily_excel(raw_bytes, uploaded_file.name)
    existing_bytes, existing_meta = raw_bytes, saved_meta
    st.success(f"Saved for today ({today_str}): {saved_meta['filename']}")

if existing_meta:
    c_status, c_clear = st.columns([4, 1])
    with c_status:
        st.caption(
            f"Daily cache active for {existing_meta.get('day_key', today_str)} | "
            f"File: {existing_meta.get('filename', '')} | Uploaded: {existing_meta.get('uploaded_at', '')}"
        )
    with c_clear:
        if st.button("Clear Today's File"):
            clear_daily_excel()
            st.rerun()

if not existing_bytes:
    st.info("Required sheets: `Current_Renewal_Patients`, `Historical_Renewed_2026`. Optional: `Reasons`, `Escalation Whatsapp`, `Escalation Mail`.")
    st.stop()

# -----------------------------------------------------------------------------
# Process Data
# -----------------------------------------------------------------------------
data = load_and_process_workbook(existing_bytes)
current_df = data["current_df"]
calling_df = data["calling_df"]
renewed_df = data["renewed_df"]
historical_df = data["historical_df"]
reasons_df = data["reasons_df"]
esc_wa_df = data["esc_wa_df"]
esc_mail_df = data["esc_mail_df"]
deferred_nps_cols = data["deferred_nps_cols"]

# Escalation IDs across WhatsApp & Mail
esc_ids = set()
for _df_esc in (esc_wa_df, esc_mail_df):
    if _df_esc is not None and not _df_esc.empty:
        _eid_col = find_col(_df_esc, ["Patient ID", "Client ID", "Member ID", "ID"])
        if _eid_col:
            esc_ids.update(_df_esc[_eid_col].dropna().astype(str).str.strip().tolist())

id_col_call = find_col(calling_df, ["Patient ID", "Client ID", "Member ID", "ID"])
name_col_call = find_col(calling_df, ["Patient Name", "Name", "Client Name"])

if id_col_call and esc_ids:
    is_esc_series = calling_df[id_col_call].astype(str).str.strip().isin(esc_ids)
else:
    is_esc_series = pd.Series(False, index=calling_df.index)

manual_high_cnt = int((calling_df["_manual_score"] >= 65.0).sum()) if "_manual_score" in calling_df.columns else 0
logistic_high_cnt = int((calling_df["Risk Probability (%)"] >= 65.0).sum()) if "Risk Probability (%)" in calling_df.columns else 0
active_high_cnt = int((calling_df["Risk Tier"] == "High").sum()) if "Risk Tier" in calling_df.columns else 0
esc_cnt = int(is_esc_series.sum())
no_esc_cnt = int(len(calling_df) - esc_cnt)
mod_cnt = int((calling_df["Risk Tier"] == "Moderate").sum()) if "Risk Tier" in calling_df.columns else 0
low_cnt = int((calling_df["Risk Tier"] == "Low").sum()) if "Risk Tier" in calling_df.columns else 0

# Top KPI Row (Matching Classic Layout)
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Call List", len(calling_df))
k2.metric("Manual High", manual_high_cnt)
k3.metric("Logistic High", logistic_high_cnt)
k4.metric("Active High", active_high_cnt)
k5.metric("Escalation", esc_cnt)
k6.metric("No Escalation", no_esc_cnt)

# -----------------------------------------------------------------------------
# Tabs (Matching Classic Tab Structure)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "📞 Renewal Call List",
        "⏳ Reason Pending",
        "👤 Patient Drill-down",
        "🧠 Logistic Model",
        "🎯 Prediction vs Actual",
        "✉️ Email Report",
    ]
)

with tab1:
    f1, f2, f3 = st.columns([1.2, 1.4, 1.4])
    with f1:
        role_sel = st.selectbox("Role (50/50)", ["All", "LCM", "HC"])
    with f2:
        tier_sel = st.multiselect("Risk Tier", ["High", "Moderate", "Low"], default=["High", "Moderate", "Low"])
    with f3:
        show_def_nps = st.checkbox("Include Deferred Last 3 NPS", value=False)

    view_df = calling_df.copy()
    if role_sel != "All" and "Assigned Role" in view_df.columns:
        view_df = view_df[view_df["Assigned Role"] == role_sel]
    if tier_sel and "Risk Tier" in view_df.columns:
        view_df = view_df[view_df["Risk Tier"].isin(tier_sel)]
    if not show_def_nps and deferred_nps_cols:
        view_df = view_df.drop(columns=deferred_nps_cols, errors="ignore")

    st.dataframe(view_df.drop(columns=["_manual_score"], errors="ignore"), use_container_width=True, height=420)

    xlsx_bytes = build_report_excel(calling_df, renewed_df, current_df)
    st.download_button(
        label="Download Calling List & Report (.xlsx)",
        data=xlsx_bytes,
        file_name=f"Lyfe_Renewal_Report_{today_str}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tab2:
    st.subheader("Reason Pending / Non-Renewal Reasons")
    if not reasons_df.empty:
        st.dataframe(reasons_df, use_container_width=True, height=360)
    else:
        st.info("No `Reasons` sheet found in uploaded file.")

with tab3:
    st.subheader("🚨 Escalation Filter")
    esc_filter = st.radio(
        "Escalation Filter",
        ["All Patients", "Escalation Patients", "No Escalation Patients"],
        horizontal=True,
        label_visibility="collapsed",
    )

    drill_pool = calling_df.copy()
    if esc_filter == "Escalation Patients":
        drill_pool = drill_pool[is_esc_series].copy()
    elif esc_filter == "No Escalation Patients":
        drill_pool = drill_pool[~is_esc_series].copy()

    if drill_pool.empty:
        st.info("No patients found for this filter.")
    else:
        def _fmt_patient(idx):
            r = drill_pool.loc[idx]
            pid_s = str(r[id_col_call]).strip() if id_col_call and not is_blank(r[id_col_call]) else str(idx)
            nm_s = str(r[name_col_call]).strip() if name_col_call and not is_blank(r[name_col_call]) else "Patient"
            esc_s = "Escalation" if bool(is_esc_series.loc[idx]) else "No Escalation"
            past_c = int(parse_num(r.get("Past Renewal Count", 0), 0))
            return f"{pid_s} | {nm_s} | {esc_s} | Past Renewals: {past_c}x"

        st.subheader("Select patient")
        sel_idx = st.selectbox(
            "Select patient",
            options=list(drill_pool.index),
            format_func=_fmt_patient,
            label_visibility="collapsed",
        )
        p_row = drill_pool.loc[sel_idx]

        manual_v = float(parse_num(p_row.get("_manual_score", 0), 0))
        logistic_v = float(parse_num(p_row.get("Risk Probability (%)", 0), 0))
        final_v = float(parse_num(p_row.get("Priority Score", 0), 0))
        tier_v = str(p_row.get("Risk Tier", "Low")).upper()
        caller_v = str(p_row.get("Assigned Owner", "Unassigned")).strip()
        esc_v = "Escalation" if bool(is_esc_series.loc[sel_idx]) else "No Escalation"
        past_cnt_v = int(parse_num(p_row.get("Past Renewal Count", 0), 0))
        past_dates_v = str(p_row.get("Past Renewal Dates", "")).strip()

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Manual", f"{manual_v:.1f} ({tier_v})")
        m2.metric("Logistic", f"{logistic_v:.1f} ({tier_v})")
        m3.metric("Final", f"{final_v:.1f} ({tier_v})")
        m4.metric("Caller", caller_v)
        m5.metric("Escalation", esc_v)
        m6.metric("Past Renewals", f"{past_cnt_v}x")

        st.subheader("📞 Renewal Call Talking Points")
        if past_cnt_v > 0:
            date_txt = f" ({past_dates_v})" if past_dates_v else ""
            st.markdown(f"**Positive Highlights:** Renewed {past_cnt_v}x in past{date_txt}")
        else:
            st.markdown("**Positive Highlights:** Renewed 0x in past")

        if past_cnt_v > 0 and id_col_call and not is_blank(p_row[id_col_call]) and not historical_df.empty:
            hist_id_col = find_col(historical_df, ["Patient ID", "Client ID", "Member ID", "ID"])
            if hist_id_col:
                p_hist = historical_df[
                    historical_df[hist_id_col].astype(str).str.strip() == str(p_row[id_col_call]).strip()
                ]
                if not p_hist.empty:
                    st.caption(f"Past Renewal History ({past_cnt_v}x)")
                    st.dataframe(p_hist, use_container_width=True, height=180)

with tab4:
    st.subheader("Logistic Model Risk Summary")
    model_tbl = (
        calling_df.groupby("Risk Tier", dropna=False)
        .agg(
            Count=("Priority Score", "count"),
            Avg_Manual=("_manual_score", "mean"),
            Avg_Logistic=("Risk Probability (%)", "mean"),
            Avg_Final=("Priority Score", "mean"),
        )
        .round(2)
        .reset_index()
    )
    st.dataframe(model_tbl, use_container_width=True)

with tab5:
    st.subheader("Prediction vs Actual & Historical Renewals")
    st.dataframe(
        renewed_df.drop(columns=["_manual_score"], errors="ignore"),
        use_container_width=True,
        height=220,
    )
    if not historical_df.empty:
        st.dataframe(historical_df.head(300), use_container_width=True, height=240)

with tab6:
    st.subheader("Send Daily Renewal Intelligence Report")
    default_subject = f"Lyfe Renewal Intelligence Report - {today_str}"
    default_html = build_report_html(today_str, calling_df, renewed_df, active_high_cnt, mod_cnt, low_cnt, esc_cnt)
    default_xlsx = build_report_excel(calling_df, renewed_df, current_df)

    c_e1, c_e2 = st.columns(2)
    with c_e1:
        smtp_host = st.text_input("SMTP Host", value=get_secret_value("SMTP_HOST", "smtp.gmail.com"))
        smtp_port = st.text_input("SMTP Port", value=get_secret_value("SMTP_PORT", "587"))
        smtp_user = st.text_input("SMTP Username", value=get_secret_value("SMTP_USER", ""))
        smtp_pass = st.text_input("SMTP App Password", value=get_secret_value("SMTP_PASS", ""), type="password")
    with c_e2:
        sender_email = st.text_input("From Email", value=get_secret_value("SENDER_EMAIL", smtp_user))
        to_raw = st.text_input("To Emails (comma separated)", value=get_secret_value("OPS_TO_EMAILS", ""))
        cc_raw = st.text_input("CC Emails (comma separated)", value=get_secret_value("OPS_CC_EMAILS", ""))
        bcc_raw = st.text_input("BCC Emails (comma separated)", value=get_secret_value("OPS_BCC_EMAILS", ""))

    subject_line = st.text_input("Subject", value=default_subject)

    if st.button("Send Report Email", type="primary"):
        to_list = [e.strip() for e in to_raw.split(",") if e.strip()]
        cc_list = [e.strip() for e in cc_raw.split(",") if e.strip()]
        bcc_list = [e.strip() for e in bcc_raw.split(",") if e.strip()]

        if not (smtp_host and smtp_user and smtp_pass and sender_email and to_list):
            st.error("Please fill SMTP Host, Username, App Password, From Email, and at least one To Email.")
        else:
            try:
                send_report_email(
                    smtp_host=smtp_host.strip(),
                    smtp_port=smtp_port.strip(),
                    username=smtp_user.strip(),
                    password=smtp_pass.strip(),
                    sender=sender_email.strip(),
                    to_list=to_list,
                    cc_list=cc_list,
                    bcc_list=bcc_list,
                    subject=subject_line.strip(),
                    html_body=default_html,
                    attachment_bytes=default_xlsx,
                    attachment_name=f"Lyfe_Renewal_Report_{today_str}.xlsx",
                )
                st.success(f"Report sent with subject: {subject_line.strip()}")
            except Exception as ex:
                st.error(f"Email failed: {ex}")
