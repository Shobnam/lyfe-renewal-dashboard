import base64
import hashlib
import io
import json
import os
import smtplib
from datetime import date, datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, parseaddr
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Lyfe Renewal Intelligence", page_icon="🩺", layout="wide")
st.title("🩺 Lyfe Renewal Intelligence")
st.caption("GitHub persistent latest Excel storage → Fixed manual score + Logistic Regression → Final renewal call list")

CURRENT_SHEET = "Current_Renewal_Patients"
HISTORY_SHEET = "Historical_Renewed_2026"
OUTCOME_COLUMN = "Renewal Outcome"
FACTORS = ["LCM", "HC", "CT", "Psychotherapist", "Device/Vitals", "Clinical", "NPS"]
MODEL_FEATURES = [
    "LCM Score", "HC Score", "CT Score", "Psychotherapist Score",
    "Device/Vitals Score", "Clinical Score", "NPS Score",
    "Days Since Last Completed Call", "Total Relevant Vitals - Last 30 Days",
    "LCM Calls Completed", "HC Calls Completed", "CT Calls Completed",
    "Psychotherapist Sessions Completed"
]
MANUAL_WEIGHTS = {"LCM": 10, "HC": 10, "CT": 20, "Psychotherapist": 15, "Device/Vitals": 15, "Clinical": 20, "NPS": 10}
PENALTIES = {
    "Device Available But No Recent Vitals": 15,
    "Call Gap 31-60 Days": 2,
    "Call Gap 61-90 Days": 5,
    "Call Gap More Than 90 Days": 8,
    "No Completed Call": 10,
}
HIGH_THRESHOLD, MODERATE_THRESHOLD = 75, 60
LOW_THRESHOLD = 30
LEARNING_RATE, TRAINING_ITERATIONS, REGULARIZATION = 0.025, 2200, 0.01
MANUAL_FINAL_WEIGHT, LOGISTIC_FINAL_WEIGHT = 0.50, 0.50
HIGH_VITALS_MIN = 10
SMTP_SERVER, SMTP_PORT = "smtp.sendgrid.net", 587
DEFAULT_REPORT_SENDER = "shobnambegum@lupindigitalhealth.com"
DEFAULT_REPORT_RECIPIENTS = "operationsteam@lupindigitalhealth.com"
DEFAULT_REPORT_BCC = "shobnambegum@lupindigitalhealth.com"
DEFAULT_REASON_FORM_URL = "https://forms.cloud.microsoft/Pages/ResponsePage.aspx?id=RHkqmy7ptk2euJiamGJvnSQaDfF4EXtJikgdnif6C3FUQkQyUlNIMU5RWjVJOFRNSUw2QzlBMTBSSC4u"
DATE_COLUMNS = [
    "Subscription Start Date", "Subscription End Date", "Actual Renewal Date",
    "Renewal Invoice Date", "Next Plan Start Date", "Next Plan End Date",
    "Renewal Call 1 Date", "Renewal Call 2 Date", "Renewal Call 3 Date",
    "Last Renewal Call Date", "Last Completed Renewal Call Date",
    "Last Completed Call Date", "Initial Active Weight Date", "Latest Active Weight Date",
    "Initial SBP Date", "Current SBP Date", "Initial LDL Date", "Current LDL Date",
    "Initial HbA1c Date", "Current HbA1c Date", "Latest NPS Date"
]

# ---------------- GitHub + Local Cache Helpers ----------------

LOCAL_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".github_cache")
LOCAL_XLSX_PATH = os.path.join(LOCAL_CACHE_DIR, "latest_patients_data.xlsx")
LOCAL_META_PATH = os.path.join(LOCAL_CACHE_DIR, "latest_patients_data_meta.json")


def now_ist_str():
    try:
        return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today_iso_date():
    try:
        return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
    except Exception:
        return date.today().isoformat()


def get_cfg(key, default=""):
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(key, default)
    return str(env_val or "").strip()


def _github_config():
    token = get_cfg("GITHUB_TOKEN", "")
    repo = get_cfg("GITHUB_REPO", "")
    branch = get_cfg("GITHUB_BRANCH", "main") or "main"
    file_path = (get_cfg("GITHUB_FILE_PATH", "latest_patients_data.xlsx") or "latest_patients_data.xlsx").lstrip("/")
    meta_path = (
        get_cfg("GITHUB_META_PATH", "")
        or (f"{os.path.dirname(file_path)}/latest_patients_data_meta.json".lstrip("/") if "/" in file_path else "latest_patients_data_meta.json")
    )
    return token, repo, branch, file_path, meta_path


def _gh_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _gh_get_file(token, repo, path, branch):
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    resp = requests.get(url, headers=_gh_headers(token), params={"ref": branch}, timeout=30)
    if resp.status_code == 404:
        return None, None
    resp.raise_for_status()
    data = resp.json()
    sha = data.get("sha")
    content_b64 = (data.get("content") or "").replace("\n", "").strip()

    if content_b64:
        return base64.b64decode(content_b64), sha

    # Fallback for >1MB files where Contents API omits inline `content`
    if sha:
        blob_url = f"https://api.github.com/repos/{repo}/git/blobs/{sha}"
        b_resp = requests.get(blob_url, headers=_gh_headers(token), timeout=45)
        b_resp.raise_for_status()
        b_data = b_resp.json()
        b_content = (b_data.get("content") or "").replace("\n", "").strip()
        if b_content and b_data.get("encoding") == "base64":
            return base64.b64decode(b_content), sha

    download_url = data.get("download_url")
    if download_url:
        d_resp = requests.get(download_url, headers=_gh_headers(token), timeout=45)
        d_resp.raise_for_status()
        return d_resp.content, sha

    return None, sha


def _gh_put_file(token, repo, path, branch, raw_bytes, message, sha=None):
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    payload = {
        "message": message,
        "content": base64.b64encode(raw_bytes).decode("ascii"),
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha
    resp = requests.put(url, headers=_gh_headers(token), json=payload, timeout=45)
    resp.raise_for_status()
    res_json = resp.json()
    return (res_json.get("content") or {}).get("sha")


def _save_local_cache(file_bytes, meta):
    try:
        os.makedirs(LOCAL_CACHE_DIR, exist_ok=True)
        with open(LOCAL_XLSX_PATH, "wb") as f:
            f.write(file_bytes)
        with open(LOCAL_META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except Exception:
        pass


def _load_local_cache():
    if os.path.exists(LOCAL_XLSX_PATH) and os.path.exists(LOCAL_META_PATH):
        try:
            with open(LOCAL_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            with open(LOCAL_XLSX_PATH, "rb") as f:
                raw = f.read()
            return raw, meta
        except Exception:
            pass
    return None, None


def save_latest_excel_to_github(file_bytes, original_name):
    token, repo, branch, file_path, meta_path = _github_config()
    if not token or not repo:
        raise RuntimeError("Missing GITHUB_TOKEN or GITHUB_REPO in Streamlit Secrets.")

    ts = now_ist_str()
    meta = {
        "original_name": original_name,
        "repo": repo,
        "branch": branch,
        "file_path": file_path,
        "updated_at": ts,
        "size_kb": round(len(file_bytes) / 1024, 1),
        "sha256": hashlib.sha256(file_bytes).hexdigest(),
    }

    _, existing_file_sha = _gh_get_file(token, repo, file_path, branch)
    _gh_put_file(
        token=token,
        repo=repo,
        path=file_path,
        branch=branch,
        raw_bytes=file_bytes,
        message=f"Update latest patients data ({original_name}) at {ts}",
        sha=existing_file_sha,
    )

    _, existing_meta_sha = _gh_get_file(token, repo, meta_path, branch)
    meta_bytes = json.dumps(meta, indent=2).encode("utf-8")
    _gh_put_file(
        token=token,
        repo=repo,
        path=meta_path,
        branch=branch,
        raw_bytes=meta_bytes,
        message=f"Update metadata for {original_name}",
        sha=existing_meta_sha,
    )

    meta["source"] = "Uploaded & Synced to GitHub"
    _save_local_cache(file_bytes, meta)
    return meta


def load_latest_excel_from_github():
    token, repo, branch, file_path, meta_path = _github_config()
    if not token or not repo:
        local_bytes, local_meta = _load_local_cache()
        if local_bytes:
            local_meta = dict(local_meta or {})
            local_meta["source"] = "Local Cache"
            return local_bytes, local_meta, None
        return None, None, "GITHUB_TOKEN or GITHUB_REPO is not configured in Streamlit Secrets."

    try:
        file_bytes, _ = _gh_get_file(token, repo, file_path, branch)
        if not file_bytes:
            return None, None, f"File '{file_path}' not found in '{repo}' (branch: '{branch}')."

        meta_bytes, _ = _gh_get_file(token, repo, meta_path, branch)
        meta = {}
        if meta_bytes:
            try:
                meta = json.loads(meta_bytes.decode("utf-8"))
            except Exception:
                meta = {}

        if not meta.get("original_name"):
            meta["original_name"] = os.path.basename(file_path)
        if not meta.get("updated_at"):
            meta["updated_at"] = "From GitHub"
        if not meta.get("size_kb"):
            meta["size_kb"] = round(len(file_bytes) / 1024, 1)
        meta["repo"] = repo
        meta["file_path"] = file_path
        meta["source"] = "GitHub (Persistent)"

        _save_local_cache(file_bytes, meta)
        return file_bytes, meta, None
    except requests.HTTPError as ex:
        status = ex.response.status_code if ex.response is not None else "HTTP"
        detail = ""
        try:
            detail = ex.response.text[:250] if ex.response is not None else ""
        except Exception:
            pass
        local_bytes, local_meta = _load_local_cache()
        if local_bytes:
            local_meta = dict(local_meta or {})
            local_meta["source"] = "Local Cache (GitHub API error)"
            return local_bytes, local_meta, f"GitHub API error ({status}): {detail}"
        return None, None, f"GitHub API error ({status}) while reading '{repo}/{file_path}' [{branch}]: {detail}"
    except Exception as ex:
        local_bytes, local_meta = _load_local_cache()
        if local_bytes:
            local_meta = dict(local_meta or {})
            local_meta["source"] = "Local Cache (GitHub unreachable)"
            return local_bytes, local_meta, f"GitHub sync warning: {ex}"
        return None, None, f"GitHub load error: {ex}"


# ---------------- Data Cleaning & Scoring ----------------

def clean_df(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()].copy()
    if "Patient Name" not in df.columns and "Patient Name2" in df.columns:
        df = df.rename(columns={"Patient Name2": "Patient Name"})
    return df


def normalize_identifier(s):
    return s.fillna("").astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)


def numeric_series(df, col, default=np.nan):
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(default, index=df.index, dtype=float)


def first_numeric(df, names, default=np.nan):
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for name in names:
        if name in df.columns:
            out = out.fillna(pd.to_numeric(df[name], errors="coerce"))
    return out.fillna(default) if not pd.isna(default) else out


def yes_series(df, col):
    return df[col].astype(str).str.strip().str.upper().isin(["YES", "Y", "TRUE", "1"]) if col in df.columns else pd.Series(False, index=df.index)


def service_component(df, scheduled, completed, pct, target):
    sch, comp = numeric_series(df, scheduled, 0).fillna(0), numeric_series(df, completed, 0).fillna(0)
    calculated = pd.Series(np.where(sch > 0, comp / sch * 100, np.nan), index=df.index)
    completion = numeric_series(df, pct).fillna(calculated).clip(0, 100)
    effort = (comp / float(target)).clip(0, 1) * 100
    return (completion * 0.70 + effort * 0.30).where(sch > 0)


def trend_score(s):
    text = s.astype(str).str.strip().str.upper()
    score = pd.Series(np.nan, index=s.index, dtype=float)
    score[text.str.contains("REDUCED|IMPROVED", regex=True, na=False)] = 100
    score[text.str.contains("NO CHANGE|SAME|STABLE", regex=True, na=False)] = 50
    score[text.str.contains("INCREASED|DETERIORATED", regex=True, na=False)] = 0
    score[text.str.contains("NO INITIAL|NO CURRENT|NO ACTIVE|ONLY ONE", regex=True, na=False) | text.eq("")] = np.nan
    return score


def build_components(df, historical=False):
    c = pd.DataFrame(index=df.index)
    c["LCM"] = service_component(df, "LCM Calls Scheduled", "LCM Calls Completed", "LCM Completion %", 6)
    c["HC"] = service_component(df, "HC Calls Scheduled", "HC Calls Completed", "HC Completion %", 6)
    c["CT"] = service_component(df, "CT Calls Scheduled", "CT Calls Completed", "CT Completion %", 6)
    c["Psychotherapist"] = service_component(df, "Psychotherapist Sessions Scheduled", "Psychotherapist Sessions Completed", "Psychotherapist Completion %", 4)
    available = first_numeric(df, ["Vital Devices Available", "Active Device Count"])
    inferred = (
        yes_series(df, "BP Monitor Available").astype(int)
        + yes_series(df, "Weight Scale Available").astype(int)
        + yes_series(df, "Glucometer Available").astype(int)
        + yes_series(df, "Oximeter Available").astype(int)
    )
    available = available.fillna(inferred.astype(float))
    recent = first_numeric(df, ["Total Relevant Vitals - Last 30 Days", "Vital Readings - Last 30 Days of Plan"], 0).fillna(0)
    coverage = first_numeric(df, ["Device Vital Coverage %"])
    used = first_numeric(df, ["Devices With Recent Vitals"])
    coverage = coverage.fillna(pd.Series(np.where(available > 0, used / available * 100, np.nan), index=df.index))
    activity = (recent / (available.clip(lower=1) * 4)).clip(0, 1) * 100
    c["Device/Vitals"] = (coverage.clip(0, 100).fillna(activity) * 0.8 + activity * 0.2).where(available > 0)
    trends = [trend_score(df[x]).rename(x) for x in ["Weight Trend", "SBP Trend", "LDL Trend", "HbA1c Trend"] if x in df.columns]
    c["Clinical"] = pd.concat(trends, axis=1).mean(axis=1, skipna=True) if trends else np.nan
    c["NPS"] = numeric_series(df, "Latest NPS Score").clip(0, 10) * 10
    return c, available, recent


def compute_manual_score(df, comp, avail, rec):
    base_s = weighted_score(comp, MANUAL_WEIGHTS)
    gap_s = first_numeric(df, ["Days Since Last Completed Call", "Days Since Last Completed Call at Plan End"])
    if gap_s.isna().all() and "Last Completed Call Date" in df.columns:
        gap_s = (pd.Timestamp.today().normalize() - pd.to_datetime(df["Last Completed Call Date"], errors="coerce").dt.normalize()).dt.days
    gap_s = gap_s.clip(lower=0)
    cp_s = pd.Series(0.0, index=df.index)
    cp_s[gap_s.between(31, 60)] = 2
    cp_s[gap_s.between(61, 90)] = 5
    cp_s[gap_s > 90] = 8
    cp_s[gap_s.isna()] = 10
    dp_s = ((avail > 0) & (rec <= 0)).astype(float) * 15
    man_s = (base_s - cp_s - dp_s).clip(0, 100)
    return base_s, cp_s, dp_s, man_s


def weighted_score(components, weights):
    total = pd.Series(0.0, index=components.index)
    for factor, weight in weights.items():
        total += components[factor].fillna(0).clip(0, 100) / 100 * weight
    return total / sum(weights.values()) * 100


def model_features(df, c):
    cols = [c[x].fillna(0).clip(0, 100) for x in FACTORS] + [
        first_numeric(df, ["Days Since Last Completed Call", "Days Since Last Completed Call at Plan End"], 180).clip(0, 365),
        first_numeric(df, ["Total Relevant Vitals - Last 30 Days", "Vital Readings - Last 30 Days of Plan"], 0).clip(0, 500),
        numeric_series(df, "LCM Calls Completed", 0).fillna(0).clip(0, 50),
        numeric_series(df, "HC Calls Completed", 0).fillna(0).clip(0, 50),
        numeric_series(df, "CT Calls Completed", 0).fillna(0).clip(0, 50),
        numeric_series(df, "Psychotherapist Sessions Completed", 0).fillna(0).clip(0, 50),
    ]
    return np.column_stack([x.to_numpy(float) for x in cols])


def renewal_outcome(df):
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if OUTCOME_COLUMN in df.columns:
        v = pd.to_numeric(df[OUTCOME_COLUMN], errors="coerce")
        out[v.isin([0, 1])] = v[v.isin([0, 1])]
    col = "Renewal Status" if "Renewal Status" in df.columns else "Renewal Outcome Label"
    if col in df.columns:
        s = df[col].astype(str).str.strip().str.upper()
        out[s.eq("RENEWED")] = 1
        out[s.isin(["NOT RENEWED", "EXPIRED", "LOST", "DROPPED"])] = 0
    return out


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def train_logistic(df, c):
    y0 = renewal_outcome(df)
    mask = y0.isin([0, 1])
    X = model_features(df.loc[mask].reset_index(drop=True), c.loc[mask].reset_index(drop=True))
    y = y0.loc[mask].to_numpy(float)
    r, n = int((y == 1).sum()), int((y == 0).sum())
    if not r or not n:
        raise ValueError(f"Both outcome classes required. Renewed={r}, Not Renewed={n}")
    mean, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1
    xs = (X - mean) / sd
    beta = np.zeros(xs.shape[1] + 1)
    sw = np.where(y == 1, len(y) / (2 * r), len(y) / (2 * n))
    for _ in range(TRAINING_ITERATIONS):
        e = (sigmoid(beta[0] + xs @ beta[1:]) - y) * sw
        beta[0] -= LEARNING_RATE * e.mean()
        beta[1:] -= LEARNING_RATE * ((xs.T @ e) / len(y) + REGULARIZATION * beta[1:])
    probs = sigmoid(beta[0] + xs @ beta[1:])
    preds = (probs >= 0.5).astype(float)
    accuracy = float((preds == y).mean() * 100)
    pos_scores = probs[y == 1]
    neg_scores = probs[y == 0]
    auc = float((pos_scores[:, None] > neg_scores[None, :]).mean() + 0.5 * (pos_scores[:, None] == neg_scores[None, :]).mean())
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    recall = float(tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
    precision = float(tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0
    return {
        "coefficients": beta, "means": mean, "sds": sd,
        "training_rows": len(y), "renewed_rows": r, "not_renewed_rows": n,
        "accuracy": accuracy, "auc": auc, "recall": recall, "precision": precision,
    }


def predict(df, c, m):
    x = model_features(df, c)
    return pd.Series(sigmoid(m["coefficients"][0] + ((x - m["means"]) / m["sds"]) @ m["coefficients"][1:]) * 100, index=df.index)


def possibility(s):
    return pd.Series(np.select([s >= HIGH_THRESHOLD, s >= LOW_THRESHOLD], ["HIGH", "MODERATE"], default="LOW"), index=s.index)


def logistic_label(s):
    return pd.Series(
        np.select(
            [s >= HIGH_THRESHOLD, s > MODERATE_THRESHOLD, s >= LOW_THRESHOLD],
            ["HIGH RENEWAL CHANCE", "MODERATE RENEWAL CHANCE", "LOW RENEWAL CHANCE"],
            default="VERY LOW RENEWAL CHANCE",
        ),
        index=s.index,
    )


def num(row, col, default=np.nan):
    v = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
    return default if pd.isna(v) else v


def extract_month_year_df(df):
    month_series = pd.Series("", index=df.index, dtype=str)
    source_series = pd.Series("", index=df.index, dtype=str)
    candidate_cols = [
        "Actual Renewal Date", "Renewal Invoice Date", "Subscription End Date",
        "Next Plan Start Date", "Renewal Call 3 Date", "Renewal Call 2 Date",
        "Renewal Call 1 Date", "Last Renewal Call Date", "Last Completed Call Date",
        "Subscription Start Date"
    ]
    for col in candidate_cols:
        if col in df.columns:
            dt = pd.to_datetime(df[col], errors="coerce")
            formatted = dt.dt.strftime("%b %Y").fillna("")
            missing = month_series.eq("") & formatted.ne("")
            month_series.loc[missing] = formatted.loc[missing]
            source_series.loc[missing] = col
    return month_series, source_series


def assign_callers_50_50(df):
    callers = []
    roles = []
    for idx, row in df.iterrows():
        hc = str(row.get("HC Name", "") or "").strip()
        lcm = str(row.get("LCM Name", "") or "").strip()
        if hc and lcm:
            seed_str = f"{row.get('Identifier', '')}|{row.get('Patient Name', '')}|{idx}"
            digest = hashlib.md5(seed_str.encode("utf-8")).digest()
            if digest[0] % 2 == 0:
                callers.append(lcm)
                roles.append("LCM")
            else:
                callers.append(hc)
                roles.append("HC")
        elif hc:
            callers.append(hc)
            roles.append("HC")
        elif lcm:
            callers.append(lcm)
            roles.append("LCM")
        else:
            callers.append("Unassigned")
            roles.append("UNASSIGNED")
    return pd.Series(callers, index=df.index), pd.Series(roles, index=df.index)


def _parse_excel_dates_series(raw_d):
    dt_series = pd.to_datetime(raw_d, errors="coerce")
    num_mask = pd.to_numeric(raw_d, errors="coerce").notna() & raw_d.astype(str).str.strip().str.match(r"^\d+(?:\.0)?$")
    if num_mask.any():
        excel_d = pd.to_datetime(
            pd.to_numeric(raw_d[num_mask], errors="coerce"),
            unit="D",
            origin="1899-12-30",
            errors="coerce",
        )
        dt_series.loc[num_mask] = excel_d
    return dt_series


def build_past_renewal_maps(hist_df):
    counts_map = {}
    dates_map = {}
    if hist_df is None or hist_df.empty:
        return counts_map, dates_map

    h = hist_df.copy()
    h.columns = h.columns.astype(str).str.strip()
    h = h.loc[:, ~h.columns.duplicated()].copy()

    id_col = next(
        (c for c in ["Identifier", "Patient ID", "Patient Id", "PatientIdentifier"] if c in h.columns),
        None,
    )
    if not id_col:
        return counts_map, dates_map

    h["_Key"] = normalize_identifier(h[id_col])
    h = h[h["_Key"].ne("")].copy()
    if h.empty:
        return counts_map, dates_map

    confirmed_renewed = pd.Series(True, index=h.index)
    status_col = next(
        (c for c in ["Renewal Status", "Renewal Outcome Label", "Status"] if c in h.columns),
        None,
    )
    if status_col:
        st_upper = h[status_col].astype(str).str.strip().str.upper()
        confirmed_renewed = confirmed_renewed & st_upper.isin(["RENEWED", "RENEWAL DONE", "COMPLETED"])

    if "Renewal Outcome" in h.columns:
        num_out = pd.to_numeric(h["Renewal Outcome"], errors="coerce")
        if status_col:
            confirmed_renewed = confirmed_renewed & (num_out.eq(1) | num_out.isna())
        else:
            confirmed_renewed = confirmed_renewed & num_out.eq(1)

    renewal_date_cols = [
        c for c in ["Actual Renewal Date", "Renewal Invoice Date", "Next Plan Start Date"] if c in h.columns
    ]
    parsed_renewal_dt = pd.Series(pd.NaT, index=h.index, dtype="datetime64[ns]")
    for dc in renewal_date_cols:
        parsed_renewal_dt = parsed_renewal_dt.fillna(_parse_excel_dates_series(h[dc]))

    if not status_col and "Renewal Outcome" not in h.columns:
        confirmed_renewed = confirmed_renewed & parsed_renewal_dt.notna()

    h = h[confirmed_renewed].copy()
    if h.empty:
        return counts_map, dates_map

    h["_dt"] = parsed_renewal_dt.loc[h.index]
    h["_dt_key"] = h["_dt"].dt.strftime("%Y-%m-%d").fillna("")

    has_dt = h["_dt_key"].ne("")
    h_with_dt = h[has_dt].drop_duplicates(subset=["_Key", "_dt_key"], keep="last")
    h_no_dt = h[~has_dt]
    h_final = pd.concat([h_with_dt, h_no_dt], ignore_index=True)

    counts_map = h_final.groupby("_Key").size().to_dict()

    h_valid = h_final.dropna(subset=["_dt"]).sort_values("_dt")
    for k, grp in h_valid.groupby("_Key"):
        dts = grp["_dt"].dt.strftime("%d-%b-%Y").unique().tolist()
        if dts:
            dates_map[k] = ", ".join(dts)

    return counts_map, dates_map


def build_current_month_renewed_from_history(history_df, current_renewed_df, ref_date_str):
    """Pull current-month renewals directly from Historical_Renewed_2026 (deduplicated with any current sheet renewals)."""
    ref_ts = pd.to_datetime(ref_date_str, errors="coerce")
    if pd.isna(ref_ts):
        ref_ts = pd.Timestamp.today().normalize()
    target_ym = ref_ts.strftime("%Y-%m")

    hist_rows = pd.DataFrame()
    if history_df is not None and not history_df.empty:
        h = clean_df(history_df)
        id_col = next(
            (c for c in ["Identifier", "Patient ID", "Patient Id", "PatientIdentifier"] if c in h.columns),
            None,
        )
        h["_Patient_Key"] = normalize_identifier(h[id_col]) if id_col else pd.Series("", index=h.index)

        confirmed = pd.Series(True, index=h.index)
        status_col = next(
            (c for c in ["Renewal Status", "Renewal Outcome Label", "Status"] if c in h.columns),
            None,
        )
        if status_col:
            st_upper = h[status_col].astype(str).str.strip().str.upper()
            confirmed = confirmed & st_upper.isin(["RENEWED", "RENEWAL DONE", "COMPLETED"])
        if "Renewal Outcome" in h.columns:
            num_out = pd.to_numeric(h["Renewal Outcome"], errors="coerce")
            confirmed = confirmed & (num_out.eq(1) | (num_out.isna() if status_col else False))

        renewal_date_cols = [
            c for c in ["Actual Renewal Date", "Renewal Invoice Date", "Next Plan Start Date"] if c in h.columns
        ]
        parsed_dt = pd.Series(pd.NaT, index=h.index, dtype="datetime64[ns]")
        for dc in renewal_date_cols:
            parsed_dt = parsed_dt.fillna(_parse_excel_dates_series(h[dc]))

        in_curr_month = parsed_dt.dt.strftime("%Y-%m").eq(target_ym)
        h = h[confirmed & in_curr_month].copy()
        if not h.empty:
            h["_Renewal_Dt"] = parsed_dt.loc[h.index]
            h = h.sort_values("_Renewal_Dt", ascending=False)
            non_empty_keys = h["_Patient_Key"].ne("")
            h_dedup = pd.concat([
                h[non_empty_keys].drop_duplicates(subset=["_Patient_Key"], keep="first"),
                h[~non_empty_keys],
            ], ignore_index=True)
            hist_rows = h_dedup.drop(columns=["_Renewal_Dt"], errors="ignore")

    curr_rows = current_renewed_df.copy() if current_renewed_df is not None else pd.DataFrame()
    if hist_rows.empty:
        return curr_rows
    if curr_rows.empty:
        return hist_rows

    hist_keys = set(hist_rows["_Patient_Key"].dropna().astype(str)) - {""}
    curr_extra = curr_rows[~curr_rows["_Patient_Key"].astype(str).isin(hist_keys)] if "_Patient_Key" in curr_rows.columns else curr_rows
    return pd.concat([hist_rows, curr_extra], ignore_index=True)


def format_past_renewal_details(row):
    cnt = int(round(num(row, "Past Renewals Count", 0)))
    dts = str(row.get("Past Renewal Dates", "") or "").strip()
    if cnt <= 0:
        return "No past renewals"
    return f"{cnt}x ({dts})" if dts else f"{cnt}x"


def compute_days_since_plan_end(df, ref_date_str):
    ref_ts = pd.to_datetime(ref_date_str, errors="coerce")
    if pd.isna(ref_ts):
        ref_ts = pd.Timestamp.today().normalize()
    else:
        ref_ts = ref_ts.normalize()

    days_past = pd.Series(np.nan, index=df.index, dtype=float)
    if "Subscription End Date" in df.columns:
        end_dt = pd.to_datetime(df["Subscription End Date"], errors="coerce").dt.normalize()
        days_past = (ref_ts - end_dt).dt.days.astype(float)

    if "Days to / Since Plan Expiry" in df.columns:
        exp_num = pd.to_numeric(df["Days to / Since Plan Expiry"], errors="coerce")
        days_past = days_past.fillna(exp_num)

    return days_past


def count_unique_ids(df_sub):
    if df_sub is None or df_sub.empty:
        return 0
    if "_Patient_Key" in df_sub.columns:
        keys = df_sub["_Patient_Key"].fillna("").astype(str).str.strip()
        non_empty = keys[keys.ne("")]
        empty_cnt = int(keys.eq("").sum())
        return int(non_empty.nunique()) + empty_cnt
    if "Identifier" in df_sub.columns:
        keys = normalize_identifier(df_sub["Identifier"])
        non_empty = keys[keys.ne("")]
        empty_cnt = int(keys.eq("").sum())
        return int(non_empty.nunique()) + empty_cnt
    return int(len(df_sub))


def positive_highlights(row):
    parts = []
    past_cnt = int(round(num(row, "Past Renewals Count", 0)))
    past_dts = str(row.get("Past Renewal Dates", "") or "").strip()
    if past_cnt > 0:
        parts.append(f"Past renewals: {past_cnt}x" + (f" ({past_dts})" if past_dts else ""))

    for label, completed_col, scheduled_col, minimum in [
        ("LCM", "LCM Calls Completed", "LCM Calls Scheduled", 2),
        ("HC", "HC Calls Completed", "HC Calls Scheduled", 2),
        ("CT", "CT Calls Completed", "CT Calls Scheduled", 3),
    ]:
        completed, scheduled = num(row, completed_col), num(row, scheduled_col)
        if pd.notna(completed) and pd.notna(scheduled) and scheduled > 0 and completed >= minimum:
            parts.append(f"{label}: {int(completed)}/{int(scheduled)} completed")
    for col, label, unit in [
        ("Weight Reduction (kg)", "Weight reduced", "kg"),
        ("SBP Reduction from Initial", "SBP reduced", "mmHg"),
        ("LDL Reduction from Initial", "LDL reduced", ""),
        ("HbA1c Reduction from Initial", "HbA1c reduced", ""),
    ]:
        value = num(row, col)
        if pd.notna(value) and value > 0:
            parts.append(f"{label} by {float(value):.1f}{(' ' + unit) if unit else ''}")
    nps = num(row, "Latest NPS Score")
    if pd.notna(nps) and nps >= 9:
        parts.append(f"Promoter NPS {int(round(nps))}")
    return "; ".join(parts) if parts else "No strong positive signal available"


def risk_factors(row):
    parts = []
    gap = num(row, "Days Since Last Completed Call")
    if pd.isna(gap):
        parts.append("No completed-call date available")
    elif gap > 90:
        parts.append(f"Last completed call {int(round(gap))} days ago")
    elif gap > 60:
        parts.append(f"Call gap {int(round(gap))} days")
    devices = num(row, "Vital Devices Available", num(row, "Active Device Count", 0))
    vitals = num(row, "Total Relevant Vitals - Last 30 Days", 0)
    if devices > 0 and vitals == 0:
        parts.append("Device available but no recent vitals")
    pending_calls = num(row, "System Renewal Calls Remaining", 0)
    if pending_calls > 0:
        parts.append(f"{int(round(pending_calls))} renewal call(s) pending")
    return "; ".join(parts) if parts else "No major risk flag"


def _fmt_date(val):
    dt = pd.to_datetime(val, errors="coerce")
    return dt.strftime("%d-%b-%Y") if pd.notna(dt) else ""


def _fmt_num(val):
    f = float(val)
    return f"{f:.1f}".rstrip("0").rstrip(".")


def _vital_increase_note(row, label, unit, red_col, init_col, curr_col, trend_col):
    red_val = num(row, red_col)
    init_val = num(row, init_col)
    curr_val = num(row, curr_col)
    trend_txt = str(row.get(trend_col, "") or "").strip().upper()

    inc_amount = None
    if pd.notna(red_val) and red_val < 0:
        inc_amount = abs(float(red_val))
    elif pd.notna(init_val) and pd.notna(curr_val) and curr_val > init_val:
        inc_amount = float(curr_val - init_val)

    range_str = ""
    if pd.notna(init_val) and pd.notna(curr_val):
        range_str = f" ({_fmt_num(init_val)} → {_fmt_num(curr_val)}{(' ' + unit) if unit else ''})"

    if inc_amount is not None:
        unit_str = f" {unit}" if unit else ""
        return f"{label} increased by +{_fmt_num(inc_amount)}{unit_str}{range_str}"

    if any(k in trend_txt for k in ["INCREASED", "GAINED", "DETERIORATED"]):
        return f"{label} increased{range_str}"

    return None


def not_suggested_simple(row):
    notes = []

    for label, unit, red_col, init_col, curr_col, trend_col in [
        ("Weight", "kg", "Weight Reduction (kg)", "Initial Active Weight (kg)", "Latest Active Weight (kg)", "Weight Trend"),
        ("SBP", "mmHg", "SBP Reduction from Initial", "Initial SBP", "Current SBP", "SBP Trend"),
        ("HbA1c", "", "HbA1c Reduction from Initial", "Initial HbA1c", "Current HbA1c", "HbA1c Trend"),
        ("LDL", "", "LDL Reduction from Initial", "Initial LDL", "Current LDL", "LDL Trend"),
    ]:
        v_note = _vital_increase_note(row, label, unit, red_col, init_col, curr_col, trend_col)
        if v_note:
            notes.append(v_note)

    gap_days = num(row, "Days Since Last Completed Call")
    last_call_str = _fmt_date(row.get("Last Completed Call Date"))
    if pd.isna(gap_days):
        notes.append(f"Last call date missing ({last_call_str})" if last_call_str else "Last call date missing")
    elif gap_days > 30:
        if last_call_str:
            notes.append(f"Last call {last_call_str} ({int(round(gap_days))}d ago)")
        else:
            notes.append(f"Last call {int(round(gap_days))}d ago")

    ct_sch = num(row, "CT Calls Scheduled", 0)
    ct_comp = num(row, "CT Calls Completed", 0)
    if ct_sch <= 0 and ct_comp <= 0:
        notes.append("CT: 0 scheduled, 0 completed")
    elif ct_sch > 0 and ct_comp == 0:
        notes.append(f"CT: {int(round(ct_sch))} scheduled, 0 completed")

    psy_sch = num(row, "Psychotherapist Sessions Scheduled", 0)
    psy_comp = num(row, "Psychotherapist Sessions Completed", 0)
    if psy_sch <= 0 and psy_comp <= 0:
        notes.append("Psychotherapy: 0 scheduled, 0 completed")
    elif psy_sch > 0 and psy_comp == 0:
        notes.append(f"Psychotherapy: {int(round(psy_sch))} scheduled, 0 completed")

    devices = num(row, "Vital Devices Available", num(row, "Active Device Count", 0))
    vitals = num(row, "Total Relevant Vitals - Last 30 Days", 0)
    if devices > 0 and vitals == 0:
        notes.append("No vitals in last 30 days")

    if str(row.get("Escalation Status", "") or "").strip() == "Escalation":
        notes.append("Active escalation")

    return notes


def suggested_pitch(row):
    name = str(row.get("Patient Name", "patient") or "patient").strip()
    plan = str(row.get("Current Plan Name", "current plan") or "current plan").strip()
    logistic = num(row, "Logistic Model Score", 0)
    guidance = (
        "Ask for renewal confirmation and next-plan preference."
        if logistic >= HIGH_THRESHOLD
        else "Reinforce achieved benefits and resolve objections."
        if logistic >= LOW_THRESHOLD
        else "First understand barriers, affordability and service concerns."
    )
    return (
        f"Discuss renewal with {name}. Highlight {row.get('Positive Highlights', '')}. "
        f"Position renewal as continuity of {plan}, care-team support, monitoring and further improvement. {guidance}"
    )


def prepare_reason_data(df):
    if df.empty:
        return pd.DataFrame(columns=["_Patient_Key", "Reason", "Reason Comment", "Reason Completion Time"])
    df = clean_df(df)
    lm = {c.lower().strip(): c for c in df.columns}
    pick = lambda a: next((lm[x] for x in a if x in lm), None)
    p = pick(["patient id", "patientid", "identifier", "patient identifier"])
    r = pick(["primary reason", "primary reason for non-renewal", "reason", "renewal reason"])
    if not p or not r:
        return pd.DataFrame(columns=["_Patient_Key", "Reason", "Reason Comment", "Reason Completion Time"])
    cm = pick(["comment", "comments", "remark", "remarks"])
    tm = pick(["completion time", "completed time", "response time", "submitted at"])
    out = pd.DataFrame({
        "_Patient_Key": normalize_identifier(df[p]),
        "Reason": df[r].fillna("").astype(str).str.strip(),
        "Reason Comment": df[cm].fillna("").astype(str).str.strip() if cm else "",
        "Reason Completion Time": pd.to_datetime(df[tm], errors="coerce") if tm else pd.NaT,
    })
    return out[out["_Patient_Key"].ne("")].sort_values("Reason Completion Time", na_position="first").drop_duplicates("_Patient_Key", keep="last")


def _clean_esc_val(series):
    s = series.fillna("").astype(str).str.strip()
    s = s.replace({"0": "", "0.0": "", "nan": "", "NaN": "", "None": "", "NONE": "", "null": "", "NULL": ""})
    return s.str.strip()


def prepare_escalation(df, source):
    cols = ["_Patient_Key", "Escalation Source", "Escalation Date", "Owner", "Team", "Bucket", "Sub-Bucket", "Issue Type", "Type Of Issue", "Findings", "Voice Details", "Action Status", "Ops Analysis", "Escalation Raised By", "Status", "LCM", "HC"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = clean_df(df)
    lm = {c.lower().strip(): c for c in df.columns}
    pick = lambda *a: next((lm[x.lower()] for x in a if x.lower() in lm), None)
    p = pick("Patient Id", "Patient ID", "Identifier", "Patient Identifier")
    if not p:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(index=df.index)
    out["_Patient_Key"] = normalize_identifier(df[p])
    out["Escalation Source"] = source
    d = pick("Esc_Date", "Esc Date", "Escalation Date", "Date")
    if d:
        raw_d = df[d]
        parsed_d = pd.to_datetime(raw_d, errors="coerce")
        num_mask = pd.to_numeric(raw_d, errors="coerce").notna() & raw_d.astype(str).str.strip().str.match(r"^\d+(?:\.0)?$")
        if num_mask.any():
            excel_d = pd.to_datetime(pd.to_numeric(raw_d[num_mask], errors="coerce"), unit="D", origin="1899-12-30", errors="coerce")
            parsed_d.loc[num_mask] = excel_d
        out["Escalation Date"] = parsed_d
    else:
        out["Escalation Date"] = pd.NaT

    col_g = df.columns[6] if len(df.columns) > 6 else None
    col_i = df.columns[8] if len(df.columns) > 8 else None

    mapping = {
        "Owner": ["Owner"], "Team": ["Team"], "Bucket": ["Bucket"],
        "Sub-Bucket": ["Sub-Bucket", "Sub Bucket"], "Issue Type": ["Issue Type"],
        "Type Of Issue": ["Type Of Issue"], "Findings": ["Findings", "Finding"],
        "Voice Details": ["Voice Details", "Voice Issue", "Voice", "Call Issue", "Call Details"],
        "Action Status": ["Action Status", "Action_Status", "Action"],
        "Ops Analysis": ["Ops Analysis", "Ops Analy", "Ops Analy:"],
        "Escalation Raised By": ["Escalation raised by", "Escalation Raised By"],
        "Status": ["Status"], "LCM": ["LCM"], "HC": ["HC"],
    }
    for k, a in mapping.items():
        x = pick(*a)
        if k == "Findings" and not x and col_g is not None:
            x = col_g
        if k == "Voice Details":
            if source == "WhatsApp" and col_g is not None:
                x = x or col_g
            else:
                x = x or pick("Findings", "Finding") or col_g
        if k == "Action Status":
            x = x or col_i
        out[k] = _clean_esc_val(df[x]) if x else ""
    return out[out["_Patient_Key"].ne("")][cols]


def is_valid_email(value):
    parsed = parseaddr(str(value or "").strip())[1]
    return bool(parsed and "@" in parsed and "." in parsed.split("@")[-1])


def parse_email_list(value):
    parts = str(value or "").replace(";", ",").split(",")
    return list(dict.fromkeys(x.strip() for x in parts if is_valid_email(x.strip())))


def connect_sendgrid(api_key):
    server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=60)
    server.ehlo()
    server.starttls()
    server.ehlo()
    server.login("apikey", api_key.strip())
    return server


def _caller_count_table(df, role_label, name_col):
    cols = [
        f"{role_label} Name",
        "Unique IDs",
        "0 Calls",
        "1 Call",
        "2 Calls",
        "3 Calls",
        "3+ Reason Pending",
        "End +7d (0 Calls)",
        "End +15d (<2 Calls)",
        "End +30d (<3 Calls)",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    role_df = df[df.get("Caller Role", pd.Series("", index=df.index)).eq(role_label)].copy()
    if role_df.empty and name_col in df.columns:
        role_df = df[df[name_col].fillna("").astype(str).str.strip().ne("")].copy()
        caller_series = role_df[name_col].fillna("").astype(str).str.strip()
    else:
        caller_series = role_df["Caller"].fillna("").astype(str).str.strip()
    if role_df.empty:
        return pd.DataFrame(columns=cols)

    id_series = (
        normalize_identifier(role_df["Identifier"])
        if "Identifier" in role_df.columns
        else pd.Series(role_df.index.astype(str), index=role_df.index)
    )
    id_key = pd.Series(
        np.where(id_series.ne(""), id_series, role_df.index.astype(str)),
        index=role_df.index,
    )
    call_cnt = pd.to_numeric(role_df.get("Renewal Calls Completed Count", 0), errors="coerce").fillna(0)
    reason_txt = role_df.get("Reason", pd.Series("", index=role_df.index)).fillna("").astype(str).str.strip()
    days_past = pd.to_numeric(role_df.get("Days Since Plan End", np.nan), errors="coerce")

    work = pd.DataFrame({
        "Caller": caller_series,
        "_ID": id_key,
        "c0": call_cnt.eq(0),
        "c1": call_cnt.eq(1),
        "c2": call_cnt.eq(2),
        "c3": call_cnt.eq(3),
        "c3p": call_cnt.ge(3) & reason_txt.eq(""),
        "o7": days_past.ge(7) & call_cnt.eq(0),
        "o15": days_past.ge(15) & call_cnt.lt(2),
        "o30": days_past.ge(30) & call_cnt.lt(3),
    })

    def _uniq(mask_col):
        sub = work[work[mask_col]]
        if sub.empty:
            return pd.Series(dtype=int)
        return sub.groupby("Caller")["_ID"].nunique()

    summary = (
        work.groupby("Caller", as_index=False)["_ID"]
        .nunique()
        .rename(columns={"Caller": f"{role_label} Name", "_ID": "Unique IDs"})
    )

    mapping = {
        "0 Calls": _uniq("c0"),
        "1 Call": _uniq("c1"),
        "2 Calls": _uniq("c2"),
        "3 Calls": _uniq("c3"),
        "3+ Reason Pending": _uniq("c3p"),
        "End +7d (0 Calls)": _uniq("o7"),
        "End +15d (<2 Calls)": _uniq("o15"),
        "End +30d (<3 Calls)": _uniq("o30"),
    }
    for out_col, s_map in mapping.items():
        summary[out_col] = summary[f"{role_label} Name"].map(s_map).fillna(0).astype(int)

    summary = summary.sort_values(
        ["Unique IDs", f"{role_label} Name"], ascending=[False, True]
    ).reset_index(drop=True)
    return summary[cols]


def _df_to_html_table(summary_df, col1_name):
    metric_cols = [c for c in summary_df.columns if c != col1_name]
    if summary_df.empty:
        headers = "".join(
            f"<th align='right'>{c}</th>" for c in (metric_cols or ["ID Count"])
        )
        return (
            f"<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;width:100%;font-size:12px'>"
            f"<tr style='background:#fafafa'><th align='left'>{col1_name}</th>{headers}</tr>"
            f"<tr><td colspan='{1 + max(1, len(metric_cols))}'>No records</td></tr></table>"
        )

    headers = "".join(
        f"<th align='right'>{'ID Count' if c == 'Unique IDs' else c}</th>" for c in metric_cols
    )
    rows_html = []
    for _, r in summary_df.iterrows():
        cells = "".join(f"<td align='right'>{int(r[c])}</td>" for c in metric_cols)
        rows_html.append(f"<tr><td>{r[col1_name]}</td>{cells}</tr>")

    total_cells = "".join(
        f"<td align='right'><b>{int(summary_df[c].sum())}</b></td>" for c in metric_cols
    )
    rows_html.append(
        f"<tr style='background:#f0f2f6'><td><b>Total</b></td>{total_cells}</tr>"
    )
    return (
        f"<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;width:100%;font-size:12px'>"
        f"<tr style='background:#fafafa'><th align='left'>{col1_name}</th>{headers}</tr>"
        f"{''.join(rows_html)}</table>"
    )


def renewal_report_excel(call_df, current_renewed_df, pending_df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        call_out = call_df.drop(columns=["_Patient_Key"], errors="ignore").copy()
        if "Caller" not in call_out.columns:
            call_out.insert(0, "Caller", "")
        front_cols = [
            c for c in [
                "Identifier", "Patient Name", "Email", "Caller", "Caller Role",
                "Past Renewal Details", "Subscription Start Date", "Subscription End Date",
                "Days Remaining", "Source", "HC Name", "LCM Name",
            ] if c in call_out.columns
        ]
        rest_cols = [c for c in call_out.columns if c not in front_cols]
        call_out = call_out[front_cols + rest_cols]

        call_out.to_excel(writer, sheet_name="Calling List", index=False)
        current_renewed_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Current Month Renewed", index=False)
        pending_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Reason Pending", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_report_html(call_df, pending_df, renewed_count, reason_form_url=""):
    generated_date = datetime.now().strftime("%d-%b-%Y")
    clean_url = str(reason_form_url or "").strip()
    form_block = (
        f"<p style='margin-top:16px'><b>Note:</b> For patients with 3 or more completed renewal calls and no recorded non-renewal reason, please <a href='{clean_url}' target='_blank'>kindly click here to fill reason form</a> so non-renewal tracking remains complete and accurate.</p>"
        if clean_url else ""
    )
    lcm_table = _df_to_html_table(_caller_count_table(call_df, "LCM", "LCM Name"), "LCM Name")
    hc_table = _df_to_html_table(_caller_count_table(call_df, "HC", "HC Name"), "HC Name")
    return f"""<html><body style='font-family:Arial,sans-serif;background:#f5f7fb;padding:20px'>
    <div style='background:white;padding:24px;border-radius:12px;max-width:1100px;margin:auto'>
    <h2 style='color:#b4235a;margin:0 0 6px 0'>Lyfe Renewal Intelligence Report</h2>
    <p style='margin:0 0 16px 0;color:#374151'><b>Generated:</b> {generated_date} &nbsp;|&nbsp; <b>Calling List:</b> {count_unique_ids(call_df)} &nbsp;|&nbsp; <b>Renewed:</b> {renewed_count} &nbsp;|&nbsp; <b>Reason Pending:</b> {count_unique_ids(pending_df)}</p>
    <h4 style='margin:14px 0 8px 0'>LCM Caller Summary (Sorted by ID Count)</h4>
    {lcm_table}
    <h4 style='margin:18px 0 8px 0'>HC Caller Summary (Sorted by ID Count)</h4>
    {hc_table}
    <p style='margin-top:16px'><b>Action required:</b> {len(pending_df)} patient(s) have at least 3 completed renewal calls and no non-renewal reason.</p>
    {form_block}
    <p style='color:#4b5563'>The attached Excel contains Calling List, Current Month Renewed, and Reason Pending sheets.</p>
    <p style='margin-bottom:0'>Regards,<br><b>Lyfe Renewal Intelligence</b></p></div></body></html>"""


def create_report_email(sender, recipients, cc_list, bcc_list, subject, html_body, attachment_bytes, attachment_name):
    message = MIMEMultipart("mixed")
    message["From"] = formataddr(("Lyfe Renewal Intelligence", sender))
    message["To"] = ", ".join(recipients)
    if cc_list:
        message["Cc"] = ", ".join(cc_list)
    if bcc_list:
        message["Bcc"] = ", ".join(bcc_list)
    message["Subject"] = subject
    alternative = MIMEMultipart("alternative")
    alternative.attach(MIMEText("The detailed renewal report is attached.", "plain", "utf-8"))
    alternative.attach(MIMEText(html_body, "html", "utf-8"))
    message.attach(alternative)
    attachment = MIMEApplication(attachment_bytes, _subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    attachment.add_header("Content-Disposition", "attachment", filename=attachment_name)
    message.attach(attachment)
    return message


TODAY = today_iso_date()

for k, v in {
    "latest_excel_bytes": None,
    "latest_excel_meta": None,
    "github_loaded_once": False,
    "last_uploaded_sig": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

if not st.session_state.github_loaded_once:
    gh_bytes, gh_meta, gh_warn = load_latest_excel_from_github()
    if gh_bytes:
        st.session_state.latest_excel_bytes = gh_bytes
        st.session_state.latest_excel_meta = gh_meta
    if gh_warn:
        st.warning(gh_warn)
    st.session_state.github_loaded_once = True

up = st.file_uploader("📂 Upload new patients_data Excel (auto-saves as latest on GitHub)", type=["xlsx"])
if up is not None:
    raw = up.getvalue()
    upload_sig = f"{up.name}|{up.size}|{hashlib.sha256(raw).hexdigest()}"
    if st.session_state.last_uploaded_sig != upload_sig:
        try:
            saved_meta = save_latest_excel_to_github(raw, up.name)
            st.session_state.latest_excel_bytes = raw
            st.session_state.latest_excel_meta = saved_meta
            st.session_state.last_uploaded_sig = upload_sig
            st.success(f"Synced latest file to GitHub: {saved_meta.get('original_name')}")
        except Exception as ex:
            st.session_state.latest_excel_bytes = raw
            st.session_state.latest_excel_meta = {
                "original_name": up.name,
                "updated_at": now_ist_str(),
                "size_kb": round(len(raw) / 1024, 1),
                "source": "Session Only (GitHub sync failed)",
            }
            st.session_state.last_uploaded_sig = upload_sig
            st.error(f"GitHub sync failed (using uploaded file in current session): {ex}")

if st.session_state.latest_excel_bytes is None:
    st.info(f"No latest file found yet. Upload an Excel with {CURRENT_SHEET} and {HISTORY_SHEET} to save it as the latest file.")
    st.stop()

meta_info = st.session_state.latest_excel_meta or {}
m_col1, m_col2, m_col3, m_col4 = st.columns([3, 2, 2, 1])
m_col1.success(f"📄 Latest File: **{meta_info.get('original_name', 'latest_patients_data.xlsx')}**")
m_col2.info(f"🕒 Updated: {meta_info.get('updated_at', 'N/A')}")
m_col3.caption(f"📦 Source: {meta_info.get('source', 'GitHub')} ({meta_info.get('size_kb', '')} KB)")
if m_col4.button("🔄 Reload GitHub"):
    st.session_state.github_loaded_once = False
    st.rerun()

try:
    xls = pd.ExcelFile(io.BytesIO(st.session_state.latest_excel_bytes), engine="openpyxl")
    current = pd.read_excel(xls, CURRENT_SHEET)
    history = pd.read_excel(xls, HISTORY_SHEET)
    lookup = {x.lower().strip(): x for x in xls.sheet_names}
    whats = pd.read_excel(xls, lookup["escalation whatsapp"]) if "escalation whatsapp" in lookup else pd.DataFrame()
    mail = pd.read_excel(xls, lookup["escalation mail"]) if "escalation mail" in lookup else pd.DataFrame()
    reason = pd.DataFrame()
    for sh in xls.sheet_names:
        if sh.lower().strip() in [CURRENT_SHEET.lower(), HISTORY_SHEET.lower(), "escalation whatsapp", "escalation mail"]:
            continue
        t = pd.read_excel(xls, sh)
        names = {str(c).lower().strip() for c in t.columns}
        if names.intersection({"patient id", "patientid", "identifier", "patient identifier"}) and names.intersection({"primary reason", "primary reason for non-renewal", "reason", "renewal reason"}):
            reason = t
            break
except Exception as e:
    st.exception(e)
    st.stop()

current, history = clean_df(current), clean_df(history)
for df in [current, history]:
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

escalations = pd.concat([prepare_escalation(whats, "WhatsApp"), prepare_escalation(mail, "Mail")], ignore_index=True)
reasons = prepare_reason_data(reason)
past_counts_map, past_dates_map = build_past_renewal_maps(history)
cc, devices, vitals = build_components(current)
hc, h_devices, h_vitals = build_components(history, True)

try:
    model = train_logistic(history, hc)
except Exception as e:
    st.error("Logistic model training failed")
    st.exception(e)
    st.stop()

mode_col, _ = st.columns([2, 4])
score_view = mode_col.selectbox(
    "⚖️ Manual vs Logistic View",
    ["Manual Only", "Logistic Only", "Combined (50/50)"],
    index=2,
)

_, _, _, h_manual = compute_manual_score(history, hc, h_devices, h_vitals)
h_logistic = predict(history, hc, model).clip(0, 100)
h_combined = (h_manual * MANUAL_FINAL_WEIGHT + h_logistic * LOGISTIC_FINAL_WEIGHT).clip(0, 100)
h_active_score = h_manual if score_view == "Manual Only" else h_logistic if score_view == "Logistic Only" else h_combined

history_outcome = renewal_outcome(history)
history_known_mask = history_outcome.isin([0, 1])
prediction_actual = history.loc[history_known_mask].copy().reset_index(drop=True)
if not prediction_actual.empty:
    active_hist_s = h_active_score.loc[history_known_mask].reset_index(drop=True)
    prediction_actual["Manual Score"] = h_manual.loc[history_known_mask].reset_index(drop=True).round(1)
    prediction_actual["Logistic Score"] = h_logistic.loc[history_known_mask].reset_index(drop=True).round(1)
    prediction_actual["Predicted Score"] = active_hist_s.clip(0, 100).round(1)
    prediction_actual["Predicted Probability"] = possibility(prediction_actual["Predicted Score"])
    prediction_actual["Predicted Outcome"] = np.where(prediction_actual["Predicted Score"] >= LOW_THRESHOLD, "RENEWED", "NOT RENEWED")
    prediction_actual["Actual Outcome"] = np.where(history_outcome.loc[history_known_mask].reset_index(drop=True).eq(1), "RENEWED", "NOT RENEWED")
    prediction_actual["Prediction Result"] = np.where(prediction_actual["Predicted Outcome"].eq(prediction_actual["Actual Outcome"]), "CORRECT", "MISS")
    m_col, m_src = extract_month_year_df(prediction_actual)
    prediction_actual["Month"] = m_col
    prediction_actual["Month Source"] = m_src

base, cp, dp, manual = compute_manual_score(current, cc, devices, vitals)
logistic = predict(current, cc, model).clip(0, 100)
combined = (manual * MANUAL_FINAL_WEIGHT + logistic * LOGISTIC_FINAL_WEIGHT).clip(0, 100)
active_score = manual if score_view == "Manual Only" else logistic if score_view == "Logistic Only" else combined

scored = current.copy()
for f in FACTORS:
    scored[f"{f} Component Score"] = cc[f].round(1)
scored["Manual Base Score Before Penalty"] = base.round(1)
scored["Call Gap Penalty"] = cp
scored["Device Penalty"] = dp
scored["Manual Renewal Score"] = manual.round(1)
scored["Manual Possibility"] = possibility(manual)
scored["Logistic Model Score"] = logistic.round(1)
scored["Logistic Possibility"] = possibility(logistic)
scored["Logistic Prediction"] = logistic_label(logistic)
scored["Combined Renewal Score"] = combined.round(1)
scored["Final Renewal Score"] = active_score.round(1)
scored["Final Renewal Possibility"] = possibility(active_score)
assigned_callers, assigned_roles = assign_callers_50_50(scored)
scored["Caller"] = assigned_callers
scored["Caller Role"] = assigned_roles
scored["_Patient_Key"] = normalize_identifier(scored.get("Identifier", pd.Series("", index=scored.index)))
scored["Past Renewals Count"] = scored["_Patient_Key"].map(lambda k: int(past_counts_map.get(k, 0))).astype(int)
scored["Past Renewal Dates"] = scored["_Patient_Key"].map(lambda k: str(past_dates_map.get(k, "") or "")).astype(str)
scored["Past Renewal Details"] = scored.apply(format_past_renewal_details, axis=1)
scored["Days Since Plan End"] = compute_days_since_plan_end(scored, TODAY)
scored["Positive Highlights"] = scored.apply(positive_highlights, axis=1)
scored["Risk Factors"] = scored.apply(risk_factors, axis=1)
scored["Suggested Renewal Pitch"] = scored.apply(suggested_pitch, axis=1)
scored = scored.merge(reasons, on="_Patient_Key", how="left")
scored["Reason"] = scored["Reason"].fillna("").astype(str).str.strip()

sys = first_numeric(scored, ["System Renewal Calls Completed", "Renewal Calls Completed"])
statuses = [c for c in ["Renewal Call 1 Status", "Renewal Call 2 Status", "Renewal Call 3 Status"] if c in scored.columns]
fallback = sum(scored[c].fillna("").astype(str).str.upper().eq("COMPLETED").astype(int) for c in statuses) if statuses else pd.Series(0, index=scored.index)
scored["Renewal Calls Completed Count"] = sys.fillna(fallback).fillna(0).astype(int)

is_renewed = scored["Renewal Status"].fillna("").astype(str).str.upper().eq("RENEWED") if "Renewal Status" in scored.columns else pd.Series(False, index=scored.index)
current_renewed_df = build_current_month_renewed_from_history(history, scored[is_renewed].copy(), TODAY)
eligible = scored[~is_renewed].copy()
received = eligible[eligible["Reason"].ne("")].copy()
call_list = eligible[eligible["Reason"].eq("")].copy()
call_list["Reason Status"] = np.where(call_list["Renewal Calls Completed Count"] >= 3, "REASON PENDING", "")
pending = call_list[call_list["Renewal Calls Completed Count"] >= 3].copy()

keys = set(escalations["_Patient_Key"].dropna().astype(str))
call_list["Escalation Status"] = np.where(call_list["_Patient_Key"].isin(keys), "Escalation", "No Escalation")
pending["Escalation Status"] = np.where(pending["_Patient_Key"].isin(keys), "Escalation", "No Escalation")

st.markdown("### 🔎 Call List Filters")
filtered = call_list.copy()
boxes = st.columns(6)
for box, (col, label) in zip(
    boxes[:5],
    [
        ("Source", "📌 Source"),
        ("Escalation Status", "🚨 Escalation"),
        ("Manual Possibility", "Manual Level"),
        ("Logistic Possibility", "Logistic Level"),
        ("Final Renewal Possibility", "Active/Final Level"),
    ],
):
    opts = sorted(filtered[col].dropna().astype(str).unique()) if col in filtered.columns else []
    sel = box.multiselect(label, opts)
    if sel:
        filtered = filtered[filtered[col].astype(str).isin(sel)]
q = boxes[5].text_input("Identifier / Name").lower().strip()
if q:
    filtered = filtered[
        filtered.get("Identifier", "").astype(str).str.lower().str.contains(q, regex=False)
        | filtered.get("Patient Name", "").astype(str).str.lower().str.contains(q, regex=False)
    ]

hc_lcm_cols = st.columns(3)
sel_hc = hc_lcm_cols[0].multiselect(
    "🩺 HC Name Filter",
    sorted(call_list["HC Name"].dropna().astype(str).str.strip().replace("", np.nan).dropna().unique()) if "HC Name" in call_list.columns else [],
)
sel_lcm = hc_lcm_cols[1].multiselect(
    "📋 LCM Name Filter",
    sorted(call_list["LCM Name"].dropna().astype(str).str.strip().replace("", np.nan).dropna().unique()) if "LCM Name" in call_list.columns else [],
)
sel_caller = hc_lcm_cols[2].multiselect(
    "📞 Caller Filter",
    sorted(call_list["Caller"].dropna().astype(str).str.strip().replace("", np.nan).dropna().unique()) if "Caller" in call_list.columns else [],
)
if sel_hc and "HC Name" in filtered.columns:
    filtered = filtered[filtered["HC Name"].fillna("").astype(str).str.strip().isin(sel_hc)]
if sel_lcm and "LCM Name" in filtered.columns:
    filtered = filtered[filtered["LCM Name"].fillna("").astype(str).str.strip().isin(sel_lcm)]
if sel_caller and "Caller" in filtered.columns:
    filtered = filtered[filtered["Caller"].fillna("").astype(str).str.strip().isin(sel_caller)]

# Call / overdue bucket filter (for selected HC/LCM/Caller)
call_cnt_base = pd.to_numeric(filtered.get("Renewal Calls Completed Count", 0), errors="coerce").fillna(0)
reason_txt_base = filtered.get("Reason", pd.Series("", index=filtered.index)).fillna("").astype(str).str.strip()
days_past_base = pd.to_numeric(filtered.get("Days Since Plan End", np.nan), errors="coerce")

bucket_masks = {
    "0 Renewal Calls": call_cnt_base.eq(0),
    "1 Renewal Call": call_cnt_base.eq(1),
    "2 Renewal Calls": call_cnt_base.eq(2),
    "3 Renewal Calls": call_cnt_base.eq(3),
    "3+ Calls - Reason Pending": call_cnt_base.ge(3) & reason_txt_base.eq(""),
    "Plan End +7d (0 Calls)": days_past_base.ge(7) & call_cnt_base.eq(0),
    "Plan End +15d (< 2 Calls)": days_past_base.ge(15) & call_cnt_base.lt(2),
    "Plan End +30d (< 3 Calls)": days_past_base.ge(30) & call_cnt_base.lt(3),
}

sel_buckets = st.multiselect(
    "📞 Call / Overdue Filter (0, 1, 2, 3 Calls, Reason Pending, +7d/+15d/+30d)",
    list(bucket_masks.keys()),
)
if sel_buckets:
    combined_mask = pd.Series(False, index=filtered.index)
    for b in sel_buckets:
        combined_mask = combined_mask | bucket_masks[b]
    filtered = filtered[combined_mask].copy()

# Call summary metrics (unique IDs based on active filters)
call_cnt_col = pd.to_numeric(filtered.get("Renewal Calls Completed Count", 0), errors="coerce").fillna(0)
reason_txt_col = filtered.get("Reason", pd.Series("", index=filtered.index)).fillna("").astype(str).str.strip()

m = st.columns(6)
m[0].metric("Call List", count_unique_ids(filtered))
m[1].metric("0 Renewal Calls", count_unique_ids(filtered[call_cnt_col.eq(0)]))
m[2].metric("1 Renewal Call", count_unique_ids(filtered[call_cnt_col.eq(1)]))
m[3].metric("2 Renewal Calls", count_unique_ids(filtered[call_cnt_col.eq(2)]))
m[4].metric("3 Renewal Calls", count_unique_ids(filtered[call_cnt_col.eq(3)]))
m[5].metric("3 Calls - Reason Pending", count_unique_ids(filtered[call_cnt_col.ge(3) & reason_txt_col.eq("")]))

# Overdue plan-end call-gap counts below metrics row
days_past_end = pd.to_numeric(filtered.get("Days Since Plan End", np.nan), errors="coerce")
overdue_7d_0 = filtered[days_past_end.ge(7) & call_cnt_col.eq(0)]
overdue_15d_lt2 = filtered[days_past_end.ge(15) & call_cnt_col.lt(2)]
overdue_30d_lt3 = filtered[days_past_end.ge(30) & call_cnt_col.lt(3)]

o_cols = st.columns(3)
o_cols[0].metric("Plan End +7d (0 Calls)", count_unique_ids(overdue_7d_0))
o_cols[1].metric("Plan End +15d (< 2 Calls)", count_unique_ids(overdue_15d_lt2))
o_cols[2].metric("Plan End +30d (< 3 Calls)", count_unique_ids(overdue_30d_lt3))

t1, t2, t3, t4, t5, t6, t7 = st.tabs([
    "📞 Renewal Call List", "⏳ Reason Pending", "👤 Patient Drill-down",
    "🧠 Logistic Model", "🎯 Prediction vs Actual", "📊 Component Scores", "✉️ Email Report"
])

with t1:
    call_display_df = filtered.sort_values("Final Renewal Score", ascending=False).copy()
    if "Past Renewal Details" in call_display_df.columns:
        preferred_front = [
            c for c in [
                "Identifier", "Patient Name", "Email", "Caller", "Caller Role",
                "Past Renewal Details", "Subscription Start Date", "Subscription End Date",
                "Days Remaining", "Source", "Current Plan Name", "Current Plan Duration",
                "Current Plan Price", "Current Plan Status", "Current Plan Pause Count",
            ] if c in call_display_df.columns
        ]
        rest_cols = [c for c in call_display_df.columns if c not in preferred_front]
        call_display_df = call_display_df[preferred_front + rest_cols]
    st.dataframe(call_display_df, use_container_width=True, hide_index=True, height=620)
    st.download_button(
        "Download CSV",
        call_display_df.drop(columns=["_Patient_Key"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
        "renewal_call_list.csv",
    )

with t2:
    st.metric("Reason Pending", len(pending))
    if DEFAULT_REASON_FORM_URL:
        st.markdown(f"[📝 Open Reason Form]({DEFAULT_REASON_FORM_URL})")
    st.dataframe(pending, use_container_width=True, hide_index=True)

with t3:
    mode = st.radio("🚨 Escalation Filter", ["All Patients", "Escalation Patients", "No Escalation Patients"], horizontal=True)
    d = filtered.copy()
    if mode == "Escalation Patients":
        d = d[d["Escalation Status"].eq("Escalation")]
    if mode == "No Escalation Patients":
        d = d[d["Escalation Status"].eq("No Escalation")]
    if d.empty:
        st.info("No patient found")
    else:
        choices = d.apply(
            lambda r: f"{r.get('Identifier','')} | {r.get('Patient Name','')} | {r.get('Escalation Status','')} | Past Renewals: {int(round(num(r, 'Past Renewals Count', 0)))}x",
            axis=1,
        ).tolist()
        choice = st.selectbox("Select patient", choices)
        row = d.iloc[choices.index(choice)]

        a, b, c, e, f, g = st.columns(6)
        a.metric("Manual", f"{num(row, 'Manual Renewal Score', 0):.1f} ({row.get('Manual Possibility', '')})")
        b.metric("Logistic", f"{num(row, 'Logistic Model Score', 0):.1f} ({row.get('Logistic Possibility', '')})")
        c.metric("Final", f"{num(row, 'Final Renewal Score', 0):.1f} ({row.get('Final Renewal Possibility', '')})")
        e.metric("Caller", row.get("Caller", ""))
        f.metric("Escalation", row.get("Escalation Status"))
        g.metric("Past Renewals", f"{int(round(num(row, 'Past Renewals Count', 0)))}x")

        st.markdown("### 📞 Renewal Call Talking Points")
        st.markdown(f"**Positive Highlights:** {row.get('Positive Highlights','')}")
        st.markdown(f"**Risk Factors:** {row.get('Risk Factors','')}")
        st.info(f"💬 **Suggested Renewal Pitch:** {row.get('Suggested Renewal Pitch','')}")

        ns_notes = not_suggested_simple(row)
        if ns_notes:
            st.markdown(
                f"<div style='color:#c62828;font-weight:600;margin-top:-6px;margin-bottom:10px'>"
                f"Not Suggested: {', '.join(ns_notes)}"
                f"</div>",
                unsafe_allow_html=True,
            )

        plan_label = str(row.get("Current Plan Name", "") or "").strip()
        ctx_left, ctx_right = st.columns([3, 2])
        with ctx_left:
            st.markdown("### 📋 Patient context")
        with ctx_right:
            if plan_label:
                st.markdown(
                    f"<div style='text-align:right;padding-top:14px;font-weight:600;color:#1f2937'>"
                    f"Plan Name: {plan_label}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        detail_sections = {
            "📅 Plan & Renewal": [
                "Source", "Email", "Caller", "Caller Role", "HC Name", "LCM Name",
                "Past Renewals Count", "Past Renewal Dates", "Past Renewal Details",
                "Current Plan Name", "Current Plan Duration",
                "Subscription Start Date", "Subscription End Date", "Days Remaining",
                "Days to / Since Plan Expiry", "Days Since Plan End", "Renewal Status", "Actual Renewal Date",
                "Renewal Invoice Date", "Next Plan Name", "Next Plan Start Date", "Next Plan End Date",
                "System Renewal Calls Scheduled", "System Renewal Calls Completed",
                "System Renewal Calls Remaining", "System Renewal Follow Up Status",
                "Renewal Call 1 Date", "Renewal Call 1 Status", "Renewal Call 1 Subject", "Renewal Call 1 Role",
                "Renewal Call 2 Date", "Renewal Call 2 Status", "Renewal Call 2 Subject", "Renewal Call 2 Role",
                "Renewal Call 3 Date", "Renewal Call 3 Status", "Renewal Call 3 Subject", "Renewal Call 3 Role",
                "Last Renewal Call Date", "Last Completed Renewal Call Date",
            ],
            "📞 Service Calls": [
                "Last Completed Call Date", "Days Since Last Completed Call",
                "LCM Calls Scheduled", "LCM Calls Completed", "LCM Completion %",
                "HC Calls Scheduled", "HC Calls Completed", "HC Completion %",
                "CT Calls Scheduled", "CT Calls Completed", "CT Completion %", "CT Physio Name",
                "Psychotherapist Sessions Scheduled", "Psychotherapist Sessions Completed",
                "Psychotherapist Completion %", "Psychotherapist Engagement",
            ],
            "⚖️ Weight Details": [
                "Initial Active Weight (kg)", "Initial Active Weight Date", "Initial Active Weight Status",
                "Latest Active Weight (kg)", "Latest Active Weight Date", "Latest Active Weight Status",
                "Total Active Weight Readings - Subscription", "Weight Reduction (kg)",
                "Weight Change %", "Weight Trend",
            ],
            "🩺 SBP Details": [
                "Initial SBP", "Initial SBP Date", "Initial SBP Status",
                "Current SBP", "Current SBP Date", "Current SBP Status",
                "SBP Reduction from Initial", "SBP Change %", "SBP Trend",
            ],
            "🧪 LDL Details": [
                "Initial LDL", "Initial LDL Date", "Current LDL", "Current LDL Date",
                "LDL Reduction from Initial", "LDL Change %", "LDL Trend",
            ],
            "🩸 HbA1c Details": [
                "Initial HbA1c", "Initial HbA1c Date", "Current HbA1c", "Current HbA1c Date",
                "HbA1c Reduction from Initial", "HbA1c Change %", "HbA1c Trend",
            ],
            "📟 Devices & Vitals": [
                "Active Device Count", "Active Devices", "BP Monitor Available", "Weight Scale Available",
                "Glucometer Available", "Oximeter Available", "BP Readings - Last 30 Days",
                "Weight Readings - Last 30 Days", "Glucose Readings - Last 30 Days",
                "SpO2 Readings - Last 30 Days", "Heart Rate Readings - Last 30 Days",
                "Total Relevant Vitals - Last 30 Days", "Last Vital Date", "Days Since Last Vital",
                "Vital Devices Available", "Devices With Recent Vitals", "Device Vital Coverage %",
                "Vital Engagement Status",
            ],
            "⭐ NPS & Feedback": [
                "Latest NPS Score", "Latest NPS Category", "Latest NPS Date",
                "Latest NPS Comments", "Latest NPS Data Source", "Average NPS Score",
                "Total NPS Responses", "Promoter Responses", "Passive Responses", "Detractor Responses",
                "Overall Service Feedback", "Health Coach Feedback", "LCM Feedback",
                "Cardio Therapy Feedback", "Meditation Feedback", "Monitoring Devices Feedback",
                "Lyfe App Feedback", "Alert Management Feedback",
            ],
        }
        for section_name, section_fields in detail_sections.items():
            visible_fields = [field for field in section_fields if field in row.index]
            if visible_fields:
                with st.expander(section_name, expanded=(section_name == "📅 Plan & Renewal")):
                    sec_df = pd.DataFrame([
                        {"Field": field, "Value": "" if pd.isna(row[field]) else str(row[field])}
                        for field in visible_fields
                    ])
                    st.dataframe(sec_df, use_container_width=True, hide_index=True)

        p_key = row["_Patient_Key"]
        p_esc = escalations[escalations["_Patient_Key"] == p_key]
        if not p_esc.empty:
            st.markdown("### 🚨 Escalation Details")
            st.dataframe(p_esc.drop(columns=["_Patient_Key"], errors="ignore"), use_container_width=True, hide_index=True)

        if p_key and not history.empty and "Identifier" in history.columns:
            p_hist = history[normalize_identifier(history["Identifier"]).eq(p_key)]
            if not p_hist.empty:
                st.markdown(f"### 🕒 Past Renewal History ({HISTORY_SHEET}) — {len(p_hist)}x")
                st.dataframe(p_hist, use_container_width=True, hide_index=True)

with t4:
    st.subheader("🧠 Logistic Regression Model")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Training Rows", model["training_rows"])
    mc2.metric("Renewed Rows", model["renewed_rows"])
    mc3.metric("Not Renewed Rows", model["not_renewed_rows"])
    mc4.metric("Accuracy", f"{model['accuracy']:.1f}%")
    mc5.metric("ROC AUC", f"{model['auc']:.3f}")
    coef_df = pd.DataFrame({
        "Feature": MODEL_FEATURES,
        "Weight": model["coefficients"][1:],
        "Mean": model["means"],
        "SD": model["sds"],
    }).sort_values("Weight", ascending=False)
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

with t5:
    mode_tag = "Manual" if score_view == "Manual Only" else "Logistic" if score_view == "Logistic Only" else "Combined"
    st.subheader(f"🎯 Historical Prediction vs Actual ({mode_tag})")
    if prediction_actual.empty:
        st.info("No historical records with known Renewal Outcome found.")
    else:
        month_dt_map = {}
        for m_str in prediction_actual["Month"].dropna().unique():
            m_clean = str(m_str).strip()
            if m_clean:
                try:
                    month_dt_map[m_clean] = datetime.strptime(m_clean, "%b %Y")
                except ValueError:
                    month_dt_map[m_clean] = datetime.min
        available_months = sorted(month_dt_map.keys(), key=lambda x: month_dt_map[x], reverse=True)
        default_month_idx = 1 if "Nov 2026" in available_months else 0

        f_col1, f_col2, f_col3 = st.columns(3)
        selected_month = f_col1.selectbox("📅 Select Month & Year", ["All Months"] + available_months, index=default_month_idx)
        selected_level = f_col2.selectbox(f"📊 {mode_tag} Level", ["All", "HIGH", "MODERATE", "LOW"])
        selected_res = f_col3.selectbox("✅ Prediction Result", ["All", "CORRECT", "MISS"])

        pa_month_df = prediction_actual.copy()
        if selected_month != "All Months":
            pa_month_df = pa_month_df[pa_month_df["Month"].eq(selected_month)]

        total_actual_renewed = int(pa_month_df["Actual Outcome"].eq("RENEWED").sum())
        caught_renewed = int(
            pa_month_df["Predicted Outcome"].eq("RENEWED").mul(pa_month_df["Actual Outcome"].eq("RENEWED")).sum()
        )
        missed_renewed = int(
            pa_month_df["Predicted Outcome"].eq("NOT RENEWED").mul(pa_month_df["Actual Outcome"].eq("RENEWED")).sum()
        )
        catch_pct = (caught_renewed / total_actual_renewed * 100) if total_actual_renewed > 0 else 0.0
        miss_pct = (missed_renewed / total_actual_renewed * 100) if total_actual_renewed > 0 else 0.0

        def level_stats(df_sub):
            total_pred = len(df_sub)
            pred_ren = int(df_sub["Predicted Outcome"].eq("RENEWED").sum()) if total_pred > 0 else 0
            pred_not_ren = int(df_sub["Predicted Outcome"].eq("NOT RENEWED").sum()) if total_pred > 0 else 0
            pred_nr_act_r = int(
                df_sub["Predicted Outcome"].eq("NOT RENEWED").mul(df_sub["Actual Outcome"].eq("RENEWED")).sum()
            ) if total_pred > 0 else 0
            act_ren = int(df_sub["Actual Outcome"].eq("RENEWED").sum()) if total_pred > 0 else 0
            act_not_ren = int(df_sub["Actual Outcome"].eq("NOT RENEWED").sum()) if total_pred > 0 else 0
            share_of_renewers_pct = (act_ren / total_actual_renewed * 100) if total_actual_renewed > 0 else 0.0
            level_ren_pct = (act_ren / total_pred * 100) if total_pred > 0 else 0.0
            return total_pred, pred_ren, pred_not_ren, pred_nr_act_r, act_ren, act_not_ren, share_of_renewers_pct, level_ren_pct

        h_tot, h_pr, h_pnr, h_pnr_ar, h_ren, h_not, h_share, h_pct = level_stats(pa_month_df[pa_month_df["Predicted Probability"].eq("HIGH")])
        m_tot, m_pr, m_pnr, m_pnr_ar, m_ren, m_not, m_share, m_pct = level_stats(pa_month_df[pa_month_df["Predicted Probability"].eq("MODERATE")])
        l_tot, l_pr, l_pnr, l_pnr_ar, l_ren, l_not, l_share, l_pct = level_stats(pa_month_df[pa_month_df["Predicted Probability"].eq("LOW")])

        s0, s1, s2, s3, s4 = st.columns(5)
        s0.metric("Actually Renewed", total_actual_renewed, delta=f"out of {len(pa_month_df)} records")
        s1.metric("Caught Renewed %", f"{catch_pct:.1f}%", delta=f"{caught_renewed} / {total_actual_renewed} caught")
        s2.metric("Missed Renewed %", f"{miss_pct:.1f}%", delta=f"{missed_renewed} / {total_actual_renewed} not caught")
        s3.metric("High → Renewed", f"{h_ren} / {h_tot}", delta=f"{h_share:.1f}% of renewed")
        s4.metric("Medium (≥30%) → Renewed", f"{m_ren} / {m_tot}", delta=f"{m_share:.1f}% of renewed")

        summary_rows = [
            {
                f"{mode_tag} Level": "HIGH (≥75%)",
                "Total Predicted": h_tot,
                "Pred Renewed": h_pr,
                "Pred Not Renewed": h_pnr,
                "Pred Not Renewed → Actually Renewed": h_pnr_ar,
                "Actually Renewed": h_ren,
                "Actual Not Renewed": h_not,
                "% of All Renewers": round(h_share, 1),
                "Level Renewal %": round(h_pct, 1),
            },
            {
                f"{mode_tag} Level": "MEDIUM / MODERATE (30% to <75%)",
                "Total Predicted": m_tot,
                "Pred Renewed": m_pr,
                "Pred Not Renewed": m_pnr,
                "Pred Not Renewed → Actually Renewed": m_pnr_ar,
                "Actually Renewed": m_ren,
                "Actual Not Renewed": m_not,
                "% of All Renewers": round(m_share, 1),
                "Level Renewal %": round(m_pct, 1),
            },
            {
                f"{mode_tag} Level": "LOW (<30%)",
                "Total Predicted": l_tot,
                "Pred Renewed": l_pr,
                "Pred Not Renewed": l_pnr,
                "Pred Not Renewed → Actually Renewed": l_pnr_ar,
                "Actually Renewed": l_ren,
                "Actual Not Renewed": l_not,
                "% of All Renewers": round(l_share, 1),
                "Level Renewal %": round(l_pct, 1),
            },
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        pa_view = pa_month_df.copy()
        if selected_level != "All":
            pa_view = pa_view[pa_view["Predicted Probability"].eq(selected_level)]
        if selected_res != "All":
            pa_view = pa_view[pa_view["Prediction Result"].eq(selected_res)]

        pa_cols = [
            c for c in [
                "Month", "Month Source", "Identifier", "Patient Name",
                "Manual Score", "Logistic Score", "Predicted Score",
                "Predicted Probability", "Predicted Outcome", "Actual Outcome", "Prediction Result"
            ] if c in pa_view.columns
        ]
        st.dataframe(pa_view[pa_cols], use_container_width=True, hide_index=True)

with t6:
    st.subheader("📊 Component Scores")
    comp_cols = ["Identifier", "Patient Name"] + [f"{f} Component Score" for f in FACTORS] + [
        "Manual Base Score Before Penalty", "Call Gap Penalty", "Device Penalty",
        "Manual Renewal Score", "Logistic Model Score", "Combined Renewal Score", "Final Renewal Score"
    ]
    available_cols = [c for c in comp_cols if c in call_list.columns]
    st.dataframe(call_list[available_cols], use_container_width=True, hide_index=True)

with t7:
    st.subheader("✉️ Send Report Email")
    report_df = filtered
    report_pending_df = report_df[
        pd.to_numeric(report_df.get("Renewal Calls Completed Count", 0), errors="coerce").fillna(0).ge(3)
        & report_df.get("Reason", pd.Series("", index=report_df.index)).fillna("").astype(str).str.strip().eq("")
    ].copy() if not report_df.empty else pending.copy()

    with st.form("report_email_form"):
        api_key = st.text_input("SendGrid API Key", type="password", value=os.getenv("SENDGRID_API_KEY", ""))
        sender = st.text_input("Sender", value=DEFAULT_REPORT_SENDER)
        recipients = st.text_input("To", value=DEFAULT_REPORT_RECIPIENTS)
        cc = st.text_input("CC", value="")
        bcc = st.text_input("BCC", value=DEFAULT_REPORT_BCC)
        reason_form_url = st.text_input("Reason Form URL", value=DEFAULT_REASON_FORM_URL)
        subject = st.text_input("Subject", value=f"Lyfe Renewal Intelligence Report - {TODAY}")

        b1, b2 = st.columns([1, 1])
        preview_btn = b1.form_submit_button("📄 Generate Report (Preview)")
        send_btn = b2.form_submit_button("✉️ Send Email")

    if preview_btn:
        renewed_cnt = count_unique_ids(current_renewed_df)
        xl_data = renewal_report_excel(report_df, current_renewed_df, report_pending_df)
        html_txt = build_report_html(
            call_df=report_df,
            pending_df=report_pending_df,
            renewed_count=renewed_cnt,
            reason_form_url=reason_form_url,
        )
        attachment_name = f"Lyfe_Renewal_Report_{TODAY}.xlsx"

        st.session_state["email_preview"] = {
            "sender": sender.strip(),
            "to": recipients.strip(),
            "cc": cc.strip(),
            "bcc": bcc.strip(),
            "subject": subject.strip(),
            "html": html_txt,
            "xl_data": xl_data,
            "attachment_name": attachment_name,
        }

    if st.session_state.get("email_preview"):
        pv = st.session_state["email_preview"]
        st.markdown("### 👀 Email Preview")
        st.markdown(
            f"**From:** `{pv['sender']}`  \n"
            f"**To:** `{pv['to']}`  \n"
            f"**CC:** `{pv['cc'] or '—'}`  \n"
            f"**BCC:** `{pv['bcc'] or '—'}`  \n"
            f"**Subject:** {pv['subject']}  \n"
            f"**Attachment:** `{pv['attachment_name']}`"
        )
        st.download_button(
            "⬇️ Download Attached Excel (Preview)",
            data=pv["xl_data"],
            file_name=pv["attachment_name"],
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        components.html(pv["html"], height=680, scrolling=True)

    if send_btn:
        to_list = parse_email_list(recipients)
        cc_list = parse_email_list(cc)
        bcc_list = parse_email_list(bcc)
        renewed_cnt = count_unique_ids(current_renewed_df)
        if not api_key.strip():
            st.error("SendGrid API key missing.")
        elif not is_valid_email(sender):
            st.error("Invalid sender email.")
        elif not to_list:
            st.error("Invalid recipient email.")
        else:
            try:
                xl_data = renewal_report_excel(report_df, current_renewed_df, report_pending_df)
                html_txt = build_report_html(
                    call_df=report_df,
                    pending_df=report_pending_df,
                    renewed_count=renewed_cnt,
                    reason_form_url=reason_form_url,
                )
                msg = create_report_email(
                    sender=sender.strip(),
                    recipients=to_list,
                    cc_list=cc_list,
                    bcc_list=bcc_list,
                    subject=subject.strip(),
                    html_body=html_txt,
                    attachment_bytes=xl_data,
                    attachment_name=f"Lyfe_Renewal_Report_{TODAY}.xlsx",
                )
                all_to = list(dict.fromkeys(to_list + cc_list + bcc_list))
                with connect_sendgrid(api_key) as srv:
                    srv.sendmail(sender.strip(), all_to, msg.as_string())
                st.success(f"Email sent to {', '.join(to_list)}")
            except Exception as ex:
                st.error(f"Error sending email: {ex}")
