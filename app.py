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

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Lyfe Renewal Intelligence", page_icon="🩺", layout="wide")
st.title("🩺 Lyfe Renewal Intelligence")
st.caption("Daily Excel upload → Fixed manual score + Logistic Regression → Final renewal call list")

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


# ---------------- GitHub Storage Helpers (Latest Upload Visible to Everyone) ----------------

def get_github_config():
    secrets = st.secrets if hasattr(st, "secrets") else {}
    token = str(secrets.get("GITHUB_TOKEN") or os.getenv("GITHUB_TOKEN") or "").strip()
    repo = str(secrets.get("GITHUB_REPO") or os.getenv("GITHUB_REPO") or "").strip()
    file_path = str(secrets.get("GITHUB_FILE_PATH") or os.getenv("GITHUB_FILE_PATH") or "data/latest_patients_data.xlsx").strip().lstrip("/")
    branch = str(secrets.get("GITHUB_BRANCH") or os.getenv("GITHUB_BRANCH") or "main").strip()
    meta_path = str(
        os.path.splitext(file_path)[0] + "_meta.json"
    ).lstrip("/")
    return {
        "enabled": bool(token and repo and file_path),
        "token": token,
        "repo": repo,
        "file_path": file_path,
        "meta_path": meta_path,
        "branch": branch or "main",
    }


def _gh_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _gh_get_file(cfg, path):
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{path}"
    resp = requests.get(url, headers=_gh_headers(cfg["token"]), params={"ref": cfg["branch"]}, timeout=30)
    if resp.status_code == 404:
        return None, None
    resp.raise_for_status()
    payload = resp.json()
    raw_bytes = base64.b64decode(payload.get("content", ""))
    return raw_bytes, payload.get("sha")


def _gh_put_file(cfg, path, content_bytes, message, sha=None):
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{path}"
    body = {
        "message": message,
        "content": base64.b64encode(content_bytes).decode("ascii"),
        "branch": cfg["branch"],
    }
    if sha:
        body["sha"] = sha
    resp = requests.put(url, headers=_gh_headers(cfg["token"]), json=body, timeout=60)
    resp.raise_for_status()
    return resp.json()


def _gh_delete_file(cfg, path, sha, message):
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{path}"
    params = {"message": message, "sha": sha, "branch": cfg["branch"]}
    resp = requests.delete(url, headers=_gh_headers(cfg["token"]), params=params, timeout=30)
    if resp.status_code == 404:
        return
    resp.raise_for_status()


def load_latest_from_github(cfg):
    excel_bytes, _ = _gh_get_file(cfg, cfg["file_path"])
    if not excel_bytes:
        return None, None, None
    meta_bytes, _ = _gh_get_file(cfg, cfg["meta_path"])
    file_name = "uploaded_patients_data.xlsx"
    upload_date = date.today().isoformat()
    if meta_bytes:
        try:
            meta = json.loads(meta_bytes.decode("utf-8"))
            file_name = meta.get("original_name") or file_name
            upload_date = meta.get("upload_date") or upload_date
        except Exception:
            pass
    return excel_bytes, file_name, upload_date


def save_latest_to_github(cfg, file_bytes, original_name):
    _, existing_sha = _gh_get_file(cfg, cfg["file_path"])
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _gh_put_file(
        cfg,
        cfg["file_path"],
        file_bytes,
        message=f"Overwrite latest renewal upload ({original_name}) at {ts}",
        sha=existing_sha,
    )
    _, existing_meta_sha = _gh_get_file(cfg, cfg["meta_path"])
    meta_payload = json.dumps({
        "original_name": original_name,
        "upload_date": date.today().isoformat(),
        "uploaded_at": ts,
    }).encode("utf-8")
    _gh_put_file(
        cfg,
        cfg["meta_path"],
        meta_payload,
        message=f"Update upload metadata for {original_name}",
        sha=existing_meta_sha,
    )


def delete_latest_from_github(cfg):
    _, excel_sha = _gh_get_file(cfg, cfg["file_path"])
    if excel_sha:
        _gh_delete_file(cfg, cfg["file_path"], excel_sha, "Remove latest renewal upload")
    _, meta_sha = _gh_get_file(cfg, cfg["meta_path"])
    if meta_sha:
        _gh_delete_file(cfg, cfg["meta_path"], meta_sha, "Remove upload metadata")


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
    return pd.Series(np.select([s >= HIGH_THRESHOLD, s > MODERATE_THRESHOLD], ["HIGH", "MODERATE"], default="LOW"), index=s.index)


def logistic_label(s):
    return pd.Series(
        np.select(
            [s >= HIGH_THRESHOLD, s > MODERATE_THRESHOLD, s >= 30],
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
    """Unbiased 50-50% distribution between HC and LCM when both are available."""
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


def positive_highlights(row):
    parts = []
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
        if logistic > MODERATE_THRESHOLD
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
    if df.empty:
        return pd.DataFrame(columns=[f"{role_label} Name", "Unique IDs"])
    role_df = df[df.get("Caller Role", pd.Series("", index=df.index)).eq(role_label)].copy()
    if role_df.empty and name_col in df.columns:
        role_df = df[df[name_col].fillna("").astype(str).str.strip().ne("")].copy()
        caller_series = role_df[name_col].fillna("").astype(str).str.strip()
    else:
        caller_series = role_df["Caller"].fillna("").astype(str).str.strip()
    if role_df.empty:
        return pd.DataFrame(columns=[f"{role_label} Name", "Unique IDs"])
    id_series = normalize_identifier(role_df["Identifier"]) if "Identifier" in role_df.columns else pd.Series(role_df.index.astype(str), index=role_df.index)
    summary = (
        pd.DataFrame({"Caller": caller_series, "_ID": id_series})
        .assign(_ID=lambda x: np.where(x["_ID"].ne(""), x["_ID"], x.index.astype(str)))
        .groupby("Caller", as_index=False)["_ID"]
        .nunique()
        .rename(columns={"Caller": f"{role_label} Name", "_ID": "Unique IDs"})
        .sort_values(["Unique IDs", f"{role_label} Name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return summary


def _df_to_html_table(summary_df, col1_name):
    if summary_df.empty:
        return f"<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;width:100%'><tr><th align='left'>{col1_name}</th><th align='right'>ID Count</th></tr><tr><td colspan='2'>No records</td></tr></table>"
    rows_html = []
    for _, r in summary_df.iterrows():
        rows_html.append(f"<tr><td>{r[col1_name]}</td><td align='right'><b>{int(r['Unique IDs'])}</b></td></tr>")
    total_cnt = int(summary_df["Unique IDs"].sum())
    rows_html.append(f"<tr style='background:#f0f2f6'><td><b>Total</b></td><td align='right'><b>{total_cnt}</b></td></tr>")
    return (
        f"<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;width:100%'>"
        f"<tr style='background:#fafafa'><th align='left'>{col1_name}</th><th align='right'>ID Count</th></tr>"
        f"{''.join(rows_html)}</table>"
    )


def renewal_report_excel(call_df, current_renewed_df, pending_df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        call_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Calling List", index=False)
        current_renewed_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Current Month Renewed", index=False)
        pending_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Reason Pending", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_report_html(call_df, pending_df, renewed_count, reason_form_url=""):
    high = int(call_df.get("Final Renewal Possibility", pd.Series(dtype=str)).eq("HIGH").sum())
    moderate = int(call_df.get("Final Renewal Possibility", pd.Series(dtype=str)).eq("MODERATE").sum())
    low = int(call_df.get("Final Renewal Possibility", pd.Series(dtype=str)).eq("LOW").sum())
    escalation = int(call_df.get("Escalation Status", pd.Series(dtype=str)).eq("Escalation").sum())
    generated = datetime.now().strftime("%d-%b-%Y %I:%M %p")
    clean_url = str(reason_form_url or "").strip()
    form_block = (
        f"<p><b>Note:</b> For patients with 3 or more completed renewal calls and no recorded non-renewal reason, please <a href='{clean_url}' target='_blank'>kindly click here to fill reason form</a> so non-renewal tracking remains complete and accurate.</p>"
        if clean_url else ""
    )
    lcm_table = _df_to_html_table(_caller_count_table(call_df, "LCM", "LCM Name"), "LCM Name")
    hc_table = _df_to_html_table(_caller_count_table(call_df, "HC", "HC Name"), "HC Name")
    return f"""<html><body style='font-family:Arial;background:#f5f7fb;padding:20px'>
    <div style='background:white;padding:24px;border-radius:12px;max-width:900px;margin:auto'>
    <h2 style='color:#b4235a'>Lyfe Renewal Intelligence Report</h2><p>Generated: {generated}</p>
    <table cellpadding='10' cellspacing='5'><tr><td><b>{len(call_df)}</b><br>Calling List</td><td><b>{renewed_count}</b><br>Renewed</td><td><b>{high}</b><br>High</td><td><b>{moderate}</b><br>Moderate</td><td><b>{low}</b><br>Low</td><td><b>{escalation}</b><br>Escalation</td><td><b>{len(pending_df)}</b><br>Reason Pending</td></tr></table>
    <h4>LCM Caller Summary (Sorted by ID Count)</h4>
    {lcm_table}
    <h4>HC Caller Summary (Sorted by ID Count)</h4>
    {hc_table}
    <p><b>Action required:</b> {len(pending_df)} patient(s) have at least 3 completed renewal calls and no non-renewal reason.</p>
    {form_block}
    <p>The attached Excel contains Calling List, Current Month Renewed, and Reason Pending sheets.</p>
    <p>Regards,<br>Lyfe Renewal Intelligence</p></div></body></html>"""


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


TODAY = date.today().isoformat()
gh_cfg = get_github_config()

for k, v in {"uploaded_excel_bytes": None, "uploaded_excel_name": None, "uploaded_excel_date": None, "gh_checked": False}.items():
    if k not in st.session_state:
        st.session_state[k] = v

if gh_cfg["enabled"] and not st.session_state.gh_checked:
    try:
        gh_bytes, gh_name, gh_date = load_latest_from_github(gh_cfg)
        if gh_bytes:
            st.session_state.uploaded_excel_bytes = gh_bytes
            st.session_state.uploaded_excel_name = gh_name
            st.session_state.uploaded_excel_date = gh_date or TODAY
    except Exception as gh_err:
        st.warning(f"GitHub sync check warning: {gh_err}")
    st.session_state.gh_checked = True

if st.session_state.uploaded_excel_bytes is None:
    up = st.file_uploader("📂 Upload today's patients_data_2026 Excel", type=["xlsx"])
    if up is None:
        st.info(f"Required: {CURRENT_SHEET}, {HISTORY_SHEET}. Optional: Reasons, Escalation Whatsapp, Escalation Mail")
        st.stop()
    raw = up.getvalue()
    if gh_cfg["enabled"]:
        try:
            save_latest_to_github(gh_cfg, raw, up.name)
        except Exception as gh_save_err:
            st.error(f"Failed to save to GitHub: {gh_save_err}")
            st.stop()
    st.session_state.uploaded_excel_bytes = raw
    st.session_state.uploaded_excel_name = up.name
    st.session_state.uploaded_excel_date = TODAY
    st.session_state.gh_checked = True
    st.rerun()
else:
    a, b, c = st.columns([4, 2, 1])
    a.success(f"📂 {st.session_state.uploaded_excel_name}")
    b.info(f"Upload date: {st.session_state.uploaded_excel_date or TODAY}")
    if c.button("🗑️ Remove"):
        if gh_cfg["enabled"]:
            try:
                delete_latest_from_github(gh_cfg)
            except Exception as gh_del_err:
                st.error(f"Failed to remove from GitHub: {gh_del_err}")
                st.stop()
        st.session_state.uploaded_excel_bytes = None
        st.session_state.uploaded_excel_name = None
        st.session_state.uploaded_excel_date = None
        st.session_state.gh_checked = True
        st.rerun()

try:
    xls = pd.ExcelFile(io.BytesIO(st.session_state.uploaded_excel_bytes), engine="openpyxl")
    current = pd.read_excel(xls, CURRENT_SHEET)
    history = pd.read_excel(xls, HISTORY_SHEET)
    lookup = {x.lower().strip(): x for x in xls.sheet_names}
    whats = pd.read_excel(xls, lookup["escalation whatsapp"]) if "escalation whatsapp" in lookup else pd.DataFrame()
    mail = pd.read_excel(xls, lookup["escalation mail"]) if "escalation mail" in lookup else pd.DataFrame()
    reason = pd.DataFrame()
    for sh in xls.sheet_names:
        if sh.lower().strip() in [CURRENT_SHEET.lower(), HISTORY_SHEET.lower(), "escalation whatsapp", "escalation mail"]:
            continue
        t = pd.read_excel(
