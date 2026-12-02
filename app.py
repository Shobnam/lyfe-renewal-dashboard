import io
import json
import os
import smtplib
import tempfile
from datetime import date, datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, parseaddr

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Lyfe Renewal Intelligence", page_icon="🩺", layout="wide")
st.title("🩺 Lyfe Renewal Intelligence")
st.caption("Daily Excel upload → Manual score & Logistic Regression → Final renewal call list")

CURRENT_SHEET = "Current_Renewal_Patients"
HISTORY_SHEET = "Historical_Renewed_2026"
OUTCOME_COLUMN = "Renewal Outcome"
FACTORS = ["LCM", "HC", "CT", "Psychotherapist", "Device/Vitals", "Clinical", "NPS"]
MODEL_FEATURES = ["LCM Score", "HC Score", "CT Score", "Psychotherapist Score", "Device/Vitals Score", "Clinical Score", "NPS Score", "Days Since Last Completed Call", "Total Relevant Vitals - Last 30 Days", "LCM Calls Completed", "HC Calls Completed", "CT Calls Completed", "Psychotherapist Sessions Completed"]
MANUAL_WEIGHTS = {"LCM": 10, "HC": 10, "CT": 20, "Psychotherapist": 15, "Device/Vitals": 15, "Clinical": 20, "NPS": 10}
PENALTIES = {"Device Available But No Recent Vitals": 15, "Call Gap 31-60 Days": 2, "Call Gap 61-90 Days": 5, "Call Gap More Than 90 Days": 8, "No Completed Call": 10}
HIGH_THRESHOLD, MODERATE_THRESHOLD = 75, 60
LEARNING_RATE, TRAINING_ITERATIONS, REGULARIZATION = 0.025, 2200, 0.01
MANUAL_FINAL_WEIGHT, LOGISTIC_FINAL_WEIGHT = 0.50, 0.50
HIGH_VITALS_MIN = 10
SMTP_SERVER, SMTP_PORT = "smtp.sendgrid.net", 587
DEFAULT_REPORT_SENDER = "shobnambegum@lupindigitalhealth.com"
DEFAULT_REPORT_RECIPIENTS = "operationsteam@lupindigitalhealth.com"
DEFAULT_REPORT_BCC = "shobnambegum@lupindigitalhealth.com"
DEFAULT_REASON_FORM_URL = "https://forms.cloud.microsoft/Pages/ResponsePage.aspx?id=RHkqmy7ptk2euJiamGJvnSQaDfF4EXtJikgdnif6C3FUQkQyUlNIMU5RWjVJOFRNSUw2QzlBMTBSSC4u"
DATE_COLUMNS = ["Subscription Start Date", "Subscription End Date", "Actual Renewal Date", "Renewal Invoice Date", "Next Plan Start Date", "Next Plan End Date", "Renewal Call 1 Date", "Renewal Call 2 Date", "Renewal Call 3 Date", "Last Renewal Call Date", "Last Completed Renewal Call Date", "Last Completed Call Date", "Initial Active Weight Date", "Latest Active Weight Date", "Initial SBP Date", "Current SBP Date", "Initial LDL Date", "Current LDL Date", "Initial HbA1c Date", "Current HbA1c Date", "Latest NPS Date"]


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
    inferred = yes_series(df, "BP Monitor Available").astype(int) + yes_series(df, "Weight Scale Available").astype(int) + yes_series(df, "Glucometer Available").astype(int) + yes_series(df, "Oximeter Available").astype(int)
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


def weighted_score(components, weights):
    total = pd.Series(0.0, index=components.index)
    for factor, weight in weights.items():
        total += components[factor].fillna(0).clip(0, 100) / 100 * weight
    return total / sum(weights.values()) * 100


def model_features(df, c):
    cols = [
        c[x].fillna(0).clip(0, 100) for x in FACTORS
    ] + [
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
        "coefficients": beta,
        "means": mean,
        "sds": sd,
        "training_rows": len(y),
        "renewed_rows": r,
        "not_renewed_rows": n,
        "accuracy": accuracy,
        "auc": auc,
        "recall": recall,
        "precision": precision,
    }


def predict(df, c, m):
    x = model_features(df, c)
    return pd.Series(sigmoid(m["coefficients"][0] + ((x - m["means"]) / m["sds"]) @ m["coefficients"][1:]) * 100, index=df.index)


def compute_manual_series(df, comp):
    base = weighted_score(comp, MANUAL_WEIGHTS)
    gap = first_numeric(df, ["Days Since Last Completed Call", "Days Since Last Completed Call at Plan End"])
    if gap.isna().all() and "Last Completed Call Date" in df.columns:
        gap = (pd.Timestamp.today().normalize() - pd.to_datetime(df["Last Completed Call Date"], errors="coerce").dt.normalize()).dt.days
    gap = gap.clip(lower=0)
    cp = pd.Series(0.0, index=df.index)
    cp[gap.between(31, 60)] = PENALTIES["Call Gap 31-60 Days"]
    cp[gap.between(61, 90)] = PENALTIES["Call Gap 61-90 Days"]
    cp[gap > 90] = PENALTIES["Call Gap More Than 90 Days"]
    cp[gap.isna()] = PENALTIES["No Completed Call"]
    devices = first_numeric(df, ["Vital Devices Available", "Active Device Count"])
    inferred = yes_series(df, "BP Monitor Available").astype(int) + yes_series(df, "Weight Scale Available").astype(int) + yes_series(df, "Glucometer Available").astype(int) + yes_series(df, "Oximeter Available").astype(int)
    devices = devices.fillna(inferred.astype(float))
    vitals = first_numeric(df, ["Total Relevant Vitals - Last 30 Days", "Vital Readings - Last 30 Days of Plan"], 0).fillna(0)
    dp = ((devices > 0) & (vitals <= 0)).astype(float) * PENALTIES["Device Available But No Recent Vitals"]
    manual = (base - cp - dp).clip(0, 100)
    return base, cp, dp, manual


def possibility(s):
    return pd.Series(np.select([s >= HIGH_THRESHOLD, s > MODERATE_THRESHOLD], ["HIGH", "MODERATE"], default="LOW"), index=s.index)


def logistic_label(s):
    return pd.Series(np.select([s >= HIGH_THRESHOLD, s > MODERATE_THRESHOLD, s >= 30], ["HIGH RENEWAL CHANCE", "MODERATE RENEWAL CHANCE", "LOW RENEWAL CHANCE"], default="VERY LOW RENEWAL CHANCE"), index=s.index)


def num(row, col, default=np.nan):
    v = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
    return default if pd.isna(v) else v


def decide_caller(row):
    hc = str(row.get("HC Name", "") or "").strip()
    lcm = str(row.get("LCM Name", "") or "").strip()
    for n in [3, 2, 1]:
        status = str(row.get(f"Renewal Call {n} Status", "") or "").strip().upper()
        role = str(row.get(f"Renewal Call {n} Role", "") or "").strip().upper()
        if status == "COMPLETED":
            if role in ["COACH", "HC", "HEALTH COACH"] and hc:
                return hc
            if role == "LCM" and lcm:
                return lcm
    if num(row, "Total Relevant Vitals - Last 30 Days", 0) >= HIGH_VITALS_MIN and lcm:
        return lcm
    improvement_cols = [
        "Weight Reduction (kg)",
        "SBP Reduction from Initial",
        "LDL Reduction from Initial",
        "HbA1c Reduction from Initial",
    ]
    if any(num(row, col, 0) > 0 for col in improvement_cols) and hc:
        return hc
    return hc or lcm or "Unassigned"


def determine_caller_role(row):
    caller = str(row.get("Caller", "") or "").strip()
    hc = str(row.get("HC Name", "") or "").strip()
    lcm = str(row.get("LCM Name", "") or "").strip()
    if caller and hc and caller.casefold() == hc.casefold():
        return "HC"
    if caller and lcm and caller.casefold() == lcm.casefold():
        return "LCM"
    return "UNASSIGNED"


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


def not_suggested_notes(row):
    reasons = []
    score_val = num(row, "Final Renewal Score", 0)
    gap = num(row, "Days Since Last Completed Call")
    devices = num(row, "Vital Devices Available", num(row, "Active Device Count", 0))
    vitals = num(row, "Total Relevant Vitals - Last 30 Days", 0)
    esc = str(row.get("Escalation Status", "") or "").strip()
    if score_val <= MODERATE_THRESHOLD:
        reasons.append(f"Score {score_val:.1f} is ≤ {MODERATE_THRESHOLD}%")
    if pd.isna(gap):
        reasons.append("No completed call")
    elif gap > 90:
        reasons.append(f"Call gap {int(round(gap))} days")
    if devices > 0 and vitals == 0:
        reasons.append("No vitals on device")
    if esc == "Escalation":
        reasons.append("Active escalation")
    return "; ".join(reasons)


def suggested_pitch(row):
    name = str(row.get("Patient Name", "patient") or "patient").strip()
    plan = str(row.get("Current Plan Name", "current plan") or "current plan").strip()
    score_val = num(row, "Final Renewal Score", 0)
    guidance = (
        "Ask for renewal confirmation and next-plan preference."
        if score_val >= HIGH_THRESHOLD
        else "Reinforce achieved benefits and resolve objections."
        if score_val > MODERATE_THRESHOLD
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
        "Owner": ["Owner"],
        "Team": ["Team"],
        "Bucket": ["Bucket"],
        "Sub-Bucket": ["Sub-Bucket", "Sub Bucket"],
        "Issue Type": ["Issue Type"],
        "Type Of Issue": ["Type Of Issue"],
        "Findings": ["Findings", "Finding"],
        "Voice Details": ["Voice Details", "Voice Issue", "Voice", "Call Issue", "Call Details"],
        "Action Status": ["Action Status", "Action_Status", "Action"],
        "Ops Analysis": ["Ops Analysis", "Ops Analy", "Ops Analy:"],
        "Escalation Raised By": ["Escalation raised by", "Escalation Raised By"],
        "Status": ["Status"],
        "LCM": ["LCM"],
        "HC": ["HC"],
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
            if source == "Mail" and col_i is not None:
                x = x or col_i
            else:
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


def renewal_report_excel(call_df, pending_df, received_df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        call_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Renewal_Call_List", index=False)
        pending_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Reason_Pending", index=False)
        received_df.drop(columns=["_Patient_Key"], errors="ignore").to_excel(writer, sheet_name="Reason_Received", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_report_html(call_df, pending_df, received_df, renewed_count, reason_form_url=""):
    high = int(call_df.get("Final Renewal Possibility", pd.Series(dtype=str)).eq("HIGH").sum())
    moderate = int(call_df.get("Final Renewal Possibility", pd.Series(dtype=str)).eq("MODERATE").sum())
    low = int(call_df.get("Final Renewal Possibility", pd.Series(dtype=str)).eq("LOW").sum())
    escalation = int(call_df.get("Escalation Status", pd.Series(dtype=str)).eq("Escalation").sum())
    generated = datetime.now().strftime("%d-%b-%Y %I:%M %p")
    clean_url = str(reason_form_url or "").strip()
    form_block = (
        f"<p><b>Note:</b> For patients with 3 or more completed renewal calls and no recorded non-renewal reason, please <a href='{clean_url}' target='_blank'>kindly click here to fill reason form</a> so non-renewal tracking remains complete and accurate.</p>"
        if clean_url
        else ""
    )
    return f"""<html><body style='font-family:Arial;background:#f5f7fb;padding:20px'>
    <div style='background:white;padding:24px;border-radius:12px;max-width:900px;margin:auto'>
    <h2 style='color:#b4235a'>Lyfe Renewal Intelligence Report</h2><p>Generated: {generated}</p>
    <table cellpadding='10' cellspacing='5'><tr><td><b>{len(call_df)}</b><br>Calling List</td><td><b>{renewed_count}</b><br>Renewed</td><td><b>{high}</b><br>High</td><td><b>{moderate}</b><br>Moderate</td><td><b>{low}</b><br>Low</td><td><b>{escalation}</b><br>Escalation</td><td><b>{len(pending_df)}</b><br>Reason Pending</td></tr></table>
    <p><b>Action required:</b> {len(pending_df)} patient(s) have at least 3 completed renewal calls and no non-renewal reason.</p>
    {form_block}
    <p>The attached Excel contains Renewal Call List, Reason Pending, and Reason Received sheets.</p>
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
CACHE_DIR = os.path.join(tempfile.gettempdir(), "lyfe_renewal_intelligence_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_EXCEL_PATH = os.path.join(CACHE_DIR, "daily_patients_data.xlsx")
CACHE_META_PATH = os.path.join(CACHE_DIR, "daily_upload_meta.json")

for k, v in {"uploaded_excel_bytes": None, "uploaded_excel_name": None, "uploaded_excel_date": None}.items():
    if k not in st.session_state:
        st.session_state[k] = v


def load_daily_cache():
    if os.path.exists(CACHE_EXCEL_PATH) and os.path.exists(CACHE_META_PATH):
        try:
            with open(CACHE_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("date") == TODAY:
                with open(CACHE_EXCEL_PATH, "rb") as f:
                    data = f.read()
                if data:
                    return data, meta.get("name", "patients_data_2026.xlsx"), TODAY
        except Exception:
            pass
    return None, None, None


def save_daily_cache(file_bytes, file_name):
    with open(CACHE_EXCEL_PATH, "wb") as f:
        f.write(file_bytes)
    with open(CACHE_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"date": TODAY, "name": file_name}, f)


def clear_daily_cache():
    for path in (CACHE_EXCEL_PATH, CACHE_META_PATH):
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


cached_bytes, cached_name, cached_date = load_daily_cache()
if cached_bytes is not None and cached_date == TODAY:
    st.session_state.uploaded_excel_bytes = cached_bytes
    st.session_state.uploaded_excel_name = cached_name
    st.session_state.uploaded_excel_date = TODAY
elif st.session_state.uploaded_excel_bytes is not None and st.session_state.uploaded_excel_date != TODAY:
    clear_daily_cache()
    st.session_state.uploaded_excel_bytes = None
    st.session_state.uploaded_excel_name = None
    st.session_state.uploaded_excel_date = None

if st.session_state.uploaded_excel_bytes is None:
    up = st.file_uploader("📂 Upload today's patients_data_2026 Excel", type=["xlsx"])
    if up is None:
        st.info(f"Required: {CURRENT_SHEET}, {HISTORY_SHEET}. Optional: Reasons, Escalation Whatsapp, Escalation Mail")
        st.stop()
    raw = up.getvalue()
    save_daily_cache(raw, up.name)
    st.session_state.uploaded_excel_bytes = raw
    st.session_state.uploaded_excel_name = up.name
    st.session_state.uploaded_excel_date = TODAY
    st.rerun()
else:
    a, b, c = st.columns([4, 2, 1])
    a.success(f"📂 {st.session_state.uploaded_excel_name}")
    b.info(f"Upload date: {TODAY}")
    if c.button("🗑️ Remove"):
        clear_daily_cache()
        st.session_state.uploaded_excel_bytes = None
        st.session_state.uploaded_excel_name = None
        st.session_state.uploaded_excel_date = None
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
cc, devices, vitals = build_components(current)
hc, _, _ = build_components(history, True)

try:
    model = train_logistic(history, hc)
except Exception as e:
    st.error("Logistic model training failed")
    st.exception(e)
    st.stop()

mode_col, _ = st.columns([2, 4])
scoring_mode = mode_col.selectbox(
    "⚖️ Scoring Mode (Manual vs Logistic)",
    ["Manual Score Only (100%)", "Logistic Score Only (100%)", "Combined (50% Manual + 50% Logistic)"],
    index=0,
)

base, cp, dp, manual = compute_manual_series(current, cc)
logistic = predict(current, cc, model).clip(0, 100)
combined = (manual * MANUAL_FINAL_WEIGHT + logistic * LOGISTIC_FINAL_WEIGHT).clip(0, 100)

if scoring_mode == "Manual Score Only (100%)":
    active_score = manual
elif scoring_mode == "Logistic Score Only (100%)":
    active_score = logistic
else:
    active_score = combined

history_outcome = renewal_outcome(history)
history_known_mask = history_outcome.isin([0, 1])
prediction_actual = history.loc[history_known_mask].copy().reset_index(drop=True)
prediction_actual_components = hc.loc[history_known_mask].copy().reset_index(drop=True)
if not prediction_actual.empty:
    _, _, _, hist_manual = compute_manual_series(prediction_actual, prediction_actual_components)
    hist_logistic = predict(prediction_actual, prediction_actual_components, model).clip(0, 100)
    hist_combined = (hist_manual * MANUAL_FINAL_WEIGHT + hist_logistic * LOGISTIC_FINAL_WEIGHT).clip(0, 100)
    prediction_actual["Manual Score"] = hist_manual.round(1)
    prediction_actual["Logistic Score"] = hist_logistic.round(1)
    prediction_actual["Combined Score"] = hist_combined.round(1)

scored = current.copy()
for f in FACTORS:
    scored[f"{f} Component Score"] = cc[f].round(1)
scored["Manual Base Score Before Penalty"] = base.round(1)
scored["Call Gap Penalty"] = cp
scored["Device Penalty"] = dp
scored["Manual Renewal Score"] = manual.round(1)
scored["Manual Possibility"] = possibility(manual)
scored["Logistic Model Score"] = logistic.round(1)
scored["Logistic Prediction"] = logistic_label(logistic)
scored["Combined Renewal Score"] = combined.round(1)
scored["Final Renewal Score"] = active_score.round(1)
scored["Final Renewal Possibility"] = possibility(active_score)
scored["Scoring Basis"] = scoring_mode
scored["Caller"] = scored.apply(decide_caller, axis=1)
scored["Caller Role"] = scored.apply(determine_caller_role, axis=1)
scored["Positive Highlights"] = scored.apply(positive_highlights, axis=1)
scored["Risk Factors"] = scored.apply(risk_factors, axis=1)
scored["Suggested Renewal Pitch"] = scored.apply(suggested_pitch, axis=1)
scored["_Patient_Key"] = normalize_identifier(scored.get("Identifier", pd.Series("", index=scored.index)))
scored = scored.merge(reasons, on="_Patient_Key", how="left")
scored["Reason"] = scored["Reason"].fillna("").astype(str).str.strip()

sys = first_numeric(scored, ["System Renewal Calls Completed", "Renewal Calls Completed"])
statuses = [c for c in ["Renewal Call 1 Status", "Renewal Call 2 Status", "Renewal Call 3 Status"] if c in scored.columns]
fallback = sum(scored[c].fillna("").astype(str).str.upper().eq("COMPLETED").astype(int) for c in statuses) if statuses else pd.Series(0, index=scored.index)
scored["Renewal Calls Completed Count"] = sys.fillna(fallback).fillna(0).astype(int)

notrenewed = scored["Renewal Status"].fillna("").astype(str).str.upper().ne("RENEWED") if "Renewal Status" in scored.columns else pd.Series(True, index=scored.index)
eligible = scored[notrenewed].copy()
received = eligible[eligible["Reason"].ne("")].copy()
call_list = eligible[eligible["Reason"].eq("")].copy()
call_list["Reason Status"] = np.where(call_list["Renewal Calls Completed Count"] >= 3, "REASON PENDING", "")
pending = call_list[call_list["Renewal Calls Completed Count"] >= 3].copy()

keys = set(escalations["_Patient_Key"].dropna().astype(str))
call_list["Escalation Status"] = np.where(call_list["_Patient_Key"].isin(keys), "Escalation", "No Escalation")
pending["Escalation Status"] = np.where(pending["_Patient_Key"].isin(keys), "Escalation", "No Escalation")
call_list["Not Suggested Notes"] = call_list.apply(not_suggested_notes, axis=1)

st.markdown("### 🔎 Call List Filters")
filtered = call_list.copy()
boxes = st.columns(7)
for box, (col, label) in zip(boxes[:6], [("Source", "📌 Source"), ("Escalation Status", "🚨 Escalation"), ("Caller", "📞 Caller"), ("HC Name", "HC"), ("LCM Name", "LCM"), ("Final Renewal Possibility", "Possibility")]):
    opts = sorted(filtered[col].dropna().astype(str).unique()) if col in filtered.columns else []
    sel = box.multiselect(label, opts)
    if sel:
        filtered = filtered[filtered[col].astype(str).isin(sel)]
q = boxes[6].text_input("Identifier / Name").lower().strip()
if q:
    filtered = filtered[filtered.get("Identifier", "").astype(str).str.lower().str.contains(q, regex=False) | filtered.get("Patient Name", "").astype(str).str.lower().str.contains(q, regex=False)]

m = st.columns(6)
m[0].metric("Call List", len(filtered))
m[1].metric("High (≥75%)", int(filtered["Final Renewal Possibility"].eq("HIGH").sum()))
m[2].metric("Moderate (>60%)", int(filtered["Final Renewal Possibility"].eq("MODERATE").sum()))
m[3].metric("Low (≤60%)", int(filtered["Final Renewal Possibility"].eq("LOW").sum()))
m[4].metric("Escalation", int(filtered["Escalation Status"].eq("Escalation").sum()))
m[5].metric("No Escalation", int(filtered["Escalation Status"].eq("No Escalation").sum()))

t1, t2, t3, t4, t5, t6, t7 = st.tabs(["📞 Renewal Call List", "⏳ Reason Pending", "👤 Patient Drill-down", "🧠 Logistic Model", "🎯 Prediction vs Actual", "📊 Component Scores", "✉️ Email Report"])

with t1:
    st.dataframe(filtered.sort_values("Final Renewal Score", ascending=False), use_container_width=True, hide_index=True, height=620)
    st.download_button(
        "⬇️ Download Filtered Call List (CSV)",
        data=filtered.drop(columns=["_Patient_Key"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name=f"renewal_call_list_{TODAY}.csv",
        mime="text/csv",
    )

with t2:
    st.subheader("⏳ Patients with 3+ Completed Renewal Calls & No Recorded Reason")
    st.dataframe(pending.drop(columns=["_Patient_Key"], errors="ignore"), use_container_width=True, hide_index=True)
    if not received.empty:
        with st.expander(f"✅ Reason Already Received ({len(received)})"):
            st.dataframe(received.drop(columns=["_Patient_Key"], errors="ignore"), use_container_width=True, hide_index=True)

with t3:
    st.subheader("👤 Patient Drill-Down")
    drill_df = filtered.sort_values("Final Renewal Score", ascending=False).reset_index(drop=True)
    if not drill_df.empty:
        options = drill_df.apply(lambda r: f"{r.get('Identifier', '')} - {r.get('Patient Name', '')}", axis=1).tolist()
        selected = st.selectbox("Select Patient", options)
        idx = options.index(selected)
        p_row = drill_df.iloc[idx]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final Score", f"{p_row['Final Renewal Score']:.1f}", p_row["Final Renewal Possibility"])
        c2.metric("Manual Score", f"{p_row['Manual Renewal Score']:.1f}", p_row["Manual Possibility"])
        c3.metric("Logistic Score", f"{p_row['Logistic Model Score']:.1f}", p_row["Logistic Prediction"])
        c4.metric("Assigned Caller", f"{p_row['Caller']} ({p_row['Caller Role']})")

        st.info(f"**Suggested Pitch:** {p_row['Suggested Renewal Pitch']}")
        if p_row.get("Not Suggested Notes"):
            st.markdown(f"<div style='color:#c62828;font-weight:600;margin-bottom:8px'>Not Suggested: {p_row['Not Suggested Notes']}</div>", unsafe_allow_html=True)
        st.success(f"**Positive Highlights:** {p_row['Positive Highlights']}")
        st.warning(f"**Risk Factors:** {p_row['Risk Factors']}")

        st.markdown("### 🩺 Clinical, Vitals, Calls & NPS Details")
        grid_fields = [
            ("Weight Reduction (kg)", "Weight Reduction"),
            ("Weight Trend", "Weight Trend"),
            ("SBP Reduction from Initial", "SBP Reduction"),
            ("SBP Trend", "SBP Trend"),
            ("LDL Reduction from Initial", "LDL Reduction"),
            ("LDL Trend", "LDL Trend"),
            ("HbA1c Reduction from Initial", "HbA1c Reduction"),
            ("HbA1c Trend", "HbA1c Trend"),
            ("Latest NPS Score", "Latest NPS"),
            ("Total Relevant Vitals - Last 30 Days", "Vitals (30d)"),
            ("Days Since Last Completed Call", "Call Gap (Days)"),
            ("Renewal Calls Completed Count", "Completed Calls"),
        ]
        for row_start in range(0, len(grid_fields), 6):
            row_items = grid_fields[row_start:row_start + 6]
            g_cols = st.columns(6)
            for i in range(6):
                if i < len(row_items):
                    col_k, col_label = row_items[i]
                    raw_v = p_row.get(col_k, "")
                    if pd.isna(raw_v) or str(raw_v).strip() == "":
                        txt_v = "—"
                    elif isinstance(raw_v, (int, float, np.number)):
                        f_v = float(raw_v)
                        txt_v = str(int(f_v)) if f_v.is_integer() else f"{f_v:.1f}"
                    else:
                        txt_v = str(raw_v).strip()
                    g_cols[i].markdown(
                        f"<div style='padding:4px 0'>"
                        f"<div style='font-size:12px;color:#555'>{col_label}</div>"
                        f"<div style='font-size:28px;font-weight:400;color:#222;white-space:nowrap;overflow:hidden;text-overflow:ellipsis'>{txt_v}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        p_key = p_row["_Patient_Key"]
        p_esc = escalations[escalations["_Patient_Key"] == p_key]
        if not p_esc.empty:
            st.error("🚨 Escalation History Found")
            st.dataframe(p_esc.drop(columns=["_Patient_Key"], errors="ignore"), use_container_width=True, hide_index=True)
        else:
            st.markdown("<div style='color:#777;font-size:14px;margin-top:6px'>No escalation record found for this patient.</div>", unsafe_allow_html=True)
    else:
        st.info("No patients available in the active call list.")

with t4:
    st.subheader("🧠 Logistic Regression Model Diagnostics")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Training Rows", model["training_rows"])
    mc2.metric("Accuracy", f"{model['accuracy']:.1f}%")
    mc3.metric("ROC AUC", f"{model['auc']:.3f}")
    mc4.metric("Precision", f"{model['precision']:.1f}%")
    mc5.metric("Recall", f"{model['recall']:.1f}%")

    coef_df = pd.DataFrame({
        "Feature": MODEL_FEATURES,
        "Weight (Standardized)": model["coefficients"][1:],
        "Feature Mean": model["means"],
        "Feature SD": model["sds"],
    }).sort_values("Weight (Standardized)", ascending=False)
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

with t5:
    st.subheader("🎯 Historical Prediction vs Actual (Manual vs Logistic)")
    if not prediction_actual.empty:
        pa_view = prediction_actual.copy()
        actual_series = history_outcome.loc[history_known_mask].reset_index(drop=True)
        if "Renewal Invoice Date" in pa_view.columns:
            inv_dates = pd.to_datetime(pa_view["Renewal Invoice Date"], errors="coerce")
            valid_dates = inv_dates.dropna()
            if not valid_dates.empty:
                d1, d2 = st.columns(2)
                start_d = d1.date_input("From Date", value=valid_dates.min().date())
                end_d = d2.date_input("To Date", value=valid_dates.max().date())
                mask_d = inv_dates.dt.date.between(start_d, end_d)
                pa_view = pa_view[mask_d].copy()
                actual_series = actual_series.loc[pa_view.index]

        pa_view["Actual Outcome"] = np.where(actual_series.eq(1), "RENEWED", "NOT RENEWED")
        renewed_sub = pa_view[pa_view["Actual Outcome"] == "RENEWED"]

        def summarize_model(df_all, df_ren, col_name):
            pred_out = np.where(df_all[col_name] >= 50, "RENEWED", "NOT RENEWED")
            acc = float((pred_out == df_all["Actual Outcome"]).mean() * 100) if len(df_all) > 0 else 0.0
            ren_prob = possibility(df_ren[col_name]) if len(df_ren) > 0 else pd.Series(dtype=str)
            high_c = int(ren_prob.eq("HIGH").sum())
            mod_c = int(ren_prob.eq("MODERATE").sum())
            low_c = int(ren_prob.eq("LOW").sum())
            gt50 = float((df_ren[col_name] > 50).mean() * 100) if len(df_ren) > 0 else 0.0
            return {
                "overall_acc": acc,
                "actual_total": len(df_all),
                "renewed_cnt": len(df_ren),
                "high": high_c,
                "moderate": mod_c,
                "low": low_c,
                "gt50_pct": gt50,
            }

        m_sum = summarize_model(pa_view, renewed_sub, "Manual Score")
        l_sum = summarize_model(pa_view, renewed_sub, "Logistic Score")

        left_box, right_box = st.columns(2)
        with left_box:
            st.markdown("#### 📋 Manual Score Performance")
            c1, c2, c3 = st.columns(3)
            c1.metric("Overall Accuracy", f"{m_sum['overall_acc']:.1f}%")
            c2.metric("Actual Outcomes", m_sum["actual_total"])
            c3.metric("Renewed in Range", m_sum["renewed_cnt"])
            c4, c5, c6, c7 = st.columns(4)
            c4.metric("High (≥75%)", m_sum["high"])
            c5.metric("Moderate (>60%)", m_sum["moderate"])
            c6.metric("Low (≤60%)", m_sum["low"])
            c7.metric("Renewed >50%", f"{m_sum['gt50_pct']:.1f}%")

        with right_box:
            st.markdown("#### 🤖 Logistic Score Performance")
            l1, l2, l3 = st.columns(3)
            l1.metric("Overall Accuracy", f"{l_sum['overall_acc']:.1f}%")
            l2.metric("Actual Outcomes", l_sum["actual_total"])
            l3.metric("Renewed in Range", l_sum["renewed_cnt"])
            l4, l5, l6, l7 = st.columns(4)
            l4.metric("High (≥75%)", l_sum["high"])
            l5.metric("Moderate (>60%)", l_sum["moderate"])
            l6.metric("Low (≤60%)", l_sum["low"])
            l7.metric("Renewed >50%", f"{l_sum['gt50_pct']:.1f}%")

        pa_view["Manual Probability"] = possibility(pa_view["Manual Score"])
        pa_view["Logistic Probability"] = possibility(pa_view["Logistic Score"])
        pa_view["Manual Pred"] = np.where(pa_view["Manual Score"] >= 50, "RENEWED", "NOT RENEWED")
        pa_view["Logistic Pred"] = np.where(pa_view["Logistic Score"] >= 50, "RENEWED", "NOT RENEWED")
        pa_view["Manual Result"] = np.where(pa_view["Manual Pred"].eq(pa_view["Actual Outcome"]), "CORRECT", "MISS")
        pa_view["Logistic Result"] = np.where(pa_view["Logistic Pred"].eq(pa_view["Actual Outcome"]), "CORRECT", "MISS")

        display_cols = [
            c for c in [
                "Identifier", "Patient Name", "Renewal Invoice Date",
                "Manual Score", "Manual Probability", "Manual Result",
                "Logistic Score", "Logistic Probability", "Logistic Result",
                "Actual Outcome",
            ] if c in pa_view.columns
        ]
        st.dataframe(pa_view[display_cols].sort_values("Logistic Score", ascending=False), use_container_width=True, hide_index=True)
    else:
        st.info("No labeled historical rows available for comparison.")

with t6:
    st.subheader("📊 Factor & Component Breakdown")
    comp_cols = ["Identifier", "Patient Name"] + [f"{f} Component Score" for f in FACTORS] + [
        "Manual Base Score Before Penalty", "Call Gap Penalty", "Device Penalty", "Manual Renewal Score", "Logistic Model Score", "Combined Renewal Score"
    ]
    available_cols = [c for c in comp_cols if c in call_list.columns]
    st.dataframe(call_list[available_cols], use_container_width=True, hide_index=True)

with t7:
    st.subheader("✉️ Dispatch Daily Renewal Report")
    with st.form("email_report_form"):
        sendgrid_key = st.text_input("SendGrid API Key", type="password", value=os.getenv("SENDGRID_API_KEY", ""))
        sender_email = st.text_input("Sender Email", value=DEFAULT_REPORT_SENDER)
        to_emails = st.text_input("To Recipients (comma-separated)", value=DEFAULT_REPORT_RECIPIENTS)
        cc_emails = st.text_input("CC Recipients (optional)", value="")
        bcc_emails = st.text_input("BCC Recipients (optional)", value=DEFAULT_REPORT_BCC)
        subject = st.text_input("Subject", value=f"Lyfe Renewal Intelligence Report - {TODAY}")
        form_url = st.text_input("Non-Renewal Reason Form URL", value=DEFAULT_REASON_FORM_URL)
        submitted = st.form_submit_button("📤 Send Report Email")

    if submitted:
        to_list = parse_email_list(to_emails)
        cc_list = parse_email_list(cc_emails)
        bcc_list = parse_email_list(bcc_emails)
        renewed_cnt = int((~notrenewed).sum())

        if not sendgrid_key.strip():
            st.error("Please enter your SendGrid API Key.")
        elif not is_valid_email(sender_email):
            st.error("Please enter a valid Sender Email.")
        elif not to_list:
            st.error("Please enter at least one valid recipient email address.")
        else:
            try:
                excel_bytes = renewal_report_excel(call_list, pending, received)
                html_body = build_report_html(call_list, pending, received, renewed_cnt, form_url)
                msg = create_report_email(
                    sender=sender_email.strip(),
                    recipients=to_list,
                    cc_list=cc_list,
                    bcc_list=bcc_list,
                    subject=subject.strip(),
                    html_body=html_body,
                    attachment_bytes=excel_bytes,
                    attachment_name=f"Lyfe_Renewal_Report_{TODAY}.xlsx",
                )
                all_rcpts = list(dict.fromkeys(to_list + cc_list + bcc_list))
                with connect_sendgrid(sendgrid_key) as server:
                    server.sendmail(sender_email.strip(), all_rcpts, msg.as_string())
                st.success(f"Report successfully emailed to {', '.join(to_list)}!")
            except Exception as err:
                st.error(f"Failed to send email: {err}")
