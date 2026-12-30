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


def build_report_html(call_df, pending_df, renewed_count, reason_form_url=""):
    generated_date = datetime.now().strftime("%d-%b-%Y")
    clean_url = str(reason_form_url or "").strip()
    form_block = (
        f"<p><b>Note:</b> For patients with 3 or more completed renewal calls and no recorded non-renewal reason, please <a href='{clean_url}' target='_blank'>kindly click here to fill reason form</a> so non-renewal tracking remains complete and accurate.</p>"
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
    <p>The attached Excel contains Calling List, Current Month Renewed, and Reason Pending sheets.</p>
    <p>Regards,<br>Lyfe Renewal Intelligence</p></div></body></html>"""
