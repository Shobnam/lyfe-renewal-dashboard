with tab3:  # Patient Drill-down tab
    st.markdown('<div class="section-title">🚨 Escalation Filter</div>', unsafe_allow_html=True)
    esc_filter = st.radio(
        "Escalation Filter",
        ["All Patients", "Escalation Patients", "No Escalation Patients"],
        horizontal=True,
        label_visibility="collapsed",
    )

    # Collect escalated IDs from WhatsApp & Mail sheets if present
    esc_ids = set()
    for _df_esc in (esc_wa_df, esc_mail_df):
        if _df_esc is not None and not _df_esc.empty:
            _eid_col = find_col(_df_esc, ["Patient ID", "Client ID", "Member ID", "ID"])
            if _eid_col:
                esc_ids.update(_df_esc[_eid_col].dropna().astype(str).str.strip().tolist())

    id_col_call = find_col(calling_df, ["Patient ID", "Client ID", "Member ID", "ID"])
    name_col_call = find_col(calling_df, ["Patient Name", "Name", "Client Name"])

    drill_pool = calling_df.copy()
    if id_col_call and esc_ids:
        is_esc_series = drill_pool[id_col_call].astype(str).str.strip().isin(esc_ids)
    else:
        is_esc_series = pd.Series(False, index=drill_pool.index)

    if esc_filter == "Escalation Patients":
        drill_pool = drill_pool[is_esc_series].copy()
    elif esc_filter == "No Escalation Patients":
        drill_pool = drill_pool[~is_esc_series].copy()

    if drill_pool.empty:
        st.info("No patients match the selected Escalation Filter in Calling List.")
    else:
        def _format_calling_patient(idx):
            r = drill_pool.loc[idx]
            pid_val = str(r[id_col_call]).strip() if id_col_call and not is_blank(r[id_col_call]) else str(idx)
            pname_val = str(r[name_col_call]).strip() if name_col_call and not is_blank(r[name_col_call]) else "Patient"
            esc_lbl = "Escalation" if bool(is_esc_series.loc[idx]) else "No Escalation"
            past_cnt_val = int(parse_num(r.get("Past Renewal Count", 0), 0))
            return f"{pid_val} | {pname_val} | {esc_lbl} | Past Renewals: {past_cnt_val}x"

        st.markdown('<div class="section-title">Select patient</div>', unsafe_allow_html=True)
        selected_idx = st.selectbox(
            "Select patient",
            options=list(drill_pool.index),
            format_func=_format_calling_patient,
            label_visibility="collapsed",
        )
        p_row = drill_pool.loc[selected_idx]

        manual_score = float(parse_num(p_row.get("_manual_score", 0), 0))
        logistic_score = float(parse_num(p_row.get("Risk Probability (%)", 0), 0))
        final_score = float(parse_num(p_row.get("Priority Score", 0), 0))
        tier_str = str(p_row.get("Risk Tier", "Low")).upper()
        caller_str = str(p_row.get("Assigned Owner", "Unassigned")).strip()
        esc_str = "Escalation" if bool(is_esc_series.loc[selected_idx]) else "No Escalation"
        past_cnt = int(parse_num(p_row.get("Past Renewal Count", 0), 0))
        past_dates = str(p_row.get("Past Renewal Dates", "")).strip()

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Manual", f"{manual_score:.1f} ({tier_str})")
        m2.metric("Logistic", f"{logistic_score:.1f} ({tier_str})")
        m3.metric("Final", f"{final_score:.1f} ({tier_str})")
        m4.metric("Caller", caller_str)
        m5.metric("Escalation", esc_str)
        m6.metric("Past Renewals", f"{past_cnt}x")

        st.markdown("### 📞 Renewal Call Talking Points")
        highlights = []
        if past_cnt > 0:
            date_suffix = f" ({past_dates})" if past_dates else ""
            highlights.append(f"Past renewals: {past_cnt}x{date_suffix}")
        else:
            highlights.append("Past renewals: 0x")

        st.markdown("**Positive Highlights:** " + " ; ".join(highlights))

        if past_cnt > 0 and id_col_call and not is_blank(p_row[id_col_call]) and not historical_df.empty:
            hist_id_col = find_col(historical_df, ["Patient ID", "Client ID", "Member ID", "ID"])
            if hist_id_col:
                matched_hist = historical_df[
                    historical_df[hist_id_col].astype(str).str.strip() == str(p_row[id_col_call]).strip()
                ]
                if not matched_hist.empty:
                    st.caption(f"Past Renewal History ({past_cnt}x)")
                    st.dataframe(matched_hist, use_container_width=True, height=180)
