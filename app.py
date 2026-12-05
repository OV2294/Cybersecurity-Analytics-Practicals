"""
Network Log Analysis Dashboard  (CSA Practical No. 1, extended)
Run:  streamlit run app.py
Needs: pip install streamlit pandas plotly numpy
Place raw_network_logs_dataset.csv next to this file (or upload it in the sidebar).
"""
import ipaddress
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Network Log Dashboard", page_icon="🛡️", layout="wide")

DEFAULT_CSV = Path(__file__).parent / "raw_network_logs_dataset.csv"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
STATUS_COLORS = {"Allowed": "#2e9e6b", "Blocked": "#d64545", "Unknown": "#9aa0a6"}
RISK_COLORS = {"High": "#d64545", "Medium": "#e8a33d", "Low": "#2e9e6b"}
TS_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%d/%m/%Y %H:%M"]
SERVICES = {21: "FTP", 22: "SSH", 25: "SMTP", 53: "DNS", 80: "HTTP", 443: "HTTPS",
            3306: "MySQL", 3389: "RDP", 8080: "HTTP-Alt"}
EXPECTED_PORTS = {"HTTP": {80, 8080}, "HTTPS": {443, 8443}, "ICMP": set()}  # ICMP has no ports
RFC1918 = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]


# ----------------------------------------------------------------------------
# Small UI helpers (work on old and new Streamlit versions)
# ----------------------------------------------------------------------------
def plot(fig):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(data, **kw):
    try:
        st.dataframe(data, width="stretch", hide_index=kw.pop("hide_index", True), **kw)
    except TypeError:
        st.dataframe(data, use_container_width=True, hide_index=kw.pop("hide_index", True), **kw)


def fmt_bytes(n: float) -> str:
    if pd.isna(n):
        return "n/a"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024:
            return f"{n:,.2f} {unit}"
        n /= 1024
    return f"{n:,.2f} PB"


def minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


# ----------------------------------------------------------------------------
# Cleaning & feature engineering (cached)
# ----------------------------------------------------------------------------
def parse_timestamps(s: pd.Series) -> pd.Series:
    """Mixed formats -> parse each format explicitly so day/month never swap."""
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in TS_FORMATS:
        mask = out.isna()
        out[mask] = pd.to_datetime(s[mask], format=fmt, errors="coerce")
    return out


def ip_type(ip) -> str:
    """Private / Public / Invalid, same logic as the practical notebook."""
    try:
        return "Private" if ipaddress.ip_address(str(ip)).is_private else "Public"
    except ValueError:
        return "Invalid"


def ip_scope(ip) -> str:
    """Internal (RFC 1918) / External (public + TEST-NET stand-ins) / Unknown."""
    if pd.isna(ip):
        return "Unknown"
    try:
        a = ipaddress.ip_address(str(ip))
    except ValueError:
        return "Unknown"
    return "Internal" if any(a in n for n in RFC1918) else "External"


def direction(src, dst) -> str:
    if src == "Unknown" or dst == "Unknown":
        return "Unknown"
    return {("Internal", "External"): "Outbound", ("External", "Internal"): "Inbound",
            ("Internal", "Internal"): "Internal", ("External", "External"): "External"}[(src, dst)]


@st.cache_data(show_spinner=False)
def clean(raw: pd.DataFrame):
    df = raw.copy()
    report = {"Raw rows": len(df)}
    missing_before = raw.isna().sum()

    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype("string").str.strip()

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["Duplicate rows removed"] = before - len(df)

    df["Protocol"] = df["Protocol"].str.upper().fillna("Unknown")
    df["Status"] = df["Status"].str.capitalize().fillna("Unknown")
    report["Missing Protocol (set to 'Unknown')"] = int((df["Protocol"] == "Unknown").sum())
    report["Missing Status (set to 'Unknown')"] = int((df["Status"] == "Unknown").sum())

    df["Port"] = pd.to_numeric(df["Port"], errors="coerce")
    report["Invalid Port ('unknown' -> NaN)"] = int(df["Port"].isna().sum())
    for c in ["Bytes_Sent", "Bytes_Received"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    report["Missing Bytes_Sent"] = int(df["Bytes_Sent"].isna().sum())
    report["Missing Bytes_Received"] = int(df["Bytes_Received"].isna().sum())
    report["Missing Destination_IP"] = int(df["Destination_IP"].isna().sum())

    df["Timestamp"] = parse_timestamps(df["Timestamp"])
    report["Unparsed timestamps"] = int(df["Timestamp"].isna().sum())
    df["Hour"] = df["Timestamp"].dt.hour
    df["Day_Name"] = df["Timestamp"].dt.day_name()
    df["Date"] = df["Timestamp"].dt.date
    df["Is_Weekend"] = df["Timestamp"].dt.dayofweek >= 5

    df["Total_Bytes"] = df[["Bytes_Sent", "Bytes_Received"]].sum(axis=1, min_count=1)
    df["Send_Recv_Ratio"] = df["Bytes_Sent"] / df["Bytes_Received"].replace(0, np.nan)

    df["IP_Type"] = df["Source_IP"].apply(ip_type)
    df["Is_Private_Source"] = df["IP_Type"] == "Private"
    report["Invalid source IPs (e.g. 999.999.1.1)"] = int((df["IP_Type"] == "Invalid").sum())

    df["Destination_IP"] = df["Destination_IP"].fillna("Unknown")
    df["Src_Scope"] = df["Source_IP"].apply(ip_scope)
    df["Dst_Scope"] = df["Destination_IP"].apply(lambda x: ip_scope(None if x == "Unknown" else x))
    df["Direction"] = [direction(s, d) for s, d in zip(df["Src_Scope"], df["Dst_Scope"])]

    df["Service"] = df["Port"].map(SERVICES).fillna("Other")
    df["Port_Label"] = np.where(df["Port"].notna(),
                                df["Port"].fillna(0).astype(int).astype(str) + " (" + df["Service"] + ")",
                                "Unknown")
    df["Proto_Port_Mismatch"] = [
        (p in EXPECTED_PORTS) and pd.notna(port) and (port not in EXPECTED_PORTS[p])
        for p, port in zip(df["Protocol"], df["Port"])
    ]
    report["Clean rows"] = len(df)
    return df, report, missing_before


@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


def compute_risk(d: pd.DataFrame, risky_ports, w: dict) -> pd.DataFrame:
    """Per-source-IP risk score (0-100) from 5 weighted, min-max normalised factors."""
    g = d.groupby("Source_IP")
    r = g.agg(
        Connections=("Source_IP", "size"),
        Blocked=("Status", lambda s: int((s == "Blocked").sum())),
        Total_Bytes=("Total_Bytes", "sum"),
        Off_Hours=("Is_Off", "sum"),
        Risky_Port_Hits=("Port", lambda s: int(s.isin(risky_ports).sum())),
    )
    r["Block_Rate"] = r["Blocked"] / r["Connections"]
    r["Risky_Port_Share"] = r["Risky_Port_Hits"] / r["Connections"]
    r["Off_Hours_Share"] = r["Off_Hours"] / r["Connections"]
    parts = {
        "block_rate": minmax(r["Block_Rate"]), "blocked": minmax(r["Blocked"]),
        "risky": minmax(r["Risky_Port_Share"]), "off": minmax(r["Off_Hours_Share"]),
        "volume": minmax(r["Total_Bytes"]),
    }
    total_w = sum(w.values()) or 1
    r["Risk_Score"] = 100 * sum(w[k] * parts[k] for k in parts) / total_w
    r["Risk_Level"] = pd.cut(r["Risk_Score"], [-0.1, 40, 70, 100.1], labels=["Low", "Medium", "High"])
    r["Risk_Level"] = r["Risk_Level"].astype(str)
    return r.reset_index().sort_values("Risk_Score", ascending=False)


# ----------------------------------------------------------------------------
# Sidebar: data, filters, security settings
# ----------------------------------------------------------------------------
st.sidebar.title("🛡️ Network Logs")
upload = st.sidebar.file_uploader("Upload CSV (optional)", type="csv")

if upload is not None:
    raw = load_csv(upload)
elif DEFAULT_CSV.exists():
    raw = load_csv(DEFAULT_CSV)
else:
    st.error("raw_network_logs_dataset.csv not found. Put it next to app.py or upload it in the sidebar.")
    st.stop()

required = {"Timestamp", "Source_IP", "Destination_IP", "Protocol", "Port", "Status", "Bytes_Sent", "Bytes_Received"}
if not required.issubset(raw.columns):
    st.error(f"CSV is missing columns: {sorted(required - set(raw.columns))}")
    st.stop()

df_all, report, missing_before = clean(raw)

st.sidebar.markdown("### Filters")
st.sidebar.caption("Filters apply to every tab.")
protocols = sorted(df_all["Protocol"].unique())
statuses = sorted(df_all["Status"].unique())
sel_proto = st.sidebar.multiselect("Protocol", protocols, default=protocols)
sel_status = st.sidebar.multiselect("Status", statuses, default=statuses)
sel_scope = st.sidebar.radio("Source IP type", ["All", "Private only", "Public only", "Invalid only"])
valid_dates = df_all["Timestamp"].dropna()
d_min, d_max = valid_dates.min().date(), valid_dates.max().date()
date_range = st.sidebar.date_input("Date range", (d_min, d_max), min_value=d_min, max_value=d_max)

with st.sidebar.expander("⚙️ Security settings"):
    port_opts = sorted(int(p) for p in df_all["Port"].dropna().unique())
    risky_ports = st.multiselect("Risky / sensitive ports", port_opts,
                                 default=[p for p in (21, 22, 3306, 3389) if p in port_opts],
                                 format_func=lambda p: f"{p} ({SERVICES.get(p, 'Other')})")
    off_start = st.slider("Off-hours start (hour)", 18, 23, 22)
    off_end = st.slider("Off-hours end (hour)", 0, 9, 6)
    st.caption("Risk score weights")
    w = {
        "block_rate": st.slider("Block rate", 0, 100, 35),
        "blocked": st.slider("Blocked count", 0, 100, 20),
        "risky": st.slider("Risky-port share", 0, 100, 20),
        "off": st.slider("Off-hours share", 0, 100, 15),
        "volume": st.slider("Traffic volume", 0, 100, 10),
    }

df = df_all[df_all["Protocol"].isin(sel_proto) & df_all["Status"].isin(sel_status)]
if sel_scope == "Private only":
    df = df[df["IP_Type"] == "Private"]
elif sel_scope == "Public only":
    df = df[df["IP_Type"] == "Public"]
elif sel_scope == "Invalid only":
    df = df[df["IP_Type"] == "Invalid"]
if isinstance(date_range, tuple) and len(date_range) == 2:
    df = df[(df["Date"] >= date_range[0]) & (df["Date"] <= date_range[1])]

if df.empty:
    st.warning("No records match the current filters.")
    st.stop()

df = df.copy()
df["Is_Off"] = (df["Hour"] >= off_start) | (df["Hour"] < off_end)
df["Period"] = np.where(df["Is_Off"], "Off-hours", "Business hours")
df["Is_Risky_Port"] = df["Port"].isin(risky_ports)

risk = compute_risk(df, risky_ports, w)

# ----------------------------------------------------------------------------
# Header + global KPIs
# ----------------------------------------------------------------------------
st.title("Network Log Dataset Analysis")
st.caption("CSA Practical 1: cleaning, processing, transformation and extended analysis")

total_sent, total_recv = df["Bytes_Sent"].sum(), df["Bytes_Received"].sum()
n_allowed = int((df["Status"] == "Allowed").sum())
n_blocked = int((df["Status"] == "Blocked").sum())
top_proto = df["Protocol"].mode().iloc[0]

k = st.columns(5)
k[0].metric("Records", f"{len(df):,}")
k[1].metric("Total traffic", fmt_bytes(total_sent + total_recv))
k[2].metric("Allowed", f"{n_allowed:,}")
k[3].metric("Blocked", f"{n_blocked:,}")
k[4].metric("Top protocol", top_proto)

(tab_over, tab_tasks, tab_traffic, tab_time, tab_ports, tab_flows,
 tab_sec, tab_risk, tab_drill, tab_stats, tab_dq, tab_data) = st.tabs([
    "🏠 Overview", "📋 Practical Tasks", "📈 Traffic", "🕒 Time", "🔌 Ports & Protocols",
    "🌐 Network Flows", "🚨 Security", "⚠️ Risk Scoring", "🔍 IP Drill-down",
    "📊 Statistics", "🧹 Data Quality", "🗂️ Data & Export"])

# ============================================================================
# 🏠 OVERVIEW
# ============================================================================
with tab_over:
    block_rate = n_blocked / len(df)
    off_share = df["Is_Off"].mean()
    peak_hour = int(df["Hour"].value_counts().idxmax())
    peak_day = df["Day_Name"].value_counts().idxmax()

    r1 = st.columns(6)
    r1[0].metric("Block rate", f"{block_rate:.1%}")
    r1[1].metric("Unique sources", df["Source_IP"].nunique())
    r1[2].metric("Unique destinations", df["Destination_IP"].nunique())
    r1[3].metric("Avg bytes / connection", fmt_bytes(df["Total_Bytes"].mean()))
    r1[4].metric("Peak hour", f"{peak_hour:02d}:00")
    r1[5].metric("Off-hours share", f"{off_share:.1%}")

    st.subheader("Key insights")
    top_src = df["Source_IP"].value_counts()
    ports_bl = df[df["Status"] == "Blocked"]["Port_Label"].value_counts()
    ins = [
        f"**{block_rate:.1%}** of connections were blocked ({n_blocked} of {len(df)}).",
        f"Busiest hour is **{peak_hour:02d}:00** and busiest weekday is **{peak_day}**.",
        f"**{top_src.index[0]}** is the most active source with {top_src.iloc[0]} connections "
        f"({top_src.iloc[0] / len(df):.1%} of all traffic).",
        f"**{top_proto}** is the most used protocol ({(df['Protocol'] == top_proto).mean():.1%} of records).",
        f"**{off_share:.1%}** of connections happen off-hours ({off_start:02d}:00 to {off_end:02d}:00).",
        f"**{df['Proto_Port_Mismatch'].mean():.1%}** of records use a protocol on an unexpected port "
        "(e.g. HTTP on 3389, or any port on ICMP).",
    ]
    if len(ports_bl):
        ins.append(f"Most blocked destination port is **{ports_bl.index[0]}** ({ports_bl.iloc[0]} blocks).")
    if len(risk):
        ins.append(f"Highest-risk source is **{risk.iloc[0]['Source_IP']}** "
                   f"(risk score {risk.iloc[0]['Risk_Score']:.0f}/100).")
    ins.append(f"**{(df['Direction'] == 'Outbound').mean():.1%}** of traffic is outbound (internal to external), "
               f"**{(df['Direction'] == 'Inbound').mean():.1%}** inbound.")
    for line in ins:
        st.markdown(f"- {line}")

    daily = df.groupby(["Date", "Status"]).size().reset_index(name="Connections")
    plot(px.bar(daily, x="Date", y="Connections", color="Status", color_discrete_map=STATUS_COLORS,
                title="Daily connections by status"))
    c, d = st.columns(2)
    with c:
        plot(px.pie(df, names="Status", hole=0.5, color="Status", color_discrete_map=STATUS_COLORS,
                    title="Status split"))
    with d:
        plot(px.bar(df["Direction"].value_counts().reset_index(), x="Direction", y="count",
                    title="Traffic direction"))

# ============================================================================
# 📋 PRACTICAL TASKS (1-8)
# ============================================================================
with tab_tasks:
    (s_all, s1, s2, s3, s4, s5, s6, s7, s8) = st.tabs([
        "📋 Summary", "1 · Traffic", "2 · Hours", "3 · Days", "4 · Private IPs",
        "5 · Allowed/Blocked", "6 · Top Sources", "7 · Protocols", "8 · Repeated Blocks"])

    with s_all:
        st.subheader("All 8 tasks at a glance")
        top5_all = df["Source_IP"].value_counts().head(5)
        bl_all = df[df["Status"] == "Blocked"]["Source_IP"].value_counts()
        rep_all = bl_all[bl_all > 1]
        priv_all = df.loc[df["IP_Type"] == "Private", "Source_IP"].nunique()
        peak_d = df["Day_Name"].value_counts().idxmax()

        r1 = st.columns(4)
        with r1[0].container(border=True):
            st.markdown("**1 · Total traffic**")
            st.metric("Combined", fmt_bytes(total_sent + total_recv))
            st.caption(f"Sent {total_sent:,.0f} B | Received {total_recv:,.0f} B")
        with r1[1].container(border=True):
            st.markdown("**2 · Hour extracted**")
            st.metric("Peak hour", f"{peak_hour:02d}:00")
            st.caption("Hour column added from Timestamp")
        with r1[2].container(border=True):
            st.markdown("**3 · Day extracted**")
            st.metric("Busiest day", peak_d)
            st.caption("Day_Name column added from Timestamp")
        with r1[3].container(border=True):
            st.markdown("**4 · Private IPs**")
            st.metric("Unique private sources", priv_all)
            st.caption("Via ipaddress.is_private")
        r2 = st.columns(4)
        with r2[0].container(border=True):
            st.markdown("**5 · Allowed / Blocked**")
            st.metric("Allowed", n_allowed)
            st.metric("Blocked", n_blocked)
        with r2[1].container(border=True):
            st.markdown("**6 · Top 5 source IPs**")
            table(top5_all.rename("Connections").reset_index(), hide_index=True)
        with r2[2].container(border=True):
            st.markdown("**7 · Top protocol**")
            st.metric("Most used", top_proto)
            st.caption(f"{int((df['Protocol'] == top_proto).sum())} records")
        with r2[3].container(border=True):
            st.markdown("**8 · Repeated blocks**")
            st.metric("IPs blocked > 1 time", len(rep_all))
            table(rep_all.rename("Blocks").head(5).reset_index(), hide_index=True)
            st.caption("Top 5 shown. Full list in task 8.")

    with s1:
        st.subheader("Task 1: Total network traffic")
        c1, c2, c3 = st.columns(3)
        c1.metric("Bytes sent", f"{total_sent:,.0f}", fmt_bytes(total_sent), delta_color="off")
        c2.metric("Bytes received", f"{total_recv:,.0f}", fmt_bytes(total_recv), delta_color="off")
        c3.metric("Combined", f"{total_sent + total_recv:,.0f}", fmt_bytes(total_sent + total_recv), delta_color="off")
        left, right = st.columns(2)
        with left:
            plot(px.pie(values=[total_sent, total_recv], names=["Sent", "Received"], hole=0.5, title="Sent vs received"))
        by_proto = df.groupby("Protocol")[["Bytes_Sent", "Bytes_Received"]].sum().reset_index()
        with right:
            plot(px.bar(by_proto, x="Protocol", y=["Bytes_Sent", "Bytes_Received"], barmode="group",
                        title="Traffic by protocol"))
        daily_t = df.groupby("Date")["Total_Bytes"].sum().reset_index()
        plot(px.line(daily_t, x="Date", y="Total_Bytes", markers=True, title="Daily total traffic"))

    with s2:
        st.subheader("Task 2: Hour extracted from timestamp")
        hourly = (df.groupby("Hour").agg(Connections=("Hour", "size"), Traffic=("Total_Bytes", "sum"))
                  .reindex(range(24), fill_value=0).reset_index())
        pk = hourly.loc[hourly["Connections"].idxmax()]
        st.info(f"Busiest hour: **{int(pk['Hour']):02d}:00** with **{int(pk['Connections'])}** connections.")
        plot(px.bar(hourly, x="Hour", y="Connections", title="Connections per hour of day"))
        plot(px.line(hourly, x="Hour", y="Traffic", markers=True, title="Traffic volume per hour"))
        with st.expander("Sample: Timestamp → Hour"):
            table(df[["Timestamp", "Hour"]].dropna().head(10))

    with s3:
        st.subheader("Task 3: Day extracted from timestamp")
        dcnt = (df.groupby("Day_Name").agg(Connections=("Day_Name", "size"), Traffic=("Total_Bytes", "sum"))
                .reindex(DAY_ORDER, fill_value=0).reset_index())
        bz = dcnt.loc[dcnt["Connections"].idxmax()]
        st.info(f"Busiest day: **{bz['Day_Name']}** with **{int(bz['Connections'])}** connections.")
        l, r = st.columns(2)
        with l:
            plot(px.bar(dcnt, x="Day_Name", y="Connections", title="Connections by weekday"))
        with r:
            plot(px.bar(dcnt, x="Day_Name", y="Traffic", title="Traffic by weekday"))
        heat = df.pivot_table(index="Day_Name", columns="Hour", values="Source_IP", aggfunc="count", fill_value=0)
        heat = heat.reindex(index=DAY_ORDER, columns=range(24), fill_value=0)
        plot(px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                       labels=dict(x="Hour", y="Day", color="Connections"), title="Activity heatmap (day × hour)"))

    with s4:
        st.subheader("Task 4: Private IP addresses")

        def ips_of(kind):
            vals = df.loc[df["IP_Type"] == kind, "Source_IP"].unique()
            return sorted(vals) if kind == "Invalid" else sorted(vals, key=lambda x: ipaddress.ip_address(x))

        priv, pub, inv = ips_of("Private"), ips_of("Public"), ips_of("Invalid")
        c1, c2, c3 = st.columns(3)
        c1.metric("Unique private source IPs", len(priv))
        c2.metric("Unique public source IPs", len(pub))
        c3.metric("Invalid source IPs", len(inv))
        doc_only = [ip for ip in priv if not any(ipaddress.ip_address(ip) in n for n in RFC1918)]
        if doc_only:
            st.info(f"Note: {', '.join(doc_only)} are reserved documentation (TEST-NET) addresses. Python's "
                    "`is_private` counts them as private, so they appear in the private list, exactly as in the notebook.")
        if inv:
            st.warning(f"Invalid IP values found: {', '.join(inv)}. They are neither private nor public.")
        l, r = st.columns(2)
        with l:
            plot(px.pie(df, names="IP_Type", hole=0.5, title="Records by source IP type"))
        with r:
            ip_status = df.groupby(["IP_Type", "Status"]).size().reset_index(name="Count")
            plot(px.bar(ip_status, x="IP_Type", y="Count", color="Status", barmode="group",
                        color_discrete_map=STATUS_COLORS, title="IP type by status"))
        l, r = st.columns(3)[:2]
        l.markdown("**Private source IPs**")
        with l:
            table(pd.DataFrame({"Private_IP": priv}))
        r.markdown("**Public / invalid source IPs**")
        with r:
            table(pd.DataFrame({"IP": pub + inv, "Type": ["Public"] * len(pub) + ["Invalid"] * len(inv)}))

    with s5:
        st.subheader("Task 5: Allowed vs blocked connections")
        sc = df["Status"].value_counts().reset_index()
        sc.columns = ["Status", "Count"]
        l, r = st.columns([1, 2])
        with l:
            table(sc)
        with r:
            plot(px.pie(sc, names="Status", values="Count", hole=0.5, color="Status",
                        color_discrete_map=STATUS_COLORS, title="Status split"))
        sp = df.groupby(["Protocol", "Status"]).size().reset_index(name="Count")
        plot(px.bar(sp, x="Protocol", y="Count", color="Status", barmode="stack",
                    color_discrete_map=STATUS_COLORS, title="Status by protocol"))

    with s6:
        st.subheader("Task 6: Top 5 most frequent source IPs")
        top5 = df["Source_IP"].value_counts().head(5).reset_index()
        top5.columns = ["Source_IP", "Connections"]
        l, r = st.columns([1, 2])
        with l:
            table(top5)
        with r:
            plot(px.bar(top5.sort_values("Connections"), x="Connections", y="Source_IP", orientation="h",
                        title="Top 5 source IPs"))
        t5df = df[df["Source_IP"].isin(top5["Source_IP"])]
        plot(px.bar(t5df.groupby(["Source_IP", "Status"]).size().reset_index(name="Count"),
                    x="Source_IP", y="Count", color="Status", color_discrete_map=STATUS_COLORS,
                    title="Top 5 IPs: allowed vs blocked"))

    with s7:
        st.subheader("Task 7: Most frequently used protocol")
        pc = df["Protocol"].value_counts().reset_index()
        pc.columns = ["Protocol", "Count"]
        st.success(f"Most frequently used protocol: **{pc.iloc[0]['Protocol']}** ({int(pc.iloc[0]['Count'])} records)")
        l, r = st.columns(2)
        with l:
            plot(px.bar(pc, x="Protocol", y="Count", color="Protocol", title="Protocol frequency"))
        with r:
            plot(px.pie(pc, names="Protocol", values="Count", hole=0.45, title="Protocol share"))

    with s8:
        st.subheader("Task 8: IPs generating repeated blocked connections")
        threshold = st.slider("Minimum blocked connections to count as 'repeated'", 2, 15, 2)
        bl = df[df["Status"] == "Blocked"]["Source_IP"].value_counts()
        rep = bl[bl >= threshold].reset_index()
        rep.columns = ["Source_IP", "Block_Count"]
        st.metric(f"IPs with ≥ {threshold} blocked connections", len(rep))
        if rep.empty:
            st.info("No IPs reach this threshold.")
        else:
            l, r = st.columns([1, 2])
            with l:
                table(rep)
            with r:
                plot(px.bar(rep.sort_values("Block_Count"), x="Block_Count", y="Source_IP", orientation="h",
                            title="Repeated blocked connections by source IP", color="Block_Count",
                            color_continuous_scale="Reds"))

# ============================================================================
# 📈 TRAFFIC
# ============================================================================
with tab_traffic:
    t_a, t_b, t_c, t_d = st.tabs(["Volume & distribution", "Top talkers", "Sent vs received", "High-volume transfers"])

    with t_a:
        st.subheader("Traffic volume and distribution")
        c = st.columns(4)
        c[0].metric("Avg per connection", fmt_bytes(df["Total_Bytes"].mean()))
        c[1].metric("Median per connection", fmt_bytes(df["Total_Bytes"].median()))
        c[2].metric("Largest transfer", fmt_bytes(df["Total_Bytes"].max()))
        c[3].metric("Sent : received", f"{total_sent / total_recv:.2f}" if total_recv else "n/a")
        l, r = st.columns(2)
        with l:
            plot(px.histogram(df, x="Total_Bytes", nbins=30, marginal="box", title="Distribution of bytes per connection"))
        with r:
            plot(px.box(df, x="Protocol", y="Total_Bytes", color="Protocol", title="Bytes per connection by protocol"))
        l, r = st.columns(2)
        with l:
            sb = df.groupby("Status")["Total_Bytes"].sum().reset_index()
            plot(px.bar(sb, x="Status", y="Total_Bytes", color="Status", color_discrete_map=STATUS_COLORS,
                        title="Traffic volume by status"))
        with r:
            cum = df.sort_values("Timestamp").assign(Cumulative=lambda x: x["Total_Bytes"].fillna(0).cumsum())
            plot(px.area(cum, x="Timestamp", y="Cumulative", title="Cumulative traffic over time"))

    with t_b:
        st.subheader("Top talkers")
        n_top = st.slider("How many sources to show", 3, 15, 8)
        tt = (df.groupby("Source_IP").agg(Connections=("Source_IP", "size"), Bytes_Sent=("Bytes_Sent", "sum"),
                                          Bytes_Received=("Bytes_Received", "sum"), Total_Bytes=("Total_Bytes", "sum"))
              .sort_values("Total_Bytes", ascending=False).head(n_top).reset_index())
        plot(px.bar(tt.sort_values("Total_Bytes"), y="Source_IP", x=["Bytes_Sent", "Bytes_Received"],
                    orientation="h", barmode="stack", title=f"Top {n_top} sources by traffic volume"))
        l, r = st.columns(2)
        with l:
            dt = (df.groupby("Destination_IP")["Total_Bytes"].sum().sort_values(ascending=False).reset_index())
            plot(px.bar(dt, x="Destination_IP", y="Total_Bytes", title="Traffic by destination IP"))
        with r:
            plot(px.treemap(df.dropna(subset=["Total_Bytes"]), path=["Direction", "Source_IP"], values="Total_Bytes",
                            title="Traffic share: direction → source"))
        table(tt)

    with t_c:
        st.subheader("Sent vs received")
        sc_df = df.dropna(subset=["Bytes_Sent", "Bytes_Received"])
        plot(px.scatter(sc_df, x="Bytes_Sent", y="Bytes_Received", color="Status",
                        color_discrete_map=STATUS_COLORS, hover_data=["Source_IP", "Destination_IP", "Protocol", "Port"],
                        title="Bytes sent vs bytes received per connection"))
        l, r = st.columns(2)
        with l:
            ratio = (df.groupby("Protocol")[["Bytes_Sent", "Bytes_Received"]].sum()
                     .assign(Ratio=lambda x: x["Bytes_Sent"] / x["Bytes_Received"]).reset_index())
            plot(px.bar(ratio, x="Protocol", y="Ratio", title="Sent : received ratio by protocol"))
        with r:
            src_ratio = (df.groupby("Source_IP")[["Bytes_Sent", "Bytes_Received"]].sum()
                         .assign(Ratio=lambda x: x["Bytes_Sent"] / x["Bytes_Received"]).reset_index()
                         .sort_values("Ratio"))
            plot(px.bar(src_ratio, x="Ratio", y="Source_IP", orientation="h", title="Sent : received ratio by source"))

    with t_d:
        st.subheader("High-volume and upload-heavy transfers")
        l, r = st.columns(2)
        pct = l.slider("High-volume threshold (percentile of total bytes)", 80, 99, 95)
        ratio_thr = r.slider("Upload-heavy threshold (sent ÷ received)", 2.0, 20.0, 5.0, 0.5)
        thr = df["Total_Bytes"].quantile(pct / 100)
        hv = df[df["Total_Bytes"] >= thr].sort_values("Total_Bytes", ascending=False)
        up = df[df["Send_Recv_Ratio"] >= ratio_thr].sort_values("Send_Recv_Ratio", ascending=False)
        m = st.columns(3)
        m[0].metric("Threshold", fmt_bytes(thr))
        m[1].metric("High-volume transfers", len(hv))
        m[2].metric("Upload-heavy transfers", len(up))
        cols = ["Timestamp", "Source_IP", "Destination_IP", "Protocol", "Port", "Status",
                "Bytes_Sent", "Bytes_Received", "Total_Bytes", "Send_Recv_Ratio"]
        st.markdown("**High-volume transfers**")
        table(hv[cols].head(20))
        st.markdown("**Upload-heavy transfers (data leaving, little coming back)**")
        if up.empty:
            st.info("No transfers reach this ratio.")
        else:
            plot(px.bar(up.groupby("Source_IP").size().reset_index(name="Count").sort_values("Count"),
                        x="Count", y="Source_IP", orientation="h", title="Upload-heavy transfers per source"))
            table(up[cols].head(20))

# ============================================================================
# 🕒 TIME
# ============================================================================
with tab_time:
    ti_a, ti_b, ti_c, ti_d = st.tabs(["Trend", "Hour × day patterns", "Business vs off-hours", "Weekday vs weekend"])

    with ti_a:
        st.subheader("Activity over time")
        res = st.radio("Resolution", ["Hourly", "6-hourly", "Daily"], index=1, horizontal=True)
        rule = {"Hourly": "h", "6-hourly": "6h", "Daily": "D"}[res]
        ts = df.dropna(subset=["Timestamp"]).set_index("Timestamp")
        agg = ts.resample(rule).agg(Connections=("Source_IP", "size"), Traffic=("Total_Bytes", "sum"))
        agg["Blocked"] = ts["Status"].eq("Blocked").resample(rule).sum()
        agg["Block_Rate"] = (agg["Blocked"] / agg["Connections"]).where(agg["Connections"] > 0)
        agg = agg.reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=agg["Timestamp"], y=agg["Connections"], name="Connections", mode="lines"))
        fig.add_trace(go.Scatter(x=agg["Timestamp"], y=agg["Blocked"], name="Blocked", mode="lines",
                                 line=dict(color=STATUS_COLORS["Blocked"])))
        fig.update_layout(title=f"Connections and blocks ({res.lower()})")
        plot(fig)
        l, r = st.columns(2)
        with l:
            plot(px.line(agg, x="Timestamp", y="Traffic", title=f"Traffic volume ({res.lower()})"))
        with r:
            plot(px.line(agg, x="Timestamp", y="Block_Rate", title=f"Block rate ({res.lower()})"))

    with ti_b:
        st.subheader("Hour and day patterns")
        hs = df.groupby(["Hour", "Status"]).size().reset_index(name="Count")
        plot(px.bar(hs, x="Hour", y="Count", color="Status", color_discrete_map=STATUS_COLORS,
                    title="Connections per hour, split by status"))
        br = df.groupby("Hour")["Status"].apply(lambda s: (s == "Blocked").mean()).reindex(range(24)).reset_index(name="Block_Rate")
        plot(px.line(br, x="Hour", y="Block_Rate", markers=True, title="Block rate by hour of day"))
        hp = df.pivot_table(index="Date", columns="Hour", values="Source_IP", aggfunc="count", fill_value=0)
        hp = hp.reindex(columns=range(24), fill_value=0)
        plot(px.imshow(hp, aspect="auto", color_continuous_scale="YlOrRd",
                       labels=dict(x="Hour", y="Date", color="Connections"), title="Calendar heatmap (date × hour)"))
        blocked_heat = (df[df["Status"] == "Blocked"].pivot_table(index="Day_Name", columns="Hour", values="Source_IP",
                                                                  aggfunc="count", fill_value=0)
                        .reindex(index=DAY_ORDER, columns=range(24), fill_value=0))
        plot(px.imshow(blocked_heat, aspect="auto", color_continuous_scale="Reds",
                       labels=dict(x="Hour", y="Day", color="Blocked"), title="Blocked connections heatmap (day × hour)"))

    with ti_c:
        st.subheader(f"Business hours vs off-hours ({off_start:02d}:00 to {off_end:02d}:00 is off-hours)")
        per = df.groupby("Period").agg(Connections=("Period", "size"), Traffic=("Total_Bytes", "sum"),
                                       Blocked=("Status", lambda s: int((s == "Blocked").sum()))).reset_index()
        per["Block_Rate"] = per["Blocked"] / per["Connections"]
        m = st.columns(2)
        for i, row in per.iterrows():
            m[i % 2].metric(f"{row['Period']} connections", int(row["Connections"]),
                            f"block rate {row['Block_Rate']:.1%}", delta_color="off")
        l, r = st.columns(2)
        with l:
            plot(px.pie(per, names="Period", values="Connections", hole=0.5, title="Connections by period"))
        with r:
            plot(px.bar(per, x="Period", y="Block_Rate", color="Period", title="Block rate by period"))
        pp = df.groupby(["Period", "Protocol"]).size().reset_index(name="Count")
        plot(px.bar(pp, x="Protocol", y="Count", color="Period", barmode="group", title="Protocol usage by period"))
        off_src = df[df["Is_Off"]]["Source_IP"].value_counts().head(10).reset_index()
        off_src.columns = ["Source_IP", "Off_Hours_Connections"]
        plot(px.bar(off_src.sort_values("Off_Hours_Connections"), x="Off_Hours_Connections", y="Source_IP",
                    orientation="h", title="Top sources active off-hours"))

    with ti_d:
        st.subheader("Weekday vs weekend")
        wk = df.assign(Day_Type=np.where(df["Is_Weekend"], "Weekend", "Weekday"))
        wsum = wk.groupby("Day_Type").agg(Connections=("Day_Type", "size"), Days=("Date", "nunique"),
                                          Traffic=("Total_Bytes", "sum"),
                                          Blocked=("Status", lambda s: int((s == "Blocked").sum()))).reset_index()
        wsum["Conn_per_day"] = wsum["Connections"] / wsum["Days"]
        wsum["Block_Rate"] = wsum["Blocked"] / wsum["Connections"]
        l, r = st.columns(2)
        with l:
            plot(px.bar(wsum, x="Day_Type", y="Conn_per_day", color="Day_Type", title="Average connections per day"))
        with r:
            plot(px.bar(wsum, x="Day_Type", y="Block_Rate", color="Day_Type", title="Block rate"))
        table(wsum)
        dd = df.groupby(["Day_Name", "Status"]).size().reset_index(name="Count")
        dd["Day_Name"] = pd.Categorical(dd["Day_Name"], DAY_ORDER, ordered=True)
        plot(px.bar(dd.sort_values("Day_Name"), x="Day_Name", y="Count", color="Status",
                    color_discrete_map=STATUS_COLORS, title="Status by weekday"))

# ============================================================================
# 🔌 PORTS & PROTOCOLS
# ============================================================================
with tab_ports:
    p_a, p_b, p_c, p_d = st.tabs(["Port usage", "Port × protocol", "Port × status", "Protocol–port mismatch"])
    dfp = df.dropna(subset=["Port"])

    with p_a:
        st.subheader("Destination port usage")
        pcnt = dfp["Port_Label"].value_counts().reset_index()
        pcnt.columns = ["Port", "Connections"]
        l, r = st.columns(2)
        with l:
            plot(px.bar(pcnt, x="Port", y="Connections", title="Connections per port"))
        with r:
            plot(px.pie(pcnt, names="Port", values="Connections", hole=0.4, title="Port share"))
        pb = dfp.groupby("Port_Label")["Total_Bytes"].sum().reset_index().sort_values("Total_Bytes", ascending=False)
        plot(px.bar(pb, x="Port_Label", y="Total_Bytes", title="Traffic volume per port"))
        st.caption(f"Ports flagged as risky in the sidebar: {', '.join(str(p) for p in risky_ports) or 'none'}. "
                   f"{int(df['Is_Risky_Port'].sum())} connections ({df['Is_Risky_Port'].mean():.1%}) hit them.")

    with p_b:
        st.subheader("Port × protocol")
        pv = dfp.pivot_table(index="Port_Label", columns="Protocol", values="Source_IP", aggfunc="count", fill_value=0)
        plot(px.imshow(pv, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                       labels=dict(color="Connections"), title="Connections by port and protocol"))
        plot(px.sunburst(dfp, path=["Protocol", "Port_Label"], title="Protocol → port breakdown"))

    with p_c:
        st.subheader("Port × status")
        ps = dfp.groupby(["Port_Label", "Status"]).size().reset_index(name="Count")
        plot(px.bar(ps, x="Port_Label", y="Count", color="Status", color_discrete_map=STATUS_COLORS,
                    barmode="stack", title="Status by port"))
        pr = (dfp.groupby("Port_Label")["Status"].apply(lambda s: (s == "Blocked").mean())
              .reset_index(name="Block_Rate").sort_values("Block_Rate", ascending=False))
        plot(px.bar(pr, x="Port_Label", y="Block_Rate", color="Block_Rate", color_continuous_scale="Reds",
                    title="Block rate by port"))
        table(pr.assign(Block_Rate=pr["Block_Rate"].map("{:.1%}".format)))

    with p_d:
        st.subheader("Protocol–port mismatch")
        st.caption("Rules: HTTP expects 80/8080, HTTPS expects 443/8443, ICMP has no ports. "
                   "TCP/UDP can legitimately use any port, so they are not checked.")
        mm = df[df["Proto_Port_Mismatch"]]
        c = st.columns(3)
        c[0].metric("Mismatched records", len(mm))
        c[1].metric("Share of all records", f"{df['Proto_Port_Mismatch'].mean():.1%}")
        c[2].metric("Mismatches blocked", f"{(mm['Status'] == 'Blocked').mean():.1%}" if len(mm) else "n/a")
        if mm.empty:
            st.info("No mismatches in the current selection.")
        else:
            l, r = st.columns(2)
            with l:
                plot(px.bar(mm["Protocol"].value_counts().reset_index(), x="Protocol", y="count",
                            title="Mismatches by protocol"))
            with r:
                plot(px.bar(mm["Port_Label"].value_counts().reset_index(), x="Port_Label", y="count",
                            title="Mismatches by port"))
            table(mm[["Timestamp", "Source_IP", "Destination_IP", "Protocol", "Port", "Status"]].head(30))

# ============================================================================
# 🌐 NETWORK FLOWS
# ============================================================================
with tab_flows:
    f_a, f_b, f_c = st.tabs(["Source → destination", "Direction", "Matrix"])

    with f_a:
        st.subheader("Source → destination flows")
        top_n = st.slider("Top sources to include", 3, 15, 8, key="sankey_n")
        top_sources = df["Source_IP"].value_counts().head(top_n).index
        fl = df[df["Source_IP"].isin(top_sources)].groupby(["Source_IP", "Destination_IP"]).size().reset_index(name="Count")
        srcs = list(fl["Source_IP"].unique())
        dsts = [d for d in fl["Destination_IP"].unique()]
        labels = srcs + [f"→ {d}" for d in dsts]
        idx = {s: i for i, s in enumerate(srcs)}
        idx.update({d: len(srcs) + i for i, d in enumerate(dsts)})
        fig = go.Figure(go.Sankey(
            node=dict(label=labels, pad=15, thickness=16),
            link=dict(source=[idx[s] for s in fl["Source_IP"]], target=[idx[d] for d in fl["Destination_IP"]],
                      value=fl["Count"])))
        fig.update_layout(title="Connections from top sources to destinations", height=520)
        plot(fig)
        dd = df["Destination_IP"].value_counts().reset_index()
        dd.columns = ["Destination_IP", "Connections"]
        l, r = st.columns(2)
        with l:
            plot(px.bar(dd, x="Destination_IP", y="Connections", title="Connections per destination"))
        with r:
            dstat = df.groupby(["Destination_IP", "Status"]).size().reset_index(name="Count")
            plot(px.bar(dstat, x="Destination_IP", y="Count", color="Status", color_discrete_map=STATUS_COLORS,
                        title="Status per destination"))

    with f_b:
        st.subheader("Traffic direction")
        st.caption("Internal = RFC 1918 (10.x, 172.16-31.x, 192.168.x). Everything else valid is External; "
                   "TEST-NET addresses (203.0.113.x, 198.51.100.x) act as stand-ins for internet hosts.")
        dr = df.groupby("Direction").agg(Connections=("Direction", "size"), Traffic=("Total_Bytes", "sum"),
                                         Blocked=("Status", lambda s: int((s == "Blocked").sum()))).reset_index()
        dr["Block_Rate"] = dr["Blocked"] / dr["Connections"]
        l, r = st.columns(2)
        with l:
            plot(px.pie(dr, names="Direction", values="Connections", hole=0.5, title="Connections by direction"))
        with r:
            plot(px.bar(dr, x="Direction", y="Block_Rate", color="Direction", title="Block rate by direction"))
        plot(px.bar(df.groupby(["Direction", "Protocol"]).size().reset_index(name="Count"),
                    x="Direction", y="Count", color="Protocol", barmode="stack", title="Protocols by direction"))
        table(dr)

    with f_c:
        st.subheader("Source × destination matrix")
        mx = df.pivot_table(index="Source_IP", columns="Destination_IP", values="Status", aggfunc="count", fill_value=0)
        plot(px.imshow(mx, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                       labels=dict(color="Connections"), title="Connections: source (rows) × destination (columns)"))
        bm = (df[df["Status"] == "Blocked"]
              .pivot_table(index="Source_IP", columns="Destination_IP", values="Status", aggfunc="count", fill_value=0))
        if not bm.empty:
            plot(px.imshow(bm, text_auto=True, aspect="auto", color_continuous_scale="Reds",
                           labels=dict(color="Blocked"), title="Blocked connections: source × destination"))

# ============================================================================
# 🚨 SECURITY
# ============================================================================
with tab_sec:
    sc_a, sc_b, sc_c, sc_d, sc_e = st.tabs(["Block analysis", "Risky ports", "Bursts", "Off-hours blocks", "Suspicious sources"])

    with sc_a:
        st.subheader("Block analysis per source")
        bs = (df.groupby("Source_IP").agg(Connections=("Source_IP", "size"),
                                          Blocked=("Status", lambda s: int((s == "Blocked").sum()))).reset_index())
        bs["Block_Rate"] = bs["Blocked"] / bs["Connections"]
        bs = bs.sort_values("Block_Rate", ascending=False)
        plot(px.bar(bs, x="Source_IP", y="Block_Rate", color="Block_Rate", color_continuous_scale="Reds",
                    title="Block rate by source IP"))
        plot(px.scatter(bs, x="Connections", y="Blocked", size="Blocked", text="Source_IP", color="Block_Rate",
                        color_continuous_scale="Reds", title="Connections vs blocks per source"))
        table(bs.assign(Block_Rate=bs["Block_Rate"].map("{:.1%}".format)))

    with sc_b:
        st.subheader("Connections to risky ports")
        rp = df[df["Is_Risky_Port"]]
        if not risky_ports:
            st.info("No risky ports selected. Choose some under ⚙️ Security settings in the sidebar.")
        elif rp.empty:
            st.info("No connections to the selected risky ports in the current filters.")
        else:
            c = st.columns(3)
            c[0].metric("Connections to risky ports", len(rp))
            c[1].metric("Blocked", f"{(rp['Status'] == 'Blocked').mean():.1%}")
            c[2].metric("Allowed (exposure)", int((rp["Status"] == "Allowed").sum()))
            l, r = st.columns(2)
            with l:
                plot(px.bar(rp.groupby(["Port_Label", "Status"]).size().reset_index(name="Count"), x="Port_Label",
                            y="Count", color="Status", color_discrete_map=STATUS_COLORS, title="Risky ports by status"))
            with r:
                plot(px.bar(rp["Source_IP"].value_counts().reset_index().sort_values("count"), x="count",
                            y="Source_IP", orientation="h", title="Sources hitting risky ports"))
            st.markdown("**Risky-port connections that were allowed**")
            table(rp[rp["Status"] == "Allowed"][["Timestamp", "Source_IP", "Destination_IP", "Protocol", "Port_Label",
                                                  "Total_Bytes"]].head(30))

    with sc_c:
        st.subheader("Block bursts")
        l, r = st.columns(2)
        wres = l.radio("Window", ["Hourly", "6-hourly", "Daily"], index=1, horizontal=True, key="burst_res")
        zthr = r.slider("Burst threshold (z-score)", 1.0, 4.0, 2.0, 0.25)
        brule = {"Hourly": "h", "6-hourly": "6h", "Daily": "D"}[wres]
        blk = df[df["Status"] == "Blocked"].dropna(subset=["Timestamp"]).set_index("Timestamp")
        if len(blk) < 3:
            st.info("Not enough blocked connections to detect bursts.")
        else:
            cnt = blk["Source_IP"].resample(brule).size().rename("Blocked").reset_index()
            sd = cnt["Blocked"].std()
            cnt["z"] = (cnt["Blocked"] - cnt["Blocked"].mean()) / sd if sd > 0 else 0.0
            cnt["Burst"] = cnt["z"] >= zthr
            fig = px.line(cnt, x="Timestamp", y="Blocked", title=f"Blocked connections per window ({wres.lower()})")
            b = cnt[cnt["Burst"]]
            fig.add_trace(go.Scatter(x=b["Timestamp"], y=b["Blocked"], mode="markers", name="Burst",
                                     marker=dict(color="red", size=11)))
            plot(fig)
            st.metric("Burst windows", len(b))
            if len(b):
                names = []
                for t in b["Timestamp"]:
                    end = t + pd.tseries.frequencies.to_offset(brule)
                    names.append(", ".join(blk[(blk.index >= t) & (blk.index < end)]["Source_IP"].value_counts().head(3).index))
                table(b.assign(Top_Sources=names)[["Timestamp", "Blocked", "z", "Top_Sources"]].round(2))

    with sc_d:
        st.subheader(f"Blocked connections during off-hours ({off_start:02d}:00 to {off_end:02d}:00)")
        ob = df[(df["Status"] == "Blocked") & df["Is_Off"]]
        c = st.columns(3)
        c[0].metric("Off-hours blocks", len(ob))
        c[1].metric("Share of all blocks", f"{len(ob) / n_blocked:.1%}" if n_blocked else "n/a")
        c[2].metric("Sources involved", ob["Source_IP"].nunique())
        if ob.empty:
            st.info("No off-hours blocks in the current selection.")
        else:
            l, r = st.columns(2)
            with l:
                plot(px.bar(ob["Source_IP"].value_counts().reset_index().sort_values("count"), x="count",
                            y="Source_IP", orientation="h", title="Sources blocked off-hours"))
            with r:
                plot(px.bar(ob["Port_Label"].value_counts().reset_index(), x="Port_Label", y="count",
                            title="Ports blocked off-hours"))
            table(ob[["Timestamp", "Source_IP", "Destination_IP", "Protocol", "Port_Label"]].sort_values("Timestamp").head(30))

    with sc_e:
        st.subheader("Suspicious source summary")
        st.caption("Sources that are invalid, hit risky ports, block repeatedly, or are upload-heavy.")
        s = df.groupby("Source_IP").agg(
            Connections=("Source_IP", "size"),
            Blocked=("Status", lambda x: int((x == "Blocked").sum())),
            Risky_Port_Hits=("Is_Risky_Port", "sum"),
            Off_Hours=("Is_Off", "sum"),
            Mismatches=("Proto_Port_Mismatch", "sum"),
            Max_Ratio=("Send_Recv_Ratio", "max"),
            IP_Type=("IP_Type", "first")).reset_index()
        s["Flags"] = (
            (s["IP_Type"] == "Invalid").astype(int) + (s["Blocked"] >= 8).astype(int)
            + (s["Risky_Port_Hits"] >= s["Risky_Port_Hits"].quantile(0.75)).astype(int)
            + (s["Max_Ratio"] >= 20).astype(int))
        s = s.sort_values(["Flags", "Blocked"], ascending=False)
        table(s.round(2))
        st.caption("Flags: invalid IP, 8+ blocks, top-quartile risky-port hits, any transfer with sent ÷ received ≥ 20.")

# ============================================================================
# ⚠️ RISK SCORING
# ============================================================================
with tab_risk:
    st.subheader("Source IP risk scoring")
    st.caption("Score = weighted blend of block rate, blocked count, risky-port share, off-hours share and traffic "
               "volume, each scaled 0 to 1 across sources. Adjust weights under ⚙️ Security settings. "
               "Low < 40, Medium 40 to 70, High > 70.")
    if sum(w.values()) == 0:
        st.warning("All weights are zero. Raise at least one weight in the sidebar.")
    lv = risk["Risk_Level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    c = st.columns(3)
    for col, name in zip(c, ["High", "Medium", "Low"]):
        col.metric(f"{name} risk sources", int(lv[name]))
    l, r = st.columns(2)
    with l:
        plot(px.bar(risk.sort_values("Risk_Score"), x="Risk_Score", y="Source_IP", orientation="h",
                    color="Risk_Level", color_discrete_map=RISK_COLORS, title="Risk score by source IP"))
    with r:
        plot(px.scatter(risk, x="Block_Rate", y="Total_Bytes", size="Connections", color="Risk_Level",
                        color_discrete_map=RISK_COLORS, hover_name="Source_IP",
                        title="Block rate vs traffic volume (bubble = connections)"))
    comp = risk.set_index("Source_IP")[["Block_Rate", "Risky_Port_Share", "Off_Hours_Share"]]
    plot(px.imshow(comp, text_auto=".0%", aspect="auto", color_continuous_scale="OrRd",
                   title="Risk factors per source"))
    show = risk[["Source_IP", "Risk_Score", "Risk_Level", "Connections", "Blocked", "Block_Rate",
                 "Risky_Port_Hits", "Off_Hours", "Total_Bytes"]].round(3)
    table(show)

# ============================================================================
# 🔍 IP DRILL-DOWN
# ============================================================================
with tab_drill:
    st.subheader("Drill into one source IP")
    ip_list = list(risk["Source_IP"])
    ip = st.selectbox("Source IP (sorted by risk score)", ip_list)
    di = df[df["Source_IP"] == ip]
    rrow = risk[risk["Source_IP"] == ip].iloc[0]
    c = st.columns(5)
    c[0].metric("Connections", len(di))
    c[1].metric("Blocked", f"{int((di['Status'] == 'Blocked').sum())} ({(di['Status'] == 'Blocked').mean():.0%})")
    c[2].metric("Traffic", fmt_bytes(di["Total_Bytes"].sum()))
    c[3].metric("Risk score", f"{rrow['Risk_Score']:.0f} ({rrow['Risk_Level']})")
    c[4].metric("IP type", di["IP_Type"].iloc[0])
    l, r = st.columns(2)
    with l:
        plot(px.pie(di, names="Protocol", hole=0.45, title="Protocols used"))
    with r:
        plot(px.pie(di, names="Status", hole=0.45, color="Status", color_discrete_map=STATUS_COLORS,
                    title="Status split"))
    l, r = st.columns(2)
    with l:
        plot(px.bar(di["Port_Label"].value_counts().reset_index(), x="Port_Label", y="count", title="Ports contacted"))
    with r:
        plot(px.bar(di["Destination_IP"].value_counts().reset_index(), x="Destination_IP", y="count",
                    title="Destinations contacted"))
    hr = di.groupby("Hour").size().reindex(range(24), fill_value=0).reset_index(name="Connections")
    plot(px.bar(hr, x="Hour", y="Connections", title="Activity by hour"))
    plot(px.scatter(di.dropna(subset=["Timestamp"]), x="Timestamp", y="Total_Bytes", color="Status",
                    color_discrete_map=STATUS_COLORS, symbol="Protocol", title="Connection timeline"))
    st.markdown("**All records for this IP**")
    table(di.sort_values("Timestamp")[["Timestamp", "Destination_IP", "Protocol", "Port_Label", "Status",
                                       "Bytes_Sent", "Bytes_Received"]])

# ============================================================================
# 📊 STATISTICS
# ============================================================================
with tab_stats:
    st_a, st_b, st_c = st.tabs(["Numeric summary", "Correlation", "Categorical breakdown"])

    with st_a:
        st.subheader("Descriptive statistics")
        num = df[["Bytes_Sent", "Bytes_Received", "Total_Bytes", "Port", "Hour"]]
        table(num.describe().T.round(2).reset_index().rename(columns={"index": "Column"}))
        sel = st.selectbox("Distribution of", ["Bytes_Sent", "Bytes_Received", "Total_Bytes", "Hour"])
        plot(px.histogram(df, x=sel, nbins=30, marginal="violin", color="Status",
                          color_discrete_map=STATUS_COLORS, title=f"Distribution of {sel} by status"))

    with st_b:
        st.subheader("Correlation")
        cdf = df[["Bytes_Sent", "Bytes_Received", "Total_Bytes", "Port", "Hour"]].dropna()
        if len(cdf) < 3:
            st.info("Not enough rows for a correlation matrix.")
        else:
            plot(px.imshow(cdf.corr().round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                           title="Correlation matrix (numeric columns)"))

    with st_c:
        st.subheader("Categorical breakdown")
        cat = st.selectbox("Break down", ["Protocol", "Status", "Day_Name", "Port_Label", "Direction", "Source_IP"])
        cc = df[cat].value_counts().reset_index()
        cc.columns = [cat, "Count"]
        cc["Share"] = (cc["Count"] / cc["Count"].sum()).map("{:.1%}".format)
        l, r = st.columns(2)
        with l:
            plot(px.bar(cc, x=cat, y="Count", title=f"{cat} frequency"))
        with r:
            table(cc)
        bt = df.groupby(cat).agg(Connections=(cat, "size"),
                                 Block_Rate=("Status", lambda s: (s == "Blocked").mean()),
                                 Avg_Bytes=("Total_Bytes", "mean")).round(3).reset_index()
        st.markdown(f"**Block rate and average bytes by {cat}**")
        table(bt)

# ============================================================================
# 🧹 DATA QUALITY
# ============================================================================
with tab_dq:
    st.subheader("Data cleaning summary")
    l, r = st.columns([1, 2])
    with l:
        st.table(pd.DataFrame(report.items(), columns=["Step", "Count"]).set_index("Step"))
    with r:
        mb = missing_before[missing_before > 0].reset_index()
        mb.columns = ["Column", "Missing"]
        if len(mb):
            plot(px.bar(mb, x="Column", y="Missing", title="Missing values in the raw file"))
    st.markdown(
        "- Whitespace stripped from all text columns (e.g. `' UDP '`, `' Allowed '`)\n"
        "- Protocol upper-cased, Status capitalised (`tcp`/`Tcp` → `TCP`, `blocked`/`BLOCKED` → `Blocked`)\n"
        "- Mixed timestamp formats (`yyyy-mm-dd`, `yyyy/mm/dd`, `dd/mm/yyyy`) parsed explicitly, so day and month never swap\n"
        "- Port value `unknown` set to NaN; missing Destination_IP labelled `Unknown`\n"
        "- Exact duplicate rows dropped; missing byte counts left as NaN so sums skip them\n"
        "- Invalid IP strings (e.g. `999.999.1.1`) kept but labelled `Invalid`"
    )
    st.markdown("**Features added by the dashboard**")
    table(pd.DataFrame({
        "Column": ["Hour", "Day_Name", "Total_Bytes", "Send_Recv_Ratio", "IP_Type", "Src_Scope / Dst_Scope",
                   "Direction", "Service / Port_Label", "Proto_Port_Mismatch", "Is_Off / Period"],
        "Meaning": ["Hour of day (task 2)", "Weekday name (task 3)", "Sent + received", "Sent ÷ received",
                    "Private / Public / Invalid (task 4)", "Internal (RFC 1918) or External",
                    "Inbound / Outbound / Internal / External", "Well-known service name for the port",
                    "Protocol used on an unexpected port", "Off-hours flag from the sidebar settings"]}))
    with st.expander("Raw vs cleaned sample"):
        a, b = st.columns(2)
        a.markdown("Raw")
        with a:
            table(raw.head(10))
        b.markdown("Cleaned")
        with b:
            table(df_all.head(10)[raw.columns.tolist()])

# ============================================================================
# 🗂️ DATA & EXPORT
# ============================================================================
with tab_data:
    st.subheader("Cleaned data (filtered)")
    table(df)
    c = st.columns(3)
    c[0].download_button("⬇️ Cleaned data (CSV)", df.to_csv(index=False).encode(),
                         "cleaned_network_logs.csv", "text/csv")
    c[1].download_button("⬇️ Risk scores (CSV)", risk.to_csv(index=False).encode(),
                         "source_ip_risk_scores.csv", "text/csv")
    c[2].download_button("⬇️ Key insights (TXT)",
                         ("NETWORK LOG ANALYSIS: KEY INSIGHTS\n\n" +
                          "\n".join("- " + i.replace("**", "") for i in ins)).encode(),
                         "key_insights.txt", "text/plain")
