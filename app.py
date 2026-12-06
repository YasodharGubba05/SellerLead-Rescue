from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from seller_lead_rescue.data import DATA_PATH, load_or_create_leads
from seller_lead_rescue.model import train_and_score
from seller_lead_rescue.recommendations import recommend_action


st.set_page_config(
    page_title="SellerLead Rescue",
    page_icon="↗",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#172554"
BLUE = "#2563EB"
TEAL = "#0F9D8A"
ORANGE = "#F59E0B"
RED = "#DC4C4C"
MUTED = "#64748B"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #F5F7FB; color: #172554; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: #172554; }
    h1 { letter-spacing: -0.04em; }
    section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E8EDF5; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
    div[data-testid="stMetric"] {
      background: #FFFFFF; border: 1px solid #E8EDF5; border-radius: 14px;
      padding: 18px 20px; box-shadow: 0 2px 8px rgba(23,37,84,.025);
    }
    div[data-testid="stMetricLabel"] { color: #64748B; font-size: .82rem; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #172554; font-family: 'Manrope', sans-serif; }
    .eyebrow { color: #2563EB; font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
    .subtle { color: #64748B; font-size: .95rem; }
    .panel-title { font-family: 'Manrope', sans-serif; font-size: 1.05rem; font-weight: 700; color:#172554; margin: 0 0 .2rem; }
    .risk-pill { color: #B42318; background:#FEECEB; padding: 4px 9px; border-radius: 999px; font-size: .75rem; font-weight:700; }
    div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_data(data_path: str, refresh_key: int) -> pd.DataFrame:
    return load_or_create_leads(Path(data_path), regenerate=refresh_key > 0)


@st.cache_resource(show_spinner="Training the lead recovery model...")
def get_model(leads: pd.DataFrame):
    return train_and_score(leads)


def chart_layout(fig, height: int = 330):
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=10, t=22, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=MUTED, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E8EDF5")
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    return fig


def render_overview(leads: pd.DataFrame, model):
    total = len(leads)
    converted = int((leads["Lead Status"] == "Converted").sum())
    dropped = int((leads["Lead Status"] == "Dropped").sum())
    active_count = int((leads["Lead Status"] == "Active").sum())
    closed = converted + dropped

    st.markdown('<div class="eyebrow">Sales operations · lead recovery</div>', unsafe_allow_html=True)
    st.title("SellerLead Rescue")
    st.markdown(
        '<p class="subtle">Find the moments sellers disengage — and give your team a clear next best action.</p>',
        unsafe_allow_html=True,
    )
    st.caption("Prototype using fictional, synthetic seller leads. No real CARS24 customer data.")

    cols = st.columns(4)
    cols[0].metric("Total seller leads", f"{total:,}", "Synthetic dataset")
    cols[1].metric("Conversion rate", f"{converted / total:.1%}", f"{converted:,} converted")
    cols[2].metric("Closed-lead drop-off", f"{dropped / closed:.1%}", f"{dropped:,} dropped")
    cols[3].metric("Active leads to rescue", f"{active_count:,}", "Model-scored")

    left, right = st.columns([1.45, 1], gap="large")
    with left:
        st.markdown('<div class="panel-title">Selling journey funnel</div>', unsafe_allow_html=True)
        st.caption("Leads reaching each milestone")
        stage_counts = [
            total,
            int(leads["Valuation Completed"].sum()),
            int(leads["Inspection Scheduled"].sum()),
            int(leads["Inspection Completed"].sum()),
            converted,
        ]
        funnel = go.Figure(
            go.Funnel(
                y=["Lead created", "Valuation", "Inspection scheduled", "Inspection completed", "Converted"],
                x=stage_counts,
                textinfo="value+percent initial",
                marker=dict(color=[NAVY, "#3156A6", BLUE, "#25A7A1", TEAL]),
                connector=dict(line=dict(color="#DCE4EF", width=1)),
            )
        )
        st.plotly_chart(chart_layout(funnel, 350), use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown('<div class="panel-title">Why sellers drop off</div>', unsafe_allow_html=True)
        st.caption("Closed leads · primary recorded reason")
        reasons = leads.loc[leads["Lead Status"] == "Dropped", "Drop-off Reason"].value_counts().rename_axis("Reason").reset_index(name="Leads")
        reason_chart = px.bar(
            reasons.sort_values("Leads"),
            x="Leads",
            y="Reason",
            orientation="h",
            text="Leads",
            color_discrete_sequence=[BLUE],
        )
        reason_chart.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(chart_layout(reason_chart, 350), use_container_width=True, config={"displayModeBar": False})

    st.markdown("#### Where is the biggest bottleneck?")
    b1, b2, b3 = st.columns(3, gap="large")
    with b1:
        by_stage = leads[leads["Lead Status"] == "Dropped"]["Drop-off Stage"].value_counts().rename_axis("Stage").reset_index(name="Leads")
        fig = px.bar(by_stage.sort_values("Leads"), x="Leads", y="Stage", orientation="h", color_discrete_sequence=[ORANGE])
        st.markdown('<div class="panel-title">Drop-offs by stage</div>', unsafe_allow_html=True)
        st.plotly_chart(chart_layout(fig, 245), use_container_width=True, config={"displayModeBar": False})
    with b2:
        value_bins = pd.qcut(leads["Estimated Value (INR)"], q=4, duplicates="drop")
        value_labels = [
            f"₹{interval.left / 100_000:.1f}–{interval.right / 100_000:.1f}L"
            for interval in value_bins.cat.categories
        ]
        value_bins = value_bins.cat.rename_categories(value_labels)
        value_stats = leads.assign(Value_Band=value_bins).groupby("Value_Band", observed=False).agg(
            Leads=("Lead ID", "size"),
            Dropped=("Lead Status", lambda values: (values == "Dropped").sum()),
        ).reset_index()
        value_stats["Drop-off rate"] = value_stats["Dropped"] / value_stats["Leads"]
        fig = px.bar(value_stats, x="Value_Band", y="Drop-off rate", text=value_stats["Drop-off rate"].map("{:.0%}".format), color_discrete_sequence=[TEAL])
        fig.update_traces(textposition="outside")
        fig.update_yaxes(tickformat=".0%")
        st.markdown('<div class="panel-title">Drop-off rate by car value</div>', unsafe_allow_html=True)
        st.plotly_chart(chart_layout(fig, 245), use_container_width=True, config={"displayModeBar": False})
    with b3:
        stage_stats = leads[leads["Lead Status"] != "Active"].groupby("Current Stage").agg(
            Leads=("Lead ID", "size"),
            Dropped=("Lead Status", lambda values: (values == "Dropped").sum()),
        ).reset_index()
        stage_stats["Drop-off rate"] = stage_stats["Dropped"] / stage_stats["Leads"]
        biggest = stage_stats.sort_values("Drop-off rate", ascending=False).iloc[0]
        st.markdown('<div class="panel-title">Priority insight</div>', unsafe_allow_html=True)
        st.info(
            f"**{biggest['Current Stage']}** has the highest observed drop-off rate "
            f"({biggest['Drop-off rate']:.0%}, {int(biggest['Dropped'])} leads). "
            "Prioritize timely outreach before this point."
        )
        st.markdown(
            f"<p class='subtle'>Model ROC-AUC <b>{model.metrics['ROC-AUC']:.2f}</b> on a held-out set of closed leads.</p>",
            unsafe_allow_html=True,
        )


def render_recovery(leads: pd.DataFrame, model):
    st.markdown('<div class="eyebrow">Prioritized outreach</div>', unsafe_allow_html=True)
    st.title("Recovery queue")
    st.markdown(
        '<p class="subtle">Active leads ranked by predicted drop-off probability, with a practical next action for each seller.</p>',
        unsafe_allow_html=True,
    )

    metrics = model.metrics
    with st.expander("Model quality & methodology", expanded=False):
        mcols = st.columns(4)
        for col, metric in zip(mcols, ["ROC-AUC", "Precision", "Recall", "Accuracy"]):
            col.metric(metric, f"{metrics[metric]:.2f}")
        st.caption(
            "Logistic Regression trained on closed synthetic leads. A stratified 75/25 holdout measures performance. "
            "Drop-off stage, lead status, conversion outcome, and drop-off reason are excluded from model features."
        )

    scored = model.active_leads.copy()
    threshold = st.slider("High-risk threshold", min_value=0.30, max_value=0.85, value=0.55, step=0.05)
    scored["Recommended Action"] = scored.apply(recommend_action, axis=1)
    scored = scored.sort_values("Drop-off Probability", ascending=False)
    high_risk = scored[scored["Drop-off Probability"] >= threshold]
    st.caption(f"{len(high_risk):,} of {len(scored):,} active leads are above the selected risk threshold.")

    if high_risk.empty:
        st.success("No active leads currently meet this risk threshold. Lower the threshold to review more leads.")
        return

    options = high_risk["Lead ID"].tolist()
    selected_id = st.selectbox("Lead details", options, format_func=lambda lead_id: f"{lead_id} · {high_risk.loc[high_risk['Lead ID'] == lead_id, 'Drop-off Probability'].iloc[0]:.0%} risk")
    selected = high_risk.loc[high_risk["Lead ID"] == selected_id].iloc[0]
    c1, c2, c3 = st.columns([1, 1, 1.4], gap="large")
    with c1:
        st.metric("Predicted drop-off risk", f"{selected['Drop-off Probability']:.0%}")
        st.progress(float(selected["Drop-off Probability"]))
    with c2:
        st.metric("Current stage", selected["Current Stage"])
        st.caption(f"{int(selected['Days Since Last Interaction'])} days since last interaction")
    with c3:
        st.markdown("**Recommended next action**")
        st.success(recommend_action(selected))
        st.caption("Suggested from the lead's current engagement and journey signals.")

    display = high_risk[
        [
            "Lead ID",
            "Car Brand",
            "Current Stage",
            "Estimated Value (INR)",
            "Days Since Last Interaction",
            "Follow-ups",
            "Drop-off Probability",
            "Recommended Action",
        ]
    ].copy()
    display["Estimated Value (INR)"] = display["Estimated Value (INR)"].map(lambda value: f"₹{value:,.0f}")
    display["Drop-off Probability"] = display["Drop-off Probability"].map(lambda value: f"{value:.0%}")
    st.dataframe(display, use_container_width=True, hide_index=True)


with st.sidebar:
    st.markdown("## SellerLead\n### Rescue")
    st.caption("AI-assisted lead recovery")
    page = st.radio("Workspace", ["Overview", "Recovery queue"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Dataset**")
    refresh = st.button("Regenerate synthetic data", use_container_width=True)
    st.caption("1,500 fictional seller leads · seed 42")
    st.divider()
    st.caption("Built for a prototype. Predictions are decision support, not guarantees.")

if refresh:
    st.cache_data.clear()
    st.cache_resource.clear()

leads = get_data(str(DATA_PATH), 1 if refresh else 0)
model = get_model(leads)

if page == "Overview":
    render_overview(leads, model)
else:
    render_recovery(leads, model)
