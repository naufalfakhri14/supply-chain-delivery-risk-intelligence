import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="Supply Chain Risk Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "raw" / "DataCoSupplyChainDataset.csv"
MODEL_PATH = BASE_DIR / "models" / "late_delivery_risk_model.pkl"
FEATURE_PATH = BASE_DIR / "models" / "feature_importance.csv"

# ============================================================
# DESIGN
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --bg:#0D1016;
        --panel:#151922;
        --panel2:#1B202B;
        --border:rgba(255,255,255,.075);
        --text:#F4F1EA;
        --muted:#9E9A93;
        --accent:#C8A96B;
        --danger:#E06A6A;
        --warning:#C8A96B;
        --success:#5BA88A;
        --blue2:#8A8F98;
    }

    .stApp { background: var(--bg); color: var(--text); }

    html, body, [class*="css"] {
        font-size: 16px;
    }

    .stApp, .stApp p, .stApp label, .stApp span, .stApp div {

    /* Typography: consistent high-contrast white text */
    .stApp,
    .stApp p,
    .stApp label,
    .stApp span,
    .stApp div,
    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown strong,
    .stMarkdown b,
    [data-testid="stSidebar"] *,
    [data-testid="stHeader"] *,
    [data-testid="stToolbar"] * {
        color: #FFFFFF !important;
    }

    .metric-label,
    .metric-value,
    .metric-note,
    .brand-kicker,
    .brand-title,
    .brand-subtitle,
    .hero-kicker,
    .hero-title,
    .hero-copy,
    .section-head,
    .insight-title,
    .insight-copy,
    .callout,
    .tag,
    .footer {
        color: #FFFFFF !important;
    }

    .stSelectbox label,
    .stSlider label,
    .stNumberInput label,
    .stMultiSelect label {
        color: #FFFFFF !important;
    }

    [data-testid="stDataFrame"] *,
    [data-testid="stTable"] * {
        color: #FFFFFF !important;
    }

        font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] label {
        font-size: .90rem !important;
    }

    .stSelectbox label,
    .stSlider label,
    .stNumberInput label,
    .stMultiSelect label {
        font-size: .90rem !important;
        font-weight: 700 !important;
    }

    .stButton > button {
        font-size: .92rem !important;
    }

    [data-testid="stSidebar"] { background:#0E1219; border-right:1px solid var(--border); }
    [data-testid="stSidebar"] * { color:var(--text); }

    #MainMenu, footer { visibility:hidden; }

    .block-container {
        max-width: 1500px;
        padding-top: 1.1rem;
        padding-bottom: 2rem;
    }

    .brand-kicker {
        text-transform:uppercase;
        letter-spacing:.14em;
        font-size:.76rem;
        color:var(--muted);
        font-weight:800;
    }

    .brand-title {
        font-size:1.28rem;
        font-weight:850;
        margin:.2rem 0 .2rem;
    }

    .brand-subtitle {
        color:#817F7A;
        font-size:.88rem;
        line-height:1.4;
    }

    .hero {
        background:
            radial-gradient(circle at 86% 18%, rgba(118,167,255,.18), transparent 30%),
            radial-gradient(circle at 55% 120%, rgba(95,124,255,.09), transparent 36%),
            linear-gradient(135deg,#111D31 0%,#0D1829 100%);
        border:1px solid var(--border);
        border-radius:24px;
        padding:1.65rem 1.8rem;
        margin-bottom:1rem;
    }

    .hero-kicker {
        text-transform:uppercase;
        letter-spacing:.13em;
        color:#C9C5BC;
        font-size:.78rem;
        font-weight:800;
    }

    .hero-title {
        font-size:2.45rem;
        font-weight:900;
        line-height:1.05;
        margin-top:.35rem;
    }

    .hero-copy {
        color:#C6C4BE;
        max-width:1050px;
        line-height:1.65;
        font-size:1.04rem;
        margin-top:.62rem;
    }

    .metric-card {
        background:var(--panel);
        border:1px solid var(--border);
        border-radius:17px;
        padding:1rem 1.05rem;
        min-height:108px;
    }

    .metric-label {
        text-transform:uppercase;
        letter-spacing:.08em;
        font-size:.67rem;
        color:var(--muted);
        font-weight:800;
    }

    .metric-value {
        font-size:1.90rem;
        font-weight:900;
        margin-top:.2rem;
    }

    .metric-note {
        color:#817F7A;
        font-size:.80rem;
        margin-top:.25rem;
    }

    .section-head {
        font-size:1.20rem;
        font-weight:850;
        margin:.4rem 0 .55rem;
    }

    .card {
        background:var(--panel);
        border:1px solid var(--border);
        border-radius:17px;
        padding:1rem 1.1rem;
        margin-bottom:.85rem;
    }

    .insight {
        background:#151922;
        border:1px solid rgba(118,167,255,.17);
        border-radius:13px;
        padding:.82rem .95rem;
        margin-top:.55rem;
    }

    .insight-title {
        font-size:.86rem;
        font-weight:850;
        margin-bottom:.2rem;
    }

    .insight-copy {
        color:#C6C4BE;
        font-size:.90rem;
        line-height:1.6;
    }

    .callout {
        background:#151922;
        border-left:3px solid var(--accent);
        border-radius:10px;
        padding:.8rem .9rem;
        color:#C6C4BE;
        font-size:.92rem;
        line-height:1.55;
    }

    .tag {
        display:inline-block;
        background:#24231F;
        color:#E4D2AE;
        border:1px solid rgba(255,255,255,.07);
        border-radius:999px;
        padding:.26rem .56rem;
        margin:.1rem .15rem .1rem 0;
        font-size:.78rem;
        font-weight:700;
    }

    .footer {
        color:#6C6A66;
        font-size:.78rem;
        text-align:center;
        margin-top:1.6rem;
    }


    .metric-card {
        box-shadow: 0 8px 24px rgba(0,0,0,.14);
    }

    .section-head {
        color:#F4F1EA;
    }

    div[data-testid="stMetric"] {
        background:var(--panel);
        border:1px solid var(--border);
        border-radius:14px;
    }

    /* Refined executive controls */
    [data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"] {
        color:#E9E5DC !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"] > div:first-child {
        border-color:#5BA88A !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"][aria-checked="true"] > div:first-child {
        background:#5BA88A !important;
        border-color:#5BA88A !important;
    }

    .stButton > button {
        border-radius:11px;
        min-height:2.65rem;
        font-weight:800;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap:1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# LOAD
# ============================================================

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, encoding="latin1")

    df["order date (DateOrders)"] = pd.to_datetime(
        df["order date (DateOrders)"],
        errors="coerce"
    )

    df["shipping date (DateOrders)"] = pd.to_datetime(
        df["shipping date (DateOrders)"],
        errors="coerce"
    )

    df["shipping_delay_days"] = (
        df["Days for shipping (real)"]
        - df["Days for shipment (scheduled)"]
    )

    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_importance():
    try:
        return pd.read_csv(FEATURE_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(FEATURE_PATH, encoding="latin1")


try:
    df = load_data()
    model = load_model()
    feature_importance = load_feature_importance()
except FileNotFoundError as e:
    st.error(
        f"Required file was not found: {e}. "
        "Check the data/ and models/ folders."
    )
    st.stop()
except Exception as e:
    st.error(f"Application initialization failed: {e}")
    st.stop()

# ============================================================
# HELPERS
# ============================================================

def friendly_feature(x):
    mapping = {
        "cat__Shipping Mode_Standard Class":"Standard Class",
        "cat__Shipping Mode_First Class":"First Class",
        "cat__Shipping Mode_Second Class":"Second Class",
        "cat__Shipping Mode_Same Day":"Same Day",
        "num__Order Item Discount":"Order Item Discount",
        "num__Order Item Product Price":"Product Price",
        "num__Order Item Quantity":"Quantity",
    }
    return mapping.get(
        x,
        x.replace("cat__","").replace("num__","").replace("_"," ")
    )


def money(x):
    return f"${x:,.0f}"


def risk_band(p):
    if p >= .75:
        return "CRITICAL", "#E56B6F"
    if p >= .50:
        return "HIGH", "#D9823B"
    if p >= .30:
        return "MEDIUM", "#C8A96B"
    return "LOW", "#4FB286"


def build_order_input(
    shipping_mode,
    market,
    region,
    department,
    category,
    segment,
    quantity,
    discount,
    product_price,
    order_year,
    order_month,
    order_day,
    order_hour
):
    return pd.DataFrame([{
        "Shipping Mode": shipping_mode,
        "Market": market,
        "Order Region": region,
        "Department Name": department,
        "Category Name": category,
        "Customer Segment": segment,
        "Order Item Quantity": quantity,
        "Order Item Discount": discount,
        "Order Item Product Price": product_price,
        "order_year": order_year,
        "order_month": order_month,
        "order_day_of_week": order_day,
        "order_hour": order_hour,
    }])


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding:.4rem 0 1rem;">
        <div class="brand-kicker">Supply Chain Intelligence</div>
        <div class="brand-title">Operations Risk Center</div>
        <div class="brand-subtitle">
            Understand performance. Detect risk. Prioritize action.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Overview",
        "Operations Explorer",
        "Business Value",
        "Risk Simulator",
        "Model & Insights",
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    <div class="small" style="color:#9E9A93;line-height:1.6;">
    <b>Dataset:</b> 180,519 orders<br>
    <b>Target:</b> Late delivery risk<br>
    <b>Final model:</b> Random Forest<br>
    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    total_orders = len(df)
    late_orders = int(df["Late_delivery_risk"].sum())
    late_rate = late_orders / total_orders
    total_sales = df["Sales"].sum()
    total_profit = df["Order Profit Per Order"].sum()

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Executive decision view</div>
            <div class="hero-title">Supply Chain Performance & Delivery Risk</div>
            <div class="hero-copy">
                A business-facing intelligence dashboard that connects
                operational delivery performance, commercial value, and
                machine-learning risk prediction.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    cols = st.columns(5)

    cards = [
        ("Total orders", f"{total_orders:,}", "Transaction population"),
        ("Late-delivery risk", f"{late_rate:.2%}", "Share of orders"),
        ("Late-risk orders", f"{late_orders:,}", "Orders requiring attention"),
        ("Total sales", money(total_sales), "Observed sales"),
        ("Total profit", money(total_profit), "Observed profit"),
    ]

    for c, (label, value, note) in zip(cols, cards):
        c.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    left, right = st.columns([1.12, .88])

    with left:
        st.markdown('<div class="section-head">Where is delivery risk concentrated?</div>', unsafe_allow_html=True)

        mode_df = (
            df.groupby("Shipping Mode")["Late_delivery_risk"]
            .mean()
            .mul(100)
            .reset_index(name="Late Risk")
            .sort_values("Late Risk", ascending=False)
        )

        fig = px.bar(
            mode_df,
            x="Shipping Mode",
            y="Late Risk",
            text="Late Risk",
            color="Shipping Mode",
            color_discrete_map={
                "First Class":"#E06A6A",
                "Second Class":"#D58A4A",
                "Same Day":"#C8A96B",
                "Standard Class":"#5BA88A",
            },
            template="plotly_dark"
        )
        fig.update_traces(
            marker_color="#9E9A93",
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )
        fig.update_layout(
            height=380,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#FFFFFF"),
            margin=dict(l=10,r=10,t=10,b=10),
            yaxis_title="Late-delivery risk (%)",
            xaxis_title=""
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            """
            <div class="insight">
                <div class="insight-title">Primary operational signal</div>
                <div class="insight-copy">
                    First Class records <b>95.32%</b> late-delivery risk,
                    while Standard Class records <b>38.07%</b>. The gap is
                    approximately <b>57 percentage points</b>, making shipping
                    configuration the strongest observed operational signal.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with right:
        st.markdown('<div class="section-head">Business impact</div>', unsafe_allow_html=True)

        top_sales = (
            df.groupby("Category Name")["Sales"]
            .sum()
            .sort_values(ascending=False)
            .head(8)
            .reset_index()
        )

        fig = px.bar(
            top_sales.sort_values("Sales"),
            x="Sales",
            y="Category Name",
            orientation="h",
            text="Sales",
            color_discrete_sequence=["#BCA06A"],
            template="plotly_dark"
        )
        fig.update_traces(
            marker_color="#9C7E45",
            texttemplate="%{text:.2s}",
            textposition="outside"
        )
        fig.update_layout(
            height=380,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#FFFFFF"),
            margin=dict(l=10,r=10,t=10,b=10),
            xaxis_title="Sales",
            yaxis_title=""
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            """
            <div class="insight">
                <div class="insight-title">Business-value signal</div>
                <div class="insight-copy">
                    High commercial value does not automatically imply the
                    highest operational risk. Prioritization should combine
                    <b>risk + business impact</b>, not risk alone.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    st.markdown(
        """
        <div class="card">
            <div class="section-head">How to read this dashboard</div>
            <div class="callout">
                <b>1. Find the operational signal</b> → identify where late delivery is concentrated.
                <br><b>2. Quantify business exposure</b> → assess sales/profit alongside risk.
                <br><b>3. Simulate a risky order</b> → use the model for case-level prioritization.
                <br><b>4. Take action</b> → use the insights as decision support, not automatic decisions.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# OPERATIONS EXPLORER
# ============================================================

elif page == "Operations Explorer":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Operational analytics</div>
            <div class="hero-title">Operations Explorer</div>
            <div class="hero-copy">
                Compare late-delivery risk across operational dimensions and
                uncover whether risk is systemic or concentrated in specific
                segments.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    dimensions = {
        "Shipping Mode": "Shipping Mode",
        "Order Region": "Order Region",
        "Department": "Department Name",
        "Product Category": "Category Name",
        "Customer Segment": "Customer Segment",
    }

    selected = st.selectbox(
        "Primary operational dimension",
        list(dimensions.keys())
    )

    col = dimensions[selected]

    summary = (
        df.groupby(col)
        .agg(
            Orders=("Order Id", "count"),
            Late_Risk=("Late_delivery_risk", "mean"),
            Sales=("Sales", "sum")
        )
        .reset_index()
    )

    summary["Late_Risk"] *= 100
    summary = summary.sort_values("Late_Risk", ascending=False)

    min_orders = st.slider(
        "Minimum order volume shown",
        0,
        int(summary["Orders"].max()),
        0,
        step=max(1, int(summary["Orders"].max()/100))
    )

    filtered = summary[summary["Orders"] >= min_orders].copy()

    fig = px.bar(
        filtered,
        x="Late_Risk",
        y=col,
        orientation="h" if selected != "Shipping Mode" else "v",
        text="Late_Risk",
        color="Late_Risk",
        color_continuous_scale=["#5BA88A", "#C8A96B", "#E06A6A"],
        template="plotly_dark"
    )
    fig.update_traces(
        marker_color="#BCA06A",
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )
    fig.update_layout(
        height=470,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10,r=15,t=10,b=10),
        font=dict(color="#FFFFFF"),
        xaxis_title="Late-delivery risk (%)" if selected != "Shipping Mode" else "",
        yaxis_title="" if selected != "Shipping Mode" else "Shipping Mode",
        coloraxis_showscale=False
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        filtered.style.format({
            "Late_Risk":"{:.2f}%",
            "Sales":"${:,.0f}",
            "Orders":"{:,.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    if selected == "Shipping Mode":
        st.markdown(
            """
            <div class="callout">
                <b>Analytical read:</b> shipping mode shows far greater
                separation than region, department, product category, or
                customer segment. This is why it receives the highest priority
                in the predictive model.
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    st.markdown('<div class="section-head">Shipping mode × region</div>', unsafe_allow_html=True)

    heat = (
        df.groupby(["Order Region", "Shipping Mode"])["Late_delivery_risk"]
        .mean()
        .mul(100)
        .reset_index(name="Late Risk")
        .pivot(index="Order Region", columns="Shipping Mode", values="Late Risk")
    )

    fig = px.imshow(
        heat,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale=["#E8E3D8", "#C8A96B", "#E56B6F"],
        labels={"color":"Late risk (%)"},
    )
    fig.update_layout(
        height=620,
        margin=dict(l=10,r=10,t=10,b=10),
        coloraxis_colorbar_title="Risk %"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="insight">
            <div class="insight-title">What this interaction tells us</div>
            <div class="insight-copy">
                First Class remains highly risky across many regions, suggesting
                a broad shipping-mode pattern rather than a single geographic
                bottleneck.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# BUSINESS VALUE
# ============================================================

elif page == "Business Value":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Commercial intelligence</div>
            <div class="hero-title">Business Value vs Operational Risk</div>
            <div class="hero-copy">
                Revenue alone does not determine operational priority. This
                view combines commercial value with delivery risk to show
                where business exposure may be highest.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    cat = (
        df.groupby("Category Name")
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Order Profit Per Order", "sum"),
            Orders=("Order Id", "count"),
            Late_Risk=("Late_delivery_risk", "mean")
        )
        .reset_index()
    )

    cat["Late_Risk"] *= 100
    cat["Margin"] = np.where(cat["Sales"] != 0, cat["Profit"] / cat["Sales"] * 100, 0)

    left, right = st.columns([1.25,.75])

    with left:
        fig = px.scatter(
            cat,
            x="Sales",
            y="Late_Risk",
            size="Orders",
            color="Margin",
            hover_name="Category Name",
            hover_data={"Sales":":,.0f","Late_Risk":":.2f","Margin":":.2f","Orders":":,.0f"},
            template="plotly_dark",
            color_continuous_scale=["#3A2F19", "#C8A96B", "#F0D993"],
        )
        fig.update_layout(
            height=550,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#FFFFFF"),
            xaxis_title="Total sales",
            yaxis_title="Late-delivery risk (%)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        # --------------------------------------------------------
        # Priority logic — native Streamlit components only.
        # This prevents HTML from being rendered as code.
        # --------------------------------------------------------
        st.markdown("### Priority Logic")
        st.caption(
            "Combine financial exposure with delivery risk. High risk alone "
            "does not automatically mean highest business priority."
        )

        priority_df = cat.copy()
        sales_cutoff = priority_df["Sales"].median()
        risk_cutoff = priority_df["Late_Risk"].median()

        priority_df["Priority"] = np.select(
            [
                (priority_df["Sales"] >= sales_cutoff) &
                (priority_df["Late_Risk"] >= risk_cutoff),
                (priority_df["Sales"] >= sales_cutoff) &
                (priority_df["Late_Risk"] < risk_cutoff),
                (priority_df["Sales"] < sales_cutoff) &
                (priority_df["Late_Risk"] >= risk_cutoff),
            ],
            [
                "High value + High risk",
                "High value + Low risk",
                "Low value + High risk",
            ],
            default="Low value + Low risk"
        )

        priority_order = [
            "High value + High risk",
            "High value + Low risk",
            "Low value + High risk",
            "Low value + Low risk",
        ]

        priority_counts = (
            priority_df["Priority"]
            .value_counts()
            .reindex(priority_order, fill_value=0)
        )

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("High value + high risk", int(priority_counts.iloc[0]))
        p2.metric("High value + low risk", int(priority_counts.iloc[1]))
        p3.metric("Low value + high risk", int(priority_counts.iloc[2]))
        p4.metric("Low value + low risk", int(priority_counts.iloc[3]))

        st.info(
            "**Decision rule:** investigate *High value + High risk* first "
            "because it combines meaningful financial exposure with elevated "
            "delivery risk. Use the other segments for monitoring or targeted review."
        )

        top_priority = priority_df[
            priority_df["Priority"] == "High value + High risk"
        ].sort_values(
            ["Sales", "Late_Risk"],
            ascending=False
        )

        if not top_priority.empty:
            top_cat = top_priority.iloc[0]
            st.success(
                f"**Highest-priority category:** {top_cat['Category Name']} — "
                f"sales ${top_cat['Sales']:,.0f}, late-delivery risk "
                f"{top_cat['Late_Risk']:.2f}%."
            )

    st.markdown('<div class="section-head">Top commercial categories</div>', unsafe_allow_html=True)

    top = cat.sort_values("Sales", ascending=False).head(15).copy()

    st.dataframe(
        top[
            ["Category Name","Orders","Sales","Profit","Margin","Late_Risk"]
        ].style.format({
            "Orders":"{:,.0f}",
            "Sales":"${:,.0f}",
            "Profit":"${:,.0f}",
            "Margin":"{:.2f}%",
            "Late_Risk":"{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# RISK SIMULATOR
# ============================================================

elif page == "Risk Simulator":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Predictive decision support</div>
            <div class="hero-title">Late Delivery Risk Simulator</div>
            <div class="hero-copy">
                Configure an order profile, run the trained model, and inspect
                the resulting late-delivery risk. Use the score to prioritize
                operational review — not to automate a decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    a, b = st.columns([1.15,.85])

    with a:
        st.markdown('<div class="card"><div class="section-head">Order configuration</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            shipping_mode = st.selectbox(
                "Shipping Mode",
                sorted(df["Shipping Mode"].dropna().unique())
            )
            market = st.selectbox(
                "Market",
                sorted(df["Market"].dropna().unique())
            )
            region = st.selectbox(
                "Order Region",
                sorted(df["Order Region"].dropna().unique())
            )
            department = st.selectbox(
                "Department",
                sorted(df["Department Name"].dropna().unique())
            )
            category = st.selectbox(
                "Product Category",
                sorted(df["Category Name"].dropna().unique())
            )
            segment = st.selectbox(
                "Customer Segment",
                sorted(df["Customer Segment"].dropna().unique())
            )

        with c2:
            quantity = st.number_input(
                "Order Item Quantity",
                min_value=1,
                max_value=int(df["Order Item Quantity"].max()),
                value=1
            )
            discount = st.slider(
                "Order Item Discount",
                0.0,
                float(df["Order Item Discount"].max()),
                0.0
            )
            product_price = st.number_input(
                "Product Price",
                min_value=0.0,
                max_value=float(df["Order Item Product Price"].max()),
                value=float(df["Order Item Product Price"].median())
            )
            year = st.selectbox(
                "Order Year",
                sorted(df["order date (DateOrders)"].dt.year.dropna().unique().astype(int))
            )
            month = st.selectbox(
                "Order Month",
                list(range(1,13)),
                index=0
            )
            day = st.selectbox(
                "Day of Week",
                ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            )
            hour = st.slider(
                "Order Hour",
                0, 23, 12
            )

        st.markdown('</div>', unsafe_allow_html=True)

        run = st.button(
            "Run risk assessment",
            type="primary",
            use_container_width=True
        )

    with b:
        st.markdown(
            """
            <div class="card">
                <div class="section-head">Why these inputs?</div>
                <div class="small">
                    The model uses information intended to be available before
                    the delivery outcome: shipping configuration, commercial
                    order characteristics, product context, geography,
                    customer segment, and order timing.
                </div>
            </div>

            <div class="card">
                <div class="section-head">Excluded from prediction</div>
                <div class="small">
                    Actual shipping duration, delivery status, and derived
                    shipping delay are excluded to prevent target leakage.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if run:
        X_input = build_order_input(
            shipping_mode,
            market,
            region,
            department,
            category,
            segment,
            quantity,
            discount,
            product_price,
            year,
            month,
            day,
            hour
        )

        probability = float(model.predict_proba(X_input)[0,1])
        label, color = risk_band(probability)

        st.write("")

        left, right = st.columns([1,.9])

        with left:
            st.markdown('<div class="card"><div class="section-head">Model output</div>', unsafe_allow_html=True)

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability*100,
                    number={"suffix":"%","font":{"size":42,"color":"#FFFFFF"}},
                    gauge={
                        "axis":{"range":[0,100],"tickcolor":"#8F8D88"},
                        "bar":{"color":color},
                        "bgcolor":"#20231F",
                        "borderwidth":0,
                        "steps":[
                            {"range":[0,30],"color":"#163226"},
                            {"range":[30,50],"color":"#393219"},
                            {"range":[50,75],"color":"#38201A"},
                            {"range":[75,100],"color":"#3A1C1F"},
                        ]
                    }
                )
            )
            gauge.update_layout(
                height=300,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10,r=10,t=15,b=5)
            )
            st.plotly_chart(gauge, use_container_width=True)

            st.markdown(
                f"""
                <div style="text-align:center;font-size:1.45rem;font-weight:900;color:{color};">
                    {label} RISK
                </div>
                <div class="small" style="text-align:center;margin-top:.3rem;">
                    Predicted late-delivery probability: <b>{probability:.1%}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown('</div>', unsafe_allow_html=True)

        with right:
            st.markdown('<div class="card"><div class="section-head">Order profile</div>', unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="small">
                    <b>Shipping:</b> {shipping_mode}<br>
                    <b>Market:</b> {market}<br>
                    <b>Region:</b> {region}<br>
                    <b>Department:</b> {department}<br>
                    <b>Category:</b> {category}<br>
                    <b>Customer segment:</b> {segment}<br>
                    <b>Quantity:</b> {quantity}<br>
                    <b>Discount:</b> {discount:,.2f}<br>
                    <b>Product price:</b> ${product_price:,.2f}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown('</div>', unsafe_allow_html=True)

            if probability >= .5:
                st.error(
                    "Operational implication: prioritize this order/profile for risk review."
                )
            else:
                st.success(
                    "Operational implication: lower modeled risk under the current feature configuration."
                )

        report = X_input.copy()
        report["Predicted_Late_Risk"] = probability
        report["Risk_Band"] = label

        st.download_button(
            "Download risk assessment",
            report.to_csv(index=False),
            "late_delivery_risk_assessment.csv",
            "text/csv"
        )


# ============================================================
# MODEL & INSIGHTS
# ============================================================

elif page == "Model & Insights":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Model transparency</div>
            <div class="hero-title">Model & Analytical Insights</div>
            <div class="hero-copy">
                Understand what the model learned, how well it performs,
                and where its interpretation should stop.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    metrics = pd.DataFrame({
        "Metric":[
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "PR-AUC"
        ],
        "Score":[
            .6975,
            .8497,
            .5447,
            .6638,
            .7351,
            .8044
        ]
    })

    a,b = st.columns([.75,1.25])

    with a:
        st.dataframe(
            metrics.style.format({"Score":"{:.4f}"}),
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            """
            <div class="callout">
                <b>Read this correctly:</b> precision is high, while recall is
                moderate. The model is better suited to identifying a
                relatively high-confidence subset of risky orders than to
                catching every late-risk order.
            </div>
            """,
            unsafe_allow_html=True
        )

    with b:
        fig = px.bar(
            metrics,
            x="Score",
            y="Metric",
            orientation="h",
            text="Score",
            template="plotly_dark"
        )
        fig.update_traces(
            marker_color="#BCA06A",
            texttemplate="%{text:.3f}",
            textposition="outside"
        )
        fig.update_layout(
            height=360,
            margin=dict(l=10,r=10,t=10,b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-head">Top feature importance</div>', unsafe_allow_html=True)

    fi = feature_importance.copy()
    fi["Display"] = fi["Feature"].map(friendly_feature)
    top = fi.head(12).sort_values("Importance")

    fig = px.bar(
        top,
        x="Importance",
        y="Display",
        orientation="h",
        text="Importance",
        template="plotly_dark"
    )
    fig.update_traces(
        marker_color="#9C7E45",
        texttemplate="%{text:.3f}",
        textposition="outside"
    )
    fig.update_layout(
        height=460,
        margin=dict(l=10,r=10,t=10,b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="insight">
            <div class="insight-title">Cross-method evidence</div>
            <div class="insight-copy">
                Shipping Mode appears consistently across the project:
                it creates the largest EDA differences, has the strongest
                categorical association (Cramér's V = 0.4571), and dominates
                Random Forest feature importance. This convergence is the
                central analytical finding.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="card">
            <div class="section-head">Interpretation boundary</div>
            <div class="small">
                Feature importance describes model contribution and does not
                establish causality. The dashboard is intended for operational
                prioritization and decision support rather than automatic
                execution of interventions.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown(
    """
    <div class="footer">
        Supply Chain Performance & Delivery Risk Intelligence ·
        Data Quality → EDA → Statistics → Leakage Control → ML → Decision Support
    </div>
    """,
    unsafe_allow_html=True
)