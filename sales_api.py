
from flask import Flask, jsonify, request, send_file
import pandas as pd
import numpy as np
import io, os, json, warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ── ML ──────────────────────────────────────────────────────────────────
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ── Visualization ───────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── Export ──────────────────────────────────────────────────────────────
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.chart import BarChart, LineChart, Reference
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors as rl_colors
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                 Paragraph, Spacer, HRFlowable)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ═══════════════════════════════════════════════════════════════════════
app = Flask(__name__)
_BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(_BASE, "sales.csv")

# ── Helpers ─────────────────────────────────────────────────────────────

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  dayfirst=True)
    df["Year"]       = df["Order Date"].dt.year
    df["Month"]      = df["Order Date"].dt.month
    df["Quarter"]    = df["Order Date"].dt.quarter
    df["YearMonth"]  = df["Order Date"].dt.to_period("M").astype(str)
    df["DaysToShip"] = (df["Ship Date"] - df["Order Date"]).dt.days
    return df

def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    plt.close(fig)
    return buf

DARK  = "#07080d"
CARD  = "#12141f"
GRID  = "#1e2235"
C1    = "#e4ff3d"
C2    = "#3dffd4"
C3    = "#ff5c87"
C4    = "#7b61ff"
TEXT  = "#eef0fa"
MUTED = "#6b7094"
PALETTE = [C4, C1, C3, C2, "#ff9f43", "#54a0ff", "#5f27cd", "#00d2d3"]

def dark_fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=DARK)
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT)
    ax.grid(color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
    return fig, ax

def dark_figs(nrows, ncols, w=14, h=6):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=DARK)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        ax.set_facecolor(CARD)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
    return fig, axes

# ═══════════════════════════════════════════════════════════════════════
#  ROOT
# ═══════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return jsonify({
        "api": "Sales Intelligence API",
        "version": "2.0",
        "dataset": "US Retail Sales 2015–2018 · 9,800 records",
        "sections": {
            "health":     "GET  /health",
            "export": {
                "csv":      "GET  /export/csv?group=<category|region|segment|monthly>",
                "excel":    "GET  /export/excel",
                "pdf":      "GET  /export/pdf",
            },
            "ml": {
                "forecast":  "GET  /ml/forecast?months=<n>",
                "cluster":   "GET  /ml/cluster?k=<n>",
                "predict":   "POST /ml/predict  {sales, category, region, segment, ship_mode}",
                "feature_importance": "GET /ml/feature-importance",
                "anomalies": "GET  /ml/anomalies",
            },
            "viz": {
                "trend":      "GET  /viz/trend",
                "heatmap":    "GET  /viz/heatmap",
                "correlation":"GET  /viz/correlation",
                "forecast_plot": "GET /viz/forecast?months=<n>",
                "cluster_plot":  "GET /viz/cluster?k=<n>",
            },
            "clean": {
                "summary":   "GET  /clean/summary",
                "report":    "GET  /clean/report",
                "apply":     "GET  /clean/apply",
            }
        }
    })


@app.route("/health")
def health():
    df = load_data()
    return jsonify({
        "status": "ok",
        "rows": len(df),
        "columns": list(df.columns),
        "date_range": {
            "start": str(df["Order Date"].min().date()),
            "end":   str(df["Order Date"].max().date())
        },
        "total_sales": round(df["Sales"].sum(), 2),
        "null_counts": df.isnull().sum().to_dict()
    })


# ═══════════════════════════════════════════════════════════════════════
#  ① EXPORT ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════

@app.route("/export/csv")
def export_csv():
    """
    Export aggregated CSV.
    ?group=category | region | segment | monthly | subcat
    Default: full cleaned dataset
    """
    df = load_data()
    group = request.args.get("group", "full").lower()

    if group == "category":
        out = df.groupby("Category").agg(
            Total_Sales=("Sales", "sum"),
            Orders=("Order ID", "nunique"),
            Customers=("Customer ID", "nunique"),
            Avg_Order=("Sales", "mean"),
            Max_Sale=("Sales", "max")
        ).reset_index().round(2)
    elif group == "region":
        out = df.groupby("Region").agg(
            Total_Sales=("Sales", "sum"),
            Orders=("Order ID", "nunique"),
            Customers=("Customer ID", "nunique"),
        ).reset_index().round(2)
    elif group == "segment":
        out = df.groupby("Segment").agg(
            Total_Sales=("Sales", "sum"),
            Orders=("Order ID", "nunique"),
        ).reset_index().round(2)
    elif group == "monthly":
        out = df.groupby("YearMonth").agg(
            Total_Sales=("Sales", "sum"),
            Orders=("Order ID", "nunique"),
        ).reset_index().sort_values("YearMonth").round(2)
    elif group == "subcat":
        out = df.groupby(["Category", "Sub-Category"]).agg(
            Total_Sales=("Sales", "sum"),
            Orders=("Order ID", "nunique"),
        ).reset_index().sort_values("Total_Sales", ascending=False).round(2)
    else:
        out = df.drop(columns=["Year", "Month", "Quarter", "YearMonth", "DaysToShip"], errors="ignore")

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"sales_{group}_{datetime.now().strftime('%Y%m%d')}.csv"
    )


@app.route("/export/excel")
def export_excel():
    """
    Multi-sheet styled Excel workbook with embedded charts.
    """
    df = load_data()
    buf = io.BytesIO()
    wb = openpyxl.Workbook()

    HEADER_FILL = PatternFill("solid", fgColor="0D0F1E")
    ACCENT_FILL = PatternFill("solid", fgColor="2A1F6E")
    HEADER_FONT = Font(bold=True, color="E4FF3D", name="Calibri", size=11)
    BODY_FONT   = Font(color="EEF0FA", name="Calibri", size=10)
    ALT_FILL    = PatternFill("solid", fgColor="12141F")
    THIN = Border(
        left=Side(style="thin", color="1E2235"),
        right=Side(style="thin", color="1E2235"),
        top=Side(style="thin", color="1E2235"),
        bottom=Side(style="thin", color="1E2235"),
    )

    def style_sheet(ws, headers):
        for col_num, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_num, value=header)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = THIN
        ws.row_dimensions[1].height = 24

    def fill_rows(ws, data_rows, start_row=2):
        for r, row in enumerate(data_rows, start_row):
            fill = ALT_FILL if r % 2 == 0 else PatternFill("solid", fgColor="0E1019")
            for c, val in enumerate(row, 1):
                cell = ws.cell(row=r, column=c, value=val)
                cell.fill = fill
                cell.font = BODY_FONT
                cell.border = THIN
                cell.alignment = Alignment(horizontal="right" if isinstance(val, (int,float)) else "left")

    # ── Sheet 1: Summary KPIs ──
    ws1 = wb.active
    ws1.title = "📊 KPI Summary"
    ws1.sheet_view.showGridLines = False
    ws1.sheet_properties.tabColor = "E4FF3D"

    kpi_headers = ["Metric", "Value"]
    style_sheet(ws1, kpi_headers)
    kpis = [
        ("Total Revenue ($)", round(df["Sales"].sum(), 2)),
        ("Total Orders", df["Order ID"].nunique()),
        ("Total Customers", df["Customer ID"].nunique()),
        ("Avg Order Value ($)", round(df.groupby("Order ID")["Sales"].sum().mean(), 2)),
        ("Max Single Sale ($)", round(df["Sales"].max(), 2)),
        ("Top Category", df.groupby("Category")["Sales"].sum().idxmax()),
        ("Top Region", df.groupby("Region")["Sales"].sum().idxmax()),
        ("Top State", df.groupby("State")["Sales"].sum().idxmax()),
        ("Top Customer", df.groupby("Customer Name")["Sales"].sum().idxmax()),
        ("Best Year", int(df.groupby("Year")["Sales"].sum().idxmax())),
        ("Avg Days to Ship", round(df["DaysToShip"].mean(), 1)),
    ]
    fill_rows(ws1, kpis)
    ws1.column_dimensions["A"].width = 28
    ws1.column_dimensions["B"].width = 22

    # ── Sheet 2: Category Analysis ──
    ws2 = wb.create_sheet("📦 Category")
    ws2.sheet_view.showGridLines = False
    cat_df = df.groupby("Category").agg(
        Total_Sales=("Sales","sum"), Orders=("Order ID","nunique"),
        Avg_Sale=("Sales","mean"), Max_Sale=("Sales","max")
    ).reset_index().round(2)
    hdrs = ["Category","Total Sales","Orders","Avg Sale","Max Sale"]
    style_sheet(ws2, hdrs)
    fill_rows(ws2, cat_df.values.tolist())
    for col in ["A","B","C","D","E"]:
        ws2.column_dimensions[col].width = 18

    # ── Sheet 3: Monthly Trend ──
    ws3 = wb.create_sheet("📈 Monthly Trend")
    ws3.sheet_view.showGridLines = False
    monthly = df.groupby("YearMonth")["Sales"].sum().reset_index().sort_values("YearMonth")
    style_sheet(ws3, ["Year-Month", "Total Sales ($)"])
    fill_rows(ws3, monthly.values.tolist())
    ws3.column_dimensions["A"].width = 16
    ws3.column_dimensions["B"].width = 18

    # Add Line Chart
    lc = LineChart()
    lc.title = "Monthly Revenue Trend"
    lc.style = 10
    lc.height = 12
    lc.width  = 22
    data_ref = Reference(ws3, min_col=2, min_row=1, max_row=len(monthly)+1)
    cats_ref  = Reference(ws3, min_col=1, min_row=2, max_row=len(monthly)+1)
    lc.add_data(data_ref, titles_from_data=True)
    lc.set_categories(cats_ref)
    ws3.add_chart(lc, "D2")

    # ── Sheet 4: Regional ──
    ws4 = wb.create_sheet("🌍 Regional")
    ws4.sheet_view.showGridLines = False
    reg_df = df.groupby(["Region","Category"])["Sales"].sum().reset_index().round(2)
    style_sheet(ws4, ["Region","Category","Total Sales"])
    fill_rows(ws4, reg_df.values.tolist())
    for col in ["A","B","C"]:
        ws4.column_dimensions[col].width = 18

    # ── Sheet 5: Top Customers ──
    ws5 = wb.create_sheet("👤 Top Customers")
    ws5.sheet_view.showGridLines = False
    cust_df = df.groupby("Customer Name")["Sales"].sum().reset_index()\
                .sort_values("Sales", ascending=False).head(20).round(2)
    cust_df["Rank"] = range(1, len(cust_df)+1)
    cust_df = cust_df[["Rank","Customer Name","Sales"]]
    style_sheet(ws5, ["Rank","Customer Name","Total Sales ($)"])
    fill_rows(ws5, cust_df.values.tolist())
    for col, w in zip(["A","B","C"],[8,26,18]):
        ws5.column_dimensions[col].width = w

    # ── Sheet 6: Raw Cleaned Data ──
    ws6 = wb.create_sheet("📋 Raw Data")
    ws6.sheet_view.showGridLines = False
    raw = df.drop(columns=["Year","Month","Quarter","YearMonth"], errors="ignore")
    style_sheet(ws6, list(raw.columns))
    fill_rows(ws6, raw.values.tolist())
    for i, col in enumerate(raw.columns, 1):
        ws6.column_dimensions[openpyxl.utils.get_column_letter(i)].width = 16

    wb.save(buf)
    buf.seek(0)
    return send_file(buf, mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     as_attachment=True, download_name="sales_intelligence.xlsx")


@app.route("/export/pdf")
def export_pdf():
    """
    Styled PDF report: Executive Summary + tables.
    """
    df = load_data()
    buf = io.BytesIO()

    doc = SimpleDocTemplate(buf, pagesize=landscape(A4),
                            leftMargin=1.5*cm, rightMargin=1.5*cm,
                            topMargin=1.5*cm, bottomMargin=1.5*cm)
    styles = getSampleStyleSheet()
    elems  = []

    DARK_COL = rl_colors.HexColor("#07080d")
    ACC1     = rl_colors.HexColor("#e4ff3d")
    ACC2     = rl_colors.HexColor("#7b61ff")
    ACC3     = rl_colors.HexColor("#3dffd4")
    LIGHT    = rl_colors.HexColor("#eef0fa")
    MID      = rl_colors.HexColor("#1e2235")

    title_style = ParagraphStyle("Title", parent=styles["Normal"],
        fontSize=22, textColor=ACC1, alignment=TA_CENTER,
        fontName="Helvetica-Bold", spaceAfter=4)
    sub_style = ParagraphStyle("Sub", parent=styles["Normal"],
        fontSize=10, textColor=rl_colors.HexColor("#6b7094"),
        alignment=TA_CENTER, spaceAfter=16)
    sec_style = ParagraphStyle("Sec", parent=styles["Normal"],
        fontSize=13, textColor=ACC2, fontName="Helvetica-Bold",
        spaceBefore=14, spaceAfter=6)
    body_style = ParagraphStyle("Body", parent=styles["Normal"],
        fontSize=9, textColor=LIGHT, leading=14)

    def make_table(header_row, data_rows, col_widths=None):
        table_data = [header_row] + data_rows
        t = Table(table_data, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("BACKGROUND",    (0,0), (-1,0),  DARK_COL),
            ("TEXTCOLOR",     (0,0), (-1,0),  ACC1),
            ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0,0), (-1,0),  9),
            ("ALIGN",         (0,0), (-1,-1), "CENTER"),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [rl_colors.HexColor("#0e1019"),
                                               rl_colors.HexColor("#12141f")]),
            ("TEXTCOLOR",     (0,1), (-1,-1), LIGHT),
            ("FONTSIZE",      (0,1), (-1,-1), 8),
            ("GRID",          (0,0), (-1,-1), 0.4, MID),
            ("TOPPADDING",    (0,0), (-1,-1), 5),
            ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ]
        t.setStyle(TableStyle(style_cmds))
        return t

    # Title block
    elems.append(Paragraph("SALES INTELLIGENCE REPORT", title_style))
    elems.append(Paragraph(f"US Retail · 2015–2018 · Generated {datetime.now().strftime('%d %b %Y, %H:%M')}", sub_style))
    elems.append(HRFlowable(width="100%", thickness=1, color=MID))
    elems.append(Spacer(1, 0.3*cm))

    # KPIs
    elems.append(Paragraph("Executive KPIs", sec_style))
    kpi_data = [
        ["$2,261,537", "4,922", "793", "$459.48", "Technology"],
        ["Total Revenue", "Total Orders", "Customers", "Avg Order Value", "Top Category"]
    ]
    kpi_table = Table(kpi_data, colWidths=[5.5*cm]*5)
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), ACC2),
        ("TEXTCOLOR",   (0,0), (-1,0), LIGHT),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,0), 14),
        ("BACKGROUND",  (0,1), (-1,1), DARK_COL),
        ("TEXTCOLOR",   (0,1), (-1,1), rl_colors.HexColor("#6b7094")),
        ("FONTSIZE",    (0,1), (-1,1), 8),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("GRID",        (0,0), (-1,-1), 0.4, MID),
        ("TOPPADDING",  (0,0), (-1,-1), 7),
        ("BOTTOMPADDING",(0,0), (-1,-1), 7),
    ]))
    elems.append(kpi_table)
    elems.append(Spacer(1, 0.4*cm))

    # Category table
    elems.append(Paragraph("Revenue by Category", sec_style))
    cat_df = df.groupby("Category").agg(
        Total_Sales=("Sales","sum"), Orders=("Order ID","nunique"),
        Avg_Sale=("Sales","mean"), Share=("Sales","sum")
    ).reset_index()
    total = cat_df["Total_Sales"].sum()
    cat_rows = [[r["Category"], f"${r['Total_Sales']:,.2f}",
                 str(int(r["Orders"])), f"${r['Avg_Sale']:,.2f}",
                 f"{r['Total_Sales']/total*100:.1f}%"] for _, r in cat_df.iterrows()]
    elems.append(make_table(["Category","Total Sales","Orders","Avg Sale","Share %"],
                             cat_rows, [5*cm,4*cm,3*cm,4*cm,3*cm]))
    elems.append(Spacer(1, 0.4*cm))

    # Regional table
    elems.append(Paragraph("Revenue by Region", sec_style))
    reg_df = df.groupby("Region")["Sales"].sum().reset_index().sort_values("Sales", ascending=False)
    reg_rows = [[r["Region"], f"${r['Sales']:,.2f}", f"{r['Sales']/total*100:.1f}%"]
                for _, r in reg_df.iterrows()]
    elems.append(make_table(["Region","Total Sales","Share %"], reg_rows, [6*cm,6*cm,6*cm]))
    elems.append(Spacer(1, 0.4*cm))

    # Top 10 customers
    elems.append(Paragraph("Top 10 Customers by Lifetime Value", sec_style))
    cust_df = df.groupby("Customer Name")["Sales"].sum().reset_index()\
               .sort_values("Sales", ascending=False).head(10)
    cust_rows = [[str(i+1), r["Customer Name"], f"${r['Sales']:,.2f}"]
                 for i, (_, r) in enumerate(cust_df.iterrows())]
    elems.append(make_table(["#","Customer Name","Total Sales"], cust_rows, [2*cm,10*cm,6*cm]))
    elems.append(Spacer(1, 0.4*cm))

    # Top products
    elems.append(Paragraph("Top 10 Products by Revenue", sec_style))
    prod_df = df.groupby("Product Name")["Sales"].sum().reset_index()\
               .sort_values("Sales", ascending=False).head(10)
    prod_rows = [[str(i+1), r["Product Name"][:55], f"${r['Sales']:,.2f}"]
                 for i, (_, r) in enumerate(prod_df.iterrows())]
    elems.append(make_table(["#","Product Name","Total Sales"], prod_rows, [2*cm,15*cm,6*cm]))

    doc.build(elems)
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf",
                     as_attachment=True, download_name="sales_report.pdf")


# ═══════════════════════════════════════════════════════════════════════
#  ② ML ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════

@app.route("/ml/forecast")
def ml_forecast():
    """
    Time-series revenue forecast using Linear Regression on time index.
    ?months=6  (default 6, max 24)
    Returns: past monthly actuals + future forecast with confidence band.
    """
    df = load_data()
    months = min(int(request.args.get("months", 6)), 24)

    monthly = df.groupby("YearMonth")["Sales"].sum().reset_index().sort_values("YearMonth")
    monthly["t"] = np.arange(len(monthly))

    X = monthly[["t"]].values
    y = monthly["Sales"].values

    model = LinearRegression()
    model.fit(X, y)

    # Polynomial fit for better curve
    from numpy.polynomial.polynomial import Polynomial
    poly = Polynomial.fit(monthly["t"].values, y, deg=3)

    future_t  = np.arange(len(monthly), len(monthly) + months)
    future_y  = poly(future_t)
    std_resid  = np.std(y - poly(monthly["t"].values))

    # Build period labels
    last_period = pd.Period(monthly["YearMonth"].iloc[-1], freq="M")
    future_labels = [(last_period + i + 1).strftime("%Y-%m") for i in range(months)]

    return jsonify({
        "model": "Polynomial Regression (degree=3)",
        "history": {
            "labels": monthly["YearMonth"].tolist(),
            "actual": [round(v, 2) for v in y.tolist()]
        },
        "forecast": {
            "labels": future_labels,
            "predicted": [round(max(v, 0), 2) for v in future_y.tolist()],
            "lower_bound": [round(max(v - 1.96*std_resid, 0), 2) for v in future_y.tolist()],
            "upper_bound": [round(v + 1.96*std_resid, 2) for v in future_y.tolist()],
        },
        "model_metrics": {
            "r2_on_history": round(r2_score(y, poly(monthly["t"].values)), 4),
            "mae_on_history": round(mean_absolute_error(y, poly(monthly["t"].values)), 2),
            "std_residual": round(float(std_resid), 2),
        }
    })


@app.route("/ml/cluster")
def ml_cluster():
    """
    K-Means customer segmentation.
    ?k=4  (default 4, max 8)
    Returns: cluster assignments + summary stats per cluster.
    """
    df = load_data()
    k = min(int(request.args.get("k", 4)), 8)

    cust = df.groupby("Customer ID").agg(
        Total_Sales    = ("Sales",     "sum"),
        Order_Count    = ("Order ID",  "nunique"),
        Avg_Sale       = ("Sales",     "mean"),
        Max_Sale       = ("Sales",     "max"),
        Unique_Products= ("Product ID","nunique"),
        Avg_Ship_Days  = ("DaysToShip","mean"),
    ).reset_index()

    features = ["Total_Sales","Order_Count","Avg_Sale","Max_Sale","Unique_Products"]
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(cust[features])

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    cust["Cluster"] = km.fit_predict(X_scaled)

    # Inertia curve for elbow method
    inertias = {}
    for ki in range(2, min(k+4, 9)):
        inertias[ki] = KMeans(n_clusters=ki, random_state=42, n_init=10).fit(X_scaled).inertia_

    summary = cust.groupby("Cluster")[features].mean().round(2).reset_index()
    summary["Customer_Count"] = cust.groupby("Cluster").size().values

    # Label clusters by Total_Sales rank
    rank_map = {c: f"Cluster {i+1}" for i, c in
                enumerate(summary.sort_values("Total_Sales", ascending=False)["Cluster"])}
    cust["Cluster_Label"] = cust["Cluster"].map(rank_map)
    summary["Label"] = summary["Cluster"].map(rank_map)

    return jsonify({
        "k": k,
        "algorithm": "K-Means (StandardScaler features)",
        "features_used": features,
        "cluster_summary": summary.to_dict(orient="records"),
        "elbow_data": {str(k): round(v, 2) for k, v in inertias.items()},
        "sample_assignments": cust[["Customer ID","Cluster_Label","Total_Sales","Order_Count"]]
                                  .sort_values("Total_Sales", ascending=False)
                                  .head(20).to_dict(orient="records")
    })


@app.route("/ml/predict", methods=["POST"])
def ml_predict():
    """
    Predict sales for a new order using Gradient Boosting.
    Body JSON: {
        "category":  "Technology",
        "region":    "West",
        "segment":   "Consumer",
        "ship_mode": "Standard Class",
        "month":     11,
        "year":      2019
    }
    """
    df = load_data()
    body = request.get_json(force=True) or {}

    # Feature engineering
    le = LabelEncoder()
    for col in ["Category", "Sub-Category", "Region", "Segment", "Ship Mode", "State"]:
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))

    feature_cols = ["Category_enc","Region_enc","Segment_enc","Ship Mode_enc","Month","Year"]
    X = df[feature_cols]
    y = df["Sales"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingRegressor(n_estimators=120, max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    # Encode input
    def safe_encode(series, value):
        le2 = LabelEncoder()
        le2.fit(series.astype(str))
        val = str(value)
        return int(le2.transform([val])[0]) if val in le2.classes_ else 0

    input_vec = [[
        safe_encode(df["Category"],   body.get("category",  "Technology")),
        safe_encode(df["Region"],     body.get("region",    "West")),
        safe_encode(df["Segment"],    body.get("segment",   "Consumer")),
        safe_encode(df["Ship Mode"],  body.get("ship_mode", "Standard Class")),
        int(body.get("month", 6)),
        int(body.get("year",  2025)),
    ]]

    pred = model.predict(input_vec)[0]
    y_pred_test = model.predict(X_test)

    return jsonify({
        "input": body,
        "predicted_sales": round(float(pred), 2),
        "model": "Gradient Boosting Regressor",
        "model_performance": {
            "r2_score": round(r2_score(y_test, y_pred_test), 4),
            "mae":      round(mean_absolute_error(y_test, y_pred_test), 2),
        },
        "note": "Prediction based on category, region, segment, ship mode, month, year"
    })


@app.route("/ml/feature-importance")
def feature_importance():
    """
    Random Forest feature importance for predicting Sales.
    """
    df = load_data()
    le = LabelEncoder()
    for col in ["Category", "Region", "Segment", "Ship Mode"]:
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))

    feature_cols = ["Category_enc","Region_enc","Segment_enc","Ship Mode_enc","Month","Year","Quarter"]
    feature_names= ["Category","Region","Segment","Ship Mode","Month","Year","Quarter"]

    X = df[feature_cols]
    y = df["Sales"]

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    importances = rf.feature_importances_
    ranked = sorted(zip(feature_names, importances.tolist()), key=lambda x: x[1], reverse=True)

    return jsonify({
        "model": "Random Forest Regressor (100 trees)",
        "r2_score": round(r2_score(y, rf.predict(X)), 4),
        "feature_importance": [{"feature": f, "importance": round(v, 5)} for f, v in ranked]
    })


@app.route("/ml/anomalies")
def ml_anomalies():
    """
    Detect anomalous sales orders using IQR + Z-score method.
    """
    df = load_data()
    q1, q3 = df["Sales"].quantile([0.25, 0.75])
    iqr = q3 - q1
    iqr_mask = (df["Sales"] < q1 - 1.5*iqr) | (df["Sales"] > q3 + 1.5*iqr)

    z_scores = (df["Sales"] - df["Sales"].mean()) / df["Sales"].std()
    z_mask   = z_scores.abs() > 3

    anomalies = df[iqr_mask | z_mask].copy()
    anomalies["z_score"] = z_scores[iqr_mask | z_mask].round(3)
    anomalies["anomaly_type"] = np.where(
        anomalies["Sales"] > q3 + 1.5*iqr, "High Outlier", "Low Outlier"
    )

    out = anomalies[["Order ID","Product Name","Category","Sales",
                      "Region","Segment","anomaly_type","z_score"]] \
              .sort_values("Sales", ascending=False) \
              .head(30)

    return jsonify({
        "method": "IQR (1.5×) + Z-Score (|z| > 3)",
        "total_anomalies": int(len(anomalies)),
        "anomaly_rate_pct": round(len(anomalies)/len(df)*100, 2),
        "thresholds": {
            "iqr_lower": round(q1 - 1.5*iqr, 2),
            "iqr_upper": round(q3 + 1.5*iqr, 2),
            "z_score_cutoff": 3
        },
        "top_anomalies": out.to_dict(orient="records")
    })


# ═══════════════════════════════════════════════════════════════════════
#  ③ VISUALIZATION ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════

@app.route("/viz/trend")
def viz_trend():
    """Monthly revenue trend + YoY category bars in one dark-themed PNG."""
    df = load_data()
    fig, axes = dark_figs(1, 2, w=16, h=6)
    fig.suptitle("Sales Trend Analysis", color=TEXT, fontsize=14, fontweight="bold", y=1.02)

    # Left: Monthly line
    ax1 = axes[0]
    monthly = df.groupby("YearMonth")["Sales"].sum().sort_index()
    ax1.plot(range(len(monthly)), monthly.values, color=C1, linewidth=2)
    ax1.fill_between(range(len(monthly)), monthly.values, alpha=0.12, color=C1)
    ax1.set_title("Monthly Revenue", color=TEXT, fontsize=11, pad=8)
    ax1.set_xticks(range(0, len(monthly), 6))
    ax1.set_xticklabels([l for i, l in enumerate(monthly.index) if i % 6 == 0], rotation=30, ha="right")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax1.set_facecolor(CARD)

    # Right: YoY stacked
    ax2 = axes[1]
    yoy = df.groupby(["Year","Category"])["Sales"].sum().unstack()
    x   = np.arange(len(yoy))
    cols_map = {"Furniture": C3, "Office Supplies": C2, "Technology": C4}
    bottom = np.zeros(len(yoy))
    for cat, color in cols_map.items():
        if cat in yoy.columns:
            vals = yoy[cat].values
            ax2.bar(x, vals, bottom=bottom, label=cat, color=color, alpha=0.85, width=0.55)
            bottom += vals
    ax2.set_xticks(x)
    ax2.set_xticklabels(yoy.index, color=MUTED)
    ax2.set_title("YoY Revenue by Category", color=TEXT, fontsize=11, pad=8)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax2.legend(facecolor=DARK, edgecolor=GRID, labelcolor=MUTED, fontsize=8)
    ax2.set_facecolor(CARD)

    fig.tight_layout()
    return send_file(fig_to_bytes(fig), mimetype="image/png")


@app.route("/viz/heatmap")
def viz_heatmap():
    """State × Category revenue heatmap."""
    df = load_data()
    pivot = df.groupby(["State","Category"])["Sales"].sum().unstack(fill_value=0)
    top_states = df.groupby("State")["Sales"].sum().nlargest(15).index
    pivot = pivot.loc[pivot.index.isin(top_states)]

    fig, ax = dark_fig(12, 7)
    sns.heatmap(pivot/1000, ax=ax, cmap="YlOrRd", linewidths=0.5,
                linecolor=DARK, annot=True, fmt=".0f",
                cbar_kws={"shrink": 0.8, "label": "Revenue ($K)"})
    ax.set_title("Revenue Heatmap: Top 15 States × Category ($K)", color=TEXT, fontsize=13, pad=12)
    ax.set_xlabel("Category", color=MUTED)
    ax.set_ylabel("State", color=MUTED)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    return send_file(fig_to_bytes(fig), mimetype="image/png")


@app.route("/viz/correlation")
def viz_correlation():
    """Correlation matrix of numeric + encoded features."""
    df = load_data()
    le = LabelEncoder()
    for col in ["Category","Region","Segment","Ship Mode"]:
        df[col+"_enc"] = le.fit_transform(df[col].astype(str))

    corr_cols = ["Sales","Month","Year","Quarter","DaysToShip",
                 "Category_enc","Region_enc","Segment_enc","Ship Mode_enc"]
    labels = ["Sales","Month","Year","Quarter","Ship Days",
              "Category","Region","Segment","Ship Mode"]

    corr = df[corr_cols].corr()
    corr.columns = labels
    corr.index   = labels

    fig, ax = dark_fig(9, 7)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, ax=ax, mask=mask, cmap="coolwarm", center=0,
                annot=True, fmt=".2f", linewidths=0.5, linecolor=DARK,
                vmin=-1, vmax=1,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", color=TEXT, fontsize=13, pad=12)
    ax.tick_params(colors=MUTED, labelsize=9)
    fig.tight_layout()
    return send_file(fig_to_bytes(fig), mimetype="image/png")


@app.route("/viz/forecast")
def viz_forecast():
    """Forecast visualization PNG."""
    df = load_data()
    months = min(int(request.args.get("months", 12)), 24)

    monthly = df.groupby("YearMonth")["Sales"].sum().reset_index().sort_values("YearMonth")
    monthly["t"] = np.arange(len(monthly))
    t = monthly["t"]
    y = monthly["Sales"].values

    from numpy.polynomial.polynomial import Polynomial
    poly = Polynomial.fit(t.values, y, deg=3)
    resid_std = np.std(y - poly(t.values))

    future_t = np.arange(len(monthly), len(monthly) + months)
    future_y = poly(future_t)
    last_period = pd.Period(monthly["YearMonth"].iloc[-1], freq="M")
    future_labels = [(last_period + i + 1).strftime("%Y-%m") for i in range(months)]

    all_t = np.concatenate([t.values, future_t])
    all_y = np.concatenate([y, future_y])

    fig, ax = dark_fig(14, 5)
    ax.plot(t.values, y, color=C2, linewidth=2, label="Actual", zorder=3)
    ax.plot(future_t, future_y, color=C1, linewidth=2, linestyle="--", label="Forecast")
    ax.fill_between(future_t,
                    np.maximum(future_y - 1.96*resid_std, 0),
                    future_y + 1.96*resid_std,
                    alpha=0.15, color=C1, label="95% CI")
    ax.axvline(len(monthly)-1, color=MUTED, linewidth=1, linestyle=":")
    ax.text(len(monthly)-0.5, ax.get_ylim()[1]*0.95, "Forecast →",
            color=MUTED, fontsize=9, va="top")

    all_labels = monthly["YearMonth"].tolist() + future_labels
    step = max(1, len(all_labels)//10)
    ticks = list(range(0, len(all_labels), step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([all_labels[i] for i in ticks], rotation=30, ha="right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))
    ax.set_title(f"Revenue Forecast — Next {months} Months", color=TEXT, fontsize=13, pad=10)
    ax.legend(facecolor=DARK, edgecolor=GRID, labelcolor=MUTED, fontsize=9)
    fig.tight_layout()
    return send_file(fig_to_bytes(fig), mimetype="image/png")


@app.route("/viz/cluster")
def viz_cluster():
    """2D PCA cluster scatter plot."""
    from sklearn.decomposition import PCA
    df = load_data()
    k = min(int(request.args.get("k", 4)), 8)

    cust = df.groupby("Customer ID").agg(
        Total_Sales    =("Sales","sum"),
        Order_Count    =("Order ID","nunique"),
        Avg_Sale       =("Sales","mean"),
        Unique_Products=("Product ID","nunique"),
    ).reset_index()

    features = ["Total_Sales","Order_Count","Avg_Sale","Unique_Products"]
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(cust[features])

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels_arr = km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    X2d = pca.fit_transform(X_scaled)

    fig, ax = dark_fig(10, 6)
    cluster_colors = PALETTE[:k]
    for ci in range(k):
        mask = labels_arr == ci
        ax.scatter(X2d[mask, 0], X2d[mask, 1],
                   color=cluster_colors[ci], s=40, alpha=0.75, label=f"Cluster {ci+1}")

    # Centroids
    centers_2d = pca.transform(km.cluster_centers_)
    ax.scatter(centers_2d[:,0], centers_2d[:,1], color="white",
               marker="X", s=160, zorder=5, label="Centroids", edgecolors=DARK)

    ax.set_title(f"Customer Clusters (K={k}) · PCA Projection", color=TEXT, fontsize=13, pad=10)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", color=MUTED)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", color=MUTED)
    ax.legend(facecolor=DARK, edgecolor=GRID, labelcolor=MUTED, fontsize=9)
    fig.tight_layout()
    return send_file(fig_to_bytes(fig), mimetype="image/png")


# ═══════════════════════════════════════════════════════════════════════
#  ④ DATA CLEANING ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════

@app.route("/clean/summary")
def clean_summary():
    """Full data quality report — nulls, types, duplicates, outliers."""
    df_raw = pd.read_csv(DATA_PATH)

    total_rows = len(df_raw)
    dup_rows   = int(df_raw.duplicated().sum())
    null_total = int(df_raw.isnull().sum().sum())

    col_report = []
    for col in df_raw.columns:
        nulls = int(df_raw[col].isnull().sum())
        dtype = str(df_raw[col].dtype)
        unique= int(df_raw[col].nunique())
        report = {"column": col, "dtype": dtype, "nulls": nulls,
                  "null_pct": round(nulls/total_rows*100, 2), "unique_values": unique}
        if df_raw[col].dtype in [np.float64, np.int64]:
            report["min"] = round(float(df_raw[col].min()), 2)
            report["max"] = round(float(df_raw[col].max()), 2)
            report["mean"]= round(float(df_raw[col].mean()), 2)
            # Outlier count (IQR)
            q1, q3 = df_raw[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            report["outlier_count"] = int(((df_raw[col] < q1-1.5*iqr) | (df_raw[col] > q3+1.5*iqr)).sum())
        col_report.append(report)

    # Suspicious date check
    df_raw["Order Date"] = pd.to_datetime(df_raw["Order Date"], dayfirst=True, errors="coerce")
    df_raw["Ship Date"]  = pd.to_datetime(df_raw["Ship Date"],  dayfirst=True, errors="coerce")
    negative_shipping = int((df_raw["Ship Date"] < df_raw["Order Date"]).sum())
    same_day_shipping = int((df_raw["Ship Date"] == df_raw["Order Date"]).sum())

    return jsonify({
        "dataset": {"rows": total_rows, "columns": len(df_raw.columns)},
        "quality_issues": {
            "duplicate_rows": dup_rows,
            "total_null_cells": null_total,
            "negative_ship_days": negative_shipping,
            "same_day_shipped": same_day_shipping,
        },
        "column_report": col_report
    })


@app.route("/clean/report")
def clean_report():
    """Actionable cleaning recommendation list."""
    df_raw = pd.read_csv(DATA_PATH)
    df_raw["Order Date"] = pd.to_datetime(df_raw["Order Date"], dayfirst=True, errors="coerce")
    df_raw["Ship Date"]  = pd.to_datetime(df_raw["Ship Date"],  dayfirst=True, errors="coerce")

    issues = []

    # Nulls
    for col in df_raw.columns:
        n = int(df_raw[col].isnull().sum())
        if n > 0:
            issues.append({"issue": "Missing Values", "column": col,
                           "count": n, "action": f"Impute or drop {n} null rows in '{col}'"})

    # Duplicates
    dup = int(df_raw.duplicated().sum())
    if dup:
        issues.append({"issue": "Duplicate Rows", "column": "ALL",
                       "count": dup, "action": "df.drop_duplicates(inplace=True)"})

    # Postal Code as string
    issues.append({"issue": "Type Mismatch", "column": "Postal Code",
                   "count": len(df_raw), "action": "Cast Postal Code to string (leading zeros)"})

    # Numeric outliers
    q1, q3 = df_raw["Sales"].quantile([0.25, 0.75])
    iqr = q3 - q1
    out_count = int(((df_raw["Sales"] < q1-1.5*iqr) | (df_raw["Sales"] > q3+1.5*iqr)).sum())
    if out_count:
        issues.append({"issue": "Sales Outliers (IQR)", "column": "Sales",
                       "count": out_count, "action": "Cap/clip or log-transform Sales"})

    # Negative ship days
    neg = int((df_raw["Ship Date"] < df_raw["Order Date"]).sum())
    if neg:
        issues.append({"issue": "Negative Ship Days", "column": "Ship Date",
                       "count": neg, "action": "Investigate and correct reversed dates"})

    return jsonify({
        "total_issues": len(issues),
        "issues": issues,
        "clean_script_hint": "Call GET /clean/apply to receive cleaned CSV"
    })


@app.route("/clean/apply")
def clean_apply():
    """Apply all cleaning transformations and return cleaned CSV."""
    df = pd.read_csv(DATA_PATH)

    report = {"steps": []}

    # 1. Parse dates
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  dayfirst=True, errors="coerce")
    report["steps"].append("Parsed Order Date and Ship Date to datetime")

    # 2. Drop duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    dropped = before - len(df)
    report["steps"].append(f"Removed {dropped} duplicate rows")

    # 3. Fill nulls
    for col in df.select_dtypes(include="object").columns:
        n = df[col].isnull().sum()
        if n > 0:
            df[col].fillna("Unknown", inplace=True)
            report["steps"].append(f"Filled {n} nulls in '{col}' with 'Unknown'")

    for col in df.select_dtypes(include="number").columns:
        n = df[col].isnull().sum()
        if n > 0:
            df[col].fillna(df[col].median(), inplace=True)
            report["steps"].append(f"Filled {n} nulls in '{col}' with median")

    # 4. Fix Postal Code type
    df["Postal Code"] = df["Postal Code"].astype(str).str.zfill(5)
    report["steps"].append("Cast Postal Code to zero-padded string")

    # 5. Feature engineering
    df["DaysToShip"] = (df["Ship Date"] - df["Order Date"]).dt.days.clip(lower=0)
    df["Year"]       = df["Order Date"].dt.year
    df["Month"]      = df["Order Date"].dt.month
    df["Quarter"]    = df["Order Date"].dt.quarter
    df["YearMonth"]  = df["Order Date"].dt.to_period("M").astype(str)
    df["Sales_Log"]  = np.log1p(df["Sales"])
    report["steps"].append("Added DaysToShip, Year, Month, Quarter, YearMonth, Sales_Log columns")

    # 6. Clip extreme Sales outliers at 99.5th percentile
    cap = df["Sales"].quantile(0.995)
    df["Sales_Capped"] = df["Sales"].clip(upper=cap)
    report["steps"].append(f"Added Sales_Capped (clipped at 99.5th pct = ${cap:.2f})")

    report["final_shape"] = {"rows": len(df), "columns": len(df.columns)}

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    # Attach cleaning report as header comment
    header  = "# CLEANING REPORT\n"
    header += "\n".join(f"# {i+1}. {s}" for i, s in enumerate(report["steps"]))
    header += f"\n# Final shape: {report['final_shape']['rows']} rows × {report['final_shape']['columns']} cols\n\n"
    full_csv = (header + buf.getvalue()).encode()

    return send_file(
        io.BytesIO(full_csv),
        mimetype="text/csv",
        as_attachment=True,
        download_name="sales_cleaned.csv"
    )


# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(debug=True, port=5000)
