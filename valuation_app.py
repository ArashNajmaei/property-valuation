"""
Hybrid Home Valuation — three models with confidence intervals.

Enter a subject property and ~10 recent comparable sales; the app runs:
  1. Adjusted Comparable Sales (appraiser method)
  2. Hedonic Regression (log-linear OLS, prediction interval)
  3. Similarity-Weighted price-per-size (kNN-style, bootstrap interval)
and blends them (inverse-variance) into a hybrid valuation with a confidence band.

Engine functions are dependency-light (numpy/pandas only) so they can be reused
or tested outside Streamlit. scipy is used if present, else a built-in t-table.
"""
import base64
import math
from datetime import date, datetime

import numpy as np
import pandas as pd

try:
    from scipy.stats import t as _t
    def t_ppf(dof):
        return float(_t.ppf(0.975, max(1, dof)))
except Exception:  # pragma: no cover - fallback when scipy is unavailable
    _T_TABLE = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
                8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
                15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
                22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
                29: 2.045, 30: 2.042}
    def t_ppf(dof):
        d = int(max(1, dof))
        return _T_TABLE.get(d, 1.96)

Z95 = 1.959963985


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def money(v):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return f"${v:,.0f}"


def pct(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.1%}"


def years_between(sale, today):
    if isinstance(sale, (int, float)):
        return 0.0
    return (today - sale).days / 365.25


def time_adjust(price, sale_date, today, growth):
    """Bring a past sale price to 'today' at an annual growth rate."""
    yrs = years_between(sale_date, today)
    return price * ((1 + growth) ** yrs)


PRIMARY_SIZE = "building_area"   # falls back to land_size when building area absent


def _primary_size_col(df):
    if "building_area" in df and (df["building_area"] > 0).all():
        return "building_area"
    return "land_size"


# ---------------------------------------------------------------------------
# Model 1 — Adjusted Comparable Sales (appraiser method)
# ---------------------------------------------------------------------------
def model_adjusted_comps(comps, subject, adj, growth, today, recency_halflife=2.0):
    """
    adj: dict of $ per unit for each attribute difference (subject - comp).
    Returns dict with estimate, lo, hi, se, and a per-comp detail DataFrame.
    """
    rows = []
    for _, c in comps.iterrows():
        tadj_price = time_adjust(c["price"], c["sale_date"], today, growth)
        adjustments = {
            "Land": (subject["land_size"] - c["land_size"]) * adj["land"],
            "Building": (subject.get("building_area", 0) - c.get("building_area", 0)) * adj["building"],
            "Beds": (subject["beds"] - c["beds"]) * adj["bed"],
            "Baths": (subject["baths"] - c["baths"]) * adj["bath"],
            "Cars": (subject["cars"] - c["cars"]) * adj["car"],
            "Condition": (subject["condition"] - c["condition"]) * adj["condition"],
        }
        total_adj = sum(adjustments.values())
        adjusted_value = tadj_price + total_adj
        gross_adj_pct = (sum(abs(a) for a in adjustments.values()) / tadj_price) if tadj_price else np.nan
        yrs = years_between(c["sale_date"], today)
        recency_w = 0.5 ** (abs(yrs) / recency_halflife)          # newer sales weigh more
        quality_w = 1.0 / (1.0 + max(0.0, gross_adj_pct))          # less-adjusted comps weigh more
        weight = recency_w * quality_w
        rows.append({
            "Address": c.get("address", ""), "Sale price": c["price"],
            "Time-adj price": tadj_price, "Net adjustment": total_adj,
            "Adjusted value": adjusted_value, "Gross adj %": gross_adj_pct, "Weight": weight,
        })
    detail = pd.DataFrame(rows)
    w = detail["Weight"].values
    vals = detail["Adjusted value"].values
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()
    est = float(np.sum(w * vals))
    # effective sample size and weighted standard error
    n_eff = 1.0 / np.sum(w ** 2)
    var_w = float(np.sum(w * (vals - est) ** 2))
    se = math.sqrt(var_w / max(1.0, n_eff)) if n_eff > 1 else float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    tcrit = t_ppf(max(1, int(round(n_eff)) - 1))
    return {"name": "Adjusted comparables", "estimate": est, "se": se,
            "lo": est - tcrit * se, "hi": est + tcrit * se, "detail": detail}


# ---------------------------------------------------------------------------
# Model 2 — Hedonic Regression (log-linear OLS with prediction interval)
# ---------------------------------------------------------------------------
def model_hedonic(comps, subject, growth, today, feature_cols):
    df = comps.copy()
    df["tadj_price"] = [time_adjust(p, d, today, growth)
                        for p, d in zip(df["price"], df["sale_date"])]
    # keep only features that exist and vary across comps (avoid singularity)
    feats = [f for f in feature_cols if f in df and df[f].std(ddof=0) > 1e-9]
    if not feats:
        return {"name": "Hedonic regression", "estimate": np.nan, "se": np.nan,
                "lo": np.nan, "hi": np.nan, "coef": pd.DataFrame(), "r2": np.nan,
                "note": "No usable (varying) features for regression."}
    y = np.log(df["tadj_price"].values.astype(float))
    Xraw = df[feats].values.astype(float)
    X = np.column_stack([np.ones(len(df)), Xraw])
    n, p = X.shape
    dof = n - p
    if dof < 1:
        return {"name": "Hedonic regression", "estimate": np.nan, "se": np.nan,
                "lo": np.nan, "hi": np.nan, "coef": pd.DataFrame(), "r2": np.nan,
                "note": f"Too few comps ({n}) for {p} parameters — add comps or drop features."}
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    rss = float(resid @ resid)
    sigma2 = rss / dof
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss if tss > 0 else np.nan
    smearing = float(np.mean(np.exp(resid)))            # Duan's smearing (log-bias correction)
    x0 = np.array([1.0] + [float(subject.get(f, 0.0)) for f in feats])
    yhat0 = float(x0 @ beta)
    se_pred = math.sqrt(sigma2 * (1.0 + float(x0 @ XtX_inv @ x0)))
    tcrit = t_ppf(dof)
    est = math.exp(yhat0) * smearing
    lo = math.exp(yhat0 - tcrit * se_pred) * smearing
    hi = math.exp(yhat0 + tcrit * se_pred) * smearing
    coef = pd.DataFrame({
        "Feature": ["(baseline)"] + feats,
        "Coef (log)": beta,
        "% per unit": [np.nan] + [math.exp(b) - 1 for b in beta[1:]],
    })
    se_dollar = (hi - lo) / (2 * Z95)
    return {"name": "Hedonic regression", "estimate": est, "se": se_dollar,
            "lo": lo, "hi": hi, "coef": coef, "r2": r2, "dof": dof,
            "note": (f"{n} comps, {p} parameters, {dof} residual d.o.f." +
                     ("  Low d.o.f. — treat the interval as wide." if dof < 3 else ""))}


# ---------------------------------------------------------------------------
# Model 3 — Similarity-Weighted price-per-size (kNN-style, bootstrap interval)
# ---------------------------------------------------------------------------
def model_similarity(comps, subject, growth, today, geo_weight=1.0, n_boot=2000, seed=7):
    df = comps.copy().reset_index(drop=True)
    size_col = _primary_size_col(df)
    subj_size = float(subject.get(size_col, 0.0)) or 1.0
    tadj = np.array([time_adjust(p, d, today, growth) for p, d in zip(df["price"], df["sale_date"])], float)
    comp_size = df[size_col].values.astype(float)
    comp_size = np.where(comp_size <= 0, np.nan, comp_size)
    implied = tadj * (subj_size / comp_size)            # scale each comp to the subject's size

    sim_feats = [f for f in ["land_size", "building_area", "beds", "baths", "cars", "condition"]
                 if f in df and df[f].std(ddof=0) > 1e-9]
    if sim_feats:
        F = df[sim_feats].values.astype(float)
        mu, sd = F.mean(0), F.std(0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Fz = (F - mu) / sd
        s0 = (np.array([float(subject.get(f, 0.0)) for f in sim_feats]) - mu) / sd
        dist = np.sqrt(((Fz - s0) ** 2).sum(1))
    else:
        dist = np.zeros(len(df))
    if "distance_km" in df and (df["distance_km"] > 0).any():
        dist = dist + geo_weight * df["distance_km"].values.astype(float)

    valid = ~np.isnan(implied)
    implied_v = implied[valid]
    w = 1.0 / (dist[valid] + 0.5) ** 2
    if w.sum() <= 0 or implied_v.size == 0:
        return {"name": "Similarity-weighted", "estimate": np.nan, "se": np.nan,
                "lo": np.nan, "hi": np.nan, "detail": pd.DataFrame(),
                "note": "Need sizes and features to compute similarity."}
    wn = w / w.sum()
    est = float(np.sum(wn * implied_v))

    rng = np.random.default_rng(seed)
    m = implied_v.size
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, m, m)
        ww = w[idx]
        boot[b] = np.sum(ww / ww.sum() * implied_v[idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = float(np.std(boot, ddof=1))

    detail = pd.DataFrame({
        "Address": df["address"].values[valid] if "address" in df else np.arange(m),
        "Time-adj price": tadj[valid], f"{size_col}": comp_size[valid],
        "Implied value": implied_v, "Distance": dist[valid], "Weight": wn,
    })
    return {"name": "Similarity-weighted", "estimate": est, "se": se,
            "lo": float(lo), "hi": float(hi), "detail": detail,
            "note": f"Size-normalised on {size_col.replace('_', ' ')}; interval from {n_boot} bootstraps."}


# ---------------------------------------------------------------------------
# Hybrid — inverse-variance blend (with optional manual weights)
# ---------------------------------------------------------------------------
def hybrid_valuation(models, manual_weights=None):
    usable = [m for m in models if m.get("estimate") is not None
              and not (isinstance(m["estimate"], float) and math.isnan(m["estimate"]))
              and m.get("se") is not None and not math.isnan(m["se"]) and m["se"] > 0]
    if not usable:
        return {"estimate": np.nan, "lo": np.nan, "hi": np.nan, "se": np.nan,
                "weights": {}, "label": "n/a", "usable": []}
    ests = np.array([m["estimate"] for m in usable])
    ses = np.array([m["se"] for m in usable])
    if manual_weights:
        w = np.array([manual_weights.get(m["name"], 0.0) for m in usable], float)
        if w.sum() <= 0:
            w = 1.0 / ses ** 2
    else:
        w = 1.0 / ses ** 2                              # inverse-variance
    w = w / w.sum()
    point = float(np.sum(w * ests))
    within = float(np.sum((w ** 2) * (ses ** 2)))       # combined sampling variance
    between = float(np.sum(w * (ests - point) ** 2))    # model disagreement
    se = math.sqrt(within + between)
    lo, hi = point - Z95 * se, point + Z95 * se
    halfwidth = (Z95 * se) / point if point else np.nan
    label = "High" if halfwidth < 0.08 else "Medium" if halfwidth < 0.16 else "Low"
    return {"estimate": point, "lo": lo, "hi": hi, "se": se,
            "weights": {m["name"]: float(wi) for m, wi in zip(usable, w)},
            "halfwidth": halfwidth, "label": label, "usable": [m["name"] for m in usable]}


# ---------------------------------------------------------------------------
# Branded HTML valuation report
# ---------------------------------------------------------------------------
def valuation_report_html(subject, val_date, growth, models, hy):
    def row(k, v):
        return f"<tr><th>{k}</th><td>{v}</td></tr>"

    subj_rows = "".join([
        row("Address", subject.get("address", "")),
        row("Land size", f"{subject.get('land_size', 0):,.0f} m²"),
        row("Building area", f"{subject.get('building_area', 0):,.0f} m²" if subject.get("building_area") else "Not entered"),
        row("Bedrooms", subject.get("beds", "")), row("Bathrooms", f"{subject.get('baths', 0):g}"),
        row("Car spaces", subject.get("cars", "")), row("Condition (1-5)", subject.get("condition", "")),
        row("Valuation date", val_date.strftime("%d %b %Y")),
        row("Market growth (time adj.)", f"{growth:.1%} p.a."),
    ])
    mrows = ""
    for m in models:
        e = m.get("estimate")
        if e is None or (isinstance(e, float) and math.isnan(e)):
            mrows += f'<tr><td>{m["name"]}</td><td>—</td><td>—</td><td>—</td></tr>'
        else:
            w = hy["weights"].get(m["name"])
            mrows += (f'<tr><td>{m["name"]}</td><td class="num">{money(e)}</td>'
                      f'<td class="num">{money(m["lo"])} – {money(m["hi"])}</td>'
                      f'<td class="num">{(pct(w) if w else "—")}</td></tr>')

    return f"""
    <html><head><meta charset="utf-8"><title>Hybrid Valuation Report</title>
    <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{ --ink:#0F2138; --brass:#C29B4A; --slate:#55677B; --line:#E4EAF1; }}
        * {{ box-sizing:border-box; }}
        body {{ font-family:'Inter',Arial,sans-serif; max-width:820px; margin:0 auto; padding:44px 26px 60px;
            color:#1A2A3A; background:#F5F7FA; }}
        .report {{ background:#fff; border:1px solid var(--line); border-radius:16px; overflow:hidden;
            box-shadow:0 20px 50px -30px rgba(15,33,56,0.5); }}
        .head {{ display:flex; justify-content:space-between; align-items:center; gap:24px; padding:30px 34px;
            color:#EAF0F7; background:linear-gradient(120deg,var(--ink),#1C3350); border-bottom:3px solid var(--brass); }}
        .head .eyebrow {{ text-transform:uppercase; letter-spacing:0.2em; font-size:0.64rem; font-weight:600; color:var(--brass); }}
        .head .val {{ font-family:'Fraunces',serif; font-size:2.3rem; font-weight:600; color:#fff; margin-top:6px; }}
        .head .band {{ font-size:0.86rem; color:#B9C6D6; margin-top:4px; }}
        .badge {{ text-align:center; flex-shrink:0; }}
        .badge .lab {{ font-family:'Fraunces',serif; font-size:1.2rem; font-weight:600; color:#fff;
            border:3px solid var(--brass); border-radius:12px; padding:12px 16px; }}
        .badge .cap {{ margin-top:7px; text-transform:uppercase; letter-spacing:0.12em; font-size:0.62rem; color:var(--brass); }}
        .body {{ padding:14px 34px 26px; }}
        h3 {{ font-family:'Fraunces',serif; font-size:1.05rem; color:var(--ink); margin:18px 0 8px;
            padding-bottom:5px; border-bottom:1px solid var(--line); }}
        table {{ border-collapse:collapse; width:100%; }}
        th, td {{ padding:9px 11px; border-bottom:1px solid var(--line); text-align:left; font-size:0.88rem; }}
        th {{ color:var(--slate); font-weight:600; font-size:0.74rem; text-transform:uppercase; letter-spacing:0.03em; width:46%; }}
        td {{ font-weight:600; color:var(--ink); font-variant-numeric:tabular-nums; }}
        .mtable th {{ width:auto; background:#0F2138; color:#EAF0F7; }}
        .num {{ font-variant-numeric:tabular-nums; }}
        .notes {{ padding:0 34px 30px; }}
        .notes p {{ font-size:0.8rem; color:var(--slate); line-height:1.55; border-left:3px solid var(--brass);
            padding-left:13px; margin:10px 0; }}
    </style></head>
    <body><div class="report">
        <div class="head">
            <div><div class="eyebrow">Hybrid Home Valuation Report</div>
                <div class="val">{money(hy['estimate'])}</div>
                <div class="band">95% range {money(hy['lo'])} – {money(hy['hi'])} (±{pct(hy['halfwidth'])})</div></div>
            <div class="badge"><div class="lab">{hy['label']}</div><div class="cap">confidence</div></div>
        </div>
        <div class="body">
            <h3>Subject property</h3><table>{subj_rows}</table>
            <h3>Model estimates</h3>
            <table class="mtable"><tr><th>Model</th><th>Estimate</th><th>95% interval</th><th>Blend weight</th></tr>
            {mrows}
            <tr style="background:#FBF3E3"><td><b>Hybrid</b></td><td class="num"><b>{money(hy['estimate'])}</b></td>
            <td class="num"><b>{money(hy['lo'])} – {money(hy['hi'])}</b></td><td class="num">100%</td></tr></table>
        </div>
        <div class="notes">
            <p>The hybrid blends the models by inverse-variance weighting, widened for the disagreement between them.
            Confidence reflects the width of the hybrid interval relative to the estimate.</p>
            <p>Educational estimate based on the comparables and assumptions entered. Not a certified valuation,
            appraisal or financial advice. Verify comparable sales and adjustment values independently.</p>
        </div>
    </div></body></html>
    """


# ===========================================================================
# Streamlit UI  (only runs under `streamlit run`; engine above stays importable)
# ===========================================================================
if __name__ == "__main__":
    import plotly.graph_objects as go
    import plotly.io as pio
    import streamlit as st

    INK, INK2, BRASS, SLATE = "#0F2138", "#1C3350", "#C29B4A", "#55677B"
    POS, NEG, GRID = "#1F7A5C", "#A83A46", "#EDF1F6"

    _tpl = go.layout.Template()
    _tpl.layout = go.Layout(
        font=dict(family="Inter, system-ui, sans-serif", color="#1A2A3A", size=13),
        title=dict(font=dict(family="Fraunces, Georgia, serif", size=16, color=INK), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[INK, BRASS, "#4C7A99", POS, NEG],
        xaxis=dict(gridcolor=GRID, zerolinecolor="#D8E0EA", linecolor="#D8E0EA"),
        yaxis=dict(gridcolor=GRID, zerolinecolor="#D8E0EA", linecolor="rgba(0,0,0,0)"),
        margin=dict(l=8, r=8, t=52, b=8),
        hoverlabel=dict(bgcolor=INK, font_color="#fff", bordercolor=BRASS),
    )
    pio.templates["synaptive"] = _tpl
    pio.templates.default = "plotly_white+synaptive"

    st.set_page_config(page_title="Hybrid Home Valuation", page_icon="🏡", layout="wide")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
        :root{ --ink:#0F2138; --ink-2:#1C3350; --brass:#C29B4A; --paper:#F5F7FA; --surface:#fff;
            --line:#E4EAF1; --slate:#55677B; --pos:#1F7A5C; --warn:#B9821F; --neg:#A83A46; }
        html, body, [data-testid="stAppViewContainer"]{ font-family:'Inter',system-ui,sans-serif; color:#1A2A3A; }
        [data-testid="stAppViewContainer"]{ background:var(--paper); }
        .block-container{ padding-top:1.4rem; max-width:1280px; }
        h1,h2,h3,h4{ font-family:'Fraunces',Georgia,serif; color:var(--ink); letter-spacing:-0.01em; }
        [data-testid="stMarkdownContainer"] h3{ font-weight:600; font-size:1.16rem; padding-bottom:0.4rem;
            border-bottom:1px solid var(--line); }
        .hero{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:24px;
            background:radial-gradient(1200px 400px at 88% -40%, rgba(194,155,74,0.20), transparent 60%),
            linear-gradient(120deg,var(--ink) 0%,var(--ink-2) 100%); color:#EAF0F7; border-radius:18px;
            padding:26px 32px; margin-bottom:20px; border:1px solid rgba(194,155,74,0.28);
            box-shadow:0 18px 40px -24px rgba(15,33,56,0.55); }
        .hero-eyebrow{ text-transform:uppercase; letter-spacing:0.22em; font-size:0.68rem; font-weight:600;
            color:var(--brass); margin-bottom:8px; }
        .hero-val{ font-family:'Fraunces',serif; font-size:2.6rem; font-weight:600; color:#fff; line-height:1; }
        .hero-band{ font-size:0.95rem; color:#B9C6D6; margin-top:8px; }
        .hero-sub{ font-size:0.86rem; color:#93A6BC; margin-top:2px; }
        .conf{ text-align:center; }
        .conf .lab{ text-transform:uppercase; letter-spacing:0.14em; font-size:0.7rem; font-weight:700;
            padding:6px 16px; border-radius:999px; }
        .conf.High .lab{ background:rgba(31,122,92,0.20); color:#7FD6B3; border:1px solid rgba(31,122,92,0.5); }
        .conf.Medium .lab{ background:rgba(194,155,74,0.18); color:#E7D6AC; border:1px solid rgba(194,155,74,0.5); }
        .conf.Low .lab{ background:rgba(168,58,70,0.20); color:#EBA6AE; border:1px solid rgba(168,58,70,0.5); }
        .conf .cap{ font-size:0.68rem; color:#93A6BC; margin-top:6px; letter-spacing:0.05em; }
        [data-testid="stMetric"]{ background:var(--surface); border:1px solid var(--line); padding:14px 16px;
            border-radius:14px; position:relative; overflow:hidden; }
        [data-testid="stMetric"]::before{ content:""; position:absolute; top:0; left:0; right:0; height:3px; background:var(--brass); }
        [data-testid="stMetricValue"]{ font-weight:700; color:var(--ink); font-variant-numeric:tabular-nums; font-size:1.3rem; }
        [data-testid="stMetricLabel"]{ text-transform:uppercase; letter-spacing:0.08em; font-size:0.66rem !important;
            font-weight:600; color:var(--slate); }
        .good,.warn,.bad{ padding:15px 17px; border-radius:12px; border:1px solid var(--line); border-left-width:5px; }
        .good{ background:#ECF5F0; border-left-color:var(--pos); }
        .warn{ background:#FBF3E3; border-left-color:var(--warn); }
        .bad{ background:#F8ECEE; border-left-color:var(--neg); }
        [data-testid="stSidebar"]{ background:linear-gradient(180deg,#FBFCFE,#F1F4F9); border-right:1px solid var(--line); }
        [data-testid="stSidebar"] h1{ font-size:1.15rem; border-bottom:2px solid var(--brass); padding-bottom:8px; }
        [data-testid="stSidebar"] h3{ font-size:0.76rem !important; text-transform:uppercase; letter-spacing:0.1em;
            color:var(--slate); font-family:'Inter',sans-serif; font-weight:700; border:none; }
        [data-testid="stDownloadButton"] button, .stButton button{ background:var(--ink); color:#fff;
            border:1px solid var(--ink); border-radius:10px; font-weight:600; }
        [data-testid="stDownloadButton"] button:hover, .stButton button:hover{ background:var(--brass);
            border-color:var(--brass); color:var(--ink); }
        .eyebrow{ text-transform:uppercase; letter-spacing:0.16em; font-size:0.7rem; font-weight:700; color:var(--brass); }
        .lead{ color:var(--slate); font-size:0.92rem; margin:2px 0 12px; }
        </style>
        """, unsafe_allow_html=True)

    # ---------------- Sidebar: subject property + method settings ----------------
    st.sidebar.title("🏡 Subject property")
    with st.sidebar:
        s_addr = st.text_input("Address", "1b First Street, Lithgow NSW 2790")
        val_date = st.date_input("Valuation date", value=date.today())
        c1, c2 = st.columns(2)
        with c1:
            s_land = st.number_input("Land size (m²)", 0.0, value=588.0, step=10.0)
            s_beds = st.number_input("Bedrooms", 0, 15, 3)
            s_cars = st.number_input("Car spaces", 0, 15, 1)
        with c2:
            s_bldg = st.number_input("Building area (m²)", 0.0, value=190.0, step=5.0,
                                     help="Internal/living area. Enter 0 if unknown — models fall back to land size.")
            s_bath = st.number_input("Bathrooms", 0.0, 15.0, 2.0, 0.5)
            s_cond = st.slider("Condition (1 poor – 5 excellent)", 1, 5, 4)

        st.subheader("Market & method")
        mkt_growth = st.number_input("Market growth for time adjustment (% p.a.)", -20.0, 40.0, 4.0, 0.5,
            help="Brings older sales to the valuation date. Use the suburb's recent growth.") / 100

        with st.expander("Comparable-sales adjustment values ($)"):
            adj_land = st.number_input("Per m² of land", 0.0, value=800.0, step=50.0)
            adj_bldg = st.number_input("Per m² of building", 0.0, value=2000.0, step=100.0)
            adj_bed = st.number_input("Per bedroom", 0.0, value=15000.0, step=1000.0)
            adj_bath = st.number_input("Per bathroom", 0.0, value=12000.0, step=1000.0)
            adj_car = st.number_input("Per car space", 0.0, value=10000.0, step=1000.0)
            adj_cond = st.number_input("Per condition point", 0.0, value=20000.0, step=1000.0)

        with st.expander("Hedonic & similarity settings"):
            hed_feats = st.multiselect("Hedonic regression features",
                ["land_size", "building_area", "beds", "baths", "cars", "condition"],
                default=["land_size", "building_area", "baths", "condition"],
                help="Fewer features = more stable with ~10 comps. 3–4 is a good balance.")
            geo_weight = st.slider("Weight on distance (km) in similarity", 0.0, 3.0, 1.0, 0.25)

        with st.expander("Hybrid blending"):
            blend = st.radio("Blend method", ["Inverse-variance (recommended)", "Manual weights"], index=0)
            man_w = None
            if blend == "Manual weights":
                wa = st.slider("Adjusted comparables", 0.0, 1.0, 0.5, 0.05)
                wh = st.slider("Hedonic regression", 0.0, 1.0, 0.25, 0.05)
                ws = st.slider("Similarity-weighted", 0.0, 1.0, 0.25, 0.05)
                man_w = {"Adjusted comparables": wa, "Hedonic regression": wh, "Similarity-weighted": ws}

    subject = {"address": s_addr, "land_size": s_land, "building_area": s_bldg,
               "beds": s_beds, "baths": s_bath, "cars": s_cars, "condition": s_cond}
    adj = {"land": adj_land, "building": adj_bldg, "bed": adj_bed,
           "bath": adj_bath, "car": adj_car, "condition": adj_cond}

    # ---------------- Header ----------------
    st.markdown(
        f"""<div class="hero" style="padding-bottom:22px">
        <div><div class="hero-eyebrow">Hybrid Home Valuation</div>
        <div style="font-family:'Fraunces',serif;font-size:1.5rem;font-weight:600;color:#fff">{s_addr}</div>
        <div class="hero-sub">Three models &middot; confidence intervals &middot; inverse-variance hybrid &middot;
        <b style="color:var(--brass)">Dr Ash Najmaei</b></div></div></div>""",
        unsafe_allow_html=True)

    # ---------------- Comparable sales input ----------------
    st.markdown('<div class="eyebrow">Comparable sales</div>', unsafe_allow_html=True)
    st.markdown('<p class="lead">Enter up to ~10 recent sales of similar properties. Sources: state '
                'Valuer-General / land-registry bulk sales, Domain and PropTrack sold listings.</p>',
                unsafe_allow_html=True)

    sample = pd.DataFrame({
        "address": ["4 Example St", "12 Sample Ave", "7 Comparable Rd", "21 Market St", "3 Nearby Cl",
                    "18 Local Pl", "9 Similar St", "33 Recent Rd", "5 Analog Ave", "27 Proxy St"],
        "price": [590000, 615000, 640000, 572000, 605000, 660000, 598000, 625000, 583000, 648000],
        "sale_date": pd.to_datetime(["2026-06-10", "2026-05-02", "2026-06-28", "2026-03-15", "2026-04-20",
                                     "2026-07-05", "2026-02-11", "2026-06-01", "2026-05-19", "2026-07-18"]),
        "land_size": [560, 605, 640, 520, 590, 700, 545, 610, 575, 655],
        "building_area": [175, 188, 205, 160, 182, 220, 168, 195, 178, 210],
        "beds": [3, 3, 4, 3, 3, 4, 3, 4, 3, 4],
        "baths": [1, 2, 2, 1, 2, 3, 1, 2, 2, 2],
        "cars": [1, 2, 2, 1, 1, 2, 1, 2, 1, 2],
        "condition": [3, 4, 4, 3, 4, 5, 3, 4, 3, 5],
        "distance_km": [0.8, 1.2, 0.5, 2.1, 0.9, 1.6, 2.4, 0.7, 1.1, 1.9],
    })
    use_sample = st.checkbox("Start from example data (edit freely)", value=True)
    seed_df = sample if use_sample else sample.iloc[0:0].copy()

    edited = st.data_editor(
        seed_df, num_rows="dynamic", use_container_width=True, hide_index=True, key="comps",
        column_config={
            "address": st.column_config.TextColumn("Address"),
            "price": st.column_config.NumberColumn("Sale price ($)", format="$%d", min_value=0),
            "sale_date": st.column_config.DateColumn("Sale date"),
            "land_size": st.column_config.NumberColumn("Land m²", min_value=0),
            "building_area": st.column_config.NumberColumn("Building m²", min_value=0),
            "beds": st.column_config.NumberColumn("Beds", min_value=0, step=1),
            "baths": st.column_config.NumberColumn("Baths", min_value=0, step=0.5),
            "cars": st.column_config.NumberColumn("Cars", min_value=0, step=1),
            "condition": st.column_config.NumberColumn("Condition 1-5", min_value=1, max_value=5, step=1),
            "distance_km": st.column_config.NumberColumn("Dist km", min_value=0),
        })

    # ---------------- Clean & validate ----------------
    comps = edited.copy()
    for col in ["price", "land_size", "building_area", "beds", "baths", "cars", "condition", "distance_km"]:
        if col in comps:
            comps[col] = pd.to_numeric(comps[col], errors="coerce")
    if "sale_date" in comps:
        comps["sale_date"] = pd.to_datetime(comps["sale_date"], errors="coerce").dt.date
    comps = comps.dropna(subset=["price"])
    comps = comps[comps["price"] > 0]
    comps["land_size"] = comps["land_size"].fillna(0.0)
    comps["building_area"] = comps["building_area"].fillna(0.0)
    for col, dflt in [("beds", subject["beds"]), ("baths", subject["baths"]), ("cars", subject["cars"]),
                      ("condition", subject["condition"]), ("distance_km", 0.0)]:
        comps[col] = comps[col].fillna(dflt)
    comps["sale_date"] = comps["sale_date"].fillna(val_date)

    if len(comps) < 3:
        st.markdown('<div class="warn">Enter at least 3 valid comparable sales (with a sale price) to run the '
                    'models. More comps — ideally 8–10 — give tighter, more reliable estimates.</div>',
                    unsafe_allow_html=True)
        st.stop()

    # ---------------- Run models ----------------
    m1 = model_adjusted_comps(comps, subject, adj, mkt_growth, val_date)
    m2 = model_hedonic(comps, subject, mkt_growth, val_date, hed_feats)
    m3 = model_similarity(comps, subject, mkt_growth, val_date, geo_weight)
    models = [m1, m2, m3]
    hy = hybrid_valuation(models, man_w)

    # ---------------- Hybrid hero ----------------
    lab = hy["label"]
    st.markdown(
        f"""<div class="hero {lab}">
        <div><div class="hero-eyebrow">Hybrid valuation estimate</div>
        <div class="hero-val">{money(hy['estimate'])}</div>
        <div class="hero-band">95% range&nbsp; {money(hy['lo'])} &ndash; {money(hy['hi'])}
        &nbsp;(&plusmn;{pct(hy['halfwidth'])})</div>
        <div class="hero-sub">Blended from {len(hy['usable'])} models &middot; {blend.split(' (')[0]}</div></div>
        <div class="conf {lab}"><span class="lab">{lab} confidence</span>
        <div class="cap">interval half-width {pct(hy['halfwidth'])}</div></div></div>""",
        unsafe_allow_html=True)

    a, b, c = st.columns(3)
    for col, m in zip((a, b, c), models):
        with col:
            if m.get("estimate") is not None and not (isinstance(m["estimate"], float) and math.isnan(m["estimate"])):
                w = hy["weights"].get(m["name"])
                delta = f"weight {w:.0%}" if w else "excluded"
                st.metric(m["name"], money(m["estimate"]), delta,
                          delta_color="off", help=f"95% CI {money(m['lo'])} – {money(m['hi'])}")
            else:
                st.metric(m["name"], "—", "excluded", delta_color="off")

    # ---------------- Forest plot ----------------
    st.markdown("### Model estimates and intervals")
    rows = [(m["name"], m) for m in models
            if m.get("estimate") is not None and not (isinstance(m["estimate"], float) and math.isnan(m["estimate"]))]
    fig = go.Figure()
    for i, (name, m) in enumerate(rows):
        fig.add_trace(go.Scatter(
            x=[m["estimate"]], y=[name], mode="markers",
            marker=dict(size=13, color=BRASS, line=dict(color=INK, width=1.5)),
            error_x=dict(type="data", symmetric=False,
                         array=[m["hi"] - m["estimate"]], arrayminus=[m["estimate"] - m["lo"]],
                         color=SLATE, thickness=2, width=8),
            showlegend=False, hovertemplate=f"{name}<br>%{{x:$,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[hy["estimate"]], y=["Hybrid"], mode="markers",
        marker=dict(size=17, color=INK, symbol="diamond", line=dict(color=BRASS, width=2)),
        error_x=dict(type="data", symmetric=False, array=[hy["hi"] - hy["estimate"]],
                     arrayminus=[hy["estimate"] - hy["lo"]], color=INK, thickness=2.5, width=10),
        showlegend=False, hovertemplate="Hybrid<br>%{x:$,.0f}<extra></extra>"))
    fig.add_vline(x=hy["estimate"], line=dict(color=BRASS, width=1.5, dash="dot"))
    fig.update_layout(height=300, xaxis_tickprefix="$", xaxis_tickformat=",.0f",
                      xaxis_title="Estimated value", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

    # ---------------- Dashboard handoff ----------------
    st.markdown(
        f'<div class="good">Feed the investment dashboard: use <b>{money(hy["estimate"])}</b> as the AVM estimate '
        f'and set AVM confidence to <b>{lab}</b>. The 95% range is {money(hy["lo"])} – {money(hy["hi"])}.</div>',
        unsafe_allow_html=True)

    # ---------------- Per-model detail ----------------
    t1, t2, t3 = st.tabs(["Adjusted comparables", "Hedonic regression", "Similarity-weighted"])
    with t1:
        st.caption("Each comp is time-adjusted to the valuation date, then adjusted for its differences from the "
                   "subject using your per-unit values. Weight favours recent, low-adjustment comps. Appraisers "
                   "treat comps needing large gross adjustments (>25%) as weak.")
        d = m1["detail"].copy()
        for cc in ["Sale price", "Time-adj price", "Net adjustment", "Adjusted value"]:
            d[cc] = d[cc].map(money)
        d["Gross adj %"] = d["Gross adj %"].map(pct)
        d["Weight"] = (d["Weight"] / d["Weight"].sum()).map(pct)
        st.dataframe(d, use_container_width=True, hide_index=True)
    with t2:
        st.caption("Log-linear OLS on the time-adjusted comps: log(price) on the selected features, with a "
                   "prediction interval for the subject. % per unit is the marginal effect of each feature.")
        if not m2.get("coef", pd.DataFrame()).empty:
            cf = m2["coef"].copy()
            cf["Coef (log)"] = cf["Coef (log)"].map(lambda v: f"{v:.4f}")
            cf["% per unit"] = cf["% per unit"].map(lambda v: "—" if pd.isna(v) else f"{v:+.1%}")
            st.dataframe(cf, use_container_width=True, hide_index=True)
            r2 = m2.get("r2")
            st.markdown(f"**R²** {r2:.3f} &nbsp;·&nbsp; {m2.get('note','')}" if r2 == r2 else m2.get("note", ""))
        else:
            st.markdown(f'<div class="warn">{m2.get("note","Regression unavailable.")}</div>', unsafe_allow_html=True)
    with t3:
        st.caption(m3.get("note", ""))
        if not m3.get("detail", pd.DataFrame()).empty:
            d = m3["detail"].copy()
            for cc in ["Time-adj price", "Implied value"]:
                d[cc] = d[cc].map(money)
            d["Distance"] = d["Distance"].map(lambda v: f"{v:.2f}")
            d["Weight"] = d["Weight"].map(pct)
            st.dataframe(d, use_container_width=True, hide_index=True)

    # ---------------- Export ----------------
    st.markdown("### Export")
    report = valuation_report_html(subject, val_date, mkt_growth, models, hy)
    st.download_button("⬇ Download valuation report (HTML)", report,
                       file_name=f"{s_addr.split(',')[0].replace(' ', '_')}_valuation.html",
                       mime="text/html", use_container_width=True)
    st.download_button("⬇ Download comparables (CSV)", comps.to_csv(index=False),
                       "comparables.csv", "text/csv", use_container_width=True)

    st.divider()
    st.caption("Educational valuation tool. Estimates depend entirely on the comparables and assumptions you "
               "enter and are not a certified valuation, appraisal or financial advice. Verify comparable sales "
               "and adjustment values independently before relying on any figure.")
