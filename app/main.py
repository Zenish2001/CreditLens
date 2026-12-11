"""Credit Risk Workbench: Streamlit UI (guideline item 3).

Six screens:

  Overview            what was built and what it found
  Data Explorer       the dataset and its univariate signal
  Feature Selection   Ridge / LASSO / ElasticNet / LARS + stability selection
  Model Performance   Random Forest vs XGBoost, full vs selected features
  SHAP & Ablation     XGBoost interpretability and drop-column feature audit
  Risk Calculator     live PD / LGD prediction and Expected Loss

Numbers are read from artifacts/ produced by the three notebooks, so the app
shows exactly what the notebooks reported and starts instantly.

Colour comes from `src/theme.py`, whose three categorical slots were checked
with the data-viz palette validator (see that module's docstring).

Run:  .venv/bin/streamlit run app/main.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import theme as T  # noqa: E402
from src.config import (  # noqa: E402
    ALL_FEATURES,
    BINARY_FEATURES,
    DEFAULT_EAD,
    FIGURES_DIR,
    RESULTS_DIR,
    TARGET_SHORT,
    TARGETS,
)
from src.data import load_raw, load_split  # noqa: E402
from src.training import load_model  # noqa: E402

PD_COL, LGD_COL = TARGETS
BINARY_SET = set(BINARY_FEATURES)

st.set_page_config(
    page_title="Credit Risk Workbench",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(T.CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_raw() -> pd.DataFrame:
    return load_raw()


@st.cache_data(show_spinner=False)
def get_selected() -> dict:
    return json.loads((RESULTS_DIR / "selected_features.json").read_text())


@st.cache_data(show_spinner=False)
def get_csv(name: str, index_col=0):
    p = RESULTS_DIR / name
    return pd.read_csv(p, index_col=index_col) if p.exists() else None


@st.cache_resource(show_spinner=False)
def get_model(model_name: str, target: str, feature_set: str = "selected"):
    return load_model(model_name, target, feature_set)


@st.cache_data(show_spinner=False)
def get_split(target: str):
    return load_split(target)


@st.cache_data(show_spinner="Computing the LASSO path…")
def get_lasso_path(target: str):
    """Computed live so the path chart matches the app's own styling."""
    from sklearn.linear_model import lasso_path
    from sklearn.preprocessing import StandardScaler

    X_tr, _, y_tr, _ = load_split(target)
    Xs = StandardScaler().fit_transform(X_tr)
    alphas, coefs, _ = lasso_path(Xs, np.asarray(y_tr, dtype=float), n_alphas=110)
    return alphas, coefs, list(X_tr.columns)


@st.cache_data(show_spinner="Computing SHAP values…")
def get_shap_values(target: str):
    """TreeSHAP attributions for the selected-feature XGBoost model on test split."""
    import shap

    bundle = load_model("XGBoost", target, "selected")
    _, X_te, _, _ = load_split(target)
    Xs = X_te[bundle["features"]]
    vals = np.asarray(shap.TreeExplainer(bundle["model"]).shap_values(Xs), dtype=float)
    return vals, Xs


def plot(fig, height=360, **kw):
    fig.update_layout(**T.plotly_layout(height=height, **kw))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def tiles(items):
    """items: list of (label, value, note, accent). One grid, so every tile in
    the row gets the same width and height."""
    st.markdown(T.tile_row([T.tile(*item) for item in items]), unsafe_allow_html=True)


def header(eyebrow: str, title: str, sub: str):
    st.markdown(
        f'<div class="cr-head"><div class="cr-eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><div class='cr-sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.markdown(
    '<div class="cr-brand-block"><div class="cr-brand">Credit Risk Workbench</div>'
    '<div class="cr-brand-sub">INFO7374 · Trading System Engineering</div></div>',
    unsafe_allow_html=True,
)

# label -> (Material icon, URL slug)
NAV = {
    "Overview": ("dashboard", "overview"),
    "Data Explorer": ("table_chart", "data"),
    "Feature Selection": ("filter_alt", "features"),
    "Model Performance": ("leaderboard", "models"),
    "SHAP & Ablation": ("science", "shap"),
    "Risk Calculator": ("calculate", "calculator"),
}
PAGES = list(NAV)
_from_url = {slug: p for p, (_, slug) in NAV.items()}.get(st.query_params.get("page"), PAGES[0])
# Still a radio underneath (one rerun per click, keyboard support); theme.CSS
# hides the dots and draws each option as a menu item. The page is mirrored in
# the URL (?page=...) so a refresh or a shared link opens the same page.
page = st.sidebar.radio(
    "Navigate", PAGES, index=PAGES.index(_from_url), key="nav",
    label_visibility="collapsed", format_func=lambda p: f":material/{NAV[p][0]}: {p}",
)
st.query_params["page"] = NAV[page][1]

missing = [
    p.name for p in (
        RESULTS_DIR / "selected_features.json",
        RESULTS_DIR / "tree_model_results.csv",
        RESULTS_DIR / "eda_correlation_screen.csv",
    ) if not p.exists()
]
if missing:
    st.sidebar.error("Missing artifacts:\n" + "\n".join(f"- `{m}`" for m in missing))

# Page-specific controls render here, above the footer note. Pages run after this
# block, so without a reserved slot their widgets land below the divider.
SIDEBAR_SLOT = st.sidebar.container()

st.sidebar.divider()
_sel = get_selected()["features"]
st.sidebar.markdown(
    "<div class='cr-facts'>"
    "<b>1,000</b> synthetic borrowers<br>"
    "<b>200</b> candidate features<br>"
    f"<b>{len(_sel[PD_COL])}</b> retained for PD · <b>{len(_sel[LGD_COL])}</b> for LGD"
    "<span class='cr-facts-note'>Models are pre-trained. The 20% test split was scored once.</span>"
    "</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

def page_overview() -> None:
    df, sel = get_raw(), get_selected()["features"]
    header(
        "Final Project",
        "Default Probability &amp; Loss Given Default",
        "Two independent models over 200 anonymised loan features, reduced to a "
        "handful of real drivers, then combined into the number a lender prices "
        "against: <b>Expected Loss = PD × LGD × EAD</b>.",
    )

    res = get_csv("tree_model_results.csv", index_col=None)
    best_pd = res[res.Target == "PD"].sort_values("Test_RMSE").iloc[0]
    best_lgd = res[res.Target == "LGD"].sort_values("Test_RMSE").iloc[0]

    tiles([
        ("Features in", "200", "100 numeric · 100 binary", False),
        ("Retained for PD", f"{len(sel[PD_COL])}", f"{len(sel[PD_COL])/200:.0%} of candidates", True),
        ("Retained for LGD", f"{len(sel[LGD_COL])}", f"{len(sel[LGD_COL])/200:.0%} of candidates", True),
        ("Best test R² for PD", f"{best_pd.Test_R2:.3f}", f"{best_pd.Model} · RMSE {best_pd.Test_RMSE:.4f}", False),
        ("Best test R² for LGD", f"{best_lgd.Test_R2:.3f}", f"{best_lgd.Model} · RMSE {best_lgd.Test_RMSE:.4f}", False),
    ])

    st.markdown(T.section("How it was built"), unsafe_allow_html=True)
    st.markdown(T.grid([
        T.card(title, body, eyebrow=n) for n, title, body in [
        ("01", "Feature selection",
         "Ridge, LASSO, ElasticNet and Least Angle Regression, each behind a "
         "scaler and cross-validated. Because one LASSO fit is an unstable "
         "estimate of a feature <i>set</i>, the final call comes from "
         "<b>bootstrap stability selection</b>: 300 refits on random 50% "
         "subsamples, keeping only what survives ≥ 80% of them."),
        ("02", "Tree ensembles",
         "Random Forest and XGBoost tuned by randomized search over K-fold CV, "
         "trained on <b>both</b> the full 200 features and the selected subset. "
         "That 2×2×2 design tests whether selection discarded anything the "
         "trees could have used."),
        ("03", "This interface",
         "Explore the data, see what was selected and why, compare every model "
         "on the held-out test set, and price a single loan live in the "
         "Risk Calculator."),
    ]], cols=3), unsafe_allow_html=True)

    st.markdown(T.section("What it found"), unsafe_allow_html=True)
    a, b = st.columns([3, 2], gap="medium")
    with a:
        st.markdown(
            T.note(
                "Cutting 96% of the features made the models better",
                "Not merely cheaper. Cross-validated R² rose from 0.556 → 0.574 "
                "for PD and 0.402 → 0.421 for LGD once the noise columns were "
                "dropped, and every one of the four tree configurations improved "
                "on the held-out test set too. Two unrelated model families "
                "reached that conclusion independently.",
                "good",
            )
            + T.note(
                "PD and LGD share no drivers at all",
                "The two targets correlate at r = −0.035, and the selected sets "
                "do not overlap by a single feature. Modelling them separately "
                "is not a convenience; it is what the data calls for.",
            )
            + T.note(
                "⚠ We audited our own feature set and found a mistake in it",
                "<code>Feature_95</code> cleared the 0.80 stability rule at 0.81. "
                "A drop-column ablation shows its contribution is zero within "
                "noise, matching a known-noise control, and SHAP ranks it last of "
                "eight. PD really has <b>7</b> drivers. The 8-feature set is kept "
                "as the headline because revising a pre-registered rule after "
                "seeing test numbers would bias the reported performance.",
                "warn",
            ),
            unsafe_allow_html=True,
        )
    with b:
        for target in TARGETS:
            st.markdown(
                '<div class="cr-card" style="margin-bottom:.85rem">'
                f'<div class="cr-eyebrow">{TARGET_SHORT[target]} drivers</div>'
                f'<div style="margin:.6rem 0 .2rem">{T.chips(sel[target], BINARY_SET)}</div>'
                f'<p style="font-size:.78rem;color:{T.INK_3};margin:.4rem 0 0">'
                f'<span style="color:{T.CHIP_NUM_TEXT}">■</span> numeric &nbsp;&nbsp;'
                f'<span style="color:{T.CHIP_BIN_TEXT}">■</span> binary</p></div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Data Explorer
# ---------------------------------------------------------------------------

def page_data() -> None:
    df = get_raw()
    header(
        "Step 01",
        "Data Explorer",
        "1,000 borrowers, 202 columns, no missing values and no duplicate rows. "
        "Both targets are continuous, so this is a regression problem throughout.",
    )

    r = df[PD_COL].corr(df[LGD_COL])
    tiles([
        ("Observations", "1,000", "no missing · no duplicates", False),
        ("PD mean", f"{df[PD_COL].mean():.3f}", f"range {df[PD_COL].min():.3f}–{df[PD_COL].max():.3f}", False),
        ("LGD mean", f"{df[LGD_COL].mean():.3f}", f"range {df[LGD_COL].min():.3f}–{df[LGD_COL].max():.3f}", False),
        ("corr(PD, LGD)", f"{r:+.3f}", "effectively independent", True),
    ])

    st.markdown(T.section("Target distributions"), unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    for col, target, colour in ((c1, PD_COL, T.SERIES_1), (c2, LGD_COL, T.SERIES_2)):
        with col:
            st.markdown(f"**{TARGET_SHORT[target]}** · `{target}`")
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=df[target], nbinsx=44, marker_color=colour,
                marker_line_color=T.SURFACE, marker_line_width=1,
                hovertemplate="%{x:.3f}<br>%{y} loans<extra></extra>"))
            m = float(df[target].mean())
            # Sit the label above the plot frame: inside, it lands on the tallest
            # bar whenever the mean falls near the mode (it does for LGD).
            fig.add_vline(x=m, line_dash="dot", line_color=T.INK_2, line_width=1.5,
                          annotation_text=f"mean {m:.3f}",
                          annotation_position="top", annotation_yref="paper",
                          annotation_y=1.0, annotation_yanchor="bottom",
                          annotation_font=dict(size=11, color=T.INK_2))
            plot(fig, 300, xaxis_title=target, yaxis_title="loans", showlegend=False,
                 margin=dict(l=8, r=8, t=24, b=8))

    st.markdown(
        T.note(
            "PD is not a 0/1 label",
            "It is a continuous, right-skewed rate in (0, 1), so the task is "
            "<b>regression</b>, matching the guideline's wording. LGD is also a "
            "rate in (0, 1): the guideline calls it 'positive continuous', but "
            "empirically it runs 0.059–0.947, the standard LGD convention.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(T.section("Univariate signal screen"), unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    target = c1.radio("Target", TARGETS, horizontal=True, key="target_data",
                      format_func=lambda t: f"{TARGET_SHORT[t]} · {t}")
    k = c2.slider("Features shown", 5, 40, 15)

    screen = get_csv("eda_correlation_screen.csv")
    sel = get_selected()["features"][target]
    key = "abs_PD" if target == PD_COL else "abs_LGD"
    top = screen.sort_values(key, ascending=False).head(k).iloc[::-1]
    noise = 1.96 / np.sqrt(len(df))

    fig = go.Figure()
    fig.add_vrect(x0=-noise, x1=noise, fillcolor=T.NEUTRAL_MARK, opacity=0.5, line_width=0,
                  layer="below")
    for kind, colour in (("numeric", T.SERIES_1), ("binary", T.SERIES_2)):
        sub = top[top["kind"] == kind]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            x=sub[f"corr_{target}"], y=sub.index, orientation="h", name=kind,
            marker_color=colour, marker_line_color=T.SURFACE, marker_line_width=1,
            hovertemplate="%{y}<br>r = %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color=T.AXIS, line_width=1)
    plot(fig, 30 * k + 95, xaxis_title="Pearson correlation with target",
         barmode="overlay", bargap=0.34)

    st.caption(
        f"Shaded band is ±1.96/√n ≈ ±{noise:.3f}, where a pure-noise feature's "
        "correlation lands 95% of the time. This screen is linear, so it "
        "understates any feature acting only through curvature."
    )
    st.markdown(
        f"**Selected for {TARGET_SHORT[target]}:** &nbsp;{T.chips(sel, BINARY_SET)}",
        unsafe_allow_html=True,
    )

    with st.expander("Scale audit: why standardization is mandatory"):
        scale = get_csv("eda_scale_audit.csv")
        if scale is not None:
            ratio = scale["std"].max() / scale["std"].min()
            st.markdown(
                f"The 100 numeric features span standard deviations from "
                f"**{scale['std'].min():.2f}** to **{scale['std'].max():.2f}**, a "
                f"**{ratio:.0f}× range**. L1/L2 penalties act on raw coefficient "
                "magnitude, so unscaled, the penalty would fall almost entirely on "
                "the small-scale columns regardless of how predictive they are. "
                "Every penalized model is wrapped in `Pipeline(StandardScaler → model)`, "
                "refit inside each CV fold."
            )
            st.dataframe(scale.head(6).round(3), width="stretch")

    with st.expander("Browse the raw data"):
        st.dataframe(df.head(200), width="stretch", height=380)


# ---------------------------------------------------------------------------
# Feature Selection
# ---------------------------------------------------------------------------

def page_selection() -> None:
    header(
        "Step 02",
        "Feature Selection",
        "Ridge, LASSO, ElasticNet and Least Angle Regression, then bootstrap "
        "stability selection, which turns an unstable single fit into a decision.",
    )

    target = st.radio("Target", TARGETS, horizontal=True, key="target_features",
                      format_func=lambda t: f"{TARGET_SHORT[t]} · {t}")
    tag = TARGET_SHORT[target]
    sel_all = get_selected()
    feats = sel_all["features"][target]
    perf = get_csv(f"selector_performance_{tag}.csv")
    stab = get_csv(f"stability_{tag}.csv")

    tiles([
        ("Retained", f"{len(feats)} / 200", f"{len(feats)/200:.1%} of candidates", True),
        ("Stability threshold", f"{sel_all['threshold']:.0%}", "of bootstrap subsamples", False),
        ("Subsamples", f"{sel_all['n_boot']}", "50% draws · α re-chosen each time", False),
        ("LASSO kept at CV <span class='keep-case'>α</span>", f"{int(perf.loc['LASSO','n_selected'])}", "before stability filtering", False),
    ])

    st.markdown(T.section("The four selection methods"), unsafe_allow_html=True)
    show = perf[["n_selected", "alpha", "CV_RMSE_mean", "CV_MAE_mean", "CV_R2_mean"]].rename(
        columns={"n_selected": "Features kept", "alpha": "CV-chosen α",
                 "CV_RMSE_mean": "CV RMSE", "CV_MAE_mean": "CV MAE", "CV_R2_mean": "CV R²"})
    st.dataframe(show.round(4), width="stretch")
    st.markdown(
        T.note(
            "Ridge is the control, not a competitor",
            "L2 shrinks coefficients but never to zero, so Ridge cannot select: "
            "it keeps all 200, and each noise column adds a little variance to "
            "every prediction. Meanwhile <code>ElasticNetCV</code> independently "
            "chose <code>l1_ratio = 1.0</code>, meaning it <i>became</i> LASSO: "
            "with no correlated feature groups in this data, its ridge component "
            "had nothing to do. That is a finding, not a null result.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(T.section("Bootstrap stability selection"), unsafe_allow_html=True)
    top = stab.sort_values("LASSO", ascending=False).head(16).iloc[::-1]
    thr = sel_all["threshold"]
    kept = top["LASSO"] >= thr
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=top["LASSO"], y=top.index, orientation="h",
        marker_color=[T.SERIES_1 if k else T.NEUTRAL_MARK for k in kept],
        marker_line_color=T.SURFACE, marker_line_width=1,
        text=[f"{v:.2f}" for v in top["LASSO"]], textposition="outside",
        textfont=dict(size=10, color=T.INK_2),
        hovertemplate="%{y}<br>retained in %{x:.0%} of subsamples<extra></extra>"))
    fig.add_vline(x=thr, line_dash="dash", line_color=T.INK, line_width=1.5,
                  annotation_text=f"threshold {thr:.0%}", annotation_position="top",
                  annotation_font=dict(size=11, color=T.INK))
    plot(fig, 540, xaxis_title="fraction of subsamples that kept it",
         xaxis_range=[0, 1.14], showlegend=False, margin=dict(l=8, r=8, t=24, b=8))
    st.caption(
        "Blue = retained · grey = rejected. Every bar is direct-labelled, so the "
        "cut never rests on colour alone."
    )

    if target == PD_COL:
        st.markdown(
            T.note(
                "⚠ An honest caveat, and how it resolved",
                "<code>Feature_95</code> survives 81% against an 80% threshold, "
                "with <code>Feature_104</code> (74%) and <code>Feature_64</code> "
                "(72%) just below: the cut slices a shoulder, not a gap. The "
                "drop-column ablation settled it: removing <code>Feature_95</code> "
                "changes CV RMSE by −0.0018, zero within noise and the same "
                "magnitude as adding a feature known to be pure noise. SHAP ranks "
                "it last of eight. <b>PD really has 7 drivers.</b> The 8-feature "
                "set stays as the headline because the rule was fixed in advance, "
                "and carrying the extra feature costs nothing.",
                "warn",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            T.note(
                "✓ A clean separation",
                "Five features sit at 98–100% and the next candidate drops to 66%. "
                "Nothing lies near the threshold, so this cut is unambiguous.",
                "good",
            ),
            unsafe_allow_html=True,
        )

    st.markdown(T.section("The regularization path"), unsafe_allow_html=True)
    alphas, coefs, names = get_lasso_path(target)
    strong = np.argsort(np.abs(coefs).max(axis=1))[::-1][:8]
    loga = np.log10(alphas)

    fig = go.Figure()
    for j in range(coefs.shape[0]):
        if j not in strong:
            fig.add_trace(go.Scatter(
                x=loga, y=coefs[j], mode="lines", showlegend=False, hoverinfo="skip",
                line=dict(color=T.NEUTRAL_MARK, width=1), opacity=0.55))
    for rank, j in enumerate(strong):
        fig.add_trace(go.Scatter(
            x=loga, y=coefs[j], mode="lines", name=names[j],
            line=dict(color=T.PATH_RAMP[rank % len(T.PATH_RAMP)], width=2),
            hovertemplate=f"{names[j]}<br>log10(α) = %{{x:.2f}}<br>coef = %{{y:.4f}}<extra></extra>"))
    cv_alpha = float(perf.loc["LASSO", "alpha"])
    fig.add_vline(x=float(np.log10(cv_alpha)), line_dash="dash", line_color=T.INK,
                  line_width=1.5, annotation_text=f"CV α = {cv_alpha:.4f}",
                  annotation_font=dict(size=11, color=T.INK))
    plot(fig, 430, xaxis_title="log10(α), higher = stronger penalty",
         yaxis_title="standardized coefficient")
    st.caption(
        "Read right to left: at a heavy penalty every coefficient is zero, and as "
        "the penalty relaxes, features enter one at a time, so order of entry "
        "ranks usefulness. Grey lines are the ~190 features that never leave zero."
    )

    st.markdown(T.section("Final feature set"), unsafe_allow_html=True)
    cons = get_csv(f"selection_consensus_{tag}.csv")
    if cons is not None:
        st.dataframe(cons.loc[feats].round(3), width="stretch")


# ---------------------------------------------------------------------------
# Model Performance
# ---------------------------------------------------------------------------

def page_performance() -> None:
    header(
        "Step 03",
        "Model Performance",
        "Random Forest and XGBoost, tuned by randomized search over K-fold CV, on "
        "both the full 200 features and the selected subset. Test metrics come "
        "from the 20% split held out from the start and scored exactly once.",
    )

    res = get_csv("tree_model_results.csv", index_col=None)
    if res is None:
        st.error("`tree_model_results.csv` not found. Run notebook 03.")
        return

    tag = st.radio(
        "Target", ["PD", "LGD"], horizontal=True, key="target_models",
        format_func=lambda t: f"{t} · {'Default_Probability' if t == 'PD' else 'Loss_Given_Default'}")
    sub = res[res.Target == tag].copy()
    best = sub.sort_values("Test_RMSE").iloc[0]
    full_best = sub[sub.Features == "full"].sort_values("Test_RMSE").iloc[0]

    tiles([
        ("Best model", best["Model"], f"on {int(best['n_features'])} selected features", True),
        ("Test RMSE", f"{best.Test_RMSE:.4f}", f"MAE {best.Test_MAE:.4f}", False),
        ("Test R²", f"{best.Test_R2:.3f}", f"vs {full_best.Test_R2:.3f} using all 200", False),
        ("Tuning time", f"{best.fit_seconds:.0f}s", f"vs {full_best.fit_seconds:.0f}s using all 200", False),
    ])

    st.markdown(T.section("Full vs selected features"), unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    for col, metric, title, fmt in (
        (c1, "Test_RMSE", "Test RMSE, lower is better", ".4f"),
        (c2, "Test_R2", "Test R², higher is better", ".3f"),
    ):
        with col:
            st.markdown(f"**{title}**")
            models = ["RandomForest", "XGBoost"]
            fig = go.Figure()
            for fs, colour, label in (("full", T.NEUTRAL_MARK, "all 200 features"),
                                      ("selected", T.SERIES_1, "selected features")):
                vals = [float(sub[(sub.Model == m) & (sub.Features == fs)][metric].iloc[0]) for m in models]
                fig.add_trace(go.Bar(
                    x=models, y=vals, name=label, marker_color=colour,
                    marker_line_color=T.SURFACE, marker_line_width=2,
                    text=[format(v, fmt) for v in vals], textposition="outside",
                    textfont=dict(size=11, color=T.INK_2),
                    hovertemplate="%{x}<br>%{y:.4f}<extra></extra>"))
            plot(fig, 340, barmode="group", bargap=0.34, bargroupgap=0.06)

    st.markdown(
        T.note(
            "✓ Selection won every single time",
            "Selection improved both models on both targets, on cross-validation "
            "and on the held-out test set. Random Forest gained most: on all 200 "
            "features it drew about 60 candidates at each split, and with most "
            "features being noise, many splits went to features that only looked "
            "useful by chance. With a handful of strong features, every candidate "
            "carries signal. Tuning also ran far faster.",
            "good",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(T.section("All configurations"), unsafe_allow_html=True)
    st.dataframe(
        sub[["Model", "Features", "n_features", "CV_RMSE_mean", "CV_RMSE_sd",
             "Test_RMSE", "Test_MAE", "Test_R2"]].rename(columns={
                 "n_features": "n feat", "CV_RMSE_mean": "CV RMSE", "CV_RMSE_sd": "CV sd",
                 "Test_RMSE": "Test RMSE", "Test_MAE": "Test MAE", "Test_R2": "Test R²"}).round(4),
        hide_index=True, width="stretch")

    st.markdown(T.section("Predicted vs actual, held-out test set"), unsafe_allow_html=True)
    target = PD_COL if tag == "PD" else LGD_COL
    model_name = st.radio("Model", ["XGBoost", "RandomForest"], horizontal=True)
    bundle = get_model(model_name, target, "selected")
    _, X_te, _, y_te = get_split(target)
    pred = bundle["model"].predict(X_te[bundle["features"]])

    lo = float(min(y_te.min(), pred.min()))
    hi = float(max(y_te.max(), pred.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="perfect prediction",
        line=dict(dash="dash", color=T.AXIS, width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=y_te, y=pred, mode="markers", name="test loans",
        marker=dict(size=8, color=T.SERIES_1, opacity=0.55,
                    line=dict(width=1, color=T.SURFACE)),
        hovertemplate="actual %{x:.3f}<br>predicted %{y:.3f}<extra></extra>"))
    plot(fig, 440, xaxis_title=f"actual {target}", yaxis_title="predicted")
    st.caption(
        "Points sit flatter than the diagonal: the classic shrinkage pattern. "
        "Extreme borrowers are pulled toward the mean, so the riskiest loans are "
        "systematically under-predicted rather than randomly mis-predicted."
    )

    with st.expander("Tuned hyperparameters"):
        for _, row in sub.iterrows():
            st.markdown(f"**{row['Model']} · {row['Features']} features**")
            st.json(json.loads(row["best_params"]), expanded=False)


# ---------------------------------------------------------------------------
# SHAP & Ablation
# ---------------------------------------------------------------------------

def page_shap_ablation() -> None:
    header(
        "Step 04 · Audit",
        "SHAP &amp; Ablation",
        "Opening the XGBoost model with TreeSHAP to see how each driver moves "
        "predictions, then verifying true contribution with drop-column ablation.",
    )

    tag = st.radio(
        "Target", ["PD", "LGD"], horizontal=True, key="target_shap",
        format_func=lambda t: f"{t} · {'Default_Probability' if t == 'PD' else 'Loss_Given_Default'}",
    )
    target = PD_COL if tag == "PD" else LGD_COL
    vals, Xs = get_shap_values(target)
    feats = list(Xs.columns)

    mean_abs = pd.Series(np.abs(vals).mean(axis=0), index=feats).sort_values(ascending=False)
    top_feat = mean_abs.index[0]

    ablation = get_csv("ablation.csv", index_col=None)
    sub_ab = ablation[ablation.Target == tag].copy() if ablation is not None else None
    max_drop_feat, max_drop_val = "n/a", 0.0
    if sub_ab is not None and not sub_ab.empty:
        ref = sub_ab[sub_ab.Variant == "selected (all)"].iloc[0]
        sub_ab["delta_cv"] = sub_ab["CV_RMSE"] - ref["CV_RMSE"]
        sub_ab["delta_test"] = sub_ab["Test_RMSE"] - ref["Test_RMSE"]
        drops = sub_ab[sub_ab.Variant.str.startswith("drop ")].sort_values("delta_cv", ascending=False)
        if not drops.empty:
            max_drop_feat = drops.iloc[0]["Variant"].replace("drop ", "")
            max_drop_val = float(drops.iloc[0]["delta_cv"])

    real_count = "7 of 8" if tag == "PD" else "5 of 5"
    real_note = "Feature_95 fails ablation" if tag == "PD" else "clean separation"
    tiles([
        ("Explained model", "XGBoost", f"{len(feats)} selected features · test set", False),
        ("Top SHAP driver", top_feat, f"mean |SHAP| = {mean_abs.iloc[0]:.4f}", True),
        ("Biggest drop cost", max_drop_feat, f"+{max_drop_val:.4f} CV RMSE if removed", False),
        ("Audit verdict", real_count, real_note, True),
    ])

    st.markdown(T.section("SHAP feature attribution"), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1], gap="medium")

    with c1:
        st.markdown("**Mean |SHAP| impact on test predictions**")
        ordered = mean_abs.iloc[::-1]
        colors = [T.SERIES_2 if f in BINARY_SET else T.SERIES_1 for f in ordered.index]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=ordered.values, y=ordered.index, orientation="h",
            marker_color=colors, marker_line_color=T.SURFACE, marker_line_width=1,
            text=[f"{v:.4f}" for v in ordered.values], textposition="outside",
            textfont=dict(size=10, color=T.INK_2),
            hovertemplate="%{y}<br>mean |SHAP| = %{x:.4f}<extra></extra>",
        ))
        plot(fig, 360, xaxis_title="mean |SHAP value|",
             xaxis_range=[0, float(ordered.max()) * 1.22], showlegend=False)
        st.caption("Blue = numeric · orange = binary. Ranks drivers by average impact across the 200 test loans.")

    with c2:
        st.markdown("**Nonlinear dependence curve**")
        inspect_feat = st.radio("Inspect feature", list(mean_abs.index), horizontal=True)
        idx = feats.index(inspect_feat)
        x_vals = Xs[inspect_feat].to_numpy()
        s_vals = vals[:, idx]
        fig = go.Figure()
        fig.add_hline(y=0, line_dash="dash", line_color=T.AXIS, line_width=1.2)
        fig.add_trace(go.Scatter(
            x=x_vals, y=s_vals, mode="markers",
            marker=dict(
                size=7,
                color=T.SERIES_2 if inspect_feat in BINARY_SET else T.SERIES_1,
                opacity=0.6,
                line=dict(width=1, color=T.SURFACE),
            ),
            hovertemplate=f"{inspect_feat} = %{{x:.3f}}<br>SHAP = %{{y:+.4f}}<extra></extra>",
        ))
        extra = {"xaxis_tickvals": [0, 1]} if inspect_feat in BINARY_SET else {}
        plot(fig, 295, xaxis_title=inspect_feat, yaxis_title="SHAP contribution",
             showlegend=False, **extra)
        st.caption("Curvature shows the logistic nonlinearity that linear LASSO cannot fit directly.")

    beeswarm = FIGURES_DIR / f"03_shap_summary_{tag}.png"
    if beeswarm.exists():
        with st.expander("SHAP beeswarm summary (direction & feature values from Notebook 03)"):
            st.image(str(beeswarm), width="stretch")

    st.markdown(T.section("Drop-column ablation audit"), unsafe_allow_html=True)
    if sub_ab is None or sub_ab.empty:
        st.error("`ablation.csv` not found. Run notebook 03.")
        return

    drops = sub_ab[sub_ab.Variant.str.startswith("drop ")].copy()
    drops["feature"] = drops["Variant"].str.replace("drop ", "", regex=False)
    drops = drops.sort_values("delta_cv", ascending=True)
    bar_colors = [T.SERIES_1 if v > 0 else T.CRITICAL for v in drops["delta_cv"]]

    fig = go.Figure()
    fig.add_vline(x=0, line_color=T.AXIS, line_width=1.2)
    fig.add_trace(go.Bar(
        x=drops["delta_cv"], y=drops["feature"], orientation="h",
        marker_color=bar_colors, marker_line_color=T.SURFACE, marker_line_width=1,
        text=[f"{v:+.4f}" for v in drops["delta_cv"]], textposition="outside",
        textfont=dict(size=10, color=T.INK_2),
        hovertemplate="drop %{y}<br>Δ CV RMSE = %{x:+.4f}<extra></extra>",
    ))
    lo_x = min(-0.006, float(drops["delta_cv"].min()) * 1.35)
    hi_x = float(drops["delta_cv"].max()) * 1.22
    plot(fig, 340, xaxis_title="Δ CV RMSE when removed",
         xaxis_range=[lo_x, hi_x], showlegend=False)
    st.caption("Blue = genuine driver (removing it hurts CV RMSE) · red = zero/negative contribution.")

    if tag == "PD":
        st.markdown(
            T.note(
                "⚠ Audit finding: Feature_95 adds zero signal within noise",
                "Removing <code>Feature_95</code> slightly <i>improves</i> CV RMSE "
                "(−0.0018), matching the noise-floor fluctuation of adding back "
                "known noise (<code>Feature_146</code>), while SHAP already ranks "
                "it last of eight. PD really has <b>7</b> true drivers; the 8-feature "
                "set is kept as the headline to avoid revising a pre-registered rule on test results.",
                "warn",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            T.note(
                "✓ All five LGD drivers verified by ablation",
                "Every single LGD feature produces a positive drop-column cost on CV "
                "(led by <code>Feature_11</code> at +0.0181 RMSE), confirming the "
                "clean 5-feature stability selection.",
                "good",
            ),
            unsafe_allow_html=True,
        )

    with st.expander("Full ablation table (including near-threshold & noise controls)"):
        show_ab = sub_ab[["Variant", "k", "CV_RMSE", "delta_cv", "Test_RMSE", "delta_test", "Test_R2"]].rename(
            columns={"delta_cv": "Δ CV RMSE", "delta_test": "Δ Test RMSE",
                     "CV_RMSE": "CV RMSE", "Test_RMSE": "Test RMSE", "Test_R2": "Test R²"}
        )
        st.dataframe(show_ab.round(4), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Risk Calculator
# ---------------------------------------------------------------------------

def page_calculator() -> None:
    header(
        "Live scoring",
        "Risk Calculator",
        "Price a single loan. Adjust the drivers the models actually use and both "
        "re-score instantly. Because the PD and LGD feature sets are disjoint, "
        "moving a PD driver leaves LGD untouched, and vice versa.",
    )

    df = get_raw()
    sel = get_selected()["features"]
    with SIDEBAR_SLOT:
        model_name = st.radio("Scoring model", ["XGBoost", "RandomForest"], horizontal=True)
    pd_bundle = get_model(model_name, PD_COL, "selected")
    lgd_bundle = get_model(model_name, LGD_COL, "selected")

    c1, c2 = st.columns([3, 1], gap="medium")
    preset = c1.radio("Starting profile", ["Dataset median", "Random borrower"], horizontal=True)
    if preset == "Random borrower":
        if "row_idx" not in st.session_state:
            st.session_state.row_idx = int(np.random.randint(len(df)))
        if c2.button("Draw another", width="stretch"):
            st.session_state.row_idx = int(np.random.randint(len(df)))
        base = df.iloc[st.session_state.row_idx]
        c1.caption(f"Borrower #{st.session_state.row_idx} from the dataset.")
        profile = f"row{st.session_state.row_idx}"
    else:
        base = df[ALL_FEATURES].median()
        profile = "median"

    values: dict[str, float] = {}
    tab_pd, tab_lgd = st.container(border=True).tabs(
        [f"PD drivers ({len(sel[PD_COL])})", f"LGD drivers ({len(sel[LGD_COL])})"])

    # A keyed widget ignores a changed default value after its first render, so
    # the profile goes into the key: a new profile gets fresh widgets at its values.
    def controls(container, feats, prefix):
        with container:
            cols = container.columns(2, gap="medium")
            for i, f in enumerate(feats):
                key = f"{prefix}_{f}_{profile}"
                with cols[i % 2]:
                    if f in BINARY_SET:
                        values[f] = float(st.radio(f, [0, 1], index=int(base[f]), key=key,
                                                   horizontal=True))
                    else:
                        lo, hi = float(df[f].min()), float(df[f].max())
                        values[f] = float(st.slider(f, lo, hi, float(base[f]),
                                                    step=(hi - lo) / 200, key=key))

    controls(tab_pd, sel[PD_COL], "pd")
    controls(tab_lgd, sel[LGD_COL], "lgd")

    row = pd.Series(base[ALL_FEATURES], index=ALL_FEATURES).astype(float)
    for k, v in values.items():
        row[k] = v
    frame = row.to_frame().T

    pd_hat = float(np.clip(pd_bundle["model"].predict(frame[pd_bundle["features"]])[0], 0, 1))
    lgd_hat = float(np.clip(lgd_bundle["model"].predict(frame[lgd_bundle["features"]])[0], 0, 1))

    st.markdown(T.section("Exposure"), unsafe_allow_html=True)
    ead = st.number_input(
        "Exposure at Default (EAD)", min_value=1_000.0, max_value=10_000_000.0,
        value=float(DEFAULT_EAD), step=5_000.0, format="%0.0f",
        help="Not present in the dataset. Supply the loan's outstanding exposure.")
    el = pd_hat * lgd_hat * ead

    q90, q25 = df[PD_COL].quantile(0.90), df[PD_COL].quantile(0.25)
    if pd_hat > q90:
        pill, pill_bg, pill_fg, icon = "High risk", "rgba(58,16,17,.88)", T.CRITICAL_TEXT, "▲"
    elif pd_hat < q25:
        pill, pill_bg, pill_fg, icon = "Low risk", "rgba(9,44,16,.88)", T.SUCCESS_TEXT, "▼"
    else:
        pill, pill_bg, pill_fg, icon = "Moderate risk", "rgba(60,44,6,.88)", T.WARNING_TEXT, "●"

    st.markdown(T.section("Result"), unsafe_allow_html=True)
    h1, h2 = st.columns([2, 3], gap="medium")
    with h1:
        st.markdown(
            f'<div class="cr-hero cr-glowing">{T.GLOW}<div class="cr-hero-label">Expected Loss</div>'
            f'<div class="cr-hero-value">${el:,.0f}</div>'
            f'<div class="cr-hero-note">{el/ead:.2%} of ${ead:,.0f} exposure</div>'
            f'<div style="margin-top:.9rem"><span class="cr-pill" '
            f'style="background:{pill_bg};color:{pill_fg}">{icon}&nbsp; {pill}</span></div></div>',
            unsafe_allow_html=True,
        )
    with h2:
        tiles([
            ("Probability of Default", f"{pd_hat:.1%}", f"portfolio mean {df[PD_COL].mean():.1%}", True),
            ("Loss Given Default", f"{lgd_hat:.1%}", f"portfolio mean {df[LGD_COL].mean():.1%}", True),
        ])
        st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)
        st.latex(rf"EL = {pd_hat:.4f} \times {lgd_hat:.4f} \times {ead:,.0f} = {el:,.0f}")

    st.markdown(T.section("Where this borrower sits"), unsafe_allow_html=True)
    pct = float((df[PD_COL] < pd_hat).mean())
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df[PD_COL], nbinsx=46, marker_color=T.NEUTRAL_MARK,
        marker_line_color=T.SURFACE, marker_line_width=1, name="portfolio",
        hovertemplate="PD %{x:.3f}<br>%{y} loans<extra></extra>"))
    fig.add_vline(x=pd_hat, line_color=T.SERIES_1, line_width=3,
                  annotation_text=f"this loan · {pct:.0%} percentile",
                  annotation_font=dict(size=11, color=T.SERIES_1))
    plot(fig, 300, xaxis_title="Default_Probability across the portfolio",
         yaxis_title="loans", showlegend=False)

    st.caption(
        "Features outside the two selected driver sets stay at the chosen "
        "profile's values. The models consume only the selected features, so "
        "those columns cannot affect the prediction."
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

ROUTES = {
    "Overview": page_overview,
    "Data Explorer": page_data,
    "Feature Selection": page_selection,
    "Model Performance": page_performance,
    "SHAP & Ablation": page_shap_ablation,
    "Risk Calculator": page_calculator,
}

try:
    ROUTES[page]()
except FileNotFoundError as exc:
    st.error(f"Missing artifact: {exc}")
    st.caption("Run the notebooks in order to regenerate the artifacts.")

# Page-switch behaviour: start the new page at the top, replay the entrance
# animation on elements Streamlit reused from the previous page, and on phones
# close the overlay sidebar so the chosen page is actually visible. Streamlit
# re-runs this script whenever it remounts the element (e.g. a widget change
# adds rows above it), so it remembers the last page and acts only on a switch.
_PAGE_SWITCH_JS = """<script data-page="__SLUG__">
(() => {
  if (window.__crPage === "__SLUG__") return;
  window.__crPage = "__SLUG__";
  const main = document.querySelector('[data-testid="stMain"]');
  if (main) {
    main.scrollTo({ top: 0, behavior: "instant" });
    for (const a of main.getAnimations({ subtree: true })) {
      if (a.animationName === "crRise") { a.cancel(); a.play(); }
    }
  }
  const sidebar = document.querySelector('[data-testid="stSidebar"]');
  if (window.matchMedia("(max-width: 768px)").matches
      && sidebar && sidebar.getAttribute("aria-expanded") === "true") {
    document.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
  }
})();
</script>"""
st.html(T.BACKGROUND_JS + _PAGE_SWITCH_JS.replace("__SLUG__", NAV[page][1]),
        unsafe_allow_javascript=True)
