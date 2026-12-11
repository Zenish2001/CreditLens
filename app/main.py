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
# Router
# ---------------------------------------------------------------------------

ROUTES = {
    "Overview": page_overview,
}

try:
    ROUTES.get(page, lambda: st.info("This page is not built yet."))()
except FileNotFoundError as exc:
    st.error(f"Missing artifact: {exc}")
    st.caption("Run the notebooks in order to regenerate the artifacts.")
