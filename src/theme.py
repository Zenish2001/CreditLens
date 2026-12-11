"""Design system for the Credit Risk Workbench (dark).

Colour values come from the validated reference palette, stepped for a dark
surface. The three categorical slots used here (blue / orange / aqua) were
checked with the palette validator on the card surface #151516 under
`--mode dark --pairs all`:

    Lightness band      PASS   all inside L 0.48-0.70
    Chroma floor        PASS   all >= 0.1
    CVD separation      PASS   worst all-pairs dE 12.8 (deutan)
    Normal-vision floor PASS   worst all-pairs dE 19.4
    Contrast vs surface PASS   all >= 3:1

The eight-step blue ramp for the LASSO paths passes `--ordinal` on the same
surface (monotone lightness, every gap >= 0.06, light end 2.64:1).

The chrome around the charts follows a quiet, Apple-like dark system: a
near-black page, slightly lifted cards with a hairline ring instead of
borders, system fonts with tight display tracking, segmented controls, and
ease-out motion that respects prefers-reduced-motion. Headline cards carry a
slow drifting blue glow.
"""

from __future__ import annotations

import json
from urllib.parse import quote

# --- Categorical slots (fixed order, never cycled) -------------------------
SERIES_1 = "#338ced"   # blue
SERIES_2 = "#e76624"   # orange
SERIES_3 = "#00a888"   # aqua
CATEGORICAL = [SERIES_1, SERIES_2, SERIES_3]

# Ordinal blue ramp, brightest first (rank 1 stands out most on dark).
PATH_RAMP = ["#cbe2fd", "#abcff8", "#89bcf4", "#66a8f0",
             "#4193ed", "#267ee1", "#1f6bc6", "#1758ad"]

# --- Status (reserved; always shipped with an icon or label) ---------------
GOOD = "#0aac23"
WARNING = "#fbb315"
CRITICAL = "#dc3c3d"
SUCCESS_TEXT = "#53c556"   # 8.3:1 on the card
WARNING_TEXT = "#fbb315"   # 10.1:1
CRITICAL_TEXT = "#ff7a7a"  # 7.2:1

# --- Surfaces and ink ------------------------------------------------------
SURFACE = "#151516"        # chart surface / card
SURFACE_2 = "#2c2c2e"      # raised: selected segment, tooltips
PAGE = "#0a0a0b"           # page plane
INK = "#f5f5f7"            # primary text - 16.8:1 on the card
INK_2 = "#a1a1a6"          # secondary text (axis, legend, labels) - 7.1:1
INK_3 = "#6e6e73"          # tertiary, large or decorative text only - 3.6:1
BODY = "#c7c7cc"           # paragraph text - 10.8:1
ACCENT_TEXT = "#6aabf1"    # blue for text - 7.6:1 on the card
GRID = "#2a2a2d"           # hairline gridline
AXIS = "#48484c"           # baseline
BORDER = "rgba(255,255,255,0.10)"
NEUTRAL_MARK = "#4a4a4f"   # de-emphasised marks (rejected / context)
CHIP_NUM_TEXT = "#8cbdf5"  # chip text, numeric feature - 9.3:1
CHIP_BIN_TEXT = "#f5a06e"  # chip text, binary feature - 8.8:1

FONT = ('-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI Variable Text", '
        '"Segoe UI", system-ui, Roboto, "Helvetica Neue", Arial, sans-serif')
FONT_DISPLAY = ('-apple-system, BlinkMacSystemFont, "SF Pro Display", '
                '"Segoe UI Variable Display", "Segoe UI", system-ui, Roboto, '
                '"Helvetica Neue", Arial, sans-serif')

# Sidebar toggle glyph (a window with a left pane), drawn with a CSS mask so it
# takes the button's text colour. Replaces Streamlit's double-chevron icons.
_SIDEBAR_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
    "stroke='black' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'>"
    "<rect x='3' y='4.5' width='18' height='15' rx='3.5'/><path d='M9.5 4.5v15'/>"
    "<path d='M5.9 8.6h1.3M5.9 11.2h1.3'/></svg>"
)
SIDEBAR_ICON = "data:image/svg+xml," + quote(_SIDEBAR_SVG)

# The drifting glow: blurred colour fields that sit under a card's content.
# Put GLOW inside any element with the class "cr-glowing".
GLOW = '<div class="cr-glow" aria-hidden="true"><i></i><i></i><i></i><i></i></div>'


# Radio groups play two roles. The page menu (key="nav") is drawn as sidebar
# menu items; every other radio is a horizontal choice drawn as an Apple-style
# segmented control (used instead of dropdowns, whose search box accepts typing).
NAV = '.st-key-nav [role="radiogroup"]'
SEG = '[data-testid="stElementContainer"]:not(.st-key-nav) [data-testid="stRadio"] [role="radiogroup"]'

# The card around a Plotly chart goes on its element container. Streamlit fixes
# that box to the figure height and sizes the figure to whatever space is left
# inside it, so padding there shrinks the figure to fit. Padding on the chart
# element itself would push the figure down and clip its x-axis labels.
CHART = ('[data-testid="stElementContainer"]:has(> [data-testid="stFullScreenFrame"]'
         ' > [data-testid="stPlotlyChart"])')

# ---------------------------------------------------------------------------
# Plotly template
# ---------------------------------------------------------------------------

def plotly_layout(height: int = 360, **overrides) -> dict:
    """Shared layout: recessive chrome, generous margins, consistent type."""
    layout = dict(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=INK_2),
        title_text="",
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(
            gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
            tickfont=dict(size=11, color=INK_2),
            title_font=dict(size=11, color=INK_2),
        ),
        yaxis=dict(
            gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
            tickfont=dict(size=11, color=INK_2),
            title_font=dict(size=11, color=INK_2),
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
            font=dict(size=11, color=INK_2),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=SURFACE_2, bordercolor=BORDER,
            font=dict(family=FONT, size=12, color=INK),
        ),
        bargap=0.28,
    )
    layout.update(overrides)
    return layout


# ---------------------------------------------------------------------------
# Page CSS
# ---------------------------------------------------------------------------

CSS = f"""
<style>
  :root {{
    color-scheme: dark;
    --cr-ease: cubic-bezier(.32, .72, 0, 1);        /* settle: sidebar, controls */
    --cr-ease-out: cubic-bezier(.22, 1, .36, 1);    /* entrances */
    --cr-shadow: 0 0 0 1px rgba(255,255,255,.06), 0 1px 2px rgba(0,0,0,.4), 0 10px 30px rgba(0,0,0,.35);
    --cr-shadow-lift: 0 0 0 1px rgba(255,255,255,.08), 0 2px 6px rgba(0,0,0,.45), 0 18px 44px rgba(0,0,0,.5);
    --cr-segment-bg: rgba(118,118,128,.24);
  }}

  /* ---- base ---- */
  html, body, [class*="st-"]:not([data-testid="stIconMaterial"]) {{ font-family: {FONT}; }}
  html {{ -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
          text-rendering: optimizeLegibility; }}
  /* The page is see-through down to the live background canvas (BACKGROUND_JS),
     which sits under everything; html keeps the page colour as a fallback. */
  html, body {{ background: {PAGE}; }}
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background: transparent !important; }}
  .cr-bg {{
    position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: -1;
    pointer-events: none; display: block;
  }}
  ::selection {{ background: rgba(51,140,237,.4); }}

  /* The broad font rule above also matches Streamlit's icon spans (their class
     starts with "st-"), which replaced the Material ligature font and rendered
     icon names as literal text. Restore the icon font explicitly. */
  [data-testid="stIconMaterial"],
  span.material-symbols-rounded,
  .material-icons, .material-icons-outlined {{
    font-family: "Material Symbols Rounded", "Material Icons" !important;
  }}

  /* ---- Streamlit chrome ----
     Hide Deploy, the main menu, the running indicator and the coloured top line,
     but keep the toolbar itself: in Streamlit 1.52 the button that reopens a
     collapsed sidebar lives inside it. Hiding the whole toolbar left no way to
     bring the sidebar back. The header is see-through and lets clicks pass,
     except on its buttons. */
  #MainMenu, footer,
  [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
  [data-testid="stToolbarActions"], [data-testid="stStatusWidget"],
  [data-testid="stDecoration"], [data-testid="stHeaderActionElements"] {{
    display: none !important;
  }}
  [data-testid="stHeader"] {{ background: transparent; pointer-events: none; }}
  [data-testid="stHeader"] button {{ pointer-events: auto; }}

  .block-container {{ padding-top: 3.6rem; padding-bottom: 5rem; max-width: 1240px; }}

  /* ---- type ---- */
  h1, h2, h3, h4, .cr-display {{
    font-family: {FONT_DISPLAY} !important; color: {INK};
    letter-spacing: -0.022em; font-weight: 650;
  }}
  h1 {{ font-size: clamp(2rem, 1.35rem + 1.7vw, 2.85rem); line-height: 1.07;
        font-weight: 700 !important; letter-spacing: -0.032em; }}
  h2 {{ font-size: 1.35rem; margin-top: .2rem; }}
  h3 {{ font-size: 1.08rem; }}
  p, li {{ color: {BODY}; font-size: 0.95rem; line-height: 1.6; }}
  strong, b {{ color: {INK}; }}
  [data-testid="stCaptionContainer"] p {{ color: {INK_2}; font-size: .82rem; }}
  [data-testid="stWidgetLabel"] p {{ color: {INK_2}; font-size: .84rem; font-weight: 500; }}
  a {{ color: {ACCENT_TEXT}; }}

  /* ---- page header ---- */
  .cr-head {{ margin-bottom: 2.4rem; }}
  .cr-eyebrow {{ font-size: .92rem; font-weight: 600; color: {ACCENT_TEXT};
                 letter-spacing: -.005em; margin-bottom: .45rem; }}
  .cr-sub {{ color: {INK_2}; font-size: 1.12rem; line-height: 1.5; max-width: 64ch;
             margin-top: .7rem; letter-spacing: -.01em; }}
  .cr-sub b, .cr-sub strong {{ color: {INK}; font-weight: 600; }}

  /* ---- section heading ---- */
  .cr-section {{
    font-family: {FONT_DISPLAY}; font-size: 1.28rem; font-weight: 650;
    letter-spacing: -.022em; color: {INK}; margin: 3rem 0 1rem;
  }}

  /* ---- equal-height card grid ---- */
  .cr-grid {{ display: grid; gap: 1rem; align-items: stretch; }}
  .cr-grid-3 {{ grid-template-columns: repeat(3, 1fr); }}
  .cr-grid-2 {{ grid-template-columns: repeat(2, 1fr); }}
  @media (max-width: 1100px) {{ .cr-grid-3, .cr-grid-2 {{ grid-template-columns: 1fr; }} }}

  /* ---- stat tiles ----
     One grid per row: equal columns (as many as fit, at least 160px each) and
     equal rows, so every tile is the same size even when one note wraps. */
  .cr-tiles {{
    display: grid; gap: .9rem; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    grid-auto-rows: 1fr;
  }}
  @media (max-width: 640px) {{ .cr-tiles {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .7rem; }} }}
  .cr-tile {{
    background: {SURFACE}; border-radius: 18px; padding: 1.1rem 1.25rem 1.2rem;
    height: 100%; box-sizing: border-box; box-shadow: var(--cr-shadow);
  }}
  .cr-tile-label {{ font-size: .8rem; font-weight: 500; color: {INK_2}; margin-bottom: .55rem; }}
  /* Greek letters must not be case-mapped - uppercase alpha reads as Latin "A". */
  .cr-tile-label .keep-case {{ text-transform: none; }}
  /* Shrink with the viewport so numbers fit their tile instead of splitting
     ("0.57" / "0"); long text values may still wrap rather than spill out. */
  .cr-tile-value {{
    font-family: {FONT_DISPLAY}; font-size: clamp(1.35rem, 0.95rem + 1.05vw, 2.05rem);
    font-weight: 650; color: {INK}; line-height: 1.05; letter-spacing: -.028em;
    font-variant-numeric: tabular-nums;
  }}
  .cr-tile-note {{ font-size: .8rem; color: {INK_2}; margin-top: .45rem; line-height: 1.4; }}
  .cr-accent .cr-tile-label {{ color: {ACCENT_TEXT}; }}
  .cr-accent .cr-tile-label::before {{
    content: ""; display: inline-block; width: 6px; height: 6px; border-radius: 50%;
    background: {SERIES_1}; margin: 0 .42rem .1rem 0; vertical-align: middle;
  }}
  @media (max-width: 1100px) {{ .cr-tile {{ padding: .9rem 1rem 1rem; }} }}

  /* ---- generic card ---- */
  .cr-card {{
    background: {SURFACE}; border-radius: 18px; padding: 1.45rem 1.5rem 1.5rem;
    box-shadow: var(--cr-shadow);
  }}
  .cr-card .cr-eyebrow {{ font-size: .8rem; margin-bottom: .7rem; font-variant-numeric: tabular-nums; }}
  .cr-card h4 {{ margin: 0 0 .55rem; font-size: 1.06rem; }}
  .cr-card p:last-child {{ margin-bottom: 0; }}

  /* ---- chips ---- */
  .cr-chip {{
    display: inline-block; padding: .22rem .62rem; border-radius: 999px;
    font-size: .76rem; font-weight: 600; margin: 0 .32rem .38rem 0;
  }}
  .cr-chip-num {{ background: rgba(51,140,237,.16); color: {CHIP_NUM_TEXT}; }}
  .cr-chip-bin {{ background: rgba(231,102,36,.17); color: {CHIP_BIN_TEXT}; }}

  /* ---- callouts ---- */
  .cr-note {{
    background: rgba(51,140,237,.10); padding: .95rem 1.15rem;
    border-radius: 14px; margin: .6rem 0; box-shadow: inset 0 0 0 1px rgba(51,140,237,.14);
  }}
  .cr-note.warn {{ background: rgba(251,179,21,.09); box-shadow: inset 0 0 0 1px rgba(251,179,21,.14); }}
  .cr-note.good {{ background: rgba(10,172,35,.10); box-shadow: inset 0 0 0 1px rgba(10,172,35,.16); }}
  .cr-note p {{ margin: 0; font-size: .9rem; line-height: 1.58; }}
  .cr-note-title {{ font-weight: 650; color: {INK}; font-size: .92rem; margin-bottom: .25rem; }}

  code, .cr-card code, .cr-note code {{
    background: rgba(255,255,255,.09) !important; color: {INK} !important;
    padding: .08em .38em; border-radius: 6px; font-size: .88em; font-weight: 550;
  }}

  /* ---- charts, tables, images, expanders: lifted cards on the page ---- */
  {CHART} {{
    background: {SURFACE}; border-radius: 18px; padding: .9rem 1rem .7rem;
    box-shadow: var(--cr-shadow);
  }}
  [data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; box-shadow: var(--cr-shadow); }}
  [data-testid="stImage"] img {{ border-radius: 14px; }}
  [data-testid="stExpander"] details {{
    background: {SURFACE}; border: none; border-radius: 16px; box-shadow: var(--cr-shadow);
  }}
  [data-testid="stExpander"] summary {{ padding: .9rem 1.15rem; border-radius: 16px;
                                        transition: color .2s ease; }}
  [data-testid="stExpander"] summary:hover {{ color: {ACCENT_TEXT}; }}
  [data-testid="stExpander"] summary p {{ font-weight: 600; color: inherit; }}

  /* Bordered containers (st.container(border=True)) read as cards too. */
  div[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][style*="border"],
  [data-testid="stVerticalBlockBorderWrapper"] {{
    background: {SURFACE}; border: none !important; border-radius: 20px !important;
    box-shadow: var(--cr-shadow); padding: 1.2rem 1.35rem 1.1rem !important;
  }}

  /* ---- segmented controls: horizontal radios and tabs ----
     Options sit side by side on one line; only a long list (4+ options, e.g.
     "Inspect feature") may wrap. In the narrow sidebar the control spans the
     full width and splits it into equal halves. */
  {SEG},
  .stTabs [data-baseweb="tab-list"] {{
    display: inline-flex; width: auto; flex-wrap: nowrap; gap: 2px; padding: 3px;
    border-radius: 11px; background: var(--cr-segment-bg); border: none;
  }}
  {SEG}:has(> label:nth-of-type(4)) {{ flex-wrap: wrap; }}
  [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
  [data-testid="stSidebar"] [data-testid="stRadio"] {{ width: 100% !important; }}
  [data-testid="stSidebar"] {SEG} {{ display: flex; width: 100%; }}
  [data-testid="stSidebar"] {SEG} label {{
    flex: 1 1 0; min-width: 0; display: flex; justify-content: center; padding: .4rem .4rem !important;
  }}
  [data-testid="stSidebar"] {SEG} label p {{ font-size: .82rem !important; }}
  @media (max-width: 640px) {{
    [data-testid="stElementContainer"]:has(> [data-testid="stRadio"]),
    [data-testid="stRadio"] {{ width: 100% !important; }}
    {SEG}:not(:has(> label:nth-of-type(4))) {{ display: flex; width: 100%; align-items: stretch; }}
    {SEG}:not(:has(> label:nth-of-type(4))) label {{
      flex: 1 1 0; min-width: 0; display: flex; justify-content: center; padding: .42rem .5rem;
    }}
    {SEG}:not(:has(> label:nth-of-type(4))) label p {{
      white-space: normal; text-align: center; font-size: .8rem; line-height: 1.3;
    }}
  }}
  {SEG} label {{
    margin: 0; padding: .4rem 1rem; border-radius: 8px; cursor: pointer;
    transition: background .3s var(--cr-ease), box-shadow .3s var(--cr-ease);
  }}
  {SEG} label > div:first-child {{ display: none; }}
  {SEG} label p {{
    margin: 0; font-size: .86rem; font-weight: 500; color: {INK}; white-space: nowrap;
  }}
  {SEG} label:hover {{ background: rgba(255,255,255,.07); }}
  {SEG} label:has(input:checked),
  .stTabs [aria-selected="true"] {{
    background: #636366 !important;
    box-shadow: 0 1px 3px rgba(0,0,0,.35), inset 0 0 0 .5px rgba(255,255,255,.08);
  }}
  {SEG} label:has(input:checked) p {{ font-weight: 600; }}
  {SEG} label:has(input:focus-visible) {{
    outline: 2px solid {SERIES_1}; outline-offset: 1px;
  }}
  .stTabs [data-baseweb="tab"] {{
    height: auto; padding: .42rem 1.05rem; margin: 0; border-radius: 8px; background: transparent;
    transition: background .3s var(--cr-ease), box-shadow .3s var(--cr-ease);
  }}
  .stTabs [data-baseweb="tab"] p {{ font-size: .86rem; font-weight: 500; color: {INK}; }}
  .stTabs [aria-selected="true"] p {{ font-weight: 600; }}
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
  .stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.1rem; }}

  /* ---- buttons ---- */
  [data-testid="stBaseButton-secondary"] {{
    background: rgba(51,140,237,.16); border: none; color: {ACCENT_TEXT}; font-weight: 600;
    transition: background .2s ease, transform .2s var(--cr-ease);
  }}
  [data-testid="stBaseButton-secondary"]:hover {{ background: rgba(51,140,237,.26); color: {ACCENT_TEXT}; border: none; }}
  [data-testid="stBaseButton-secondary"]:active {{ transform: scale(.97); }}
  [data-testid="stBaseButton-secondary"] p {{ color: inherit; font-weight: 600; }}

  /* ---- sliders: white thumb with a soft shadow ---- */
  [data-testid="stSlider"] [role="slider"] {{
    background: #ffffff; width: 1.3rem; height: 1.3rem;
    box-shadow: 0 1px 4px rgba(0,0,0,.5), 0 0 0 .5px rgba(0,0,0,.3);
  }}
  [data-testid="stSliderThumbValue"] {{ color: {ACCENT_TEXT}; font-weight: 600; font-size: .78rem; }}

  /* ---- sidebar ---- */
  [data-testid="stSidebar"] {{
    background: rgba(22,22,24,.82);
    -webkit-backdrop-filter: saturate(180%) blur(20px); backdrop-filter: saturate(180%) blur(20px);
    border-right: 1px solid rgba(255,255,255,.07);
    transition: transform .5s var(--cr-ease), min-width .5s var(--cr-ease),
                max-width .5s var(--cr-ease) !important;
  }}
  [data-testid="stSidebar"] hr {{ margin: 1.3rem 0 1.1rem; border-color: rgba(255,255,255,.08); }}
  /* Brand row: the name on the left and the collapse button beside it on the
     right, both centred on one 30px line. The button is Streamlit's own, so it
     is pinned over the row; the name keeps clear of it with right padding. */
  [data-testid="stSidebarHeader"] {{
    position: absolute; top: var(--cr-brand-top); right: .55rem; z-index: 3;
    height: auto; min-height: 0; padding: 0; margin: 0;
  }}
  [data-testid="stLogoSpacer"] {{ display: none; }}
  [data-testid="stSidebar"] {{ --cr-brand-top: 1.15rem; }}
  [data-testid="stSidebarUserContent"] {{ padding-top: var(--cr-brand-top); }}

  .cr-brand-block {{ padding: 0 0 1.3rem .15rem; }}
  .cr-brand {{ font-family: {FONT_DISPLAY}; font-weight: 650; font-size: 1rem; color: {INK};
               letter-spacing: -.02em; line-height: 30px; height: 30px; white-space: nowrap;
               padding-right: 1.6rem; }}
  .cr-brand-sub {{ font-size: .74rem; color: {INK_2}; margin-top: .2rem; white-space: nowrap; }}
  .cr-facts {{ font-size: .78rem; color: {INK_2}; line-height: 1.7; padding: 0 .3rem; }}
  .cr-facts b {{ color: {INK}; font-weight: 600; }}
  .cr-facts .cr-facts-note {{ display: block; margin-top: .7rem; color: {INK_3}; }}

  /* Page navigation: the sidebar radio drawn as menu items. The option's
     first child is the radio dot; the checked input marks the active page. */
  .st-key-nav, .st-key-nav [data-testid="stRadio"] {{ width: 100% !important; }}
  {NAV} {{ gap: 2px; width: 100%; }}
  {NAV} label {{
    width: 100%; margin: 0; padding: .52rem .7rem; border-radius: 10px; cursor: pointer;
    transition: background .25s var(--cr-ease), transform .2s var(--cr-ease);
  }}
  {NAV} label > div:first-child {{ display: none; }}
  {NAV} label p {{
    margin: 0; font-size: .9rem; font-weight: 500; color: {INK};
    display: flex; align-items: center; gap: .7rem;
  }}
  {NAV} label span[role="img"] {{
    font-size: 1.2rem; color: {INK_2}; transition: color .25s ease;
  }}
  {NAV} label:hover {{ background: rgba(255,255,255,.06); }}
  {NAV} label:active {{ transform: scale(.985); }}
  /* The active page: a lit blue pill with the same drifting glow as the
     headline cards, sweeping slowly back and forth behind the label. */
  {NAV} label {{ position: relative; overflow: hidden; isolation: isolate; }}
  {NAV} label:has(input:checked) {{
    background: rgba(24,62,170,.30);
    box-shadow: inset 0 0 0 1px rgba(90,150,255,.24), 0 6px 20px rgba(20,60,200,.22);
  }}
  {NAV} label:has(input:checked)::before,
  {NAV} label:has(input:checked)::after {{
    content: ""; position: absolute; z-index: -1; top: -70%; bottom: -70%;
    border-radius: 50%; pointer-events: none; will-change: transform;
  }}
  {NAV} label:has(input:checked)::before {{
    left: -25%; width: 60%;
    background: radial-gradient(closest-side, rgba(0,210,255,.55), rgba(0,210,255,0));
    filter: blur(6px); animation: crNavA 7s ease-in-out infinite alternate;
  }}
  {NAV} label:has(input:checked)::after {{
    left: 30%; width: 90%;
    background: radial-gradient(closest-side, rgba(36,104,255,.6), rgba(36,104,255,0));
    filter: blur(8px); animation: crNavB 9s ease-in-out infinite alternate;
  }}
  @keyframes crNavA {{ from {{ transform: translateX(0) scale(.9); }} to {{ transform: translateX(185%) scale(1.15); }} }}
  @keyframes crNavB {{ from {{ transform: translateX(15%); }} to {{ transform: translateX(-60%); }} }}
  {NAV} label:has(input:checked) p {{ color: {INK}; font-weight: 600; }}
  {NAV} label:has(input:checked) span[role="img"] {{ color: #8fd3ff; }}
  {NAV} label:has(input:focus-visible) {{
    outline: 2px solid {SERIES_1}; outline-offset: 1px;
  }}

  /* ---- sidebar toggle: one sidebar glyph for both directions, always visible ---- */
  [data-testid="stSidebarCollapseButton"] {{ visibility: visible !important; display: block !important; }}
  [data-testid="stSidebarCollapseButton"] button,
  [data-testid="stExpandSidebarButton"] {{
    width: 30px; height: 30px; padding: 0; border-radius: 8px; color: {INK_2};
    display: grid; place-items: center;
    transition: background .2s ease, color .2s ease, box-shadow .2s ease, transform .2s var(--cr-ease);
  }}
  [data-testid="stSidebarCollapseButton"] button > span,
  [data-testid="stExpandSidebarButton"] > span {{ display: none !important; }}
  [data-testid="stSidebarCollapseButton"] button::before,
  [data-testid="stExpandSidebarButton"]::before {{
    content: ""; width: 20px; height: 20px; background: currentColor;
    -webkit-mask: url("{SIDEBAR_ICON}") center / contain no-repeat;
    mask: url("{SIDEBAR_ICON}") center / contain no-repeat;
  }}
  [data-testid="stSidebarCollapseButton"] button:hover {{ background: rgba(255,255,255,.08); color: {INK}; }}
  [data-testid="stExpandSidebarButton"] {{
    background: rgba(36,36,38,.78);
    -webkit-backdrop-filter: saturate(180%) blur(20px); backdrop-filter: saturate(180%) blur(20px);
    box-shadow: 0 0 0 1px rgba(255,255,255,.08), 0 4px 14px rgba(0,0,0,.4);
  }}
  [data-testid="stExpandSidebarButton"]:hover {{
    background: {SURFACE_2}; color: {INK};
    box-shadow: 0 0 0 1px rgba(255,255,255,.12), 0 8px 22px rgba(0,0,0,.5);
  }}
  [data-testid="stSidebarCollapseButton"] button:active,
  [data-testid="stExpandSidebarButton"]:active {{ transform: scale(.94); }}
  [data-testid="stSidebarCollapseButton"] button:focus-visible,
  [data-testid="stExpandSidebarButton"]:focus-visible {{ outline: 2px solid {SERIES_1}; outline-offset: 2px; }}

  /* ---- hero number (risk calculator) ---- */
  .cr-hero {{
    background: {SURFACE}; border-radius: 22px; padding: 1.6rem 1.75rem 1.75rem;
    box-shadow: var(--cr-shadow-lift); min-height: 14rem; box-sizing: border-box;
    container-type: inline-size;
  }}
  .cr-hero-label {{ font-size: .86rem; font-weight: 600; color: {INK_2}; margin-bottom: .55rem; }}
  .cr-hero-value {{
    /* Sized to the card, not the window, so "$13,507" stays on one line. */
    font-family: {FONT_DISPLAY}; font-size: clamp(1.9rem, 17cqi, 3.5rem);
    font-weight: 700; color: {INK}; line-height: 1; letter-spacing: -.038em;
    font-variant-numeric: tabular-nums; white-space: nowrap;
  }}
  .cr-hero-note {{ font-size: .9rem; color: {INK_2}; margin-top: .6rem; }}
  .cr-pill {{ display: inline-flex; align-items: center; gap: .45rem;
             padding: .36rem .82rem; border-radius: 999px; font-weight: 650; font-size: .86rem;
             white-space: nowrap; }}

  /* ---- drifting glow ----
     Blurred blue and cyan fields drift slowly along the bottom of headline
     cards (accent tiles, the calculator result), under the text. Only
     transform animates, so each blur is drawn once and the motion runs on the
     compositor. The fields use screen blending, so where they overlap they add
     up to the bright cyan core. */
  .cr-glowing {{ position: relative; overflow: hidden; isolation: isolate; }}
  .cr-glowing > :not(.cr-glow) {{ position: relative; z-index: 1; }}
  .cr-glow {{ position: absolute; inset: 0; z-index: 0; pointer-events: none; }}
  .cr-glow i {{
    position: absolute; display: block; border-radius: 50%;
    mix-blend-mode: screen; will-change: transform;
  }}
  .cr-glow i:nth-child(1) {{   /* deep blue bed */
    width: 150%; height: 95%; left: -25%; bottom: -52%;
    background: radial-gradient(closest-side, rgba(16,52,190,.95), rgba(16,52,190,0));
    filter: blur(14px); animation: crDriftA 17s ease-in-out infinite alternate;
  }}
  .cr-glow i:nth-child(2) {{   /* electric blue */
    width: 95%; height: 80%; left: -18%; bottom: -46%;
    background: radial-gradient(closest-side, rgba(36,104,255,.95), rgba(36,104,255,0));
    filter: blur(12px); animation: crDriftB 13s ease-in-out infinite alternate;
  }}
  .cr-glow i:nth-child(3) {{   /* cyan core */
    width: 62%; height: 58%; left: 2%; bottom: -36%;
    background: radial-gradient(closest-side, rgba(0,214,255,.95), rgba(0,214,255,0));
    filter: blur(10px); animation: crDriftC 11s ease-in-out infinite alternate;
  }}
  .cr-glow i:nth-child(4) {{   /* soft streak above the core */
    width: 130%; height: 26%; left: -15%; bottom: 6%;
    background: radial-gradient(closest-side, rgba(70,130,255,.35), rgba(70,130,255,0));
    filter: blur(10px); animation: crDriftD 15s ease-in-out infinite alternate;
  }}
  @keyframes crDriftA {{
    from {{ transform: translate(-8%, 6%) rotate(-5deg); }}
    to   {{ transform: translate(10%, -3%) rotate(6deg); }}
  }}
  @keyframes crDriftB {{
    0%   {{ transform: translate(0, 0) scale(1); }}
    50%  {{ transform: translate(42%, -8%) scale(1.12); }}
    100% {{ transform: translate(78%, 4%) scale(.94); }}
  }}
  @keyframes crDriftC {{
    0%   {{ transform: translate(-4%, 6%) scale(.9); }}
    50%  {{ transform: translate(62%, -10%) scale(1.15); }}
    100% {{ transform: translate(112%, 2%) scale(1); }}
  }}
  @keyframes crDriftD {{
    from {{ transform: translate(-12%, 6%) rotate(-12deg); }}
    to   {{ transform: translate(14%, -14%) rotate(-3deg); }}
  }}
  .cr-glowing .cr-tile-note, .cr-glowing .cr-hero-note {{
    color: rgba(245,245,247,.82); text-shadow: 0 1px 10px rgba(0,0,0,.45);
  }}

  /* A long formula (st.latex) scrolls sideways instead of being cut off. */
  .katex-display {{ overflow-x: auto; overflow-y: hidden; padding-bottom: 2px; }}

  /* ---- phones: clear the floating sidebar button ---- */
  @media (max-width: 640px) {{
    .block-container {{ padding-top: 4.2rem; }}
    .katex-display {{ font-size: .8em; }}
  }}

  /* ---- motion ----
     Content rises in on mount; app/main.py restarts these on every page switch
     so a new page always enters the same way. */
  @media (prefers-reduced-motion: no-preference) {{
    .cr-head, .cr-tile, .cr-card, .cr-note, .cr-hero, .cr-section,
    {CHART}, [data-testid="stDataFrame"], [data-testid="stExpander"] {{
      animation: crRise .7s var(--cr-ease-out) both;
    }}
    .cr-tiles > :nth-child(2), .cr-grid > :nth-child(2) {{ animation-delay: .05s; }}
    .cr-tiles > :nth-child(3), .cr-grid > :nth-child(3) {{ animation-delay: .10s; }}
    .cr-tiles > :nth-child(4) {{ animation-delay: .15s; }}
    .cr-tiles > :nth-child(5) {{ animation-delay: .20s; }}
    @keyframes crRise {{
      from {{ opacity: 0; transform: translateY(10px); }}
      to   {{ opacity: 1; transform: none; }}
    }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ animation-duration: .01ms !important; transition-duration: .01ms !important; }}
    /* a still glow, not a flicker */
    .cr-glow i, {NAV} label::before, {NAV} label::after {{ animation: none !important; }}
  }}
</style>
"""


# ---------------------------------------------------------------------------
# Live background
# ---------------------------------------------------------------------------
# Slow folds of blue silk behind every page, drawn by a fragment shader on a
# fixed canvas under the app. The coordinates are warped a few times by sine
# waves, and the folds are bands of that warped field: a dark navy body, a
# blue crest and a thin bright edge. A slow mask dims some regions and lifts
# others. Sampled over 15 minutes, 5-28% of the screen is lit at any moment
# (16% on average) and a bright crest is always in view, so the page stays
# mostly black with light moving through it.
#
# Cheap by design: half resolution (the image is soft anyway), about 30 frames
# a second, paused by the browser in a hidden tab, and a single still frame
# when the reader asks for reduced motion. Without WebGL the page stays plain.
# The guard keeps one canvas per page load across Streamlit reruns.

_BG_FRAGMENT = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform vec2 r;
uniform float t;
void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * r) / r.y;
  float tt = mod(t, 6000.0) * 0.07;
  vec2 p = uv * 2.0;
  for (int i = 1; i < 6; i++) {
    float fi = float(i);
    p.x += 0.6 / fi * sin(fi * 1.6 * p.y + tt * 1.7 + 0.4 * fi);
    p.y += 0.5 / fi * cos(fi * 1.2 * p.x + tt * 1.3 + 0.9 * fi);
  }
  float s = 0.5 + 0.5 * sin(p.x * 2.0 - p.y * 1.3 + tt * 0.6);
  float body = smoothstep(0.55, 1.0, s);
  float crest = pow(s, 12.0);
  float edge = pow(s, 48.0);
  float m = 0.5 + 0.5 * sin(uv.x * 2.4 + tt * 0.5 + 1.3) * cos(uv.y * 2.0 - tt * 0.4);
  m = 0.35 + 0.65 * smoothstep(0.2, 0.9, m);
  vec3 col = vec3(0.010, 0.030, 0.16) * body
           + vec3(0.06, 0.16, 0.78) * crest
           + vec3(0.30, 0.45, 1.00) * edge * 0.5;
  gl_FragColor = vec4(vec3(0.039, 0.039, 0.043) + col * m * 0.6, 1.0);
}
"""

BACKGROUND_JS = """<script>
(() => {
  if (window.__crBg) return;
  window.__crBg = true;
  const c = document.createElement("canvas");
  c.className = "cr-bg";
  c.setAttribute("aria-hidden", "true");
  document.body.prepend(c);
  const gl = c.getContext("webgl", { antialias: false, alpha: false, powerPreference: "low-power" });
  if (!gl) { c.remove(); return; }
  const shader = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null;
  };
  const vs = shader(gl.VERTEX_SHADER, "attribute vec2 a; void main() { gl_Position = vec4(a, 0.0, 1.0); }");
  const fs = shader(gl.FRAGMENT_SHADER, __FRAGMENT__);
  if (!vs || !fs) { c.remove(); return; }
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const a = gl.getAttribLocation(prog, "a");
  gl.enableVertexAttribArray(a);
  gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
  const uR = gl.getUniformLocation(prog, "r");
  const uT = gl.getUniformLocation(prog, "t");
  const SCALE = 0.5;
  const t0 = performance.now() - 30000;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)");
  const draw = (now) => {
    const w = Math.ceil(innerWidth * SCALE), h = Math.ceil(innerHeight * SCALE);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; gl.viewport(0, 0, w, h); }
    gl.uniform2f(uR, w, h);
    gl.uniform1f(uT, (now - t0) / 1000);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  let last = -1e9;
  const loop = (now) => {
    if (now - last >= 33) { last = now; draw(now); }
    if (!still.matches) requestAnimationFrame(loop);
  };
  draw(performance.now());   // first frame at once, not on the next repaint
  window.__crBg = { draw };
  requestAnimationFrame(loop);
  addEventListener("resize", () => { if (still.matches) requestAnimationFrame(draw); });
  still.addEventListener("change", () => { if (!still.matches) requestAnimationFrame(loop); });
})();
</script>""".replace("__FRAGMENT__", json.dumps(_BG_FRAGMENT.strip()))


def tile(label: str, value: str, note: str = "", accent: bool = False) -> str:
    """A stat tile. Accent tiles are the headline of their row and carry the glow."""
    cls = "cr-tile cr-accent cr-glowing" if accent else "cr-tile"
    glow = GLOW if accent else ""
    note_html = f'<div class="cr-tile-note">{note}</div>' if note else ""
    return (
        f'<div class="{cls}">{glow}<div class="cr-tile-label">{label}</div>'
        f'<div class="cr-tile-value">{value}</div>{note_html}</div>'
    )


def tile_row(tiles_html: list[str]) -> str:
    """A row of tiles from tile(), all the same width and height."""
    return f'<div class="cr-tiles">{"".join(tiles_html)}</div>'


def section(label: str) -> str:
    return f'<div class="cr-section">{label}</div>'


def note(title: str, body: str, kind: str = "") -> str:
    k = f" {kind}" if kind else ""
    return (
        f'<div class="cr-note{k}"><div class="cr-note-title">{title}</div>'
        f"<p>{body}</p></div>"
    )


def chips(features, binary_set) -> str:
    out = []
    for f in features:
        cls = "cr-chip-bin" if f in binary_set else "cr-chip-num"
        out.append(f'<span class="cr-chip {cls}">{f.replace("Feature_", "F")}</span>')
    return "".join(out)


def card(title: str, body: str, eyebrow: str = "") -> str:
    eb = f'<div class="cr-eyebrow">{eyebrow}</div>' if eyebrow else ""
    return f'<div class="cr-card">{eb}<h4>{title}</h4><p>{body}</p></div>'


def grid(cards: list[str], cols: int = 3) -> str:
    """Equal-height card row. `cards` are html strings from card()."""
    return f'<div class="cr-grid cr-grid-{cols}">{"".join(cards)}</div>'
