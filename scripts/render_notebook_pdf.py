"""Execute the 5 core analysis cells live and render a clean, large-font 2-page PDF."""

from __future__ import annotations

import base64
import contextlib
import html
import io
import os
import subprocess
import sys
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parents[1]
FIG_PATH = BASE_DIR / "outputs" / "review_distortion_nb.svg"
HTML_PATH = BASE_DIR / "outputs" / "uchicago_ads_notebook.html"
PDF_PATH = BASE_DIR / "outputs" / "Lingyun_Zhu_JD_Review_Rating_Distortion_v2.pdf"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

CELL_1 = """import numpy as np
import pandas as pd

raw = pd.read_csv("data/jd_reviews_scored.csv", encoding="utf-8-sig")
print(raw.shape)"""

CELL_2 = """# 1. Type parsing: Unix timestamps, numeric scores, and text lengths.
df = raw.copy()
df["date"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
for col in ["rating", "sentiment_score"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["length"] = df["review_text"].astype("string").str.strip().str.len()

# 2. Filtering: drop duplicates, invalid bounds, and 42 pre-2004 rows.
valid = (df["rating"].between(1, 5) & df["sentiment_score"].between(0, 1)
         & (df["length"] >= 2) & (df["date"] >= "2004-01-01"))
df = df.drop_duplicates("review_id").loc[valid].copy()

# 3. Trimming & dtypes: primary-only P99 trim (30k/40k) and downcasting.
p99 = float(df.loc[df["split"] == "primary", "length"].quantile(0.99))
df = df[df["length"] <= p99].copy()
assert (df["rating"] % 1 == 0).all()
star_dt = pd.CategoricalDtype([1, 2, 3, 4, 5], ordered=True)
df["rating_int"] = df["rating"].astype("int8")
df["rating_cat"] = df["rating_int"].astype(star_dt)
df["sentiment_score"] = df["sentiment_score"].astype("float32")
df["length"] = df["length"].astype("float32")
df["split"] = df["split"].astype("category")
df["flagged"] = (df["rating_int"] == 5) & (df["sentiment_score"] < 0.35)

# 4. Feature engineering: primary-only z-scores and interaction term.
prim = df[df["split"] == "primary"]
scalers = dict(mu_s=prim["sentiment_score"].mean(), sd_s=prim["sentiment_score"].std(),
               mu_l=prim["length"].mean(), sd_l=prim["length"].std(),
               p25=prim["length"].quantile(0.25), p75=prim["length"].quantile(0.75))
z_s = (df["sentiment_score"] - scalers["mu_s"]) / scalers["sd_s"]
z_l = (df["length"] - scalers["mu_l"]) / scalers["sd_l"]
df["interaction_z"] = (z_s * z_l).astype("float32")

mem = df.memory_usage(deep=True).sum() / 1024**2
print(f"{len(df):,} rows ({df['date'].min().date()} to {df['date'].max().date()}); "
      f"P99 <= {p99:.0f}; {mem:.1f} MB")"""

CELL_3 = """def summarize_distortion(data: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Share and average length of 5-star reviews with sentiment < 0.35.\"\"\"
    five = data[data["rating_int"] == 5]
    flag = five["flagged"]
    return five.groupby("split", observed=True).agg(
        n_5star=("review_id", "count"),
        flagged_pct=("flagged", lambda s: 100.0 * s.mean()),
        norm_len=("length", lambda s: s[~flag.loc[s.index]].mean()),
        flag_len=("length", lambda s: s[flag.loc[s.index]].mean()),
    )

print(summarize_distortion(df).to_string(float_format=lambda x: f"{x:6.2f}"))"""

CELL_4 = """import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

def fit_hc3_ols(train: pd.DataFrame, holdout: pd.DataFrame):
    \"\"\"Fit OLS with HC3 SEs and centered VIFs; evaluate on holdout split.\"\"\"
    feats = ["sentiment_score", "length", "interaction_z"]
    X_tr = sm.add_constant(train[feats].astype(float))
    X_ho = sm.add_constant(holdout[feats].astype(float))
    fit = sm.OLS(train["rating_int"].astype(float), X_tr).fit(cov_type="HC3")
    vifs = [variance_inflation_factor(X_tr.values, i) for i in range(1, 4)]
    p_str = ["<0.0001" if p < 1e-4 else f"{p:.4f}" for p in fit.pvalues]
    tbl = pd.DataFrame({"Coef": fit.params, "HC3_SE": fit.bse, "t": fit.tvalues,
                        "p": p_str, "VIF": [np.nan] + vifs}, index=["const"] + feats)
    pred, y = fit.predict(X_ho), holdout["rating_int"].astype(float)
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    r2_ho = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    return tbl, fit.rsquared, r2_ho, rmse

ols_tbl, r2_tr, r2_ho, rmse = fit_hc3_ols(
    df[df["split"] == "primary"], df[df["split"] == "holdout"]
)
print(ols_tbl.to_string(float_format=lambda x: f"{x:8.4f}"))
print(f"Primary R2 = {r2_tr:.4f} | Holdout R2 = {r2_ho:.4f} | RMSE = {rmse:.4f}")"""

CELL_5 = """import matplotlib.pyplot as plt
import seaborn as sns
from plot_helpers import style_panels

sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 2.55), dpi=300)
# Panel A: SnowNLP sentiment spread across 1-5 star ratings.
sns.violinplot(data=df, x="rating_cat", y="sentiment_score", ax=ax1,
               inner="quartile", cut=0, color="#4C72B0", alpha=0.75, linewidth=0.9)
# Panel B: Marginal HC3 OLS predictions at primary P25 vs. P75 review length.
grid, (b0, b1, b2, b3) = np.linspace(0.05, 0.98, 100), ols_tbl["Coef"].values
for name, pct, lv, col, ls in [("Short", "P25", scalers["p25"], "#2A9D8F", "-"),
                               ("Long", "P75", scalers["p75"], "#E76F51", "--")]:
    inter = ((grid - scalers["mu_s"]) / scalers["sd_s"]) * ((lv - scalers["mu_l"]) / scalers["sd_l"])
    ax2.plot(grid, b0 + b1 * grid + b2 * lv + b3 * inter,
             label=f"{name} ({pct} = {lv:.0f} chars)", color=col, ls=ls, lw=2.0)

pct5 = 100.0 * df.loc[df["rating_int"] == 5, "flagged"].mean()
style_panels(fig, ax1, ax2, pct5, 0.35)   # Axis labels & callout: plot_helpers.py
fig.savefig("outputs/review_distortion_nb.svg", bbox_inches="tight")"""


def run_cells() -> list[tuple[str, str]]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    os.chdir(BASE_DIR)
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    ns: dict = {}
    outputs: list[tuple[str, str]] = []
    for code in [CELL_1, CELL_2, CELL_3, CELL_4, CELL_5]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<cell>", "exec"), ns)
        outputs.append((code, buf.getvalue().rstrip()))
    return outputs


def render_cell(idx: int, code: str, out: str, formatter: HtmlFormatter) -> str:
    hl = highlight(code, PythonLexer(), formatter)
    out_html = ""
    if out:
        out_html = f"""
        <div class="cell-row out-row">
          <div class="gutter">Out:</div>
          <pre class="out-pre">{html.escape(out)}</pre>
        </div>"""
    return f"""
      <div class="cell">
        <div class="cell-row in-row">
          <div class="gutter">In [{idx}]:</div>
          <div class="code-col">{hl}</div>
        </div>{out_html}
      </div>"""


def build_html(cells: list[tuple[str, str]], svg_b64: str) -> str:
    formatter = HtmlFormatter(style="default", noclasses=False, cssclass="codehilite")
    pygments_css = formatter.get_style_defs(".codehilite")

    c1 = render_cell(1, cells[0][0], cells[0][1], formatter)
    c2 = render_cell(2, cells[1][0], cells[1][1], formatter)
    c3 = render_cell(3, cells[2][0], cells[2][1], formatter)
    c4 = render_cell(4, cells[3][0], cells[3][1], formatter)
    c5 = render_cell(5, cells[4][0], "", formatter)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>JD.com Review Rating Distortion | Lingyun Zhu</title>
<style>
  @page {{
    size: letter portrait;
    margin: 0.36in 0.46in 0.32in 0.46in;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif;
    color: #111827;
    background: #ffffff;
  }}
  .page {{
    width: 100%;
    page-break-after: always;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}
  h1 {{
    font-size: 16pt;
    font-weight: 700;
    margin: 0 0 3px 0;
    letter-spacing: -0.015em;
  }}
  .sub {{
    font-size: 9pt;
    color: #1f2937;
    margin: 0 0 2px 0;
  }}
  .link-line {{
    font-size: 8.6pt;
    color: #111827;
    margin: 0 0 8px 0;
  }}
  .link-line a {{
    color: #111827;
    text-decoration: none;
  }}
  .overview {{
    font-size: 8.2pt;
    line-height: 1.35;
    color: #1f2937;
    margin: 0 0 8px 0;
  }}
  .overview p {{
    margin: 0 0 3px 0;
  }}
  .overview p:last-child {{
    margin-bottom: 0;
  }}
  h2 {{
    font-size: 10.5pt;
    font-weight: 700;
    margin: 8px 0 5px 0;
    color: #111827;
  }}
  .page-2 h2:first-child {{
    margin-top: 0;
  }}
  .cell {{
    margin-bottom: 7px;
  }}
  .cell-row {{
    display: flex;
    align-items: flex-start;
  }}
  .gutter {{
    width: 42px;
    flex: 0 0 42px;
    font-size: 7.6pt;
    color: #6b7280;
    padding-top: 1px;
  }}
  .code-col {{
    flex: 1 1 auto;
    min-width: 0;
  }}
  .codehilite {{
    background: transparent !important;
    margin: 0;
    padding: 0;
  }}
  .codehilite pre {{
    margin: 0;
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 7.45pt;
    line-height: 1.19;
    white-space: pre;
  }}
  .out-row {{
    margin-top: 3px;
  }}
  .out-pre {{
    margin: 0;
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 7.4pt;
    line-height: 1.19;
    color: #111827;
    white-space: pre;
  }}
  .fig-wrap {{
    margin: 4px 0 5px 0;
    text-align: center;
  }}
  .fig-wrap img {{
    width: 100%;
    max-height: 2.08in;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  .notes {{
    margin-top: 4px;
    font-size: 7.7pt;
    line-height: 1.32;
    color: #1f2937;
  }}
  .notes p {{
    margin: 0 0 4px 0;
  }}
  .notes p:last-child {{
    margin-bottom: 0;
  }}
  {pygments_css}
</style>
</head>
<body>
  <section class="page page-1">
    <h1>JD.com Review Rating Distortion</h1>
    <p class="sub">Lingyun Zhu | Python Programming Supplement</p>
    <p class="link-line">
      <a href="https://github.com/ChrissyLing/jd-review-analytics">https://github.com/ChrissyLing/jd-review-analytics</a>
      &nbsp;|&nbsp;
      <a href="https://jd-review-analytics-fw3f.vercel.app">https://jd-review-analytics-fw3f.vercel.app</a>
    </p>
    <div class="overview">
      <p><strong>Overview:</strong> Examines how SnowNLP text sentiment and review length associate with 1-5 star ratings across 69,300 JD.com reviews (2004-2014), and measures low-sentiment complaints embedded inside 5-star ratings.</p>
      <p><strong>Workflow:</strong> CSV ingestion &amp; primary-only scaling &rarr; 5-star distortion audit &rarr; HC3 robust OLS &amp; holdout validation &rarr; visual diagnostics.</p>
    </div>
    <h2>Data preparation</h2>
    {c1}
    {c2}
    <h2>5-star rating distortion</h2>
    {c3}
  </section>

  <section class="page page-2">
    <h2>HC3 robust OLS and holdout validation</h2>
    {c4}
    <h2>Visualization</h2>
    {c5}
    <div class="fig-wrap">
      <img src="data:image/svg+xml;base64,{svg_b64}" alt="Sentiment distribution and OLS length interaction" />
    </div>
    <div class="notes">
      <p>Left: SnowNLP sentiment across 1-5 star ratings; 8.0% of 5-star reviews score below 0.35. Right: HC3 OLS predictions at primary P25 (16 chars) vs. P75 (46 chars) length; y-axis zoomed to [3.15, 4.75].</p>
      <p>Although interaction_z is statistically significant at large N (p &lt; 0.0001), the practical P25-to-P75 gap is modest (-0.026 to -0.092 stars across sentiment). Flagged 5-star reviews average ~48% longer than normal 5-star posts in both splits.</p>
      <p>Star ratings are bounded and ordinal; OLS with HC3 SEs is a linear approximation (ordered logit is a natural robustness check). SnowNLP piles near 0 and 1, so flagged 5-star posts mix genuine complaints with occasional irony or lexicon edge cases.</p>
      <p><strong>Data:</strong> Hugging Face dirtycomputer/JD_review (70,000 Chinese reviews, pre-scored with SnowNLP; fixed 30k primary / 40k holdout random split, seed=42). Full pipeline, plot_helpers.py, and interactive companion are linked above.</p>
    </div>
  </section>
</body>
</html>
"""


def main() -> None:
    cells = run_cells()
    svg_b64 = base64.b64encode(FIG_PATH.read_bytes()).decode("ascii")
    html_str = build_html(cells, svg_b64)
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html_str, encoding="utf-8")

    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--disable-gpu",
        "--user-data-dir=/tmp/chrome_pdf_profile",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    if PDF_PATH.exists():
        PDF_PATH.unlink()
    subprocess.run(cmd, check=False)
    if not PDF_PATH.exists() or PDF_PATH.stat().st_size == 0:
        raise RuntimeError(f"Chrome failed to write PDF: {PDF_PATH}")

    reader = PdfReader(str(PDF_PATH))
    num_pages = len(reader.pages)
    print(f"Generated PDF: {PDF_PATH} ({num_pages} pages)", flush=True)
    if num_pages != 2:
        raise RuntimeError(f"Expected strictly 2 pages, got {num_pages} pages!")


if __name__ == "__main__":
    main()
