# JD.com Consumer Review Analytics

Code and reproducibility files for my UChicago MS in Applied Data Science programming supplement.

- Interactive Demo: https://jd-review-analytics-fw3f.vercel.app

## Dataset
Source: Hugging Face [`dirtycomputer/JD_review`](https://huggingface.co/datasets/dirtycomputer/JD_review) (70,000 Chinese e-commerce reviews).

After deduplicating on `review_id`, filtering to valid 1-5 star ratings (`review_length >= 2`, dropping 42 corrupted pre-2004 timestamps), and trimming above the primary split's 99th length percentile (`<= 291` chars), the working sample contains **69,300** observations (`2004-01-03` to `2014-01-08`):
- Primary split: `29,680`
- Holdout split: `39,620`

## Main Findings
- **HC3 OLS (Primary fit -> Holdout validation)**:
  - `sentiment_score`: `+1.3946` (HC3 SE `0.0219`, `p < 0.0001`, VIF `1.08`)
  - `review_length`: `-0.0026` (HC3 SE `0.0002`, `p < 0.0001`, VIF `1.03`)
  - `interaction_z`: `-0.0300` (HC3 SE `0.0064`, `p < 0.0001`, VIF `1.10`)
  - Primary `R2 = 0.2041`, Holdout `R2 = 0.2028`, Holdout `RMSE = 0.9495`
- **5-star rating distortion (`sentiment < 0.35`)**:
  - **8.01%** in Primary and **8.02%** in Holdout.
  - Flagged 5-star reviews average **51.5–52.1 chars**, compared to **34.6–35.2 chars** for normal 5-star reviews.

Note: Results are associational rather than causal. Inspection of flagged 5-star samples shows a mix of genuine logistics/service complaints, mixed reviews, and occasional SnowNLP lexicon edge cases.

## Files
```text
.
├── uchicago_ads_code_sample.py   # Full standalone script
├── plot_helpers.py               # Modular plotting & annotation helpers used by the 2-page PDF
├── scripts/
│   ├── prepare_scored_csv.py     # Computes SnowNLP scores and Primary/Holdout split
│   ├── export_demo_data.py       # Exports summary stats and sample cases for demo/
│   └── render_notebook_pdf.py    # Executes the 5 core cells live and renders the 2-page PDF
├── demo/                         # Static interactive explorer (deployable to Vercel)
├── outputs/
│   └── Lingyun_Zhu_UChicago_ADS_Programming_Supplement.pdf
└── requirements.txt
```

## Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download raw CSV from Hugging Face into data/JD_review.csv, then:
python scripts/prepare_scored_csv.py
python scripts/render_notebook_pdf.py
```

## Deploy Interactive Demo (Vercel)
The `demo/` directory is plain HTML/CSS/JS backed by precomputed `demo/data.json`:
```bash
cd demo
vercel --prod
```
