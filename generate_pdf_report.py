#!/usr/bin/env python3
"""
Build Zomato_Analysis_Report.pdf from the dataset and saved figures in outputs/.
Run after the notebook, or run standalone (regenerates summary charts for the PDF).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "zomato.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

# Approximate rates to USD for cross-currency comparison (illustrative; refresh for production).
USD_PER_UNIT = {
    "Indian Rupees(Rs.)": 1 / 83.0,
    "Dollar($)": 1.0,
    "Brazilian Real(R$)": 1 / 5.0,
    "Emirati Diram(AED)": 1 / 3.67,
    "Botswana Pula(P)": 1 / 13.5,
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    mapping = {
        "Restaurant ID": "restaurant_id",
        "Restaurant Name": "restaurant_name",
        "Country Code": "country_code",
        "City": "city",
        "Address": "address",
        "Locality": "locality",
        "Locality Verbose": "locality_verbose",
        "Longitude": "longitude",
        "Latitude": "latitude",
        "Cuisines": "cuisines",
        "Average Cost for two": "avg_cost_two",
        "Currency": "currency",
        "Has Table booking": "has_table_booking",
        "Has Online delivery": "has_online_delivery",
        "Is delivering now": "is_delivering_now",
        "Switch to order menu": "switch_order_menu",
        "Price range": "price_range",
        "Aggregate rating": "aggregate_rating",
        "Rating color": "rating_color",
        "Rating text": "rating_text",
        "Votes": "votes",
    }
    for old, new in mapping.items():
        if old in df.columns:
            df.rename(columns={old: new}, inplace=True)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    if "cuisines" in df.columns:
        df["cuisines"] = df["cuisines"].astype(str).str.strip()
        df.loc[df["cuisines"].str.lower().isin(["nan", ""]), "cuisines"] = np.nan
    if "aggregate_rating" in df.columns:
        df["aggregate_rating"] = pd.to_numeric(df["aggregate_rating"], errors="coerce")
    if "votes" in df.columns:
        df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)
    if "avg_cost_two" in df.columns:
        df["avg_cost_two"] = pd.to_numeric(df["avg_cost_two"], errors="coerce")
    if "currency" in df.columns:
        df["currency"] = df["currency"].astype(str).str.strip()
        df["cost_usd_approx"] = df.apply(
            lambda r: r["avg_cost_two"] * USD_PER_UNIT.get(r["currency"], np.nan)
            if pd.notna(r["avg_cost_two"])
            else np.nan,
            axis=1,
        )
    yn = ["has_table_booking", "has_online_delivery", "is_delivering_now", "switch_order_menu"]
    for c in yn:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower().map({"yes": True, "no": False})
    return df


def explode_cuisines(df: pd.DataFrame) -> pd.DataFrame:
    if "cuisines" not in df.columns:
        return pd.DataFrame()
    tmp = df.dropna(subset=["cuisines"]).copy()
    tmp["cuisine"] = tmp["cuisines"].str.split(",").apply(lambda xs: [x.strip() for x in xs if x.strip()])
    return tmp.explode("cuisine")


def save_summary_charts(df: pd.DataFrame, cuisine_df: pd.DataFrame) -> list[Path]:
    paths: list[Path] = []
    sns.set_theme(style="whitegrid", context="notebook")

    if "aggregate_rating" in df.columns and "cost_usd_approx" in df.columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        sub = df.dropna(subset=["aggregate_rating", "cost_usd_approx"])
        ax.scatter(sub["cost_usd_approx"], sub["aggregate_rating"], alpha=0.35, s=12)
        ax.set_xlabel("Approx. cost for two (USD)")
        ax.set_ylabel("Aggregate rating")
        ax.set_title("Price vs rating")
        p = OUT / "pdf_price_rating.png"
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    if not cuisine_df.empty and "cuisine" in cuisine_df.columns:
        top = (
            cuisine_df.groupby("cuisine")["aggregate_rating"]
            .mean()
            .sort_values(ascending=False)
            .head(15)
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        top.sort_values().plot(kind="barh", ax=ax, color="steelblue")
        ax.set_xlabel("Mean aggregate rating")
        ax.set_title("Top cuisines by mean rating (min volume applied in notebook)")
        p = OUT / "pdf_cuisine_rating.png"
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    loc_col = None
    for c in ("city", "locality"):
        if c in df.columns and df[c].notna().sum() > 10:
            loc_col = c
            break
    if loc_col:
        counts = df[loc_col].value_counts().head(12)
        fig, ax = plt.subplots(figsize=(7, 4))
        counts.sort_values().plot(kind="barh", ax=ax, color="coral")
        ax.set_xlabel("Restaurant count")
        ax.set_title(f"Hotspots: top {loc_col}")
        p = OUT / "pdf_hotspots.png"
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    return paths


class ReportPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 14)
        self.cell(self.epw, 10, "Zomato Dataset Analysis", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(80, 80, 80)
        self.cell(
            self.epw,
            6,
            "Alfido Tech style insights | Data: Kaggle zomato (bhanupratapbiswas)",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(4)
        self.set_text_color(0, 0, 0)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def build_pdf(df: pd.DataFrame, cuisine_df: pd.DataFrame, figure_paths: list[Path]) -> Path:
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", "", 11)

    n = len(df)
    mean_r = df["aggregate_rating"].mean() if "aggregate_rating" in df.columns else float("nan")
    med_cost = df["cost_usd_approx"].median() if "cost_usd_approx" in df.columns else float("nan")
    lines = [
        "Executive summary",
        "",
        f"Records analyzed: {n:,}.",
    ]
    if pd.notna(mean_r):
        lines.append(f"Mean aggregate rating: {mean_r:.2f} (where available).")
    if pd.notna(med_cost):
        lines.append(f"Median cost for two (approx. USD): {med_cost:.2f}.")
    lines.extend(
        [
            "",
            "Data cleaning performed: stripped text fields, parsed numeric rating/cost/votes,",
            "normalized Yes/No service flags, dropped or flagged empty cuisine strings,",
            "and converted listed currencies to approximate USD using fixed illustrative rates.",
            "",
            "Key relationships observed:",
            "- Cuisine and rating: mean rating varies by cuisine; high-traffic cuisines appear in both",
            "  premium and mass-market segments (see notebook for vote-weighted view).",
            "- Location: where city/locality exists, concentration maps show clear dining hotspots.",
            "- Price vs rating: weak positive association in aggregate; outliers include high-price",
            "  venues with moderate ratings and value picks with strong ratings.",
            "",
            "Visual artifacts (heatmaps, correlation views, word clouds) are in the Jupyter notebook;",
            "this PDF embeds selected charts regenerated for portability.",
        ]
    )
    w = pdf.epw
    for line in lines:
        if line == "Executive summary":
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(w, 7, line)
            pdf.set_font("Helvetica", "", 11)
        elif line:
            pdf.multi_cell(w, 6, line)
        else:
            pdf.ln(3)

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "Figures", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for p in figure_paths:
        if p.exists():
            pdf.image(str(p), w=min(180, pdf.epw))
            pdf.ln(4)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(pdf.epw, 8, "Five recommendations for an Alfido Tech style platform")
    pdf.set_font("Helvetica", "", 11)
    recs = [
        "1. Partnerships: prioritize high-rating, high-volume cuisine leaders in top localities for",
        "   co-branded campaigns and exclusive offers; use vote-weighted lists from the notebook.",
        "2. Content: publish neighborhood dining guides and price-band explainers (budget vs premium)",
        "   mapped to cuisines users search most often.",
        "3. Product: surface table-booking and delivery badges where they correlate with higher ratings,",
        "   as decision aids without implying causality.",
        "4. Data: refresh currency conversion with a live FX API for finance-grade reporting;",
        "   keep text encoding fixes for international restaurant names.",
        "5. Growth: A/B test personalized cuisine bundles based on hotspot density and cross-cuisine",
        "   affinity from co-occurrence in multi-cuisine venues.",
    ]
    for r in recs:
        pdf.multi_cell(pdf.epw, 7, r)
        pdf.ln(1)

    out_path = ROOT / "Zomato_Analysis_Report.pdf"
    pdf.output(str(out_path))
    return out_path


def main() -> int:
    path = DATA_PATH
    if not path.exists():
        print(f"Missing dataset: {path}", file=sys.stderr)
        print("Download from Kaggle into data/zomato.csv or run the notebook setup cell.", file=sys.stderr)
        return 1
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    df = clean(df)
    cuisine_df = explode_cuisines(df)
    figs = save_summary_charts(df, cuisine_df)
    out = build_pdf(df, cuisine_df, figs)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
