import os
import argparse
import warnings
from pathlib import Path

import pandas as pd
import torch
from transformers import pipeline, BertTokenizer, BertForSequenceClassification
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ── Model registry ─────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "finbert": {
        "hf_name":   "ProsusAI/finbert",
        "tag":       "finbert",
        "label_map": {"positive": "positive_prob", "negative": "negative_prob", "neutral": "neutral_prob"},
    },
    "finbert_tone": {
        "hf_name":   "yiyanghkust/finbert-tone",
        "tag":       "finbert_tone",
        "label_map": {"positive": "positive_prob", "negative": "negative_prob", "neutral": "neutral_prob"},
    },
    "financialbert": {
        "hf_name":   "ahmedrachid/FinancialBERT-Sentiment-Analysis",
        "tag":       "financialbert",
        "label_map": {"positive": "positive_prob", "negative": "negative_prob", "neutral": "neutral_prob"},
    },
}

NEUTRAL_ROW = {
    "positive_prob": 1/3, "negative_prob": 1/3, "neutral_prob": 1/3,
    "composite_score": 0.0, "scaled_sentiment": 0.5,
}

# The 50 stocks for fine-tuning are excluded from this list.
PRE_TRAIN_TICKERS = [
    # Information Technology
    "acn", "adbe", "adi", "adp", "akam", "amat", "anss", "aph", "cdw", "csco", "cts", "fis", "fisv", "glw", 
    "hpe", "hpq", "ibm", "intu", "jnpr", "klac", "lrcx", "ma", "mchp", "msi", "net", "ntap", "nxpi",
    "payx", "ptc", "rop", "snps", "stx", "swks", "tel", "ter", "txn", "vrsn", "wdc", "zbra",
    # Health Care
    "a", "abt", "algn", "bax", "bdx", "bsx", "ci", "cnc", "crl", "cvs", "dgx", "dhr", "dxcm", "elv", "ew", "hca",
    "holx", "hsic", "hum", "idxx", "ilmn", "iqv", "isrg", "jnj", "lh", "lly", "mck", "mco", "mdt", "mt", "mtd",
    "pfe", "rjt", "rmd", "ste", "syk", "tmo", "uhs", "unh", "vrtx", "wat", "zts",
    # Financials
    "afl", "aig", "aon", "axp", "bac", "bk", "blk", "bro", "bx", "cb", "cfg", "cinf", "cma", "cme", "cof",
    "dfs", "fds", "fitb", "gl", "gs", "hb", "hig", "ice", "jpm", "key", "l", "mktx", "mmc", "ms", "mtb",
    "nda", "ntrs", "pgr", "pnc", "pru", "rf", "schw", "sivb", "spgi", "stt", "tfc", "trv", "usb", "wtw", "zion",
    # Consumer Discretionary
    "aap", "amcr", "aptv", "azn", "azo", "bbwi", "bby", "bwa", "ccl", "dpz", "dri", "etsy", "expe", "f", "gm",
    "gpc", "has", "hd", "hlt", "kmax", "len", "low", "lvs", "mcd", "mgm", "nclh", "nvr", "orly", "penn",
    "phm", "pool", "ptv", "rcl", "rl", "rost", "tjx", "uar", "ulta", "vfc", "whr", "wym", "yum",
    # Consumer Staples
    "adm", "bf.b", "bg", "cag", "chd", "cl", "clx", "cpb", "el", "gis", "hsy", "k", "kmb", "kr", "lw", "mdlz",
    "mkc", "mo", "mnst", "p", "pg", "pm", "sjm", "stz", "sy", "tap", "tsn", "wba",
    # Industrials
    "alk", "ame", "aos", "ba", "chrw", "cmi", "cpkg", "csx", "ctas", "de", "dov", "efx", "emr", "etn", "exp",
    "fast", "fdx", "flt", "ftl", "gd", "hon", "hlt", "i", "info", "it", "jac", "jbht", "jci", "lmt",
    "luv", "mas", "mmm", "nsc", "oa", "odfl", "otis", "pcar", "ph", "pnr", "rtx", "sna", "swk", "tt", "twc",
    "ual", "unp", "ups", "uri", "vrs", "wab", "wm",
    # Energy
    "apa", "bkr", "cog", "ctra", "dvn", "eog", "eqt", "fang", "hal", "hes", "kmi", "mro", "nov", "oke", 
    "oxy", "psx", "pxd", "slb", "vlo", "wmb", "xom", 
    # Utilities
    "aee", "aep", "ato", "awk", "cms", "cnp", "d", "dte", "duk", "ed", "eix", "etr", "evrg", "exc", "fe",
    "nee", "ni", "nrg", "pnm", "ppl", "peg", "sre", "wst", "wec", "xel",
    # Real Estate
    "are", "avb", "bxp", "cbre", "cci", "cp", "dhi", "dlr", "eqix", "eqr", "ess", "exr", "frt", "h", "invh",
    "irm", "kim", "maa", "mid", "ndc", "o", "peac", "pld", "psa", "reg", "sbac", "spg", "udr", "vno", "vtr", "well",
    # Materials
    "alb", "apd", "bll", "ce", "cf", "ctva", "dd", "dow", "ecl", "emn", "fcx", "fmc", "iff", "lin", "lyb", 
    "mlm", "nem", "nue", "pkg", "ppg", "shw", "stld", "vmc", "wlk",
    # Communication Services
    "chtr", "disca", "disck", "dish", "ea", "fox", "foxa", "ipg", "lyv", "nflx", "nws", "nwsa", 
    "omc", "ttwo", "twtr", "viav", "vz", "wbd"
]

# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Multi-LLM sentiment scoring on Kaggle for Pre-Training Pool (300+ Stocks)")
    p.add_argument("--model", default="finbert_tone", choices=list(MODEL_REGISTRY.keys()))
    
    # Updated default paths for Kaggle
    p.add_argument("--input_dir", 
                   default="/kaggle/input/datasets/adityaraj80079/fnspid-350stocks/news_data")
    p.add_argument("--output_dir", 
                   default="/kaggle/working/sentiment_results")
    
    p.add_argument("--text_field", default="article", choices=["article", "lsa", "title", "title+lsa"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--save_every", type=int, default=50)
    p.add_argument("--tickers", nargs="+", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max_length", type=int, default=512)
    return p.parse_known_args()[0]

# ── Model loading ─────────────────────────────────────────────────────────────
def load_model(model_key: str, device: str | None, max_length: int):
    cfg = MODEL_REGISTRY[model_key]
    hf_name = cfg["hf_name"]

    print(f"Loading {hf_name} ...", end=" ", flush=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"(device={device})", end=" ", flush=True)

    # Explicit BERT classes for stability on Kaggle
    tokenizer = BertTokenizer.from_pretrained(hf_name)
    model     = BertForSequenceClassification.from_pretrained(hf_name)

    pipe = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=0 if device.startswith("cuda") else -1,
        top_k=None,
        truncation=True,
        max_length=max_length,
        padding=True,
    )
    print("done.")
    return pipe, cfg["label_map"], cfg["tag"]


def get_text_series(df: pd.DataFrame, text_field: str) -> pd.Series:
    col_map = {"article": "Article", "lsa": "Lsa_summary", "title": "Article_title", "title+lsa": None}
    if text_field == "title+lsa":
        title = df.get("Article_title", pd.Series([""] * len(df))).fillna("")
        lsa   = df.get("Lsa_summary",   pd.Series([""] * len(df))).fillna("")
        return (title + " " + lsa).str.strip()
    col = col_map[text_field]
    if col not in df.columns:
        return pd.Series([""] * len(df))
    return df[col].fillna("")

def score_texts(pipe, label_map: dict, texts: list[str]) -> list[dict]:
    clean = [t if (isinstance(t, str) and t.strip()) else "[PAD]" for t in texts]
    try:
        raw_outputs = pipe(clean)
    except Exception as e:
        return [NEUTRAL_ROW.copy() for _ in texts]
    results = []
    for output, original in zip(raw_outputs, texts):
        if not (isinstance(original, str) and original.strip()):
            results.append(NEUTRAL_ROW.copy()); continue
        row = {}
        for item in output:
            key = label_map.get(item["label"].lower())
            if key: row[key] = round(item["score"], 6)
        for k in ["positive_prob", "negative_prob", "neutral_prob"]:
            row.setdefault(k, 0.0)
        composite = row["positive_prob"] - row["negative_prob"]
        row["composite_score"] = round(composite, 6)
        row["scaled_sentiment"] = round((composite + 1) / 2, 6)
        results.append(row)
    return results

def process_ticker(ticker, input_dir, output_dir, pipe, label_map, model_tag, text_field, batch_size, save_every):
    csv_in  = Path(input_dir) / f"{ticker.lower()}.csv"
    csv_out = Path(output_dir) / f"{ticker.lower()}_{model_tag}.csv"
    if not csv_in.exists(): 
        print(f"Skipping {ticker.upper()} - File not found at {csv_in}")
        return
    df = pd.read_csv(csv_in, dtype=str, low_memory=False)
    texts = get_text_series(df, text_field).tolist()
    out_cols = ["Date", "Stock_symbol", "Url", "Article_title", "positive_prob", "negative_prob", "neutral_prob", "composite_score", "scaled_sentiment", "text_field_used"]
    scored_rows = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    write_header = True
    for b_idx in tqdm(range(n_batches), desc=f" {ticker.upper()}", leave=False):
        batch_texts = texts[b_idx * batch_size : (b_idx + 1) * batch_size]
        scores = score_texts(pipe, label_map, batch_texts)
        for i, sc in enumerate(scores):
            row_idx = b_idx * batch_size + i
            base = {"Date": df.at[row_idx, "Date"] if "Date" in df.columns else "",
                    "Stock_symbol": df.at[row_idx, "Stock_symbol"] if "Stock_symbol" in df.columns else ticker.upper(),
                    "Url": df.at[row_idx, "Url"] if "Url" in df.columns else "",
                    "Article_title": df.at[row_idx, "Article_title"] if "Article_title" in df.columns else "",
                    "text_field_used": text_field}
            base.update(sc)
            scored_rows.append(base)
        if (b_idx + 1) % save_every == 0 or (b_idx + 1) == n_batches:
            pd.DataFrame(scored_rows)[out_cols].to_csv(csv_out, mode="w" if write_header else "a", header=write_header, index=False)
            write_header = False
            scored_rows = []

def aggregate_daily(output_dir, ticker, model_tag):
    scored_path = Path(output_dir) / f"{ticker.lower()}_{model_tag}.csv"
    if not scored_path.exists(): return
    df = pd.read_csv(scored_path)
    df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce").dt.normalize()
    daily = df.dropna(subset=["Date"]).groupby("Date").agg(
        avg_composite=("composite_score", "mean"), avg_scaled=("scaled_sentiment", "mean"),
        avg_positive=("positive_prob", "mean"), avg_negative=("negative_prob", "mean"),
        avg_neutral=("neutral_prob", "mean"), article_count=("composite_score", "count")
    ).reset_index().sort_values("Date")
    daily.to_csv(Path(output_dir) / f"{ticker.lower()}_{model_tag}_daily.csv", index=False)

def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tickers = [t.lower() for t in args.tickers] if args.tickers else PRE_TRAIN_TICKERS
    print(f"Starting processing for {len(tickers)} stocks...")
    
    pipe, label_map, model_tag = load_model(args.model, args.device, args.max_length)
    for ticker in tickers:
        process_ticker(ticker, input_dir, output_dir, pipe, label_map, model_tag, args.text_field, args.batch_size, args.save_every)
        aggregate_daily(output_dir, ticker, model_tag)
    print("\nProcessing Complete. Files saved to /kaggle/working/sentiment_results")

if __name__ == "__main__":
    main()
