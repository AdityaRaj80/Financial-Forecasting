import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Paths
OHLCV_DIR = r"D:\Study\FNSPID_v1\Data\full_history"
SENT_DIR  = r"D:\Study\FNSPID_v1\Data\350_sentiment_results"
MERGED_DIR = r"D:\Study\FNSPID_v1\Data\350_merged"

# Tickers to process (from Step 3 config)
ALL_350_TICKERS = [
    "acn","adbe","adi","adp","akam","amat","anss","aph","cdw","csco","cts","fis","fisv","glw",
    "hpe","hpq","ibm","intu","jnpr","klac","lrcx","ma","mchp","msi","net","ntap","nxpi",
    "payx","ptc","rop","snps","stx","swks","tel","ter","txn","vrsn","wdc","zbra",
    "a","abt","algn","bax","bdx","bsx","ci","cnc","crl","cvs","dgx","dhr","dxcm","elv","ew","hca",
    "holx","hsic","hum","idxx","ilmn","iqv","isrg","jnj","lh","lly","mck","mco","mdt","mtd",
    "pfe","rmd","ste","syk","tmo","uhs","unh","vrtx","wat","zts",
    "afl","aig","aon","axp","bac","bk","blk","bro","bx","cb","cfg","cinf","cma","cme","cof",
    "dfs","fds","fitb","gl","gs","hig","ice","jpm","key","mktx","mmc","ms","mtb",
    "ntrs","pgr","pnc","pru","rf","schw","spgi","stt","tfc","trv","usb","wtw","zion",
    "aap","aptv","azo","bbwi","bby","bwa","ccl","dpz","dri","etsy","expe","f","gm",
    "gpc","has","hd","hlt","len","low","mcd","mgm","nclh","nvr","orly",
    "phm","pool","rcl","rl","rost","tjx","ulta","vfc","whr","yum",
    "adm","bg","cag","chd","cl","clx","cpb","el","gis","hsy","k","kmb","kr","lw","mdlz",
    "mkc","mo","mnst","pg","pm","sjm","stz","tap","tsn","wba",
    "alk","ame","aos","ba","chrw","cmi","csx","ctas","de","dov","efx","emr","etn",
    "fast","fdx","flt","gd","hon","it","jbht","jci","lmt",
    "luv","mas","mmm","nsc","odfl","otis","pcar","ph","pnr","rtx","sna","swk","tt",
    "ual","unp","ups","uri","wab","wm",
    "apa","bkr","ctra","dvn","eog","eqt","hal","hes","kmi","mro","oke",
    "oxy","psx","pxd","slb","vlo","wmb","xom",
    "aee","aep","ato","awk","cms","cnp","d","dte","duk","ed","eix","etr","evrg","exc","fe",
    "nee","ni","ppl","sre","wec","xel",
    "are","avb","bxp","cbre","cci","dhi","dlr","eqix","eqr","ess","exr","frt","invh",
    "irm","kim","maa","o","pld","psa","reg","sbac","spg","udr","vtr","well",
    "alb","apd","bll","ce","cf","ctva","dd","dow","ecl","emn","fcx","fmc","iff","lin","lyb",
    "mlm","nem","nue","pkg","ppg","shw","stld","vmc","wlk",
    "chtr","ea","ipg","lyv","nflx","omc","ttwo","viav","vz",
    "aal","AAPL","ABBV","AMD","amgn","AMZN","BABA","bhp","bidu","biib","C","cat",
    "cmcsa","cmg","cop","COST","crm","CVX","dal","DIS","ebay","GE","gild","gld",
    "GOOG","gsk","INTC","KO","mrk","MSFT","mu","nke","nvda","orcl","pep","pypl",
    "qcom","QQQ","SBUX","T","tgt","tm","TSLA","TSM","uso","v","WFC","WMT","xlf",
]

def main():
    os.makedirs(MERGED_DIR, exist_ok=True)
    
    for ticker in tqdm(ALL_350_TICKERS):
        t_low = ticker.lower()
        ohlcv_path = os.path.join(OHLCV_DIR, f"{ticker.upper()}.csv")
        # Try both upper and lower for OHLCV
        if not os.path.exists(ohlcv_path):
            ohlcv_path = os.path.join(OHLCV_DIR, f"{ticker.lower()}.csv")
            
        sent_path  = os.path.join(SENT_DIR, f"{t_low}_finbert_tone_daily.csv")
        
        if not os.path.exists(ohlcv_path):
            print(f"Skipping {ticker}: OHLCV file not found.")
            continue
            
        # Load OHLCV
        df_ohlcv = pd.read_csv(ohlcv_path)
        df_ohlcv.columns = [c.strip().title() for c in df_ohlcv.columns]
        if "Date" not in df_ohlcv.columns:
             # some files might have lowercase 'date'
             df_ohlcv = df_ohlcv.rename(columns={"date": "Date"})
        
        df_ohlcv["Date"] = pd.to_datetime(df_ohlcv["Date"], utc=True, errors="coerce")
        df_ohlcv = df_ohlcv.dropna(subset=["Date"])
        
        # Load Sentiment if available
        if os.path.exists(sent_path):
            df_sent = pd.read_csv(sent_path)
            df_sent["Date"] = pd.to_datetime(df_sent["Date"], utc=True, errors="coerce")
            df_sent = df_sent.dropna(subset=["Date"])
            # Merge
            df_merged = pd.merge(df_ohlcv, df_sent, on="Date", how="left")
            # Fill missing sentiment with neutral (0.5 for scaled)
            df_merged["avg_scaled"] = df_merged["avg_scaled"].fillna(0.5)
            # Rename for Step 3 loader
            df_merged = df_merged.rename(columns={"avg_scaled": "scaled_sentiment"})
        else:
            df_merged = df_ohlcv
            df_merged["scaled_sentiment"] = 0.5
            
        # Ensure 'Close' exists
        if "Close" not in df_merged.columns:
            if "Adj_Close" in df_merged.columns:
                df_merged = df_merged.rename(columns={"Adj_Close": "Close"})
            elif "adj close" in [c.lower() for c in df_merged.columns]:
                df_merged = df_merged.rename(columns={"adj close": "Close"})
            else:
                print(f"Skipping {ticker}: Close column missing after normalization.")
                continue

        out_path = os.path.join(MERGED_DIR, f"{t_low}.csv")
        df_merged.to_csv(out_path, index=False)

if __name__ == "__main__":
    main()
