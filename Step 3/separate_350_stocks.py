import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm

INPUT_FILE = r"d:\Study\FNSPID_v1\Data\Stock_news\nasdaq_exteral_data.csv"
OUTPUT_DIR = r"d:\Study\FNSPID_v1\Data\350_stocks_news"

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

PRE_TRAIN_TICKERS_UPPER = set(t.upper() for t in PRE_TRAIN_TICKERS)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    chunksize = 1_000_000
    
    print(f"Reading from {INPUT_FILE}...")
    print(f"Filtering for {len(PRE_TRAIN_TICKERS)} tickers, outputting to {OUTPUT_DIR}")
    
    # We will accumulate chunks in memory slightly to reduce rapid I/O operations.
    # Buffer dictionary: keys are tickers, values are lists of DataFrames.
    buffer = {ticker.upper(): [] for ticker in PRE_TRAIN_TICKERS}
    
    # Process the large 23GB CSV in manageable chunks
    try:
        # Use on_bad_lines='skip' instead of erroring out when row isn't parsed perfectly.
        for chunk in tqdm(pd.read_csv(INPUT_FILE, chunksize=chunksize, dtype=str, on_bad_lines='skip')):
            # The column is called 'Stock_symbol' in your external datasets usually. Look for it:
            if 'Stock_symbol' not in chunk.columns:
                print(f"Warning: 'Stock_symbol' column not found in this chunk. Available columns: {chunk.columns}")
                continue
                
            # Filter rows that match our 350 list
            # Normalize to uppercase to be safe
            chunk['Stock_symbol'] = chunk['Stock_symbol'].astype(str).str.upper().str.strip()
            mask = chunk['Stock_symbol'].isin(PRE_TRAIN_TICKERS_UPPER)
            filtered_chunk = chunk[mask]
            
            if filtered_chunk.empty:
                continue
                
            # Append each group to the buffer
            for ticker, group in filtered_chunk.groupby('Stock_symbol'):
                buffer[ticker].append(group)
                
                # If a buffer gets sufficiently large (e.g., 5 chunks collected), flush it to disk
                if len(buffer[ticker]) >= 5:
                    df_to_write = pd.concat(buffer[ticker])
                    out_path = Path(OUTPUT_DIR) / f"{ticker.lower()}.csv"
                    write_header = not out_path.exists()
                    df_to_write.to_csv(out_path, mode='a', header=write_header, index=False)
                    buffer[ticker] = []  # reset buffer
    except FileNotFoundError:
        print(f"Error: Could not find the input file at {INPUT_FILE}")
        return

    # Flush any remaining items in buffer after finishing all chunks
    print("\nFlushing remaining buffers to disk...")
    for ticker, group_list in buffer.items():
        if group_list:
            df_to_write = pd.concat(group_list)
            out_path = Path(OUTPUT_DIR) / f"{ticker.lower()}.csv"
            write_header = not out_path.exists()
            df_to_write.to_csv(out_path, mode='a', header=write_header, index=False)

    print(f"\nSeparation complete! Files are saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
