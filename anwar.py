"""
Gemini OCR Accuracy Evaluator
==============================
Uses the new google-genai package with proper rate limit handling.

Usage:
    python anwar.py --csv '/path/to/index.csv' --images_dir /path/to/archive-4 --api_key YOUR_KEY --sample 500
"""

import re
import time
import json
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from PIL import Image
from google import genai
from google.genai import types
from sympy import simplify, sympify
from sympy.parsing.latex import parse_latex


# ---------------------------------------------
# CONFIG
# ---------------------------------------------

OCR_PROMPT = (
    "This image contains a handwritten mathematical equation. "
    "Transcribe it as a LaTeX string. "
    "Return ONLY the raw LaTeX - no explanation, no markdown, no $...$ delimiters."
)

RATE_LIMIT_DELAY = 5       # seconds between every request
MAX_RETRIES      = 5       # how many times to retry on rate limit
RETRY_BASE_WAIT  = 15      # seconds to wait on first retry (multiplies each time)


# ---------------------------------------------
# CSV LOADER
# ---------------------------------------------

def load_csv(csv_path: str, images_dir: str, sample: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"\n📂 Loaded CSV : {csv_path}")
    print(f"   Total rows : {len(df):,}")
    print(f"   Columns    : {list(df.columns)}")

    batch_col    = next((c for c in df.columns if "batch"    in c.lower()), df.columns[0])
    filename_col = next((c for c in df.columns if any(k in c.lower() for k in ["file", "image", "img", "name"])), df.columns[1])
    latex_col    = next((c for c in df.columns if any(k in c.lower() for k in ["latex", "label", "formula", "equation"])), df.columns[2])

    print(f"   batch col    -> '{batch_col}'")
    print(f"   filename col -> '{filename_col}'")
    print(f"   latex col    -> '{latex_col}'")

    df["image_path"]   = df.apply(
        lambda r: str(Path(images_dir) / str(r[batch_col]) / "background_images" / str(r[filename_col])), axis=1
    )
    df["ground_truth"] = df[latex_col].astype(str).str.strip()
    df = df[["image_path", "ground_truth"]].dropna()

    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=42).reset_index(drop=True)
        print(f"\n   Random sample of {sample:,} rows selected")
    else:
        print(f"\n   Evaluating ALL {len(df):,} rows")

    print(f"   Evaluating  : {len(df):,} samples\n")
    return df


# ---------------------------------------------
# GEMINI OCR  (with retry on rate limit)
# ---------------------------------------------

def ocr_image(client, image_path: str):
    """Send one image to Gemini, return predicted LaTeX. Retries on rate limit."""
    for attempt in range(MAX_RETRIES):
        try:
            img     = Image.open(image_path).convert("RGB")
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[OCR_PROMPT, img],
            )
            return response.text.strip()

        except FileNotFoundError:
            print(f"\n   Image not found: {image_path}")
            return None

        except Exception as e:
            err = str(e).lower()
            if "quota" in err or "rate" in err or "429" in err or "resource" in err:
                wait = RETRY_BASE_WAIT * (attempt + 1)
                print(f"\n   Rate limit hit. Waiting {wait}s before retry {attempt+1}/{MAX_RETRIES}...")
                time.sleep(wait)
            else:
                print(f"\n   OCR failed: {e}")
                return None

    print(f"\n   Gave up after {MAX_RETRIES} retries: {image_path}")
    return None


# ---------------------------------------------
# MATCHING METHODS
# ---------------------------------------------

def normalize(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.lower()
    return s

def exact_match(pred: str, truth: str) -> bool:
    return pred.strip() == truth.strip()

def fuzzy_match(pred: str, truth: str) -> bool:
    return normalize(pred) == normalize(truth)

def symbolic_match(pred: str, truth: str) -> bool:
    def parse(s):
        try:
            return parse_latex(s)
        except Exception:
            return sympify(s)
    try:
        diff = simplify(parse(pred) - parse(truth))
        return diff == 0
    except Exception:
        return False


# ---------------------------------------------
# MAIN EVALUATION LOOP
# ---------------------------------------------

def evaluate(csv_path: str, images_dir: str, api_key: str, sample: int):
    client = genai.Client(api_key=api_key)

    df    = load_csv(csv_path, images_dir, sample)
    total = len(df)

    records        = []
    exact_count    = 0
    fuzzy_count    = 0
    symbolic_count = 0
    failed_ocr     = 0

    print(f"Starting evaluation of {total:,} samples...\n")

    for _, row in tqdm(df.iterrows(), total=total, desc="Evaluating"):
        image_path   = row["image_path"]
        ground_truth = row["ground_truth"]

        prediction = ocr_image(client, image_path)
        time.sleep(RATE_LIMIT_DELAY)

        if prediction is None:
            failed_ocr += 1
            records.append({
                "image_path"   : image_path,
                "ground_truth" : ground_truth,
                "prediction"   : None,
                "exact"        : False,
                "fuzzy"        : False,
                "symbolic"     : False,
                "status"       : "failed",
            })
            continue

        is_exact    = exact_match(prediction, ground_truth)
        is_fuzzy    = fuzzy_match(prediction, ground_truth)
        is_symbolic = symbolic_match(prediction, ground_truth)

        if is_exact:    exact_count    += 1
        if is_fuzzy:    fuzzy_count    += 1
        if is_symbolic: symbolic_count += 1

        records.append({
            "image_path"   : image_path,
            "ground_truth" : ground_truth,
            "prediction"   : prediction,
            "exact"        : is_exact,
            "fuzzy"        : is_fuzzy,
            "symbolic"     : is_symbolic,
            "status"       : "ok",
        })

    # -- Print report --
    evaluated = total - failed_ocr
    print("\n" + "=" * 55)
    print("  EVALUATION RESULTS")
    print("=" * 55)
    print(f"  Total samples      : {total:,}")
    print(f"  Successfully OCR'd : {evaluated:,}")
    print(f"  OCR failures       : {failed_ocr:,}")
    if evaluated:
        print(f"\n  Exact match        : {exact_count}/{evaluated}  ({exact_count/evaluated*100:.1f}%)")
        print(f"  Fuzzy match        : {fuzzy_count}/{evaluated}  ({fuzzy_count/evaluated*100:.1f}%)")
        print(f"  Symbolic match     : {symbolic_count}/{evaluated}  ({symbolic_count/evaluated*100:.1f}%)")
    print("=" * 55 + "\n")

    # -- Save results --
    stem         = Path(csv_path).stem
    results_path = f"{stem}_evaluation_results.csv"
    pd.DataFrame(records).to_csv(results_path, index=False)
    print(f"Per-sample results saved to: {results_path}")

    summary = {
        "total_samples"     : total,
        "evaluated"         : evaluated,
        "ocr_failures"      : failed_ocr,
        "exact_match_pct"   : round(exact_count    / evaluated * 100, 1) if evaluated else 0,
        "fuzzy_match_pct"   : round(fuzzy_count    / evaluated * 100, 1) if evaluated else 0,
        "symbolic_match_pct": round(symbolic_count / evaluated * 100, 1) if evaluated else 0,
    }
    summary_path = f"{stem}_evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to           : {summary_path}\n")

    return summary


# ---------------------------------------------
# CLI
# ---------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        required=True)
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--api_key",    required=True)
    parser.add_argument("--sample",     type=int, default=500)
    args = parser.parse_args()

    evaluate(
        csv_path   = args.csv,
        images_dir = args.images_dir,
        api_key    = args.api_key,
        sample     = args.sample,
    )