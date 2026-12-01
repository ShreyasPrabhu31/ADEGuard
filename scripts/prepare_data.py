"""Step 1 - Prepare VAERS data.

Reads a merged VAERS CSV (VAERSDATA + VAERSVAX + VAERSSYMPTOMS joined on
VAERS_ID), builds a `doc_text` field per report and writes a parquet file.

Usage:
    python scripts/prepare_data.py --input data/raw/Sample_vaers_data.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from adeguard.config import MERGED_PARQUET_PATH, SAMPLE_CSV_PATH


def build_doc_text(row):
    return (
        f"VAERS ID: {row['VAERS_ID']}\n"
        f"Year: {row.get('YEAR','')}\n"
        f"Age: {row.get('AGE_YRS','')}, Sex: {row.get('SEX','')}\n\n"
        f"Vaccine / Drug Information:\n"
        f" - Type: {row.get('VAX_TYPE','')}\n"
        f" - Name: {row.get('VAX_NAME','')}\n"
        f" - Manufacturer: {row.get('VAX_MANU','')}\n\n"
        f"Symptoms:\n"
        f" - Primary: {row.get('SYMPTOM1','')}\n"
        f" - Structured: {row.get('SYMPTOMS_STRUCT','')}\n"
        f" - Narrative: {row.get('SYMPTOM_TEXT','')}\n\n"
        f"Serious Outcomes:\n"
        f" - Hospitalized: {row.get('HOSPITAL','')}\n"
        f" - Life Threatening: {row.get('L_THREAT','')}\n"
        f" - Death: {row.get('DIED','')}\n"
        f" - Disability: {row.get('DISABLE','')}\n"
        f" - Severe: {row.get('SEVERE','')}\n\n"
        f"Age Group: {row.get('AGE_GROUP','')}\n"
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=SAMPLE_CSV_PATH, help="Merged VAERS CSV")
    parser.add_argument("--output", type=Path, default=MERGED_PARQUET_PATH, help="Output parquet path")
    args = parser.parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    print(f"Loaded {len(df):,} rows")

    df["doc_text"] = df.apply(build_doc_text, axis=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"Saved {args.output}")

if __name__ == "__main__":
    main()
