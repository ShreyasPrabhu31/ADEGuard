import pandas as pd
from pathlib import Path

DATA_PATH = Path("/Users/madhumithagannavaram/Documents/VAERS_project/data/covid_vaers_adeguard_25.csv")
OUT_DIR = Path("processed")
OUT_DIR.mkdir(exist_ok=True)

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
    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"Loaded {len(df):,} rows")

    df["doc_text"] = df.apply(build_doc_text, axis=1)

    df.to_parquet(OUT_DIR / "vaers_merged.parquet", index=False)
    print("Saved processed/vaers_merged.parquet")

if __name__ == "__main__":
    main()
