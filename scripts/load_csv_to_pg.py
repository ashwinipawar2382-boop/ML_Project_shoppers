"""
Load CSV, apply transform.transform_data, and write to PostgreSQL table 'transformed_shoppers'.
Usage: python scripts/load_csv_to_pg.py [csv_path]
"""
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
import pandas as pd
import sys
from pathlib import Path

# ensure project root in path to import etl.transform
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from etl.transform import transform_data

load_dotenv()

CSV_DEFAULT = r"C:\Users\ASHWINI\OneDrive\Desktop\online_shoppers_intention__1_.csv"
csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_DEFAULT

print(f"Loading CSV from: {csv_path}")

df = pd.read_csv(csv_path)
print(f"Raw rows: {len(df)}")

# apply transform
df_transformed = transform_data(df)

# build Postgres engine from env vars
PG_HOST = os.getenv('PG_HOST', 'localhost')
PG_PORT = os.getenv('PG_PORT', '5432')
PG_USER = os.getenv('PG_USER', 'postgres')
PG_PASSWORD = os.getenv('PG_PASSWORD', 'postgres')
PG_NAME = os.getenv('PG_NAME', 'shoppers_warehouse')

engine_url = f"postgresql+psycopg2://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_NAME}"
print(f"Connecting to Postgres at: {engine_url}")

engine = create_engine(engine_url)

# write to table
print("Writing transformed data to table 'transformed_shoppers' (if_exists=replace)")
df_transformed.to_sql('transformed_shoppers', engine, if_exists='replace', index=False)
print(f"Loaded {len(df_transformed)} rows into transformed_shoppers")
