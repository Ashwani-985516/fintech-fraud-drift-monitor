import os
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class FraudDataCollector:
    def __init__(self):
        user = os.getenv("DB_USER")
        password = os.getenv("DB_PASSWORD", "")
        host = os.getenv("DB_HOST")
        if not user or not host:
            raise RuntimeError("DB_USER and DB_HOST must be set in the project .env file.")

        db_url = (
            f"mysql+mysqlconnector://{quote_plus(user)}:{quote_plus(password)}"
            f"@{host}/fraud_detection"
        )
        self.__engine = create_engine(db_url)

    def fetch_unified_data(self, limit: int | None = None) -> pd.DataFrame:
        query = """
            SELECT 
                t.*,
                i.DeviceType,
                i.DeviceInfo,
                i.id_30,
                i.id_31
            FROM train_transaction t
            LEFT JOIN train_identity i
                ON t.TransactionID = i.TransactionID
        """
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError("limit must be a positive integer or None.")
            query += f" LIMIT {limit}"

        return pd.read_sql(query, self.__engine)


if __name__ == "__main__":
    collector = FraudDataCollector()
    df = collector.fetch_unified_data(limit=100000)
    print("Data successfully fetched! Shape:", df.shape)
    print(df.head())