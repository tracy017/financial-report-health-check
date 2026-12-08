"""
SQLite 存取：把整理好的年度财务数据存进 data/financials.db。
一张表 financials：每家公司每个年份一行（代码、年份、9个科目、抓取时间）。
"""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path("data") / "financials.db"
COLUMNS = ["cash", "ar", "inventory", "short_loan", "noncur_1y",
           "revenue", "cost", "net_profit", "cfo"]


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cols = ", ".join(f"{c} REAL" for c in COLUMNS)
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS financials ("
        f"code TEXT NOT NULL, year INTEGER NOT NULL, {cols}, "
        f"fetched_at TEXT NOT NULL, PRIMARY KEY (code, year))"
    )
    return conn


def save_table(code: str, table: pd.DataFrame) -> None:
    """保存一家公司的年度数据（覆盖该公司旧数据）。"""
    df = table.reindex(columns=COLUMNS).copy()
    df.index.name = "year"
    df = df.reset_index()
    df["year"] = df["year"].astype(int)
    df.insert(0, "code", code)
    df["fetched_at"] = datetime.now().isoformat(timespec="seconds")
    with closing(_connect()) as conn:
        with conn:  # 一次事务：先删后写，中途出错不会留下半截数据
            conn.execute("DELETE FROM financials WHERE code = ?", (code,))
            df.to_sql("financials", conn, if_exists="append", index=False)


def load_table(code: str):
    """读取一家公司的年度数据。返回 (表, 抓取时间)，没有就返回 None。"""
    with closing(_connect()) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM financials WHERE code = ? ORDER BY year", conn, params=(code,))
    if df.empty:
        return None
    fetched_at = datetime.fromisoformat(df["fetched_at"].max())
    table = df.set_index("year")[COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    table.index.name = "year"      # 整列为空的科目读回来是 None，这里统一转成数字型的 NaN
    return table, fetched_at


def list_codes() -> list:
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT DISTINCT code FROM financials ORDER BY code").fetchall()
    return [r[0] for r in rows]
