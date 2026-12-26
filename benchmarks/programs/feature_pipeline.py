"""Turn a table of purchases into groups of customers, with pandas and NumPy.

Reads the purchases from a Parquet file, builds the features of each customer,
reduces them with a principal component analysis, groups the customers with
k-means from several starts, and writes the outcome to another Parquet file.
pandas works mostly in one thread. NumPy's matrix products use the BLAS threads.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = 30
MONTHS = 12
PURCHASES = 40  # for each customer, on average
COMPONENTS = 50
GROUPS = 40
ROUNDS = 30


def write_purchases(path: Path, customers: int) -> None:
    rng = np.random.default_rng(0)
    rows = customers * PURCHASES
    customer = rng.integers(0, customers, size=rows)
    budget = rng.gamma(2.0, 10.0, size=customers)
    favourite = rng.integers(0, CATEGORIES, size=customers)
    any_category = rng.integers(0, CATEGORIES, size=rows)
    purchases = pd.DataFrame(
        {
            "customer": customer,
            "day": rng.integers(0, MONTHS * 30, size=rows),
            "category": np.where(rng.random(rows) < 0.3, favourite[customer], any_category),
            "price": budget[customer] * rng.lognormal(0.0, 0.5, size=rows),
            "quantity": rng.integers(1, 6, size=rows),
        }
    )
    purchases.to_parquet(path)


def customer_features(purchases: pd.DataFrame) -> pd.DataFrame:
    purchases = purchases.sort_values(["customer", "day"], ignore_index=True)
    purchases["value"] = purchases["price"] * purchases["quantity"]
    purchases["month"] = purchases["day"] // 30
    purchases["gap"] = purchases.groupby("customer")["day"].diff()
    purchases["recent"] = purchases.groupby("customer")["value"].rolling(5, min_periods=1).mean().to_numpy()
    totals = purchases.groupby("customer").agg(
        count=("value", "size"),
        spent=("value", "sum"),
        spread=("value", "std"),
        largest=("value", "max"),
        days=("day", "nunique"),
        gap=("gap", "mean"),
        recent=("recent", "last"),
    )
    spent = purchases.pivot_table(
        index="customer", columns=["category", "month"], values="value", aggfunc="sum", fill_value=0.0
    )
    spent.columns = [f"category {category}, month {month}" for category, month in spent.columns]
    return totals.join(spent).fillna(0.0)


def principal_components(table: np.ndarray, count: int) -> np.ndarray:
    values, vectors = np.linalg.eigh(table.T @ table / len(table))
    return table @ vectors[:, np.argsort(values)[::-1][:count]]


def k_means(points: np.ndarray, start: int) -> tuple[float, np.ndarray]:
    centres = points[np.random.default_rng(start).choice(len(points), GROUPS, replace=False)]
    lengths = (points**2).sum(axis=1)
    for _ in range(ROUNDS):
        distances = lengths[:, None] - 2 * points @ centres.T + (centres**2).sum(axis=1)
        nearest = distances.argmin(axis=1)
        members = np.zeros((GROUPS, len(points)))
        members[nearest, np.arange(len(points))] = 1.0
        centres = members @ points / np.maximum(members.sum(axis=1, keepdims=True), 1.0)
    return float(distances.min(axis=1).mean()), nearest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--customers", type=int, default=100_000)
    parser.add_argument("--starts", type=int, default=10, help="starts of k-means")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder, "purchases.parquet")
        write_purchases(source, args.customers)
        features = customer_features(pd.read_parquet(source))
        table = np.log1p(features.to_numpy(dtype=float))
        table = (table - table.mean(axis=0)) / np.maximum(table.std(axis=0), 1e-9)
        reduced = principal_components(table, COMPONENTS)
        outcomes = (k_means(reduced, start) for start in range(args.starts))
        distance, features["group"] = min(outcomes, key=lambda outcome: outcome[0])
        features.to_parquet(Path(folder, "customers.parquet"))
    rows, columns = table.shape
    print(f"{rows} customers with {columns} features, mean squared distance {distance:.3f}")


if __name__ == "__main__":
    main()
