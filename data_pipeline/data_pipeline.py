from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


BASE_URL = "https://books.toscrape.com/"
FIXED_GBP_TO_INR = 105.50

                                                                    
CATEGORY_URLS = {
    "Default": "catalogue/category/books/default_15/index.html",
    "Mystery": "catalogue/category/books/mystery_3/index.html",
    "Young Adult": "catalogue/category/books/young-adult_21/index.html",
}

RATING_MAP = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5,
}

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "books_catalogue.sqlite3"
RAW_CSV = ROOT / "outputs" / "raw_books.csv"
CLEAN_CSV = ROOT / "outputs" / "clean_books.csv"
SQL_OUTPUT = ROOT / "outputs" / "sql_outputs.txt"
JOIN_COMPARE = ROOT / "outputs" / "join_comparison.txt"


def get_soup(url: str) -> BeautifulSoup:
    response = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0 (data-pipeline assignment)"},
    )
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def scrape_category(category_name: str, relative_url: str) -> list[dict]:
    rows: list[dict] = []
    next_url = BASE_URL + relative_url

    while next_url:
        soup = get_soup(next_url)

        for card in soup.select("article.product_pod"):
            title_tag = card.select_one("h3 a")
            price_tag = card.select_one("p.price_color")
            rating_tag = card.select_one("p.star-rating")
            availability_tag = card.select_one("p.instock.availability")

            rows.append(
                {
                    "title": title_tag.get("title", "").strip() if title_tag else "",
                    "price": price_tag.get_text(" ", strip=True) if price_tag else "",
                    "star_rating": (
                        " ".join(rating_tag.get("class", []))
                        .replace("star-rating", "")
                        .strip()
                        if rating_tag
                        else ""
                    ),
                    "availability": (
                        availability_tag.get_text(" ", strip=True)
                        if availability_tag
                        else ""
                    ),
                    "category": category_name,
                }
            )

        next_link = soup.select_one("li.next a")
        if next_link and next_link.get("href"):
            next_url = requests.compat.urljoin(next_url, next_link["href"])
        else:
            next_url = None

    return rows


def parse_price(value: str) -> float:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", value or "")
    if not match:
        raise ValueError(f"Cannot parse price: {value!r}")
    return float(match.group(1))


def parse_rating(value: str) -> int:
    cleaned = (value or "").strip().title()
    if cleaned not in RATING_MAP:
        raise ValueError(f"Cannot parse rating: {value!r}")
    return RATING_MAP[cleaned]


def parse_stock(value: str) -> bool:
    cleaned = (value or "").strip().lower()
    if "in stock" in cleaned:
        return True
    if "out of stock" in cleaned:
        return False
    raise ValueError(f"Cannot parse availability: {value!r}")


def clean_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    df["price_gbp"] = pd.to_numeric(
        df["price"].map(parse_price), errors="coerce"
    )
    df["rating"] = pd.to_numeric(
        df["star_rating"].map(parse_rating), errors="coerce"
    )
    df["in_stock"] = df["availability"].map(parse_stock)

                                            
    for col in ["price_gbp", "rating"]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

                                                   
    before = len(df)
    df = df.dropna(subset=["title", "category", "in_stock"]).copy()
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with missing required non-numeric fields.")

    df["rating"] = df["rating"].round().astype(int).clip(1, 5)
    df["in_stock"] = df["in_stock"].astype(bool)
    df["price_inr"] = (df["price_gbp"] * FIXED_GBP_TO_INR).round(2)

                                                                        
    return df[
        [
            "title",
            "price_gbp",
            "rating",
            "in_stock",
            "price_inr",
            "category",
        ]
    ].reset_index(drop=True)


def create_database(clean_df: pd.DataFrame) -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        conn.executescript(
            """
            CREATE TABLE categories (
                category_id INTEGER PRIMARY KEY,
                category_name TEXT NOT NULL UNIQUE
            );

            CREATE TABLE books (
                book_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                price_gbp REAL NOT NULL,
                price_inr REAL NOT NULL,
                rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                in_stock INTEGER NOT NULL CHECK (in_stock IN (0, 1)),
                category_id INTEGER NOT NULL,
                FOREIGN KEY (category_id)
                    REFERENCES categories(category_id)
            );
            """
        )

        categories = sorted(clean_df["category"].unique())
        conn.executemany(
            "INSERT INTO categories(category_name) VALUES (?)",
            [(c,) for c in categories],
        )

        category_ids = dict(
            conn.execute("SELECT category_name, category_id FROM categories")
        )

        book_rows = [
            (
                row.title,
                float(row.price_gbp),
                float(row.price_inr),
                int(row.rating),
                int(row.in_stock),
                category_ids[row.category],
            )
            for row in clean_df.itertuples(index=False)
        ]

        conn.executemany(
            """
            INSERT INTO books
                (title, price_gbp, price_inr, rating, in_stock, category_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            book_rows,
        )
        conn.commit()


QUERIES = {
    "01_select_where": """
        SELECT title, price_gbp, rating, in_stock
        FROM books
        WHERE in_stock = 1 AND rating >= 4
        ORDER BY rating DESC, price_gbp DESC
        LIMIT 10;
    """,
    "02_order_by_limit": """
        SELECT title, price_gbp, price_inr
        FROM books
        ORDER BY price_inr DESC
        LIMIT 10;
    """,
    "03_distinct": """
        SELECT DISTINCT rating
        FROM books
        ORDER BY rating;
    """,
    "04_between": """
        SELECT title, price_gbp, rating
        FROM books
        WHERE price_gbp BETWEEN 10 AND 20
        ORDER BY price_gbp;
    """,
    "05_in": """
        SELECT title, rating, in_stock
        FROM books
        WHERE category_id IN (
            SELECT category_id
            FROM categories
            WHERE category_name IN ('Mystery', 'Young Adult')
        )
        ORDER BY rating DESC, title
        LIMIT 15;
    """,
    "06_join_top_rated_per_category": """
        SELECT c.category_name, b.title, b.rating, b.price_gbp, b.in_stock
        FROM books AS b
        JOIN categories AS c
          ON b.category_id = c.category_id
        WHERE b.rating = (
            SELECT MAX(b2.rating)
            FROM books AS b2
            WHERE b2.category_id = b.category_id
        )
        ORDER BY c.category_name, b.title
        LIMIT 20;
    """,
}


def execute_and_save_queries() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        with SQL_OUTPUT.open("w", encoding="utf-8") as out:
            for name, query in QUERIES.items():
                out.write(f"\n{'=' * 80}\n{name}\n{'=' * 80}\n")
                out.write(query.strip() + "\n\n")
                result = pd.read_sql(query, conn)
                out.write(result.to_string(index=False))
                out.write("\n")

                                                 
            q1 = QUERIES["01_select_where"]
            q_join = QUERIES["06_join_top_rated_per_category"]
            df_sql_1 = pd.read_sql(q1, conn)
            df_sql_join = pd.read_sql(q_join, conn)

                                                                 
    categories_df = pd.read_sql(
        "SELECT category_id, category_name FROM categories", sqlite3.connect(DB_PATH)
    )
    books_df = pd.read_sql(
        """
        SELECT book_id, title, price_gbp, price_inr, rating, in_stock, category_id
        FROM books
        """,
        sqlite3.connect(DB_PATH),
    )

    merged = books_df.merge(categories_df, on="category_id", how="inner")
    merged["category_name"] = merged["category_name"].astype(str)

                                                          
    max_rating = merged.groupby("category_id")["rating"].transform("max")
    df_merge_join = (
        merged.loc[max_rating.eq(merged["rating"])]
        [["category_name", "title", "rating", "price_gbp", "in_stock"]]
        .sort_values(["category_name", "title"])
        .head(20)
        .reset_index(drop=True)
    )
    df_sql_join = df_sql_join.reset_index(drop=True)

    equivalent = df_sql_join.equals(df_merge_join)

    with JOIN_COMPARE.open("w", encoding="utf-8") as out:
        out.write("pd.read_sql JOIN result\n")
        out.write(df_sql_join.to_string(index=False))
        out.write("\n\npd.merge in-memory equivalent\n")
        out.write(df_merge_join.to_string(index=False))
        out.write(f"\n\nEquivalent outputs: {equivalent}\n")

    print("\nQuery outputs saved to:", SQL_OUTPUT)
    print("JOIN comparison saved to:", JOIN_COMPARE)
    print("pd.read_sql WHERE result shape:", df_sql_1.shape)
    print("JOIN equivalence:", equivalent)


def main() -> None:
    raw_rows: list[dict] = []
    for category, url in CATEGORY_URLS.items():
        rows = scrape_category(category, url)
        print(f"{category}: scraped {len(rows)} books")
        raw_rows.extend(rows)

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(RAW_CSV, index=False)

    clean_df = clean_data(raw_df)

    if len(clean_df) < 60:
        raise RuntimeError(
            f"Only {len(clean_df)} cleaned rows were produced; at least 60 are required."
        )
    if clean_df["category"].nunique() < 3:
        raise RuntimeError("At least 3 categories are required.")

    clean_df.to_csv(CLEAN_CSV, index=False)
    create_database(clean_df)
    execute_and_save_queries()

    print("\nPipeline complete.")
    print(f"Rows: {len(clean_df)}")
    print(f"Categories: {clean_df['category'].nunique()}")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    main()
