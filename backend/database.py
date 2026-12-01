
import sqlite3
from pathlib import Path

# =====================================
# KONFIGURASI DATABASE
# =====================================

ROOT = Path(__file__).resolve().parents[1]

DATABASE_DIR = ROOT / "database"

DATABASE_PATH = DATABASE_DIR / "phishguard.db"


# =====================================
# KONEKSI DATABASE
# =====================================

def get_connection():

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    return connection


# =====================================
# MEMBUAT TABEL
# =====================================

def init_db():

    connection = get_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS scan_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                url TEXT NOT NULL,

                prediction TEXT NOT NULL,

                phishing_score REAL NOT NULL,

                scan_date DATETIME DEFAULT CURRENT_TIMESTAMP

            )
        """)

        connection.commit()

        print("Database berhasil dibuat!")

    finally:

        connection.close()


# =====================================
# MENYIMPAN HASIL SCAN
# =====================================

def insert_scan(url, prediction, phishing_score):

    connection = get_connection()

    try:

        connection.execute("""

            INSERT INTO scan_history
            (url, prediction, phishing_score)

            VALUES (?, ?, ?)

        """, (
            url,
            prediction,
            phishing_score
        ))

        connection.commit()

    finally:

        connection.close()


# =====================================
# MENGAMBIL RIWAYAT SCAN
# =====================================

def get_history(limit=100):

    connection = get_connection()

    try:

        rows = connection.execute("""

            SELECT *
            FROM scan_history

            ORDER BY scan_date DESC
            LIMIT ?

        """, (limit,)).fetchall()

        return [dict(row) for row in rows]

    finally:

        connection.close()


# =====================================
# STATISTIK DASHBOARD
# =====================================

def get_statistics():

    connection = get_connection()

    try:

        total = connection.execute("""

            SELECT COUNT(*) AS total
            FROM scan_history

        """).fetchone()["total"]

        phishing = connection.execute("""

            SELECT COUNT(*) AS total
            FROM scan_history
            WHERE prediction = 'Phishing'

        """).fetchone()["total"]

        legitimate = connection.execute("""

            SELECT COUNT(*) AS total
            FROM scan_history
            WHERE prediction = 'Legitimate'

        """).fetchone()["total"]

        return {
            "total": total,
            "phishing": phishing,
            "legitimate": legitimate
        }

    finally:

        connection.close()
