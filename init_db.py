import sqlite3

conn = sqlite3.connect("patients.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER,
    gender TEXT,
    tumor_type TEXT,
    confidence REAL,
    date TEXT
)
""")

conn.commit()
conn.close()

print("Database created successfully")
