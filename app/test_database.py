import sqlite3
from database import DATABASE_FILE

conn = sqlite3.connect(DATABASE_FILE)

rows = conn.execute("""
    SELECT name, COUNT(*) AS total
    FROM people
    GROUP BY name
    HAVING COUNT(*) > 1
""").fetchall()

print("Duplicate registrations:")

for name, total in rows:
    print(name, ":", total)

conn.close()