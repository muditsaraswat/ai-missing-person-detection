
import json
import sqlite3
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).parent
DATABASE_FILE = BASE_DIR / "data" / "missing_people.db"
JSON_FILE = BASE_DIR / "data" / "missing_people.json"


def get_connection():
    DATABASE_FILE.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_FILE)


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS migration_status (
                id INTEGER PRIMARY KEY,
                completed INTEGER NOT NULL
            )
        """)

        migration = conn.execute(
            "SELECT completed FROM migration_status WHERE id = 1"
        ).fetchone()

        if migration is None:
            if JSON_FILE.exists():
                with open(JSON_FILE, "r") as file:
                    people = json.load(file)

                for person in people:
                    conn.execute(
                        "INSERT INTO people (name, embedding) VALUES (?, ?)",
                        (
                            person["name"],
                            json.dumps(person["embedding"])
                        )
                    )

            conn.execute(
                "INSERT INTO migration_status (id, completed) VALUES (1, 1)"
            )


def load_people():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT name, embedding FROM people"
        ).fetchall()

    return [
        {
            "name": name,
            "embedding": json.loads(embedding)
        }
        for name, embedding in rows
    ]


def register_person(name, embedding):
    embedding_json = json.dumps(embedding.tolist())

    with get_connection() as conn:
        conn.execute(
            "INSERT INTO people (name, embedding) VALUES (?, ?)",
            (name, embedding_json)
        )

    print(f"{name} registered successfully.")


def find_matches(target_embedding, threshold=0.40, top_k=3):
    people = load_people()
    candidates = []

    target_norm = np.linalg.norm(target_embedding)

    if target_norm == 0:
        return []

    for person in people:
        stored_embedding = np.array(
            person["embedding"], dtype=np.float32
        )

        stored_norm = np.linalg.norm(stored_embedding)

        if stored_norm == 0:
            continue

        similarity = np.dot(
            target_embedding, stored_embedding
        ) / (target_norm * stored_norm)

        if similarity >= threshold:
            candidates.append({
                "name": person["name"],
                "similarity": float(similarity)
            })

    candidates.sort(
        key=lambda candidate: candidate["similarity"],
        reverse=True
    )

    return candidates[:top_k]


def find_match(target_embedding, threshold=0.40):
    candidates = find_matches(
        target_embedding,
        threshold=threshold,
        top_k=1
    )

    if candidates:
        return candidates[0]["name"], candidates[0]["similarity"]

    return None, -1
