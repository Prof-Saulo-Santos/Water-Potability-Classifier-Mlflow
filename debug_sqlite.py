import sqlite3
import os

db_file = "test_debug.db"
if os.path.exists(db_file):
    os.remove(db_file)

print(f"Testing SQLite creation on {os.getcwd()}...")
try:
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, name TEXT)")
    cursor.execute("INSERT INTO test (name) VALUES ('test_value')")
    conn.commit()
    print("Write successful.")

    cursor.execute("SELECT * FROM test")
    print(f"Read successful: {cursor.fetchall()}")

    conn.close()
    os.remove(db_file)
    print("Cleanup successful. SQLite is working locally.")
except Exception as e:
    print(f"SQLite Test Failed: {e}")
