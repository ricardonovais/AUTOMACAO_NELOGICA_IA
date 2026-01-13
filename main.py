import psycopg

DB_CONFIG = {
    "host": "localhost",
    "port": 5435,
    "dbname": "appdb",
    "user": "postgres",
    "password": "postgres"
}

def test_db_connection():
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            version = cur.fetchone()
            print("Conectado ao PostgreSQL com sucesso!")
            print(f"Versão: {version[0]}")

if __name__ == "__main__":
    test_db_connection()