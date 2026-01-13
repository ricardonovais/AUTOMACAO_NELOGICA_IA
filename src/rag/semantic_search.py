import os
from typing import List, Dict

import psycopg
from openai import OpenAI
from dotenv import load_dotenv


# ======================================================
# ENV
# ======================================================

load_dotenv()


# ======================================================
# CONFIGURAÇÕES
# ======================================================

DB_CONFIG = {
    "host": "localhost",
    "port": 5435,
    "dbname": "appdb",
    "user": "postgres",
    "password": "postgres",
}

EMBEDDING_MODEL = "text-embedding-3-small"  # 1536


# ======================================================
# CLIENTE OPENAI
# ======================================================

def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no .env")
    return OpenAI(api_key=api_key)


# ======================================================
# BUSCA SEMÂNTICA
# ======================================================

def semantic_search(
    query: str,
    top_k: int = 5
) -> List[Dict]:
    """
    Realiza busca semântica no manual NTSL usando pgVector.
    Retorna os top_k chunks mais similares à query.
    """

    client = get_openai_client()

    # 1️⃣ Gerar embedding da query
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query
    )
    query_embedding = response.data[0].embedding

    # 2️⃣ Buscar no PostgreSQL
    conn = psycopg.connect(**DB_CONFIG)

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    source,
                    page_start,
                    page_end,
                    content,
                    embedding <-> %s::vector AS distance
                FROM manual_ntsl_chunks
                ORDER BY embedding <-> %s::vector
                LIMIT %s;
                """,
                (
                    query_embedding,
                    query_embedding,
                    top_k
                )
            )

            rows = cur.fetchall()

    finally:
        conn.close()

    # 3️⃣ Formatar resultados
    results: List[Dict] = []
    for row in rows:
        results.append({
            "source": row[0],
            "page_start": row[1],
            "page_end": row[2],
            "content": row[3],
            "distance": float(row[4]),
        })

    return results


# ======================================================
# TESTE MANUAL
# ======================================================

if __name__ == "__main__":
    query = "Como funciona o RSI na NTSL"

    print(f"\n🔍 Consulta: {query}\n")

    results = semantic_search(query, top_k=5)

    for i, r in enumerate(results, start=1):
        print("=" * 100)
        print(f"Resultado {i}")
        print(f"Páginas: {r['page_start']}–{r['page_end']}")
        print(f"Distância: {r['distance']:.4f}")
        print("\nTrecho:")
        print(r["content"][:600])
