import os
from typing import List, Dict

import psycopg
from langchain_openai import OpenAIEmbeddings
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
# MODELO DE EMBEDDINGS (LANGCHAIN)
# ======================================================

def get_embeddings_model() -> OpenAIEmbeddings:
    """
    Retorna o modelo de embeddings configurado usando LangChain.
    
    Returns:
        OpenAIEmbeddings: Instância do modelo de embeddings configurado
        
    Raises:
        RuntimeError: Se OPENAI_API_KEY não estiver configurada no .env
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no .env")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key
    )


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
    
    Args:
        query: Texto da consulta para busca semântica
        top_k: Número de resultados a retornar (padrão: 5)
        
    Returns:
        List[Dict]: Lista de dicionários contendo os chunks mais similares,
                    cada um com: source, page_start, page_end, content, distance
    """

    embeddings = get_embeddings_model()

    # 1️⃣ Gerar embedding da query
    query_embedding = embeddings.embed_query(query)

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
