import os
import time
from typing import List, Dict

import psycopg
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

from src.ingest.pdf_ingest import generate_chunks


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

EMBEDDING_MODEL = "text-embedding-3-small"  # 1536 dimensões
BATCH_SIZE = 10                              # estável no Windows
SLEEP_SECONDS = 0.2                          # evita rate-limit


# ======================================================
# INGESTÃO
# ======================================================

def ingest_manual_ntsl() -> None:
    """
    Realiza a ingestão vetorial do manual NTSL no banco de dados PostgreSQL.
    
    Processa chunks do PDF, gera embeddings usando LangChain e armazena
    no banco de dados com pgvector.
    
    Raises:
        RuntimeError: Se OPENAI_API_KEY não estiver configurada no .env
    """
    print("🚀 Iniciando ingestão vetorial do manual NTSL")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no arquivo .env")

    embeddings_model = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key
    )
    conn = psycopg.connect(**DB_CONFIG)

    chunks: List[Dict] = list(generate_chunks())
    total_chunks = len(chunks)

    if total_chunks == 0:
        print("⚠️ Nenhum chunk encontrado. Ingestão abortada.")
        return

    print(f"Total de chunks encontrados: {total_chunks}")

    inserted = 0

    try:
        with conn.cursor() as cur:
            for i in range(0, total_chunks, BATCH_SIZE):
                batch = chunks[i:i + BATCH_SIZE]
                texts = [c["content"] for c in batch]

                # Gerar embeddings usando LangChain
                embeddings = embeddings_model.embed_documents(texts)

                for chunk, embedding in zip(batch, embeddings):
                    cur.execute(
                        """
                        INSERT INTO manual_ntsl_chunks
                            (source, page_start, page_end, content, embedding)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (
                            chunk["source"],
                            chunk["page_start"],
                            chunk["page_end"],
                            chunk["content"],
                            embedding
                        )
                    )

                conn.commit()
                inserted += len(batch)

                print(f"✅ {inserted}/{total_chunks} chunks inseridos")
                time.sleep(SLEEP_SECONDS)

        print("\n🎉 INGESTÃO FINALIZADA COM SUCESSO")
        print(f"📦 TOTAL DE CHUNKS GRAVADOS: {inserted}")

    except Exception as e:
        conn.rollback()
        print("❌ Erro durante ingestão — rollback executado")
        raise e

    finally:
        conn.close()


# ======================================================
# EXECUÇÃO
# ======================================================

if __name__ == "__main__":
    ingest_manual_ntsl()
