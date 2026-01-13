import re
from pathlib import Path
from typing import List, Dict, Iterable

from pypdf import PdfReader


# ======================================================
# CONFIGURAÇÕES
# ======================================================

PDF_PATH = Path("data\ManualNTSL.pdf")   # ajuste se necessário
CHUNK_SIZE = 500                   # palavras por chunk (aprox.)
CHUNK_OVERLAP = 80                 # overlap para preservar contexto
MIN_TEXT_LEN = 150                 # filtro de páginas muito curtas


# ======================================================
# NORMALIZAÇÃO DE TEXTO
# ======================================================

def normalize_text(text: str) -> str:
    """
    Corrige problemas comuns de PDFs:
    - palavras coladas
    - ausência de espaços
    SEM afetar código NTSL.
    """

    if not text:
        return text

    text = text.strip()

    # Heurística: não normalizar blocos com forte indício de código NTSL
    code_markers = ("(", ")", ";", ":", "{", "}", "input", "var", "begin", "end")
    if any(marker in text for marker in code_markers):
        return text

    # Espaço entre letra minúscula e maiúscula (ex: todasVersões)
    text = re.sub(
        r'([a-záéíóúãõçàêôü])([A-ZÁÉÍÓÚÃÕÇÀÊÔÜ])',
        r'\1 \2',
        text
    )

    # Espaço entre letra e número
    text = re.sub(
        r'([A-Za-zÁÉÍÓÚáéíóúãõç])(\d)',
        r'\1 \2',
        text
    )

    # Espaço entre número e letra
    text = re.sub(
        r'(\d)([A-Za-zÁÉÍÓÚáéíóúãõç])',
        r'\1 \2',
        text
    )

    # Múltiplos espaços → espaço único
    text = re.sub(r'\s{2,}', ' ', text)

    return text.strip()


# ======================================================
# EXTRAÇÃO DE TEXTO DO PDF
# ======================================================

def extract_pages_text(pdf_path: Path) -> List[str]:
    reader = PdfReader(str(pdf_path))
    pages_text: List[str] = []

    for page in reader.pages:
        raw_text = page.extract_text() or ""
        clean_text = normalize_text(raw_text)
        pages_text.append(clean_text)

    return pages_text


# ======================================================
# FILTROS DE PÁGINAS
# ======================================================

def is_useful_page(text: str) -> bool:
    if not text:
        return False

    if len(text.strip()) < MIN_TEXT_LEN:
        return False

    # Heurísticas simples para índice/sumário
    if "........" in text and "Sumário" in text:
        return False

    return True


# ======================================================
# CHUNKING
# ======================================================

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> Iterable[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    total = len(words)

    while start < total:
        end = min(start + chunk_size, total)
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        if end == total:
            break

        start = end - overlap if end - overlap > start else end

    return chunks


# ======================================================
# GERADOR PRINCIPAL
# ======================================================

def generate_chunks() -> Iterable[Dict]:
    pages = extract_pages_text(PDF_PATH)
    print(f"PDF carregado: {len(pages)} páginas encontradas.")

    useful_pages: List[Dict] = []

    for idx, text in enumerate(pages, start=1):
        if is_useful_page(text):
            useful_pages.append({
                "page": idx,
                "text": text
            })

    print(f"Páginas úteis extraídas: {len(useful_pages)}")

    for page_data in useful_pages:
        page_num = page_data["page"]
        text = page_data["text"]

        for chunk in chunk_text(text):
            yield {
                "source": PDF_PATH.name,
                "page_start": page_num,
                "page_end": page_num,
                "content": chunk
            }


# ======================================================
# TESTE LOCAL
# ======================================================

if __name__ == "__main__":
    from itertools import islice

    preview = list(islice(generate_chunks(), 5))
    for i, c in enumerate(preview, start=1):
        print("=" * 100)
        print(f"Chunk {i}")
        print(f"Páginas: {c['page_start']}")
        print(c["content"][:500])
