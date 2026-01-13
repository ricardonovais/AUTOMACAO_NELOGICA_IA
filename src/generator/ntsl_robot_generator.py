import os
import re
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from src.rag.semantic_search import semantic_search


# ======================================================
# ENV
# ======================================================

load_dotenv()


# ======================================================
# CONFIGURAÇÕES
# ======================================================

GENERATION_MODEL = "gpt-4o-mini"
TOP_K_CONTEXT = 6


# ======================================================
# FUNÇÕES PROIBIDAS (HARD BLOCK)
# ======================================================

FORBIDDEN_FUNCTIONS = {
    "SampleRSI",
    "CalcRSI",
    "GetRSI",
    "IsBought",
    "IsSold",
    "SellShortAtMarket",
    "BuyToCoverAtMarket",
    "SellToCoverAtMarket",
}


# ======================================================
# MODELO DE CHAT (LANGCHAIN)
# ======================================================

def get_chat_model() -> ChatOpenAI:
    """
    Retorna o modelo de chat configurado usando LangChain.
    
    Returns:
        ChatOpenAI: Instância do modelo de chat configurado
        
    Raises:
        RuntimeError: Se OPENAI_API_KEY não estiver configurada no .env
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no .env")
    return ChatOpenAI(
        model=GENERATION_MODEL,
        temperature=0.0,
        api_key=api_key
    )


# ======================================================
# NORMALIZAÇÃO DE INPUT NTSL
# ======================================================

def normalize_input_syntax(code: str) -> str:
    """
    Corrige automaticamente:
    input X = 10;
    para:
    input
        X(10);
    """

    lines = code.splitlines()
    input_lines = []
    body_lines = []

    for line in lines:
        stripped = line.strip()
        match = re.match(r'^input\s+([A-Za-z_]\w*)\s*=\s*([0-9]+)\s*;', stripped)
        if match:
            name, value = match.groups()
            input_lines.append(f"    {name}({value});")
        else:
            body_lines.append(line)

    if input_lines:
        return "\n".join(
            ["input"]
            + input_lines
            + [""] 
            + body_lines
        )

    return code


# ======================================================
# VALIDADOR NTSL (SIMPLIFICADO E CORRETO)
# ======================================================

def validate_ntsl_code(code: str) -> str:
    """
    Bloqueia apenas funções proibidas.
    Não valida identificadores.
    """

    candidates = set(re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*\(', code))
    forbidden_used = candidates.intersection(FORBIDDEN_FUNCTIONS)

    if forbidden_used:
        return (
            "Não é possível implementar com as funções disponíveis no manual.\n"
            f"Funções proibidas encontradas: {', '.join(sorted(forbidden_used))}"
        )

    return code.strip()


# ======================================================
# PROMPT CONTROLADO (NTSL PURO)
# ======================================================

def build_prompt(context: str, question: str) -> str:
    return f"""
Você é um especialista em NTSL (Nelogica Trading System Language).

REGRAS ABSOLUTAS:
- Gere SOMENTE código NTSL válido.
- Use OBRIGATORIAMENTE a sintaxe correta de input:

input
    NomeDoParametro(valor);

- Utilize RSI(PeriodoRSI, 0).
- Utilize SOMENTE BuyAtMarket e SellAtMarket.
- NÃO use SampleRSI, CalcRSI, IsBought, IsSold ou short.
- NÃO escreva input no formato "input X = 10;".
- Se não for possível, retorne APENAS:
  "Não é possível implementar com as funções disponíveis no manual."

FORMATO:
- Retorne APENAS código NTSL.

CONTEXTO (manual NTSL):
{context}

SOLICITAÇÃO:
{question}
""".strip()


# ======================================================
# GERADOR DE ROBÔS NTSL
# ======================================================

def generate_ntsl_robot(question: str) -> str:
    """
    Gera código NTSL baseado em uma pergunta usando busca semântica e LangChain.
    
    Args:
        question: Pergunta descrevendo o robô NTSL desejado
        
    Returns:
        str: Código NTSL gerado ou mensagem de erro se não for possível implementar
    """
    chunks = semantic_search(question, top_k=TOP_K_CONTEXT)

    if not chunks:
        return "Não é possível implementar com as funções disponíveis no manual."

    context = "\n\n".join(
        f"[Páginas {c['page_start']}–{c['page_end']}]\n{c['content']}"
        for c in chunks
    )

    llm = get_chat_model()

    response = llm.invoke(build_prompt(context, question))

    raw_code = response.content.strip()

    # 🔧 Corrigir sintaxe de input se necessário
    fixed_code = normalize_input_syntax(raw_code)

    # 🔐 Validar
    return validate_ntsl_code(fixed_code)


# ======================================================
# TESTE LOCAL
# ======================================================

if __name__ == "__main__":
    question = (
        "Crie um robô NTSL que compre quando o RSI for menor que 30 "
        "e venda quando o RSI for maior que 70."
    )

    code = generate_ntsl_robot(question)

    print("\n🤖 RESULTADO FINAL:\n")
    print(code)
