# Migração para LangChain

## Visão Geral

Este documento descreve a migração do projeto de uso direto da biblioteca `openai` para `langchain` e `langchain-openai`. A migração visa padronizar o código, facilitar futuras mudanças de provedor e aproveitar as funcionalidades adicionais do LangChain.

## Motivação

### Antes (OpenAI Direto)
- Uso direto da biblioteca `openai`
- Código específico para OpenAI
- Dificuldade para trocar de provedor no futuro
- Gerenciamento manual de chamadas de API

### Depois (LangChain)
- Abstração através do LangChain
- Facilita troca de provedor (Anthropic, Cohere, etc.)
- Acesso a recursos avançados (chains, agents, memory)
- Código mais padronizado e manutenível

## Arquivos Modificados

### 1. `src/generator/ntsl_robot_generator.py`

**Mudanças:**
- Substituído `from openai import OpenAI` por `from langchain_openai import ChatOpenAI`
- Função `get_openai_client()` renomeada para `get_chat_model()`
- Chamada `client.chat.completions.create()` substituída por `llm.invoke()`

**Exemplo de Código:**

```python
# ANTES
from openai import OpenAI

def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no .env")
    return OpenAI(api_key=api_key)

client = get_openai_client()
response = client.chat.completions.create(
    model=GENERATION_MODEL,
    messages=[{"role": "user", "content": prompt}],
    temperature=0.0
)
raw_code = response.choices[0].message.content.strip()

# DEPOIS
from langchain_openai import ChatOpenAI

def get_chat_model() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no .env")
    return ChatOpenAI(
        model=GENERATION_MODEL,
        temperature=0.0,
        api_key=api_key
    )

llm = get_chat_model()
response = llm.invoke(prompt)
raw_code = response.content.strip()
```

### 2. `src/rag/semantic_search.py`

**Mudanças:**
- Substituído `from openai import OpenAI` por `from langchain_openai import OpenAIEmbeddings`
- Função `get_openai_client()` renomeada para `get_embeddings_model()`
- Chamada `client.embeddings.create()` substituída por `embeddings.embed_query()`

**Exemplo de Código:**

```python
# ANTES
from openai import OpenAI

def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no .env")
    return OpenAI(api_key=api_key)

client = get_openai_client()
response = client.embeddings.create(
    model=EMBEDDING_MODEL,
    input=query
)
query_embedding = response.data[0].embedding

# DEPOIS
from langchain_openai import OpenAIEmbeddings

def get_embeddings_model() -> OpenAIEmbeddings:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY não encontrada no .env")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key
    )

embeddings = get_embeddings_model()
query_embedding = embeddings.embed_query(query)
```

### 3. `src/vector/vector_ingest.py`

**Mudanças:**
- Substituído `from openai import OpenAI` por `from langchain_openai import OpenAIEmbeddings`
- Chamada `client.embeddings.create()` substituída por `embeddings.embed_documents()`

**Exemplo de Código:**

```python
# ANTES
from openai import OpenAI

client = OpenAI(api_key=api_key)
response = client.embeddings.create(
    model=EMBEDDING_MODEL,
    input=texts  # lista de textos
)
embeddings = [e.embedding for e in response.data]

# DEPOIS
from langchain_openai import OpenAIEmbeddings

embeddings_model = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=api_key
)
embeddings = embeddings_model.embed_documents(texts)  # retorna lista de listas
```

## Diferenças Principais

### Chat Completions

| Aspecto | OpenAI Direto | LangChain |
|---------|---------------|-----------|
| Import | `from openai import OpenAI` | `from langchain_openai import ChatOpenAI` |
| Inicialização | `OpenAI(api_key=key)` | `ChatOpenAI(model="gpt-4o-mini", api_key=key)` |
| Chamada | `client.chat.completions.create()` | `llm.invoke(prompt)` |
| Resposta | `response.choices[0].message.content` | `response.content` |
| Mensagens | Lista de dicts `[{"role": "user", "content": "..."}]` | String direta ou `HumanMessage` |

### Embeddings

| Aspecto | OpenAI Direto | LangChain |
|---------|---------------|-----------|
| Import | `from openai import OpenAI` | `from langchain_openai import OpenAIEmbeddings` |
| Inicialização | `OpenAI(api_key=key)` | `OpenAIEmbeddings(model="text-embedding-3-small", api_key=key)` |
| Query única | `client.embeddings.create(input=query)` | `embeddings.embed_query(query)` |
| Múltiplos docs | `client.embeddings.create(input=texts)` | `embeddings.embed_documents(texts)` |
| Resposta | `response.data[0].embedding` | Retorna diretamente a lista de floats |

## Dependências

As seguintes dependências já estão presentes no `requirements.txt`:

```txt
langchain>=0.2.10
langchain-community>=0.2.10
langchain-openai>=0.1.8
```

## Variáveis de Ambiente

O LangChain utiliza automaticamente a variável de ambiente `OPENAI_API_KEY` se configurada. Caso contrário, pode ser passada explicitamente no construtor:

```python
# Opção 1: Usar variável de ambiente (recomendado)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Opção 2: Passar explicitamente
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY")
)
```

## Benefícios da Migração

1. **Abstração de Provedor**: Facilita troca para outros modelos (Anthropic Claude, Cohere, etc.)
2. **Padronização**: Código consistente usando LangChain em todo o projeto
3. **Funcionalidades Extras**: Acesso a chains, agents, memory, streaming, etc.
4. **Manutenibilidade**: Código mais alinhado com as dependências já instaladas
5. **Futuro**: Base sólida para implementar RAG mais avançado com LangChain

## Testes

Após a migração, é recomendado testar:

1. **Geração de Código NTSL**: Verificar se `generate_ntsl_robot()` ainda funciona corretamente
2. **Busca Semântica**: Testar `semantic_search()` com diferentes queries
3. **Ingestão Vetorial**: Executar `ingest_manual_ntsl()` para validar embeddings em batch

## Exemplo de Teste

```python
# Teste de geração
from src.generator.ntsl_robot_generator import generate_ntsl_robot

question = "Crie um robô NTSL que compre quando o RSI for menor que 30"
code = generate_ntsl_robot(question)
print(code)

# Teste de busca semântica
from src.rag.semantic_search import semantic_search

results = semantic_search("Como funciona o RSI na NTSL", top_k=5)
for r in results:
    print(f"Páginas: {r['page_start']}-{r['page_end']}")
    print(r['content'][:200])
```

## Próximos Passos

Com a base LangChain implementada, futuras melhorias podem incluir:

- **Chains**: Criar chains para pipeline de geração de código
- **Memory**: Adicionar memória de conversação para contexto
- **Streaming**: Implementar streaming de respostas
- **Agents**: Criar agents para decisões mais complexas
- **Retrievers**: Usar retrievers do LangChain para busca semântica

## Referências

- [Documentação LangChain](https://python.langchain.com/)
- [LangChain OpenAI Integration](https://python.langchain.com/docs/integrations/llms/openai)
- [LangChain Embeddings](https://python.langchain.com/docs/integrations/text_embedding/openai)

## Histórico de Versão

- **v1.0** (2024): Migração inicial de OpenAI direto para LangChain
