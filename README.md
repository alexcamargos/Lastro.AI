# Lastro.ai

Assistente conversacional independente para consultar os Relatórios de
Política Monetária (RPM), os Relatórios de Inflação (RI) e as atas do Copom do
Banco Central do Brasil. As respostas apresentam links para as páginas
recuperadas. A aplicação sinaliza quando o recorte pedido está fora do acervo.

## Instalação e uso

Use Python 3.11 ou posterior e [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
```

Se ainda não tiver um `.env`, copie o [`.env.example`](.env.example) para
`.env` na raiz do projeto. Para usar a Groq, preencha `GROQ_API_KEY`.
O modelo padrão é `openai/gpt-oss-20b`. Para usar o Qwen, defina
`GROQ_MODEL_NAME=qwen/qwen3.8-27b`.
[Modelos disponíveis na Groq](https://console.groq.com/docs/models)

Para usar Ollama, configure `LLM_PROVIDER=ollama`, inicie o serviço local e
instale o modelo indicado por `OLLAMA_MODEL_NAME`. As variáveis
`LASTRO_EMBEDDING_MODEL` e `LASTRO_RERANKER_MODEL` também aceitam o caminho
local dos pesos para ambientes sem acesso ao Hugging Face.

```sh
uv run lastro process_batch 1
uv run lastro process_copom_minutes 2020
uv run lastro web
```

A interface Chainlit abre em `http://127.0.0.1:8000`. Para consultar no terminal
ou abrir o painel de atas, use os comandos abaixo.

```sh
uv run lastro ask "Quais riscos o Copom apontou na ata mais recente?"
uv run lastro search "Compare as decisões das reuniões 268 e 269 do Copom."
uv run lastro streamlit
```

`uv run main.py <comando>` também funciona no checkout. As interfaces ficam
disponíveis apenas na máquina local com os comandos acima.

## Acervo e atualização

`process_report` recebe a URL canônica de um PDF oficial do BCB.
`process_batch` considera os trimestres no período solicitado.
`process_copom_minutes` usa o catálogo oficial de atas e atualiza o histórico da
meta Selic. Para atualizar apenas a série de decisões, use
`uv run lastro refresh_selic`. O painel apresenta a decisão oficial, a taxa
identificada no texto da ata e um escore lexical de linguagem.

A ingestão arquiva PDFs por edição e SHA-256 em `data/raw`, extrai páginas para
`data/interim` e publica o corpus consultável em `data/processed`.
`LASTRO_DATA_DIR` permite selecionar outro diretório. Cada geração do índice
vincula vetores, trechos e páginas por manifesto. Uma reconstrução publica a
nova geração somente depois de processar as edições selecionadas.

Se você usava a estrutura anterior, execute `uv run lastro rebuild_database`.
O comando usa PDFs já arquivados com recibo e recupera novamente do BCB
as edições identificadas pelos nomes legados em `data/raw`. Se você só possui
o índice antigo, reconstrua o acervo com os comandos de ingestão acima.

## Verificação

```sh
uv run pytest
uv run ruff check src tests main.py
uv run ruff format --check src tests main.py
uv build --wheel
```

`uv run lastro evaluate` verifica a cobertura da extração.
`uv run lastro test_retrieval` verifica o recorte de consultas de referência
sobre as reuniões 268 e 269, o RPM de março de 2025 e o RI de dezembro de 2024.
Essas edições precisam estar publicadas no acervo selecionado.

[Especificação técnica](docs/spec.md) · [Licença MIT](LICENSE)
