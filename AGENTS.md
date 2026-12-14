# Trabalhando no Lastro.ai

O Lastro.ai consulta os Relatórios de Política Monetária (RPM), os Relatórios
de Inflação (RI) e as atas do Copom publicados pelo Banco Central do Brasil
(BCB). O assistente responde com referências às páginas recuperadas e informa
quando o acervo não cobre o recorte pedido. O painel usa as atas para explorar
a linguagem do Copom e cruza a taxa extraída do texto com a meta Selic oficial.

Ao assumir uma tarefa, leia a seção correspondente abaixo e compare a mudança
com o comportamento esperado na [especificação técnica](docs/spec.md). Use o
[README](README.md) para instalação, configuração e exemplos da CLI.

## Onde começar

| Se a tarefa envolve | Comece por | Testes de referência |
| --- | --- | --- |
| Catálogo, download, extração ou publicação | [Ingestão](src/lastro_ai/core/ingestion.py), [extração](src/lastro_ai/core/extracting.py), [pipeline](src/lastro_ai/core/pipeline.py) e [índice FAISS](src/lastro_ai/core/embedding.py) | [Publicação do acervo](tests/test_corpus_publication.py) |
| Recorte por edição, período ou reunião | [Recuperação](src/lastro_ai/agent/tools/retrieval.py) | [Recortes, sessão e citações](tests/test_grounding.py) |
| Respostas, citações ou provedor de linguagem | [Agente](src/lastro_ai/agent/core.py), [contrato de consulta](src/lastro_ai/api/qa.py), [prompts](src/lastro_ai/prompts/agent.toml) e [adaptadores Groq e Ollama](src/lastro_ai/agent/services/) | [Recortes, sessão e citações](tests/test_grounding.py) |
| Indicadores, histórico da Selic ou painel | [Histórico oficial](src/lastro_ai/core/rates.py), [análise das atas](src/lastro_ai/core/copom_analytics.py) e [interface Streamlit](src/lastro_ai/web/streamlit_app.py) | [Indicadores](tests/test_copom_analytics.py) e [painel](tests/test_dashboard.py) |
| Comandos, chat ou montagem dos componentes | [CLI](src/lastro_ai/cli.py), [consulta no painel](src/lastro_ai/web/document_chat.py) e [composição](src/lastro_ai/bootstrap.py) | [Fronteiras de importação](tests/test_architecture.py) |

## Contratos e composição

- Mantenha cada módulo de `src/lastro_ai/api/` autocontido, com imports
  restritos à biblioteca padrão. `corpus.py` descreve fontes e documentos
  brutos. `qa.py` define recortes, evidências e interfaces de recuperação.
- Nos módulos de implementação, consuma os contratos e receba as dependências
  por injeção. Conecte implementações concretas em `bootstrap.py` e nos demais
  pontos de composição declarados em `[tool.lastro.architecture]` no
  [pyproject.toml](pyproject.toml). O pytest verifica essas fronteiras no CI.
- Use [config.py](src/lastro_ai/config.py) para a configuração de execução e
  [`.env.example`](.env.example) como referência das variáveis. Mantenha
  credenciais e `.env` fora do Git.
- Siga PEP 8, use docstrings no estilo Google e trate exceções específicas com
  registro do erro ou propagação com contexto. As regras do Ruff ficam no
  [pyproject.toml](pyproject.toml).

## Comportamentos a preservar

- **Acervo.** Preserve o fluxo `raw/` → `interim/` → `processed/` sob
  `LASTRO_DATA_DIR`. Arquive os PDFs oficiais por edição e SHA-256 e preserve
  os recibos de coleta. As páginas normalizadas alimentam a busca e o painel.
  Use dados oficiais do BCB no acervo e reserve dados sintéticos para os testes.
- **Publicação.** Mantenha índice, trechos e páginas na mesma geração, vinculados
  pelo manifesto e seus hashes. Atualize `CURRENT` só depois que a geração
  estiver completa. Uma falha preserva a geração publicada. Uma atualização
  parcial reaproveita os vetores das edições que ficaram fora do lote.
- **Extração.** Preserve o número da página física e os rótulos que dão sentido
  às tabelas. A contagem que limita o tamanho dos trechos é a do tokenizer do
  modelo de embeddings.
- **Recuperação e respostas.** Resolva o tipo de documento, a reunião e o
  período antes de buscar e ranquear trechos. Preserve o recorte resolvido nas
  perguntas de seguimento. Comparações exigem evidência de cada recorte.
  Quando faltar cobertura, informe a lacuna. O modelo referencia IDs de
  evidência e o código valida esses IDs e monta os links `URL#page=N`.
- **Painel do Copom.** Cruze as atas com a série oficial pelo número da reunião.
  Calcule a variação da meta em pontos percentuais usando a reunião anterior
  da série oficial, inclusive quando a ata anterior estiver ausente. Preserve
  a distinção entre meta oficial, taxa extraída da ata e escore lexical
  exploratório. O cache depende das versões publicadas do corpus e da Selic.

## Ambiente e verificação

Use Python 3.11 ou posterior. O checkout indica Python 3.13 em
[`.python-version`](.python-version). Prepare o ambiente com `uv sync --locked`
e execute os comandos a partir da raiz. O comando `uv run lastro` é o ponto de
entrada instalado. `uv run main.py <comando>` usa a mesma CLI no checkout.
Para abrir o painel com a consulta integrada, use `uv run lastro web`.
O comando `uv run lastro streamlit` abre a mesma interface.

```sh
uv run pytest
uv run ruff check src tests main.py
uv run ruff format --check src tests main.py
```

Use testes em `tests/`, `tmp_path` para arquivos e `mocker` para substituir
dependências externas. Depois de instalado o ambiente, a suíte roda sem acervo
local, credenciais, downloads de modelos ou chamadas a provedores externos.
O [CI](.github/workflows/ci.yml) também verifica tipos com `uv run mypy src tests`
e mede cobertura com `uv run pytest --cov`. O workflow executa
`uv build --wheel` e confere se o pacote inclui os arquivos TOML de prompts e o
ponto de entrada.

Para verificar dados reais, use `uv run lastro evaluate` para inspecionar a
extração publicada e `uv run lastro test_retrieval` para conferir os recortes de
referência. Este último requer as edições listadas nos
[casos de avaliação](src/lastro_ai/prompts/evaluation.toml) e os modelos de
busca. Para experimentar comandos que publicam dados, aponte `LASTRO_DATA_DIR`
para um diretório separado em `scratch/`. Use `rebuild_database` para migrar o
acervo legado ou reconstruí-lo após trocar o modelo de embeddings. Consulte os
pré-requisitos de ingestão e dos provedores no [README](README.md).
