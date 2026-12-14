# Lastro.ai

Painel de política monetária para acompanhar as decisões do Copom e as
expectativas do Focus. A consulta integrada abrange as atas do Copom, os
Relatórios de Política Monetária (RPM) e os Relatórios de Inflação (RI) do
Banco Central do Brasil. As respostas citam as páginas recuperadas e informam
quando o acervo não cobre o recorte pedido.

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

O painel e a consulta abrem em [http://127.0.0.1:8501](http://127.0.0.1:8501).
`uv run lastro streamlit` é um atalho para a mesma interface. Para consultar
no terminal, use os comandos abaixo.

```sh
uv run lastro ask "Quais riscos o Copom apontou na ata mais recente?"
uv run lastro search "Compare as decisões das reuniões 268 e 269 do Copom."
```

`uv run main.py <comando>` também funciona no checkout. O servidor web aceita
conexões locais por padrão.

## Painel de política monetária

O calendário oficial inclui reuniões futuras e o horário previsto para cada
ata, quando informado pelo Banco Central. A página da reunião recebe o
comunicado assim que ele entra no catálogo do BCB e incorpora a ata quando ela
é publicada. Na comparação com a reunião anterior, alterne entre comunicado
e ata para ver as projeções de inflação, o balanço de riscos e a sinalização
para os próximos passos. As variações das projeções comparam o mesmo índice
e o mesmo horizonte nas duas reuniões.

Na aba **Linguagem**, o escore hawkish/dovish do comunicado aparece assim que
o texto oficial é carregado. A seção **Tom do comunicado** mostra o escore,
os pesos de cada direção e a variação frente ao comunicado anterior. A ata
tem seu próprio escore na mesma aba.

`uv run lastro web` consulta as fontes do BCB ao iniciar e depois a cada
cinco minutos, inclusive sem navegador conectado. Para atualizar os dados
da página separadamente, execute `uv run lastro refresh_copom`. A página
usa os documentos oficiais para a comparação. A busca por páginas na
consulta integrada usa o acervo preparado por `process_copom_minutes`.

[Calendário do Copom](https://www.bcb.gov.br/controleinflacao/copom) ·
[Catálogo de atas e comunicados](https://dadosabertos.bcb.gov.br/dataset/atas-comunicados-copom)

Escolha uma reunião para ler os destaques da ata, conferir a decisão e
comparar a sinalização do Copom com a reunião anterior. Para perguntar sobre
a ata, escolha um tema em **Leitura da ata** e clique em **Abrir pergunta**.
A sugestão aparece pronta para editar e enviar. O botão **Consultar
documentos**, no cabeçalho, abre uma conversa sobre todo o acervo.

Cada reunião tem sua própria conversa. O histórico fica na sessão da aba do
navegador e **Nova conversa** reinicia o diálogo aberto. As perguntas livres
consultam os documentos publicados. As séries numéricas do Focus e da Selic
podem ser examinadas nas abas do painel.

O menu no canto superior direito permite alternar entre tema claro, escuro e
a preferência do sistema. Para compartilhar uma reunião, selecione-a e copie
o endereço que o navegador exibe.

Os trechos, as perguntas e os indicadores são calculados localmente. O botão
**Gerar síntese** usa o provedor definido em `LLM_PROVIDER` para resumir as
páginas da ata e mostrar as fontes citadas.

Na aba **Leitura da ata**, use **Gerar análise integrada** para relacionar
a decisão da Selic, o cenário e os riscos descritos pelo Copom. O relatório
incorpora as medianas do Focus anteriores à decisão quando houver cobertura.
As citações levam ao PDF da reunião e à fonte do Focus. Se faltarem dados do
Focus para a reunião, a análise usa a ata e informa essa lacuna.

A aba **Focus** mostra como as expectativas mudaram em torno da reunião
selecionada. Use **Publicações do Focus até** para ver as expectativas que já
estavam públicas naquele dia. Por padrão, o filtro abre na véspera da decisão.
Para consultar as revisões seguintes, selecione uma data posterior. A leitura
pré-decisão da Selic mostra a mediana, o desvio-padrão, o número de respondentes
e as datas de coleta e publicação, quando o BCB disponibiliza esses dados.
O painel compara a expectativa à meta oficial a partir do dia da decisão.
Logo abaixo do filtro, **Exportar nota da reunião** oferece um PDF de uma
página com a decisão, a comparação com a reunião anterior, os números do
Focus no corte e links para o Banco Central. O CSV usa o mesmo corte e inclui
as tabelas detalhadas e os trechos completos usados na comparação.

Escolha o ano projetado para acompanhar IPCA, Selic de fim de ano, PIB,
câmbio, IGP-M, resultados primário e nominal e dívida líquida do setor
público. O gráfico marca a decisão e, quando disponível, a divulgação da ata.
As revisões mostram como as projeções mudaram no período. Outras notícias
podem ter influenciado essas mudanças.

Atualize acervos existentes para habilitar o filtro e as estatísticas por
reunião. A primeira coleta também consulta o arquivo oficial de boletins.
Por padrão, a coleta vai de 2020 até o ano corrente. Use `--start_year`
e `--end_year` para publicar outro intervalo.

```sh
uv run lastro refresh_focus
uv run lastro refresh_selic
```

O segundo comando atualiza as decisões da Selic e as datas oficiais de
divulgação das atas.

[Séries oficiais da pesquisa Focus](https://dadosabertos.bcb.gov.br/dataset/expectativas-mercado)

## Apresentação na web

Sirva a aplicação por um proxy HTTPS que encaminhe o tráfego HTTP e as
conexões WebSocket à porta do Streamlit. Mantenha o acervo publicado no
diretório `LASTRO_DATA_DIR` do servidor.

## Acervo e atualização

`process_report` recebe a URL canônica de um PDF oficial do BCB.
`process_batch` considera os trimestres no período solicitado.
`process_copom_minutes` usa o catálogo oficial de atas e atualiza o histórico da
meta Selic. Para atualizar apenas a série de decisões, use
`uv run lastro refresh_selic`. O painel apresenta a decisão oficial, a taxa
identificada no texto da ata e um escore de tom que considera o vocabulário
e a orientação futura da Selic.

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
