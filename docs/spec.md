# Confiabilidade do acervo e das respostas

O Lastro publica uma versão completa do acervo por vez. Uma atualização com
erro preserva a versão em uso. O catálogo identifica cada edição por tipo,
período ou reunião, URL oficial, data de coleta e SHA-256 do PDF. Os arquivos
brutos são imutáveis. O texto normalizado por página alimenta o índice e o
painel. O manifesto da versão publicada vincula o índice aos seus documentos.
Uma atualização parcial reaproveita os vetores das outras edições.

A recuperação aplica o recorte de tipo, reunião e período antes de ranquear
trechos. Uma comparação exige evidência de cada recorte solicitado. Perguntas
de seguimento podem reutilizar o recorte da sessão. A aplicação exibe apenas
citações resolvidas no acervo e informa a cobertura quando faltam fontes.

O Streamlit serve o painel e a consulta conversacional no mesmo endereço.
A consulta só inicia a recuperação e aciona o provedor após o envio de uma
pergunta. O diálogo geral consulta a geração atual do acervo a cada pergunta.
O diálogo aberto pela leitura da ata consulta a geração exibida na abertura e
usa a reunião selecionada como referência inicial. Uma referência explícita
a outra reunião, edição ou período tem precedência. Cada diálogo guarda seu
histórico e seu último recorte na sessão da aba do navegador.

O painel consulta uma geração do corpus e uma versão do histórico oficial da
meta Selic. A chave do cache inclui os identificadores dessas versões e o
conteúdo do léxico do Copom. Editar o TOML recalcula o histórico na próxima
execução do painel, usando as páginas já publicadas.
A conferência compara a taxa extraída da ata com a meta oficial por número de
reunião. A variação em pontos percentuais usa a reunião anterior da série
oficial, mesmo quando a ata correspondente está ausente.

## Calendário e publicações do Copom

A página de reunião usa a agenda do BCB e os catálogos independentes de
comunicados e atas. A agenda informa as datas em horário de Brasília,
inclusive quando a divulgação da ata é deslocada por feriado. Links de
reuniões futuras usam a data da decisão e continuam válidos quando o número
oficial entra no catálogo. Links existentes de reuniões numeradas também
permitem abrir a página.

O comando `web` inicia a coleta a cada cinco minutos. Cada fonte preserva sua
última versão válida em caso de falha. As respostas originais ficam no arquivo
bruto com SHA-256, URL e horário de coleta. A página aberta verifica as novas
publicações a cada 30 segundos. Os textos mais recentes são conferidos na
coleta e documentos anteriores são carregados na primeira consulta.

A página oferece links para os comunicados no portal do BCB. Quando a
edição ainda está sem página associada no acervo, o link abre o arquivo
cronológico de comunicados, com a reunião indicada no endereço.

A comparação alinha comunicado com comunicado e ata com ata da reunião
imediatamente anterior. O painel usa os horizontes explícitos da tabela do
BCB. Períodos que aparecem em apenas um documento ficam sem variação. Os
trechos literais de riscos e sinalização aparecem com as fontes das duas
reuniões e destacam mudanças de redação. A página usa esse catálogo mesmo com
o índice de busca indisponível.

Na aba **Linguagem**, o escore do comunicado usa os pesos e o limiar do mesmo
léxico das atas. A contagem usa os parágrafos do texto oficial, sem tabelas
ou chamadas em sobrescrito. Os dois comunicados usam a mesma versão do
léxico. O painel mostra a diferença entre os escores exibidos e omite a variação
quando falta o comunicado de uma das duas reuniões. A análise pode ser
calculada assim que o texto é coletado, independentemente do índice das atas.

A nota da reunião usa uma seleção comum para PDF e CSV. O PDF reúne a
decisão, as projeções para o IPCA, as mudanças de redação nos riscos e na
sinalização, as expectativas do Focus e links clicáveis para as fontes.
A comparação usa atas da mesma sequência quando há evidência nas duas.
O comunicado cobre o intervalo até a disponibilidade da ata.
O CSV inclui os horizontes da comparação, os trechos completos e as séries
do Focus no corte selecionado. Usa UTF-8 com BOM, vírgula como delimitador,
datas ISO e ponto decimal. A decisão e os documentos do Copom refletem as
publicações disponíveis na reunião. O corte temporal se aplica ao Focus.

## Leitura das atas e expectativas do Focus

A análise lexical usa texto por página. A busca produz trechos conforme o
limite do tokenizer de embeddings e repete os rótulos necessários para ler
as tabelas. O escore lexical vai de −1 a +1. O cálculo divide a diferença
entre os pesos hawkish e dovish pela soma desses pesos. Sem ocorrências
direcionais, o escore lexical é zero. O
[léxico do Copom](../src/lastro_ai/lexicons/copom.toml) reúne expressões
direcionais, vocabulário neutro e o limiar de classificação.

O texto é normalizado para reconhecer expressões separadas por quebras de
linha ou diferenças de caixa. Quando duas expressões direcionais começam
na mesma posição, o painel conta a mais longa. Negações diretas como “não
houve pressões inflacionárias” retiram a ocorrência do escore. O vocabulário
neutro aparece no painel sem peso. Os pesos são escolhas metodológicas e o
escore é exploratório. Uma ocorrência pode fazer parte de uma hipótese, de
uma comparação com o exterior ou da descrição de um ciclo passado.

O painel também procura orientação para a Selic nas seções de condução e
decisão. Cada sinal vem acompanhado de trecho e página da ata. O painel
distingue indicações de corte, alta e pausa nas altas de uma possibilidade
de alta condicional. Quando o Copom antecipa repetir um ajuste, a variação
oficial da Selic na reunião ajuda a identificar a direção. Quando o
Comitê declara que deixa os próximos movimentos em aberto, o painel
mostra “Sem direção explícita” com o trecho da ata. Sem indício
suficiente, o painel informa que a direção não foi identificada.
As expressões de orientação ficam em `[guidance]` no mesmo TOML.

O tom parte do escore lexical. Uma indicação de corte ou de alta, inclusive
uma possibilidade explícita de alta, garante pelo menos o limiar da classe
na direção sinalizada. Assim, um sinal de novos cortes continua visível
mesmo quando o Comitê descreve a política vigente como restritiva. Se a ata
trouxer direções conflitantes, uma pausa ou nenhuma direção identificada,
o tom segue o escore lexical. A aba Linguagem mostra o escore lexical e
seus pesos separadamente.

A leitura de cada ata apresenta trechos temáticos com links para as páginas
físicas do PDF. Nas atas antigas em duas colunas, a extração percorre a coluna
esquerda antes da direita. Gerações anteriores precisam republicar essas atas
para habilitar os trechos e a síntese. A comparação exige a ata da reunião
imediatamente anterior. As sugestões incluem os números das reuniões e podem
ser editadas antes do envio. A síntese por IA é opcional, usa trechos da ata
selecionada na geração exibida e reutiliza a validação de citações da consulta.

A análise macroeconômica integrada usa esses trechos e acrescenta os registros
da ata sobre projeções, fiscal, câmbio e os riscos para a inflação. As medianas
e revisões do Focus usam o mesmo corte da aba Focus, do ano da decisão aos três
anos seguintes. A tabela calcula diferenças de IPCA apenas para horizontes
anuais presentes nas duas fontes. Projeções para quatro trimestres encerrados
antes de dezembro aparecem em linhas próprias, sem diferença para o Focus
anual. A resposta vincula ao menos um parágrafo às duas fontes
quando ambas estiverem disponíveis. Sem cobertura do Focus, a análise usa a
ata e informa a lacuna. O painel associa o resultado à reunião e às versões do
corpus e do Focus.

`refresh_focus` arquiva as respostas das séries anuais e da Selic por reunião
por fonte, ano da coleta e SHA-256. O comando normaliza as medianas da base
principal (`baseCalculo = 0`). Na Selic por reunião, preserva o desvio-padrão
e o número de respondentes da mesma observação. As séries compartilham uma
versão em Parquet, independente do corpus de atas.

O arquivo oficial de boletins fornece a data de referência e a data efetiva
de divulgação. O Lastro associa a cada boletim as coletas da sua semana até
a data de referência. O filtro inclui publicações com data verificada até
o fim do dia escolhido e abre na véspera da decisão ou na data de hoje para
reuniões futuras. Acervos legados continuam com a leitura por data da coleta
até a próxima execução de `refresh_focus`.

A comparação usa cinco janelas disjuntas em dias corridos em relação à
decisão. Quando há datas oficiais, as janelas usam a divulgação e selecionam
a coleta mais recente disponível dentro de cada uma.

| Coluna | Dias em relação à decisão |
| --- | --- |
| −2 semanas | −20 a −14 |
| −1 semana | −13 a −7 |
| Pré-decisão | −6 a −1 |
| +1 semana | +1 a +7 |
| +2 semanas | +8 a +14 |

O painel calcula a revisão posterior frente à mediana pré-decisão da mesma
série. Uma janela sem cobertura fica vazia. A projeção anual mantém o mesmo
ano-alvo na comparação. O código Focus usa a série cuja coleta se encerra
no dia da decisão, quando a correspondência é única e o histórico já
avançou. Para reuniões cobertas por um calendário oficial completo com oito
datas, a ordem anual também identifica o código antes da decisão.
A meta oficial menos a última mediana pública antes da decisão dá o desvio da
decisão. Para acompanhar as revisões de curto prazo, use a mediana da reunião
seguinte com o filtro numa data posterior à decisão.

O gráfico cobre até 90 dias antes e 14 dias depois da decisão, dentro do
corte escolhido. O comando
`refresh_selic` consulta o catálogo oficial de atas e inclui as datas de
divulgação no histórico da Selic por número da reunião e data da decisão.
Quando disponível no corte, o gráfico marca a divulgação da ata. A tabela
mostra as datas de coleta e de publicação, quando verificadas, e a posição de
cada leitura em relação à ata. As revisões refletem o que mudou nas projeções
durante o período, que pode incluir outras notícias.

A comparação de quatro semanas continua disponível na aba e na análise por
IA. Ela seleciona a última coleta anterior à decisão dentro de 14 dias e
repete o critério com o corte deslocado quatro semanas para trás.
