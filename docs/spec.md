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

O painel consulta uma geração do corpus e uma versão do histórico oficial da
meta Selic. A chave do cache inclui os identificadores dessas versões e o
conteúdo do léxico do Copom. Editar o TOML recalcula o histórico na próxima
execução do painel, usando as páginas já publicadas.
A conferência compara a taxa extraída da ata com a meta oficial por número de
reunião. A variação em pontos percentuais usa a reunião anterior da série
oficial, mesmo quando a ata correspondente está ausente.

A análise lexical usa texto por página. A busca produz trechos conforme o
limite do tokenizer de embeddings e repete os rótulos necessários para ler
as tabelas. O escore do painel vai de −1 a +1. O cálculo divide a diferença
entre os pesos hawkish e dovish pela soma desses pesos. Sem ocorrências
direcionais, o escore é zero. O
[léxico do Copom](../src/lastro_ai/lexicons/copom.toml) reúne expressões
direcionais, vocabulário neutro e o limiar de classificação.

O texto é normalizado para reconhecer expressões separadas por quebras de
linha ou diferenças de caixa. Quando duas expressões direcionais começam
na mesma posição, o painel conta a mais longa. Negações diretas como “não
houve pressões inflacionárias” retiram a ocorrência do escore. O vocabulário
neutro aparece no painel sem peso. Os pesos são escolhas metodológicas e o
escore é exploratório. Uma ocorrência pode fazer parte de uma hipótese, de
uma comparação com o exterior ou da descrição de um ciclo passado.

A leitura de cada ata apresenta trechos temáticos com links para as páginas
físicas do PDF. Nas atas antigas em duas colunas, a extração percorre a coluna
esquerda antes da direita. Gerações anteriores precisam republicar essas atas
para habilitar os trechos e a síntese. A comparação exige a ata da reunião
imediatamente anterior. As perguntas para o chat incluem os números das
reuniões para que a busca aplique o mesmo recorte da leitura. A síntese por IA
é opcional, usa trechos da ata selecionada na geração exibida e
reutiliza a validação de citações do chat.

A análise macroeconômica integrada usa esses trechos e acrescenta os registros
da ata sobre projeções, fiscal, câmbio e os riscos para a inflação. As medianas
e revisões do Focus usam o mesmo corte da aba Focus, do ano da decisão aos três
anos seguintes. A resposta vincula ao menos um parágrafo às duas fontes
quando ambas estiverem disponíveis. Sem cobertura do Focus, a análise usa a
ata e informa a lacuna. O painel associa o resultado à reunião e às versões do
corpus e do Focus.

`refresh_focus` arquiva as respostas oficiais do BCB por ano e SHA-256,
normaliza as observações e publica o histórico em Parquet. A aba Focus usa uma
versão independente do corpus. Para cada indicador e ano projetado, a tabela
seleciona a última mediana da base de cálculo principal (`baseCalculo = 0`)
com data de coleta anterior à decisão, dentro dos 14 dias que a antecedem.
A revisão usa o mesmo critério com a data de corte deslocada quatro semanas
para trás. O gráfico mostra até 90 dias de coletas anteriores à decisão.
