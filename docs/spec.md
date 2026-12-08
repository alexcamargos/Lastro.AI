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
meta Selic. Os identificadores dessas duas versões formam a chave do cache.
A conferência compara a taxa extraída da ata com a meta oficial por número de
reunião. A variação em pontos percentuais usa a reunião anterior da série
oficial, mesmo quando a ata correspondente está ausente.

A análise lexical usa texto por página. A busca produz trechos conforme o
limite do tokenizer de embeddings e repete os rótulos necessários para ler
as tabelas. O painel usa um escore exploratório de linguagem.
