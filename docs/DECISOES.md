# Decisões do projeto

Registro das decisões de modelagem do `sisu-ufma-ml`. Cada decisão diz **o quê**, **por quê** e
**o que precisa ser implementado**. O relatório da Etapa 1 (`reports/relatorio_etapa1.md`) listava
estas questões como pendentes (D1 a D8); este documento as resolve.

As decisões estão marcadas como **Adotadas**. Se alguém da equipe discordar de alguma, altere este
arquivo em um commit próprio antes de mudar o código, para o registro continuar coerente.

---

## Visão geral

| # | Tema | Decisão | Status |
|---|---|---|---|
| D1 | Alvo | `NOTA_SUFICIENTE = NOTA_CANDIDATO >= NOTA_CORTE` | Implementada |
| D2 | Atributos | Lista explícita (allowlist) em `config.py` | Implementada e verificada nos dados |
| D3 | Corte anterior ausente | NaN + indicador de ausência no Pipeline | Adotada |
| D4 | Divisão | Temporal: treino 2018–2021, validação 2022 (A/B/C por grupo), teste 2023 | Implementada |
| D5 | Modelos | Regra (`>=`) + regressão logística, LightGBM, MLP; busca registrada | Executada em A: logística `C=10`, sem peso |
| D6 | Desbalanceamento | Peso de classe, comparado na validação | Comparado na regressão logística |
| D7 | Métricas | Seleção por PR-AUC; Brier para calibração | Adotada |
| D8 | Calibração e limiar | Calibrador ajustado em B; escolha e limiar em C | Executada: isotônica, limiar 0,3086 |
| D9 | Candidato repetido | Limitação declarada no artigo, inclusive entre anos | Adotada |
| D10 | Casos sem histórico | Aceitar a perda e declarar | Adotada |
| D11 | Histórico de cortes | Parquet versionado no git | Implementada |
| D12 | Nota do candidato | Calculada das 5 notas; 2 casas, meio centésimo para cima | Implementada; reproduz o CSV de 2017–2023 |
| D13 | Contrato Modelo ↔ Aplicação | Ver seção própria | Interface local em `app/main.py` |
| D14 | Avaliação final | Uma rodada em 2023 com os modelos congelados | Executada em 28/11/2026 |
| D15 | Modelo da aplicação | Logística sem recalibração, limiar 0,5 | Adotada depois do teste (28/11/2026) |

---

## D1. Alvo: `NOTA_SUFICIENTE` em vez de `APROVADO`

**Decisão.** O alvo do modelo passa a ser:

```python
NOTA_SUFICIENTE = (NOTA_CANDIDATO >= NOTA_CORTE)
```

**Por quê.** No SISU, quem é aprovado na 1ª opção não é chamado na 2ª. Por isso `APROVADO`
mistura duas situações diferentes: "a nota não bastava" e "foi aprovado em outra opção".
Os dados confirmam:

Entre as inscrições com nota e corte disponíveis:

| | Não aprovado | Aprovado |
|---|---|---|
| Nota abaixo do corte | 1.030.192 | 0 |
| Nota igual ou acima do corte | 10.355 | 39.832 |

Das 10.355 inscrições com nota suficiente e `APROVADO = N`, **10.341 são da 2ª opção**.
Com `APROVADO` como alvo, o modelo aprenderia que a 2ª opção "atrapalha", quando a nota bastava.

`NOTA_SUFICIENTE` responde exatamente à pergunta do usuário da aplicação:
*"com a minha nota, eu passaria neste curso, nesta modalidade?"*

**Cuidados.**
- `NOTA_CORTE` do próprio ano continua **proibida como atributo**. Ela só serve para construir o alvo
  e o histórico de cortes.
- As 334 inscrições sem corte permanecem no parquet com alvo ausente (`Int8` anulável).
  Dessas, 104 têm `APROVADO = 1`, o que explica a diferença entre 39.832 e os 39.936
  aprovados do relatório da Etapa 1. As linhas sem alvo ficam fora do ajuste e da avaliação supervisionada.
- Manter `APROVADO` no parquet, apenas para uma tabela de comparação no artigo
  (desempenho do modelo final medido contra o alvo antigo).

**Implementação.** `config.ALVO` aponta para `NOTA_SUFICIENTE`, que é criada em `src/limpeza.py`.
`APROVADO` fica fora de `config.ATRIBUTOS` (D2).

---

## D2. Atributos: lista explícita

**Decisão.** Os atributos do modelo são definidos por uma **lista explícita** em `src/config.py`.

**Atributos permitidos:**

```python
ATRIBUTOS_NUMERICOS = [
    "NOTA_L", "NOTA_CH", "NOTA_CN", "NOTA_M", "NOTA_R",
    "NOTA_CANDIDATO", "PERCENTUAL_BONUS",
    "CORTE_ANO_ANTERIOR", "DIF_CORTE_ANTERIOR",
    "TEM_NOTA_ZERO",
]
ATRIBUTOS_CATEGORICOS = [
    "CODIGO_CAMPUS", "NOME_CURSO_NORM", "GRAU", "TURNO",
    "MODALIDADE", "EDICAO", "OPCAO",
]
ATRIBUTOS = ATRIBUTOS_NUMERICOS + ATRIBUTOS_CATEGORICOS
```

**Excluídos e motivo:**

| Coluna | Motivo |
|---|---|
| `NOTA_CORTE`, `CLASSIFICACAO`, `MATRICULA` | Vazamento: só existem depois do resultado |
| `APROVADO` | Alvo antigo (D1) |
| `ANO` | O modelo precisa generalizar para anos que não viu |
| `SEXO`, `IDADE` | Ética: o corte depende só da nota e da modalidade. Ver variante abaixo |
| `UF_CANDIDATO`, `MUNICIPIO_CANDIDATO` | Ética e cardinalidade (3.994 municípios). O efeito "estudou no MA" já está no bônus |
| `MUNICIPIO_CAMPUS` | Redundante com `CODIGO_CAMPUS` |
| `GRUPO_CONCORRENCIA` | Redundante com `MODALIDADE` |

**Variante para a seção de ética.** Treinar o melhor modelo também **com** `SEXO` e `IDADE`, só
para comparação, e reportar a diferença. Se melhorar a métrica, isso indica que o modelo estaria
usando um atalho demográfico, o que é assunto para a discussão de vieses.

**Implementação.** `features.colunas_atributos(df)` verifica a presença das colunas obrigatórias e
retorna os atributos na ordem de `config.ATRIBUTOS`; `features.selecionar_atributos(df)` devolve só
essas colunas. A montagem da entrada (D13) termina nessa seleção. Os testes conferem a lista e a
exclusão de colunas indevidas, e nas entradas montadas dos dados de 2017–2023 não há nenhuma
coluna excluída.

---

## D3. Corte do ano anterior ausente

**Contexto.** A cobertura de `CORTE_ANO_ANTERIOR` é de 73% a 98% conforme o ano. As faltas se
concentram em 2019–2020: o grupo `BONUS_MA` surgiu em 2019 (sem histórico) e nem todos os cursos
oferecem vagas nas duas edições.

| Ano | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|
| Cobertura | 94,9% | 73,2% | 75,0% | 94,1% | 98,1% | 91,7% |

**Decisão.** Manter NaN e deixar o Pipeline imputar **com indicador de ausência**
(`SimpleImputer(add_indicator=True)`), para o modelo distinguir "sem histórico" de "corte baixo".

**Experimento opcional (validação).** Fallback: quando não houver corte da mesma edição no ano
anterior, usar o corte do mesmo curso e modalidade na **outra edição** do ano anterior. Adotar só
se melhorar a PR-AUC em 2022, e reportar no artigo de qualquer forma.

---

## D4. Divisão temporal

| Conjunto | Anos | Uso |
|---|---|---|
| Histórico | 2017 | Só alimenta o corte do ano anterior |
| Treino | 2018–2021 | Ajuste do Pipeline e dos modelos |
| Validação | 2022 | Dividida em A, B e C (abaixo) |
| Teste | 2023 | **Avaliado uma única vez**, no final |

Nunca usar divisão aleatória **entre anos**: o mesmo candidato aparece em duas linhas (opções 1 e 2)
e o objetivo é prever anos futuros. Implementado em `src/split.py`.

**Divisão interna de 2022** (registrada em 27/11/2026, antes dos experimentos). As inscrições
rotuladas de 2022 são distribuídas em cinco partições com
`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, estratificando por
`NOTA_SUFICIENTE` e agrupando por `config.CHAVE_HISTORICO` (campus, curso, grau, turno, modalidade e
edição). Todas as inscrições de uma mesma oferta e modalidade ficam, portanto, na mesma parte.

| Parte | Partições | Uso |
|---|---|---|
| A | 0, 1 e 2 | Seleção de modelos e hiperparâmetros |
| B | 3 | Ajuste dos calibradores |
| C | 4 | Comparação da calibração e escolha do limiar |

- As cinco partições só servem para construir A, B e C. **Não são cinco rodadas de validação
  cruzada.** As proporções (cerca de 60%, 20% e 20%) são aproximadas, porque os grupos têm tamanhos
  diferentes.
- O mapeamento de grupos para partições fica salvo em `reports/experimentos/particoes_2022.csv`.
- Para cada parte se registram grupos, linhas, positivos e negativos. Confere-se que não há grupo
  nem linha em mais de uma parte e que as três têm as duas classes.
- C serve para **escolher** a calibração e o limiar. Não é teste final: o teste continua sendo 2023.
- Implementado em `src/particoes.py`.

---

## D5. Modelos

O enunciado exige um baseline e **pelo menos dois modelos de famílias diferentes**.
Random Forest e LightGBM são da **mesma família** (ensemble de árvores), por isso não basta usar os dois.

| Papel | Modelo | Família |
|---|---|---|
| Baseline 1 | Regra: suficiente se `NOTA_CANDIDATO >= CORTE_ANO_ANTERIOR` (sem corte anterior: prever 0) | Regra |
| Baseline 2 | Regressão logística | Linear |
| Modelo 1 | LightGBM | Ensemble de árvores |
| Modelo 2 | Rede neural MLP (`MLPClassifier` com early stopping) | Rede neural |

SVM não é viável com as 644.845 linhas rotuladas do treino. Se a MLP for lenta, pode treinar em
subamostra estratificada do treino, com semente fixa e documentada (regra abaixo).

A regra do Baseline 1 é o adversário principal: o modelo de ML precisa superá-la. Se não superar,
isso também é um resultado e deve ser discutido com honestidade no artigo.

**Regra com `>=` (adotada em 27/11/2026, resolve a P3).** A regra passa a usar `>=`, como o alvo
(D1). Os resultados publicados em `reports/baselines_2022.md` foram obtidos com `>` no commit
`179593a`, sobre toda a validação de 2022, e ficam como registro histórico: não são comparáveis aos
números em A.

### Protocolo de comparação (registrado antes das execuções)

**Dados.** Todos os modelos são ajustados nas inscrições rotuladas de 2018–2021 e avaliados nas
**mesmas** linhas de A (D4). As entradas vêm de `montar_entrada_treino`, com o histórico de cortes
de 2017–2021. O pré-processamento aprendido (imputação pela mediana com indicador, padronização e
one-hot, como nos baselines) faz parte de cada `Pipeline` e é ajustado só nas linhas de treino
daquele modelo.

**Métricas em A.** Seleção por *average precision* (AP, D7). Também se registram ROC-AUC e Brier
(sem recalibração), e precisão, revocação e F1 com limiar 0,5, só como informação.

**Regra histórica.**
- Métricas de **decisão**: precisão, revocação e F1 da saída 0/1.
- Métricas de **ranking** (AP e ROC-AUC): escore contínuo `DIF_CORTE_ANTERIOR`. Sem corte anterior,
  o escore é −10.000, abaixo de qualquer diferença possível (as notas ficam entre 0 e cerca de
  1.050). Esses casos ficam empatados no fim da ordenação.
- A AP da saída 0/1 também é registrada, para comparação com o relatório publicado.

**Busca de hiperparâmetros** (grade completa, semente 42 em tudo):

| Modelo | Fixos | Grade | Configurações |
|---|---|---|---|
| Regressão logística | `solver="liblinear"`, `max_iter=1000` | `C` ∈ {0,1; 1; 10} × `class_weight` ∈ {nenhum, `"balanced"`} | 6 |
| LightGBM | `n_estimators=400`, `learning_rate=0,05` | `num_leaves` ∈ {15, 63} × `min_child_samples` ∈ {20, 200} × `scale_pos_weight` ∈ {1, negativos/positivos do treino} | 8 |
| MLP | `adam`, `learning_rate_init=0,001`, `batch_size=512`, `max_iter=50`, `early_stopping=True`, `validation_fraction=0,1`, `n_iter_no_change=5` | `hidden_layer_sizes` ∈ {(64,), (128, 64)} × `alpha` ∈ {0,0001; 0,001} × peso de classe ∈ {nenhum, balanceado} | 8 |

Na MLP, o peso balanceado é passado como `sample_weight` (n / (2 · contagem da classe)), porque o
`MLPClassifier` não tem `class_weight`. O early stopping separa 10% do treino da própria MLP; essa
parte não vem de 2022.

**Ensaio de custo da MLP.** Antes da busca, ajusta-se a maior configuração ((128, 64), sem peso) numa
subamostra estratificada de 50.000 linhas do treino e mede-se o tempo. A projeção para o treino
completo é esse tempo × 644.845 / 50.000 por configuração. Se a projeção das 8 configurações passar
de 40 minutos, toda a busca da MLP usa uma subamostra estratificada de **200.000** linhas do treino
(`StratifiedShuffleSplit`, semente 42), a mesma para as 8 configurações. O pré-processamento da MLP é
ajustado nessa subamostra.

**Seleção.** Escolhe-se a configuração aprendida (logística, LightGBM ou MLP) com maior AP em A. Em
empate até a quarta casa, vence a maior ROC-AUC. A regra não é candidata: é a referência.

Também se registram o tempo de ajuste, o tempo de predição em A e os avisos de convergência de cada
configuração. Todos os resultados são reportados, inclusive os inferiores à regra.

Implementado em `src/modelos.py` e `src/experimentos.py`.

**Resultado** (27/11/2026, `reports/relatorio_experimentos_2022.md`): o ensaio projetou 8,6 minutos
para a grade da MLP, abaixo do limite, e a MLP usou o treino completo. Selecionada a regressão
logística com `C=10` e sem peso de classe (AP 0,7158 em A, contra 0,5171 da regra). `C=10` está
na borda da grade; a grade não foi ampliada depois de ver os resultados.

---

## D6. Desbalanceamento

A classe positiva é rara. Nas linhas com alvo `NOTA_SUFICIENTE`:

| Ano | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|
| Com alvo | 252.606 | 186.564 | 189.735 | 156.325 | 112.221 | 91.750 | 91.178 |
| Positivos | 6.923 | 7.012 | 7.496 | 7.325 | 7.201 | 7.154 | 7.076 |
| Taxa | 2,74% | 3,76% | 3,95% | 4,69% | 6,42% | 7,80% | 7,76% |

No conjunto de treino (2018–2021) são 29.034 positivos em 644.845 linhas (4,50%).

Comparar, na validação, o modelo com e sem peso de classe (`class_weight="balanced"` /
`scale_pos_weight`). Não usar SMOTE nem reamostragem fora do Pipeline.

---

## D7. Métricas

- **Seleção do modelo:** PR-AUC na validação (mais informativa que ROC-AUC com classe rara).
- **Reportar no teste, para todos os modelos:** F1, precisão, revocação, ROC-AUC, PR-AUC, Brier e
  matriz de confusão. Destacar a melhor de cada coluna na tabela.
- **Não usar acurácia como métrica principal:** prever "não" para todos já acertaria 95,50% das
  linhas com alvo no treino e 92,20% na validação.

---

## D8. Calibração e limiar

**Contexto.** A taxa de positivos sobe ao longo dos anos (3,76% em 2018, 7,80% em 2022, 7,76% em
2023; D6) porque o número de positivos varia pouco (de 7.012 a 7.496 por ano em 2018–2023) e as
inscrições caem. Com 4,50% de positivos no treino, espera-se que o modelo **subestime** as
probabilidades em 2022–2023 (ainda a conferir na validação).

**Decisão** (protocolo adotado em 27/11/2026, antes dos experimentos; usa as partes A, B e C de
2022 da D4).

1. O modelo escolhido em A fica **congelado**: classificador e pré-processamento não são reajustados.
2. Sigmoid (Platt) e isotônica são ajustadas **só em B**, com
   `CalibratedClassifierCV(FrozenEstimator(modelo), method=...)`. Com o estimador congelado, o
   sklearn ajusta um único calibrador sobre todo o B, na escala de `decision_function` (conferido
   antes dos experimentos).
3. Em C se comparam três opções: sem recalibração, sigmoid e isotônica. Vence o **menor Brier em C**,
   acompanhado da curva de calibração das três.
4. O limiar é o que **maximiza o F1 em C** para a opção escolhida.
5. C foi usada para escolher, não para estimar o desempenho final. Depois dessas escolhas, nada é
   reajustado sem revisar este protocolo. A avaliação em 2023 fica pendente.

A aplicação mostra a **probabilidade calibrada**, por isso a calibração é parte central do trabalho,
e não um detalhe.

Implementado em `src/experimentos.py`.

**Resultado** (27/11/2026): em C, Brier 0,0525 sem recalibração, 0,0385 com sigmoid e 0,0382 com
isotônica. Pela regra, venceu a isotônica, por 0,0002; ela tem AP e log loss piores que a sigmoid
em C (relatório dos experimentos). Limiar de maior F1 em C: 0,3086 (F1 0,6156). Avaliação em
2023 pendente.

---

## D9. Candidato repetido

O mesmo candidato pode aparecer nas opções 1 e 2, e o dado não tem identificador pessoal. A divisão
por ano separa os processos seletivos no tempo, mas **não comprova que as pessoas sejam diferentes**
entre treino, validação e teste: quem se inscreveu em mais de um ano aparece em mais de um conjunto.
Dentro de um ano, as linhas também não são independentes; na divisão interna de 2022 (D4), as duas
opções de uma pessoa podem cair em partes diferentes. Declarar as duas coisas como limitação.
`OPCAO` entra como atributo. (Corrigido em 27/11/2026; resolve a P4.)

---

## D10. Casos sem histórico

Aceitar a perda de corte anterior e declarar como limitação:
- `AC_MEDICINA_REGIONAL` (2023, 5.105 linhas, só no teste);
- campi que mudaram de código (Balsas em 2023) e Turismo, que mudou de campus em 2020.

Manter `CODIGO_CAMPUS` na chave: trocar por município uniria campi diferentes de São Luís e de Imperatriz.

---

## D11. Histórico de cortes

`models/historico_cortes.parquet` (52 KB) fica **versionado**, para a aplicação funcionar logo
após clonar o repositório. O `.joblib` continua ignorado.

---

## D12. Nota do candidato

**Decisão.** Média simples das 5 notas, com o bônus, em 2 casas decimais, com o meio centésimo
para cima:

```
NOTA_CANDIDATO = arredondar2( média das 5 notas × (1 + PERCENTUAL_BONUS / 100) )
```

**Ordem das operações**, em aritmética inteira, para não depender de ponto flutuante:

1. cada prova vira um inteiro em décimos (650,3 → 6503);
2. somam-se as cinco;
3. `produto = soma × (100 + PERCENTUAL_BONUS)`;
4. um único arredondamento, no fim, depois do bônus: `centésimos = (produto + 25) // 50`;
5. `NOTA_CANDIDATO = centésimos / 100`.

As provas devem ter no máximo 1 casa decimal, o bônus deve ser inteiro e nada pode faltar; caso
contrário a função dá `ValueError`. A faixa das notas e os bônus permitidos são validados pela
aplicação.

**Implementação.** `features.calcular_nota_candidato(df)` é a única função da nota, usada no treino
e na inferência por meio da montagem da D13. A aplicação pede as 5 notas e o bônus; não há pesos
por curso.

**Verificado** (`python -m src.verificar_dados` e `tests/test_dados_reais.py`): nas 1.080.713
inscrições de 2017–2023, a nota recalculada é exatamente igual à do CSV, inclusive nos 319 empates
de meio centésimo, todos em 2023. Alternativas rejeitadas:

| Regra | Linhas divergentes | Linhas em que o alvo mudaria |
|---|---|---|
| Sem arredondar | 113.458 | 1.387 (1.228 só por ponto flutuante) |
| Meio para cima, conta inteira (adotada) | 0 | 0 |
| `round(2)` do pandas | 128 | 0 |
| Truncar em 2 casas | 56.967 | 159 |

**Alcance.** A regra foi obtida por reprodução dos dados históricos. **Não é apresentada como regra
oficial atual do SISU:** nenhuma fonte oficial foi consultada. Para citá-la como regra do SISU, ou
aplicá-la a edições futuras com essa garantia, é preciso confirmar no edital ou em norma.

**O alvo não muda:** `NOTA_SUFICIENTE` continua calculado com a `NOTA_CANDIDATO` do CSV (D1).

---

## D13. Contrato entre Modelo e Aplicação

**Arquivos que a aplicação carrega** (atualizado em 28/11/2026, D15). Todos estão versionados.

| Artefato | Conteúdo |
|---|---|
| `models/pipeline_aplicacao.joblib` | Pré-processamento + logística, sem calibrador. A aplicação chama só `predict_proba`, por meio de `src.modelo_aplicacao.estimar` |
| `models/metadados_aplicacao.json` | Atributos, colunas de entrada, montagem, limiar 0,5, origem e SHA-256 do modelo, decisão pós-teste, contexto e limitações |
| `models/historico_cortes.parquet` | Cortes por curso, modalidade, edição e ano (2017–2023) |

**Registro científico, sem uso pela aplicação:** `models/pipeline_final.joblib` (logística +
isotônica) e `models/metadados.json`, com as métricas de 2023 (D14). Esses arquivos não são
alterados.

**Interface.** A aplicação:
- carrega os arquivos com `src.modelo_aplicacao.carregar_aplicacao()`, que confere o hash do modelo;
- monta a entrada com `montar_entrada_inferencia`, por meio de `estimar(entrada, modelo, historico,
  ano_alvo=2024)`;
- informa que é uma **demonstração acadêmica com dados históricos do SISU da UFMA até 2023** (texto
  em `modelo_aplicacao.AVISO_DEMONSTRACAO`);
- quando não há corte do ano anterior (`estimativa_disponivel = False`), **mostra que não há
  estimativa confiável** (`AVISO_SEM_HISTORICO`) em vez de uma probabilidade.

**Montagem da entrada.** `NOTA_CANDIDATO`, `TEM_NOTA_ZERO`, `CORTE_ANO_ANTERIOR` e
`DIF_CORTE_ANTERIOR` são calculados por **um único caminho de código** em `src/features.py`, usado no
treino e na aplicação. Assim a aplicação **não reimplementa** o pré-processamento, como exige o
enunciado.

| Função | Uso | Corte consultado |
|---|---|---|
| `montar_entrada_treino(df, historico)` | dados históricos; exige a coluna `ANO` | `ANO − 1` de cada linha |
| `montar_entrada_inferencia(df, historico, ano_alvo)` | aplicação | `ano_alvo − 1` |

- **Entrada** (`features.COLUNAS_ENTRADA`): `CODIGO_CAMPUS`, `NOME_CURSO_NORM`, `GRAU`, `TURNO`,
  `MODALIDADE`, `EDICAO`, `OPCAO`, `PERCENTUAL_BONUS` e as 5 provas. Falta de coluna é erro.
- **Saída:** exatamente `config.ATRIBUTOS`, na ordem da lista, com o índice da entrada. As outras
  colunas são descartadas.
- **Sem histórico:** `CORTE_ANO_ANTERIOR` e `DIF_CORTE_ANTERIOR` ficam NaN (D3).
- **Histórico:** `construir_historico` dá `ValueError` se uma chave tiver mais de um corte no mesmo
  ano.
- **Fica com a aplicação:** validar a faixa das notas e do bônus e oferecer campus, curso, grau,
  turno e modalidade **a partir do histórico**. Um texto escrito de outra forma (por exemplo, o nome
  do curso sem normalização) não gera erro: só resulta em corte ausente.

**Verificado nos dados de 2017–2023** (`reports/conciliacao/verificacao_dados.md`):

- entradas de treino e de inferência iguais nas 1.080.713 linhas, ano a ano, e em 1.000 inscrições
  montadas uma por vez;
- só o corte de N−1 altera as entradas do ano N, também conferido por uma segunda implementação;
- nenhuma coluna excluída pela D2 nas entradas;
- sem histórico, corte e diferença ficam ausentes e os outros 15 atributos ficam preenchidos.

**Interface Streamlit:** `app/main.py`. O formulário usa as ofertas do ano de referência no
histórico, aceita notas de 0 a 1.000 com até uma casa decimal e limita o bônus aos percentuais
observados para a modalidade nos dados do projeto.

**Previsão para um ano novo.** A aplicação usa o corte do **ano mais recente** do histórico (2023),
chamando a montagem com `ano_alvo` igual a esse ano mais 1 (2024). Com `ano_alvo` maior, não há
corte de N−1 e os dois atributos ficam ausentes. O desempenho para edições posteriores a 2023 não
foi validado, e a aplicação precisa informar isso.

**Histórico do contrato.** O modelo escolhido na validação (27/11/2026) foi salvo em
`pipeline_final.joblib` e avaliado em 2023 (D14). A aplicação passou a usar
`pipeline_aplicacao.joblib` pela D15.

---

## D14. Avaliação final em 2023 (registrada em 28/11/2026, antes de consultar 2023)

**Modelos congelados.** Nada é ajustado durante a avaliação: modelo, pré-processamento, calibrador
e limiar.

| Abordagem | Origem | Escore das AUCs e do Brier | Decisão |
|---|---|---|---|
| Regra histórica | `NOTA_CANDIDATO >= CORTE_ANO_ANTERIOR` (D5) | `DIF_CORTE_ANTERIOR`, −10.000 sem histórico. **Não é probabilidade**: sem Brier | A própria regra (sem corte: 0) |
| Logística sem recalibração | `C=10`, sem peso; `models/modelo_selecionado_A.joblib` | `predict_proba` | Limiar padrão 0,5 |
| LightGBM | Melhor de A (15 folhas, mín. 200, sem peso), reconstruído | `predict_proba` | Limiar padrão 0,5 |
| MLP | Melhor de A ((64,), α=0,0001, peso balanceado), reconstruída | `predict_proba` | Limiar padrão 0,5 |
| **Modelo final** | `models/pipeline_final.joblib` (logística + isotônica) | `predict_proba` | Limiar dos metadados, 0.3086053412462908 |

**Congelamento** (`python -m src.avaliacao --etapa congelar`, sem ler 2023).
1. Conferir o SHA-256 do `pipeline_final.joblib`, que não é regenerado.
2. Conferir que o estimador congelado dentro dele dá as mesmas probabilidades que
   `modelo_selecionado_A.joblib`.
3. Reconstruir o LightGBM e a MLP só com o treino 2018–2021 e o procedimento de
   `src/modelos.py`, e conferir que reproduzem a AP registrada em `busca_A.csv`.
4. Conferir as métricas de C do modelo final contra os metadados.
5. Registrar o SHA-256 de cada objeto em `reports/avaliacao_2023/congelamento.json`.

Qualquer divergência interrompe o processo antes de 2023.

**Rodada oficial** (`python -m src.avaliacao --etapa avaliar`, uma única vez):
- Recusa rodar se algum hash diferir do congelamento.
- Usa só as inscrições de 2023 com alvo, com as entradas montadas por `montar_entrada_treino` e o
  histórico de cortes até 2022: cada linha consulta só o corte de 2022.
- Calcula AP, ROC-AUC, precisão, revocação, F1, matriz de confusão e, para as probabilidades, Brier.
- A análise de erros (por grupo de modalidade, com e sem histórico, edição e faixa de diferença até o
  corte) é só descritiva: nenhum resultado de 2023 altera o modelo.

**Resultado** (28/11/2026, `reports/relatorio_avaliacao_2023.md`). As conferências do congelamento
deram diferença 0,0. Em 2023, o modelo final teve AP 0,7882, ROC-AUC 0,9770, Brier 0,0416 e F1 0,6253
(limiar 0.3086053412462908). Foi o pior F1 entre os modelos aprendidos. Seu Brier foi pior que o da
logística sem recalibração (0,0294) e o do LightGBM (0,0306), e melhor que o da MLP (0,0453). Ele
superestimou as probabilidades (14,39% previstos, contra 7,76% observados). A regra teve o maior F1
(0,7659), e o LightGBM, a maior AP (0,8141).

Uma interpretação compatível com os dados, sem causalidade demonstrada, é a mudança de direção dos
cortes. A **mediana** da variação em relação ao ano anterior foi de −13,14 pontos em 2022, ano da
calibração, e de +5,52 em 2023, quando **a maioria das chaves** (61,7%) teve corte maior. O modelo
final continua sendo o registrado como resultado científico. A aplicação usa outro modelo, por uma
decisão posterior ao teste (D15).

---

## D15. Modelo da aplicação: logística sem recalibração (decisão posterior ao teste, 28/11/2026)

**Decisão.** A aplicação usa a **regressão logística selecionada em A, sem recalibração**, com o
**limiar padrão 0,5**. Resolve a P5 pela opção (b).

**É uma decisão posterior ao teste.** Ela foi tomada depois de ver os resultados de 2023 (D14), em
que esse modelo teve Brier 0,0294 contra 0,0416 do modelo final, e F1 0,7094 contra 0,6253. Por isso
**as métricas de 2023 dessa logística não são uma estimativa sem viés** do seu desempenho: elas
participaram da escolha. O artigo deve declarar isso. O resultado científico do protocolo continua
sendo o do modelo final registrado (D14).

**Artefatos** (`python -m src.modelo_aplicacao`, sem treinamento)
- `models/pipeline_aplicacao.joblib`: cópia byte a byte de `models/modelo_selecionado_A.joblib`, com
  SHA-256 `feebfb43cbfbe8c69c41a5ed85db07583f7e8b2cbacb655acd60bb09f1a39a95`, conferido contra
  `reports/avaliacao_2023/congelamento.json`.
- `models/metadados_aplicacao.json`: sem recalibração, limiar 0,5, atributos e montagem, origem e
  decisão, contexto e limitações. As métricas do modelo isotônico não são copiadas.
- Ficam inalterados: `pipeline_final.joblib`, `metadados.json`, o manifesto e os resultados de 2023.

**Limitações da escolha.**
- O limiar 0,5 não foi otimizado.
- A calibração desse modelo depende da direção dos cortes: em 2022 ele subestimou (2,55% previstos na
  parte C, contra 7,79% observados).
- Sem corte do ano anterior não há estimativa confiável (D13).

---

## Propostas resolvidas

- **P1** (arredondamento da nota) e **P2** (taxas do alvo atual): aplicadas em D12 e D6–D8.
- **P3** (regra com `>=`): adotada na D5 em 27/11/2026. Na validação de 2022 a nota é igual ao corte
  anterior em 3 linhas rotuladas. A regra com `>=` é avaliada em A, junto com os modelos; os
  baselines sobre toda a validação de 2022 não foram executados de novo, para não usar B e C fora do
  protocolo da D8.
- **P4** (D9 e pessoas repetidas entre anos): texto corrigido na D9.
- **Protocolo de calibração:** definido na D8.

## Propostas em aberto (aguardam a equipe)

### P5. Qual modelo a aplicação usa depois do teste: resolvida

Adotada a opção (b), a logística sem recalibração, na D15, como decisão posterior ao teste. A aplicação
deve avisar quando não houver corte do ano anterior (D13).

---

## Pendências fora da modelagem

- **Licença dos dados:** confirmar no Portal de Dados Abertos do MEC e atualizar o README.
- **Consolidação do CSV:** documentar como os arquivos do MEC foram baixados e unidos no recorte da
  UFMA 2017–2023 (o artigo precisa descrever a origem dos dados).
