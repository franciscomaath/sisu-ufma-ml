# Relatório da avaliação final no teste (2023)

Data: 28/11/2026. Branch `avaliacao/teste-2023`, a partir de `d41524f` (merge do PR #2).

**Resumo.** Os modelos escolhidos na validação foram avaliados uma única vez em 2023, congelados e
sem nenhum ajuste.

- **Ranking:** todos melhoraram em relação à validação. O LightGBM teve a maior AP (0,8141) e a maior
  ROC-AUC (0,9779).
- **Modelo final** (logística + isotônica, limiar 0,3086053412462908): AP 0,7882, Brier 0,0416 e F1
  0,6253. Teve **o pior F1 entre os modelos aprendidos**. O Brier foi pior que o da logística sem
  recalibração (0,0294) e o do LightGBM (0,0306), e melhor que o da MLP (0,0453).
- **Calibração:** o modelo final superestimou a probabilidade (média prevista de 14,39%, contra 7,76%
  observados), enquanto a logística sem recalibração ficou mais perto (6,78%). Uma interpretação
  compatível com os dados, mas sem causalidade demonstrada, é a mudança de direção dos cortes. A
  mediana da variação em relação ao ano anterior foi de −13,14 pontos em 2022, ano usado para calibrar,
  e de +5,52 em 2023, quando 61,7% das chaves tiveram corte maior que em 2022 (seção 4).
- **Regra histórica:** teve o maior F1 (0,7659).

Nenhum modelo foi alterado depois da leitura de 2023.

## 1. Congelamento, antes de ler 2023

O plano foi registrado na D14 (commit `57ae385`) e o congelamento, em
`reports/avaliacao_2023/congelamento.json` (commit `3e085ea`), antes da rodada oficial.

| Objeto | Arquivo | SHA-256 | No git |
|---|---|---|---|
| Modelo final | `models/pipeline_final.joblib` (10.774 bytes) | `7194bc9cd442646dc5e7dc5a90a6972758cf0b1e81d0f74f4400e0d92d27063f` | Sim, por exceção no `.gitignore` |
| Logística sem recalibração | `models/modelo_selecionado_A.joblib` | `feebfb43cbfbe8c69c41a5ed85db07583f7e8b2cbacb655acd60bb09f1a39a95` | Não |
| LightGBM (reconstruído) | `models/avaliacao_lightgbm.joblib` | `aae01a81efc44b469224897f6ce8eac417a4e4237e5850b4c9f84993399c82cb` | Não |
| MLP (reconstruída) | `models/avaliacao_mlp.joblib` | `2e0918ceafb247e379aa452ebfc55cdae839dc70e5c8cfd3e5a7089257c7d8a1` | Não |
| Metadados antes da avaliação | `models/metadados.json` | `8e16d8e2d8c7045db7206470ad3f267c2c240fc12778b4b70a80795112e108dc` | Sim |

- **Limiar do modelo final:** `0.3086053412462908`, o valor completo dos metadados.
- **Versões:** Python 3.13.17, scikit-learn 1.9.1, LightGBM 4.7.0, pandas 3.1.1, numpy 2.5.5 e
  joblib 1.6.0.
- **Pipeline final preservado:** não foi regenerado; o SHA-256 é o mesmo da etapa anterior.

**Conferências do congelamento** (diferença absoluta)

| Conferência | Resultado |
|---|---|
| O estimador dentro do modelo final dá as mesmas probabilidades que a logística selecionada, em A | Idênticas |
| AP da logística em A x registrada | 0,0 |
| Brier do modelo final em C x metadados | 0,0 |
| AP em A do LightGBM reconstruído (15 folhas, mín. 200, sem peso) x registrada | 0,0 (0,5976774004392001) |
| AP em A da MLP reconstruída ((64,), α=0,0001, balanceada) x registrada | 0,0 (0,6521151080233771) |

A reconstrução usou só o treino 2018–2021 e `src/modelos.py`, sem avisos.

## 2. Rodada oficial

`python -m src.avaliacao --etapa avaliar`:

- Conferiu os cinco hashes antes de ler 2023 e os dos modelos de novo ao final.
- Usou as 91.178 inscrições de 2023 com alvo (7.076 positivas), com as entradas montadas a partir do
  histórico de cortes **só de 2022**.
- A rodada não pode ser repetida: o script se recusa a rodar se `resultados_2023.csv` já existir.

| Abordagem | Limiar | AP | ROC-AUC | Brier | Precisão | Revocação | F1 | VP | FP | FN | VN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Regra histórica (`>=`) | regra | 0,7847* | 0,8872* | – | 0,7536 | 0,7787 | **0,7659** | 5.510 | 1.802 | 1.566 | 82.300 |
| Logística sem recalibração | 0,5 (padrão) | 0,8110 | 0,9774 | **0,0294** | **0,8092** | 0,6316 | 0,7094 | 4.469 | 1.054 | 2.607 | 83.048 |
| LightGBM sem recalibração | 0,5 (padrão) | **0,8141** | **0,9779** | 0,0306 | 0,7168 | 0,7205 | 0,7186 | 5.098 | 2.014 | 1.978 | 82.088 |
| MLP sem recalibração | 0,5 (padrão) | 0,7832 | 0,9762 | 0,0453 | 0,5818 | 0,8872 | 0,7027 | 6.278 | 4.513 | 798 | 79.589 |
| **Modelo final** (logística + isotônica) | 0.3086053412462908 | 0,7882 | 0,9770 | 0,0416 | 0,4664 | **0,9484** | 0,6253 | 6.711 | 7.678 | 365 | 76.424 |

\* As AUCs da regra usam o escore contínuo `DIF_CORTE_ANTERIOR`, com −10.000 sem histórico. **Esse
escore não é probabilidade**, por isso a regra não tem Brier. Precisão, revocação e F1 da regra vêm
da decisão binária.

Fonte: `reports/avaliacao_2023/resultados_2023.csv` e `.md`. Figuras:
`teste_2023_precisao_revocacao.png` e `teste_2023_calibracao.png`.

## 3. Validação x teste

A validação usa a parte A de 2022 para os quatro modelos e a parte C para o modelo final; as duas
partes são subconjuntos diferentes (`validacao_x_teste.csv`).

| Abordagem | AP | | ROC-AUC | | Brier | | F1 | |
|---|---|---|---|---|---|---|---|---|
| | validação | 2023 | validação | 2023 | validação | 2023 | validação | 2023 |
| Regra | 0,5171 | 0,7847 | 0,8444 | 0,8872 | – | – | 0,4251 | 0,7659 |
| Logística | 0,7158 | 0,8110 | 0,9605 | 0,9774 | 0,0511 | 0,0294 | 0,4060 | 0,7094 |
| LightGBM | 0,5977 | 0,8141 | 0,9159 | 0,9779 | 0,0521 | 0,0306 | 0,4523 | 0,7186 |
| MLP | 0,6521 | 0,7832 | 0,9363 | 0,9762 | 0,0491 | 0,0453 | 0,5770 | 0,7027 |
| Modelo final | 0,6909 (C) | 0,7882 | 0,9639 (C) | 0,9770 | 0,0382 (C) | 0,0416 | 0,6156 (C) | 0,6253 |

**O que mudou**

- **Ranking:** todos melhoraram. A ordem dos modelos mudou: o LightGBM, último em A, ficou com a maior
  AP em 2023, por 0,003 à frente da logística.
- **Brier:** caiu nos modelos sem recalibração e **subiu no modelo final** (0,0382 em C → 0,0416).
- **Revocação do final:** passou de 0,571 para 0,948, e a precisão caiu de 0,668 para 0,466. Isso
  indica que as probabilidades do final ficaram altas demais.

## 4. Interpretação: a direção dos cortes mudou em 2023

`python -m src.avaliacao --etapa explicar` (descritivo, depois da rodada oficial; não carrega
modelos) mede, para cada oferta e modalidade, a variação do corte em relação ao ano anterior
(`variacao_dos_cortes.csv`, figura `variacao_dos_cortes.png`).

| Ano N | Chaves | Mediana da variação | Média | Subiu | Caiu |
|---|---|---|---|---|---|
| 2018 | 1.002 | −8,92 | −13,82 | 26,1% | 73,9% |
| 2019 | 1.076 | −0,88 | 2,06 | 48,8% | 51,2% |
| 2020 | 1.149 | −8,90 | 0,55 | 35,8% | 64,1% |
| 2021 | 1.121 | −9,18 | −15,16 | 35,6% | 64,3% |
| 2022 | 941 | −13,14 | −27,58 | 27,7% | 72,3% |
| **2023** | 886 | **+5,52** | **+10,63** | **61,7%** | 38,3% |

**Interpretação.** Os números da tabela foram medidos. A ligação entre eles e o desempenho dos
modelos é uma **interpretação apoiada nos dados, sem causalidade demonstrada**: nenhum experimento
isolou o efeito da variação dos cortes.

1. **2018–2022:** a **mediana** da variação foi negativa em todos os anos. A média, porém, foi positiva
   em 2019 (+2,06) e em 2020 (+0,55), e a fração de chaves com corte menor variou de 51,2% a 73,9%.
   **Em 2022 a mediana e a média tiveram as maiores quedas da série** (−13,14 e −27,58), com 72,3% das
   chaves em queda. Isso é compatível com dois fatos medidos: a regra acertou só 28% dos positivos em
   A, e a logística, treinada em 2018–2021, previu em média 2,55% em C, contra 7,79% observados.
2. **Calibrador:** o isotônico, ajustado em B (2022), elevou as probabilidades; em C, a média prevista
   passou de 2,55% para 6,93%.
3. **2023:** foi o único ano da série com **mediana positiva** (+5,52), com **a maioria das chaves**
   (61,7%) em alta e média de +10,63. Nesse ano, o modelo final superestimou: previu 14,39% em média,
   contra 7,76% observados. Na faixa de −20 a 0 pontos do corte anterior, previu 40,95% em média, e
   só 11,74% tiveram nota suficiente.
4. **Regra:** a lógica é assimétrica. Se o corte atual é maior que o anterior, quem alcança o corte
   atual também supera o anterior. Superar o anterior, porém, não garante alcançar o atual. Com a
   maioria dos cortes em alta, quase todos os positivos superam o corte anterior: a revocação da
   regra subiu de 0,28 em A para 0,78 em 2023. Ainda há falsos positivos (1.802), de quem superou o
   corte anterior mas não o atual. Em 2022 ocorreu o oposto: com cortes em queda, muitos alcançaram o
   corte atual sem superar o anterior.

**Consequência para o trabalho.** Os dados são compatíveis com a hipótese de que a calibração feita
num único ano carregou para 2023 um ajuste ligado a 2022. A escolha seguiu o protocolo e não foi
alterada. Esse é o principal resultado negativo da avaliação e deve ser discutido no artigo como
hipótese.

## 5. Análise de erros do modelo final

`erros_modelo_final_2023.csv` e figura `teste_2023_erros_por_modalidade.png`; análise só
descritiva.

| Recorte | Linhas | Positivos | VP | FP | FN | Precisão | Revocação | Média prevista | Taxa observada |
|---|---|---|---|---|---|---|---|---|---|
| Ampla concorrência | 37.046 | 3.542 | 3.432 | 2.379 | 110 | 0,591 | 0,969 | 14,46% | 9,56% |
| Cotas | 49.027 | 3.382 | 3.127 | 3.991 | 255 | 0,439 | 0,925 | 13,24% | 6,90% |
| Medicina regional | 5.105 | 152 | 152 | 1.308 | 0 | 0,104 | 1,000 | 24,92% | 2,98% |
| Com histórico | 83.655 | 6.326 | 6.204 | 6.339 | 122 | 0,495 | 0,981 | 13,68% | 7,56% |
| **Sem histórico** | 7.523 | 750 | 507 | 1.339 | 243 | 0,275 | 0,676 | 22,29% | 9,97% |
| Nota − corte < −50 | 60.464 | 47 | 6 | 15 | 41 | 0,286 | 0,128 | 1,58% | 0,08% |
| −50 a −20 | 10.234 | 106 | 69 | 1.258 | 37 | 0,052 | 0,651 | 24,33% | 1,04% |
| −20 a 0 | 5.645 | 663 | 635 | 3.411 | 28 | 0,157 | 0,958 | 40,95% | 11,74% |
| 0 a 20 | 3.865 | 2.342 | 2.326 | 1.396 | 16 | 0,625 | 0,993 | 65,31% | 60,60% |
| ≥ 20 | 3.447 | 3.168 | 3.168 | 259 | 0 | 0,924 | 1,000 | 91,68% | 91,91% |

- **Falsos positivos** (7.678): concentram-se logo abaixo do corte anterior. As faixas de −50 a 0
  somam 4.669 deles. Isso é compatível com cortes que subiram na maioria das chaves.
- **Sem histórico** (7.523 linhas): 5.105 são da Medicina regional, modalidade criada em 2023 (D10);
  as demais estão em AC (1.090) e em cotas. **Comparado ao grupo com histórico**, tem Brier maior
  (0,128 contra 0,034) e revocação menor (0,676 contra 0,981). Não é o pior recorte da tabela: a
  Medicina regional (0,136) e as faixas de 0 a 20 (0,189) e de −20 a 0 (0,175) têm Brier maior, e as
  faixas abaixo de −50 (0,128) e de −50 a −20 (0,651) têm revocação menor.
- **Medicina regional:** sem corte anterior e com categoria desconhecida no one-hot, o modelo se apoia
  nas notas, que são altas em Medicina. Previu 24,92% em média para uma taxa de 2,98%, com 1.308
  falsos positivos.
- **Acima do corte por 20 pontos ou mais:** a média prevista (91,68%) e a taxa observada (91,91%) estão
  próximas. Isso indica **concordância agregada** no grupo, mas não comprova calibração dentro dele.
- **Opção e edição:** variação pequena (Brier entre 0,035 e 0,051).

## 6. Arquivos e metadados

- **`models/metadados.json`:** `metricas_teste` passou de `pendente` para `avaliado`, com as métricas,
  a matriz de confusão e o SHA-256 do congelamento. O resto não mudou, inclusive o limiar. Novo
  SHA-256: `560f4d3c11ca539f146e2938e424ae9baae8e68811b2f209bcc8009d52bb68bf`.
- **`models/pipeline_final.joblib`:** versionado por exceção no `.gitignore`. Os outros `.joblib`
  continuam ignorados.
- **`reports/avaliacao_2023/`:** `congelamento.json`, `resultados_2023.csv/.md` (SHA-256 do CSV:
  `4af47c52e07811f17f8086815a77da4c5d01f749e8d4ca12a20d07e98a9d8846`), `validacao_x_teste.csv`,
  `erros_modelo_final_2023.csv`, `curva_calibracao_2023.csv` e `variacao_dos_cortes.csv`.
- **`reports/figures/`:** `teste_2023_precisao_revocacao.png`, `teste_2023_calibracao.png`,
  `teste_2023_erros_por_modalidade.png` e `variacao_dos_cortes.png`.
- **Relatórios anteriores:** não foram alterados.

## 7. Comandos e testes

```bash
python -m src.avaliacao --etapa congelar   # 54 s; não lê 2023
python -m src.avaliacao --etapa avaliar    # rodada oficial única, 4,7 s
python -m src.avaliacao --etapa explicar   # descritiva, depois da rodada
python -m pytest -q
```

O avaliador foi testado com dados sintéticos antes da rodada oficial. Os testes cobrem: o
congelamento não lê 2023; a avaliação recusa rodar sem congelamento, com hash alterado ou pela
segunda vez; nenhum `fit` é chamado; o limiar vem completo dos metadados; e o teste consulta só o
corte de 2022.

## 8. Limitações e decisões para a equipe

1. **O modelo final não é o melhor em 2023.** Ele está registrado e não deve ser trocado com base no
   teste sem declarar isso. Se a equipe quiser outro modelo para a aplicação (por exemplo, a
   logística sem recalibração), deve registrar a decisão como **posterior ao teste** e não apresentar
   os números de 2023 desse modelo como estimativa sem viés.
   **Decisão posterior (28/11/2026):** a equipe adotou a logística sem recalibração para a aplicação
   (D15), em arquivos separados (`pipeline_aplicacao.joblib` e `metadados_aplicacao.json`). Os
   resultados deste relatório não mudam.
2. **Calibração em um único ano:** a mudança de direção dos cortes é compatível com a hipótese de que
   calibrar em um ano pode piorar o ano seguinte, mas não a demonstra. Vale discutir no artigo e na aplicação, por exemplo avisando que a
   probabilidade pode estar superestimada quando os cortes sobem.
3. **Casos sem histórico,** principalmente a Medicina regional, têm previsões pouco confiáveis. A
   aplicação deveria avisar quando não há corte anterior.
4. **Ainda faltam:** a interpretação dos atributos (SHAP ou importância), a variante com `SEXO` e
   `IDADE` (D2) e a aplicação.
5. **Figura de precisão–revocação:** a legenda encostava na linha da taxa de positivos. Foi
   corrigida numa etapa separada de apresentação (`--etapa figuras`), que repete só as previsões dos
   objetos congelados, com os hashes conferidos, e confere AP e ROC-AUC contra `resultados_2023.csv`.
   A rodada oficial não foi repetida, e seus arquivos de resultados não mudaram.
