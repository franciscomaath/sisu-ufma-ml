# sisu-ufma-ml

Estimativa da **chance de um candidato ter nota suficiente para ingressar em um curso da UFMA pelo
SISU**, a partir das notas do ENEM. Trabalho final da disciplina de Inteligência Artificial
(UFMA, 2026.2, Profa. Dra. Alana Oliveira).

## O problema

O candidato ao SISU escolhe o curso **antes** de saber a nota de corte daquele ano. Este projeto
aprende, com os resultados de anos anteriores, como o corte de cada curso e modalidade se comporta,
e devolve uma **probabilidade** de a nota do candidato ser suficiente.

- **Tarefa:** classificação binária.
- **Unidade de previsão:** uma inscrição (candidato × curso × modalidade).
- **Alvo:** `NOTA_SUFICIENTE = NOTA_CANDIDATO >= NOTA_CORTE` (ver `docs/DECISOES.md`, D1).
- **Atributo-chave:** o **corte do ano anterior** do mesmo curso, modalidade e edição, que já é
  público no momento da inscrição.
- **Validação temporal:** treino 2018–2021, validação 2022, teste 2023. Nunca aleatória.
- **Sem vazamento:** `NOTA_CORTE`, `CLASSIFICACAO` e `MATRICULA` só existem depois do resultado e
  não entram no modelo.

## Dados

- **Fonte:** microdados abertos do SISU, Ministério da Educação, Portal de Dados Abertos do MEC
  (https://dadosabertos.mec.gov.br/sisu). Licença: Open Database License (ODbL).
- **Recorte:** UFMA, 2017–2023, duas edições por ano. 1.080.713 inscrições, 31 colunas, 132 cursos, 11 campi.
- **Privacidade:** o conjunto não tem nome, CPF ou outro identificador pessoal.
- **Download do CSV consolidado** (~343 MB, não versionado):
  https://drive.google.com/file/d/1BCRwZ5n2NQ6Ej1_FD0seHs4HKo0Apbpj/view
  Salve como `data/raw/sisu_ufma_2017_2023.csv`.
- **Como o CSV foi consolidado a partir dos arquivos do MEC:** _a documentar._

## Instalação

Requer **Python 3.11 ou mais recente** (testado com 3.13).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Como reproduzir

Para usar a interface com o modelo já salvo, siga as [instruções da aplicação](#aplicação).
Os comandos abaixo documentam o fluxo dos experimentos. Para reproduzir o treinamento,
trabalhe em uma cópia separada, pois o script grava os artefatos nos caminhos versionados.

```bash
# 1. Colocar o CSV em data/raw/sisu_ufma_2017_2023.csv
python -m src.limpeza    # gera data/processed/sisu_limpo.parquet
python -m src.features   # gera models/historico_cortes.parquet e mostra a cobertura por ano
python -m src.baselines  # compara a regra e as regressões na validação de 2022
python -m src.verificar_dados  # confere a preparação; grava em reports/conciliacao/
python -m src.particoes        # divide 2022 em A/B/C (D4); grava reports/experimentos/particoes_2022.csv
python -m src.exploracao       # figuras e tabelas da exploração, só com o treino
python -m src.experimentos     # busca em A, calibração em B/C; gera models/pipeline_final.joblib e metadados.json
python -m src.avaliacao --etapa congelar   # confere e registra os modelos sem ler 2023
python -m src.avaliacao --etapa avaliar    # rodada oficial única em 2023
python -m src.avaliacao --etapa explicar   # variação dos cortes entre anos (descritiva)
python -m src.avaliacao --etapa figuras    # refaz a figura P–R com os modelos congelados (sem repetir a rodada)
pytest -q                # testes (os que usam o parquet real são pulados se ele não existir)
```

`models/pipeline_final.joblib` (registro científico, D14) e `models/pipeline_aplicacao.joblib` (usado
pela aplicação, D15) são versionados por exceção no `.gitignore`. Não execute `python -m src.experimentos`
de novo para substituí-los. Os experimentos não leem 2023; a avaliação final já foi feita e não se repete.

## Estado do projeto

| Etapa | Status |
|---|---|
| Limpeza, histórico de cortes, divisão temporal e testes | ✅ Pronta (`reports/relatorio_etapa1.md`) |
| Alvo `NOTA_SUFICIENTE` (D1) | ✅ Implementado |
| Lista explícita de atributos (D2) | ✅ Implementada |
| Nota do candidato (D12) e montagem compartilhada da entrada (D13) | ✅ Verificadas nos dados de 2017–2023 (`reports/relatorio_conciliacao.md`) |
| Regra do corte anterior e regressão logística | ✅ Comparadas na validação de 2022 |
| Divisão A/B/C de 2022, exploração, comparação em A, calibração e limiar | ✅ Feitos (`reports/relatorio_experimentos_2022.md`) |
| Avaliação final em 2023 | ✅ Feita (`reports/relatorio_avaliacao_2023.md`) |
| Aplicação Streamlit | ✅ Interface local implementada |
| Artigo SBC e vídeo | ✅ Entregues em 03/12/2026 |

## Estrutura

```
data/raw/            CSV bruto (não versionado)
data/processed/      parquet limpo (não versionado)
docs/                enunciado e decisões do projeto
notebooks/           exploração e figuras
src/                 limpeza, atributos, divisão, treino
app/                 aplicação Streamlit
models/              histórico de cortes e modelo salvo
reports/             relatórios, tabelas de resultados e figuras do artigo
tests/               testes automatizados
```

## Documentação

- [`docs/ENUNCIADO.md`](docs/ENUNCIADO.md): o que o trabalho exige e como é avaliado.
- [`docs/DECISOES.md`](docs/DECISOES.md): decisões de modelagem e seus motivos.
- [`reports/relatorio_etapa1.md`](reports/relatorio_etapa1.md): limpeza e investigação dos dados.
- [`CLAUDE.md`](CLAUDE.md): regras do projeto para quem usa o Claude Code.

## Resultados

Na parte A da validação de 2022, a regressão logística (`C=10`, sem peso de classe) teve a maior AP (0,7158), à frente da MLP (0,6521), do LightGBM (0,5977) e da regra do corte anterior (0,5171). Calibração isotônica e limiar 0,3086 foram escolhidos na parte C. [Relatório dos experimentos](reports/relatorio_experimentos_2022.md)

No teste (2023), avaliado uma única vez com os modelos congelados, o modelo final teve AP 0,7882, ROC-AUC 0,9770, Brier 0,0416 e F1 0,6253. Teve o pior F1 entre os modelos aprendidos e superestimou as probabilidades. Uma interpretação compatível com os dados, sem causalidade demonstrada: a mediana da variação dos cortes foi negativa em 2022 (ano da calibração) e positiva em 2023, quando a maioria das ofertas teve corte maior. A regra do corte anterior teve o maior F1 (0,7659), e o LightGBM, a maior AP (0,8141). [Relatório da avaliação final](reports/relatorio_avaliacao_2023.md)

Resultados anteriores, com a regra usando `>` e toda a validação de 2022: [relatório dos baselines](reports/baselines_2022.md).

## Aplicação

**Versão publicada:** https://sisu-ufma-ml.streamlit.app/

Depois de instalar as dependências, execute na raiz do repositório:

```bash
python -m streamlit run app/main.py
```

Abra o endereço exibido pelo Streamlit no terminal. A interface usa os arquivos versionados em
`models/` e funciona sem o CSV bruto, o parquet processado ou novo treinamento.

A demonstração usa os cortes de **2023** para simular o ano-alvo **2024**. Selecione uma oferta,
informe as cinco notas do ENEM, o bônus histórico aplicável e a opção de inscrição. O simulador
mostra a nota calculada, o corte anterior e a chance estimada de alcançar o corte. Quando falta
o corte da oferta no histórico, mostra que a estimativa está indisponível.

O pipeline da aplicação usa a regressão logística **sem recalibração**, com limiar 0,5. A escolha
foi feita depois da avaliação em 2023. As métricas desse ano participaram da decisão e, por isso,
oferecem evidência retrospectiva sobre o desempenho do modelo escolhido
([D15](docs/DECISOES.md#d15-modelo-da-aplicação-logística-sem-recalibração-decisão-posterior-ao-teste-28112026)).

## Vídeo

Demonstração da aplicação e resumo dos resultados (3min11):
https://drive.google.com/file/d/1ItiefE91S4XmJIySGbc6i6IrTIk5rUPF/view?usp=sharing

## Limitações

Esta ferramenta estima uma probabilidade com base em anos anteriores. **Não garante aprovação**:
o corte de cada ano depende da concorrência, das vagas e das regras daquela edição.

## Uso de IA generativa

Ferramentas de IA generativa (Claude) foram usadas como apoio no planejamento, na escrita de código
e na revisão. A declaração completa está no artigo.
