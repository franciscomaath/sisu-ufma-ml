"""Interface Streamlit da demonstração acadêmica do SISU na UFMA."""

import re
import sys
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

# O entrypoint fica em app/, enquanto os módulos do projeto ficam na raiz.
RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from src.baselines import prever_regra_corte_anterior
from src.config import CHAVE_CURSO
from src.features import COLUNAS_ENTRADA
from src.modelo_aplicacao import AVISO_DEMONSTRACAO, carregar_aplicacao, estimar


PROVAS = {
    "NOTA_L": "Linguagens",
    "NOTA_CH": "Ciências Humanas",
    "NOTA_CN": "Ciências da Natureza",
    "NOTA_M": "Matemática",
    "NOTA_R": "Redação",
}

MUNICIPIOS = {
    1337: "Bacabal",
    1006313: "Codó",
    1006314: "São Luís",
    1006315: "Imperatriz",
    1006317: "Chapadinha",
    1049617: "Grajaú",
    1049618: "São Bernardo",
    1060906: "Pinheiro",
    1062815: "Imperatriz",
    1062821: "Balsas",
    1107952: "São Luís",
    1138998: "Balsas",
}

MODALIDADES = {
    "AC": "Ampla concorrência",
    "AC_MEDICINA_REGIONAL": "Medicina com bônus regional",
    "BONUS_MA": "Bônus Maranhão",
}

# Percentuais observados por modalidade nos dados históricos usados pelo projeto.
BONUS_HISTORICOS = {"BONUS_MA": (20,), "AC_MEDICINA_REGIONAL": (5, 10, 20)}


def rotulo_modalidade(codigo: str) -> str:
    if codigo in MODALIDADES:
        return MODALIDADES[codigo]
    *grupos, renda = codigo.split("_")
    if renda not in ("RENDA", "INDEP"):
        return codigo
    nomes = {"PP": "Pretos ou pardos", "I": "Indígenas", "D": "Pessoas com deficiência"}
    if any(grupo not in nomes for grupo in grupos):
        return codigo
    faixa = "Com critério de renda" if renda == "RENDA" else "Independentemente da renda"
    return " · ".join([f"Cota ({codigo})", *(nomes[grupo] for grupo in grupos), faixa])


def mostrar_resultado(resultado, ano_alvo: int, ano_corte: int) -> None:
    if resultado is None:
        st.write("Selecione a oferta, informe as cinco notas do ENEM e clique em **Estimar chance**.")
        return

    nota = f"{resultado.nota_candidato:.2f}".replace(".", ",")
    if not resultado.estimativa_disponivel:
        st.metric("Sua nota calculada", nota)
        st.warning(resultado.mensagem)
        return

    probabilidade = resultado.probabilidade
    if probabilidade > 0.999:
        percentual = "> 99,9%"
    elif probabilidade < 0.001:
        percentual = "< 0,1%"
    else:
        percentual = f"{probabilidade:.1%}".replace(".", ",")
    corte = f"{resultado.corte_ano_anterior:.2f}".replace(".", ",")
    classificacao = "nota suficiente" if resultado.nota_suficiente_prevista else "nota abaixo do corte"
    entrada_regra = pd.DataFrame([{
        "NOTA_CANDIDATO": resultado.nota_candidato,
        "CORTE_ANO_ANTERIOR": resultado.corte_ano_anterior,
    }])
    alcanca_corte = prever_regra_corte_anterior(entrada_regra).iat[0]
    resultado_regra = f"Alcança o corte de {ano_corte}" if alcanca_corte else f"Fica abaixo do corte de {ano_corte}"
    diferenca = round(resultado.nota_candidato - resultado.corte_ano_anterior, 2)
    pontos = f"{diferenca:+.2f}".replace(".", ",") if diferenca else "0,00"

    st.html(Path(__file__).with_name("fluxo.css"))
    st.html(f"""
        <section class="fluxo-previsao" aria-label="Comparação entre o modelo e a regra do corte anterior">
            <div class="fluxo-entrada">
                <strong>Notas do ENEM e dados da oferta</strong>
                <dl>
                    <div><dt>Sua nota calculada</dt><dd>{nota}</dd></div>
                    <div><dt>Corte histórico de {ano_corte}</dt><dd>{corte}</dd></div>
                </dl>
            </div>
            <div class="fluxo-caminhos">
                <article class="fluxo-modelo" aria-label="Regressão logística">
                    <strong>Regressão logística</strong>
                    <p>Chance de alcançar o corte de {ano_alvo}</p>
                    <p class="fluxo-percentual">{escape(percentual)}</p>
                    <p>Classificação do modelo: {classificacao}</p>
                    <p>Modelo de Machine Learning treinado com inscrições de anos anteriores.</p>
                </article>
                <article class="fluxo-regra" aria-label="Regra do corte anterior">
                    <strong>Regra do corte anterior (baseline)</strong>
                    <p class="fluxo-regra-resultado">{resultado_regra}</p>
                    <p>{pontos} pontos em relação ao corte histórico</p>
                </article>
            </div>
        </section>
    """)
    st.caption(
        "A previsão se refere à chance de ter nota suficiente para a oferta. "
        "A convocação depende do processo seletivo."
    )


def main() -> None:
    st.set_page_config(page_title="Simulador SISU · UFMA", layout="wide")
    st.title("Simulador SISU · UFMA")
    st.write("Estime a chance de sua nota do ENEM alcançar o corte de uma oferta da UFMA.")
    st.caption(AVISO_DEMONSTRACAO)

    try:
        modelo, metadados, historico = st.cache_resource(carregar_aplicacao)()
    except (OSError, ValueError, RuntimeError):
        st.error("Não foi possível carregar o simulador. Confira os arquivos versionados em models/.")
        return

    periodo = metadados["historico_aplicacao"]
    ano_alvo = int(periodo["ano_alvo"])
    ano_corte = int(periodo["ultimo_ano"])
    ofertas = historico.loc[historico["ANO"].eq(ano_corte)]
    if ofertas.empty:
        st.warning(f"O histórico não contém ofertas de {ano_corte}.")
        return
    st.caption(f"Simulação para {ano_alvo} com os cortes de {ano_corte}. O desempenho em {ano_alvo} não foi validado.")

    formulario, painel = st.columns([3, 2], gap="large")
    with formulario:
        with st.container(border=True):
            st.subheader("Oferta")
            edicoes = sorted(ofertas["EDICAO"].unique())
            campo_edicao, campo_campus = st.columns([1, 2])
            edicao = campo_edicao.selectbox(
                "Edição", edicoes, format_func=lambda valor: f"{valor}ª edição", key="edicao",
            )
            ofertas = ofertas.loc[ofertas["EDICAO"].eq(edicao)]
            campi = sorted(
                ofertas["CODIGO_CAMPUS"].unique(),
                key=lambda codigo: (MUNICIPIOS.get(codigo, "").casefold(), codigo),
            )
            campus = campo_campus.selectbox(
                "Campus", campi, key=f"campus_{edicao}",
                format_func=lambda codigo: f"{MUNICIPIOS.get(codigo, 'Campus')} · {codigo}",
            )
            ofertas = ofertas.loc[ofertas["CODIGO_CAMPUS"].eq(campus)]
            colunas_curso = CHAVE_CURSO[1:]
            cursos = ofertas[colunas_curso].drop_duplicates().sort_values(colunas_curso)
            curso = st.selectbox(
                "Curso, grau e turno", list(cursos.itertuples(index=False, name=None)),
                format_func=" · ".join, key=f"curso_{edicao}_{campus}",
            )
            chave_curso = dict(zip(colunas_curso, curso, strict=True))
            ofertas = ofertas.loc[ofertas[colunas_curso].eq(chave_curso).all(axis=1)]
            modalidades = sorted(ofertas["MODALIDADE"].unique())
            modalidade = st.selectbox("Modalidade", modalidades, format_func=rotulo_modalidade, key="modalidade")

        with st.container(border=True):
            st.subheader("Suas notas do ENEM")
            st.caption("Informe valores de 0 a 1.000, com até uma casa decimal.")
            campos = st.columns(2)
            notas = {
                coluna: campos[i % 2].text_input(
                    rotulo, key=coluna, placeholder="Ex.: 650,5",
                ).strip()
                for i, (coluna, rotulo) in enumerate(PROVAS.items())
            }
            bonus = campos[1].selectbox(
                "Bônus", BONUS_HISTORICOS.get(modalidade, (0,)), format_func=lambda valor: f"{valor}%",
                key=f"bonus_{modalidade}", help="Percentuais observados no histórico para esta modalidade.",
            )
            opcao = st.radio("Opção de inscrição", (1, 2), format_func=lambda valor: f"{valor}ª opção",
                             horizontal=True, key="opcao")
            calcular = st.button("Estimar chance", key="estimar", type="primary", width="stretch")

    entrada = {
        **chave_curso, "CODIGO_CAMPUS": campus, "EDICAO": edicao, "MODALIDADE": modalidade,
        "PERCENTUAL_BONUS": bonus, "OPCAO": opcao, **notas,
    }
    valores = tuple(entrada[coluna] for coluna in COLUNAS_ENTRADA)
    if st.session_state.get("entrada_estimada") != valores:
        st.session_state.pop("resultado", None)
    if calcular:
        invalidas = [
            PROVAS[coluna] for coluna, nota in notas.items()
            if not re.fullmatch(r"[0-9]{1,4}(?:[.,][0-9])?", nota)
            or float(nota.replace(",", ".")) > 1000
        ]
        if invalidas:
            formulario.error(
                f"Informe notas de 0 a 1.000, com até uma casa decimal, para {', '.join(invalidas)}."
            )
        else:
            try:
                entrada.update({coluna: float(nota.replace(",", ".")) for coluna, nota in notas.items()})
                quadro = pd.DataFrame([entrada], columns=COLUNAS_ENTRADA)
                resultado = estimar(quadro, modelo, historico, ano_alvo, limiar=metadados["limiar"])
            except ValueError as erro:
                formulario.error(str(erro))
            else:
                st.session_state["entrada_estimada"] = valores
                st.session_state["resultado"] = resultado.iloc[0]

    with painel:
        with st.container(border=True):
            st.subheader("Resultado da simulação")
            mostrar_resultado(st.session_state.get("resultado"), ano_alvo, ano_corte)
        st.caption("A concorrência, as vagas e as regras da edição podem mudar a nota de corte.")


if __name__ == "__main__":
    main()
