"""Fluxos da interface com os artefatos versionados da D15."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src import modelo_aplicacao
from src.config import RAIZ
from src.modelo_aplicacao import AVISO_SEM_HISTORICO


APP = RAIZ / "app" / "main.py"


def preencher_notas(app, valor="600,5"):
    for campo in app.text_input:
        campo.set_value(valor)


def diagramas(app):
    return [
        elemento.proto.body for elemento in app.get("html")
        if '<section class="fluxo-previsao"' in elemento.proto.body
    ]


def test_simulador_valida_notas_e_exibe_estimativa():
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception

    app.button(key="estimar").click().run()
    assert "Linguagens" in app.error[0].value
    assert not app.metric

    preencher_notas(app)
    app.text_input(key="NOTA_M").set_value("1000,1")
    app.text_input(key="NOTA_R").set_value("600,55")
    app.button(key="estimar").click().run()
    assert "Matemática, Redação" in app.error[0].value
    assert not app.metric

    app.text_input(key="NOTA_M").set_value("600.5")
    app.text_input(key="NOTA_R").set_value("600,5")
    app.button(key="estimar").click().run()
    assert not app.exception
    assert not app.error
    fluxo, = diagramas(app)
    assert fluxo.index("Corte histórico de 2023") < fluxo.index("Regressão logística")
    assert fluxo.index("Regressão logística") < fluxo.index("Chance de alcançar o corte de 2024")
    assert "<dt>Sua nota calculada</dt><dd>600,50</dd>" in fluxo
    assert "Modelo de Machine Learning" in fluxo
    assert any("O desempenho em 2024 não foi validado." in legenda.value for legenda in app.caption)

    app.text_input(key="NOTA_M").set_value("601").run()
    assert not diagramas(app)


@pytest.mark.parametrize(
    ("probabilidade", "percentual", "classificacao"),
    [(0.4, "40,0%", "nota abaixo do corte"), (0.6, "60,0%", "nota suficiente")],
)
def test_classificacao_na_tela_acompanha_a_probabilidade(monkeypatch, probabilidade, percentual, classificacao):
    estimar_original = modelo_aplicacao.estimar

    class ModeloDeTeste:
        def predict_proba(self, atributos):
            return np.tile([1 - probabilidade, probabilidade], (len(atributos), 1))

    def estimar_com_modelo_de_teste(entrada, modelo, historico, ano_alvo, limiar):
        return estimar_original(entrada, ModeloDeTeste(), historico, ano_alvo, limiar=limiar)

    monkeypatch.setattr(modelo_aplicacao, "estimar", estimar_com_modelo_de_teste)
    app = AppTest.from_file(APP, default_timeout=20).run()
    preencher_notas(app)
    app.button(key="estimar").click().run()
    assert not app.exception
    fluxo, = diagramas(app)
    assert f'<p class="fluxo-percentual">{percentual}</p>' in fluxo
    resultado = app.session_state["resultado"]
    assert resultado.nota_candidato == 600.5
    assert resultado.corte_ano_anterior == 554.66
    assert f"Classificação do modelo: {classificacao}" in fluxo
    assert "Alcança o corte de 2023" in fluxo


@pytest.mark.parametrize(
    ("notas", "redacao", "resultado_regra", "pontos"),
    [
        ("554,6", "554,6", "Fica abaixo do corte de 2023", "-0,06"),
        ("554,6", "554,9", "Alcança o corte de 2023", "0,00"),
        ("554,7", "554,7", "Alcança o corte de 2023", "+0,04"),
    ],
)
def test_regra_historica_exibe_comparacao_em_pontos(notas, redacao, resultado_regra, pontos):
    app = AppTest.from_file(APP, default_timeout=20).run()
    preencher_notas(app, notas)
    app.text_input(key="NOTA_R").set_value(redacao)
    app.button(key="estimar").click().run()
    assert not app.exception
    fluxo, = diagramas(app)
    cartao_regra = fluxo.split('<article class="fluxo-regra"', 1)[1].split("</article>", 1)[0]
    assert "Regra do corte anterior (baseline)" in cartao_regra
    assert f'<p class="fluxo-regra-resultado">{resultado_regra}</p>' in cartao_regra
    assert f"{pontos} pontos em relação ao corte histórico" in cartao_regra
    assert "%" not in cartao_regra


def test_oferta_sem_corte_nao_exibe_probabilidade():
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.selectbox(key="edicao").select(2).run()
    app.selectbox(key="campus_2").select(1006313).run()
    app.selectbox(key="curso_2_1006313").select(("CIENCIAS NATURAIS - BIOLOGIA", "Licenciatura", "Noturno")).run()
    app.selectbox(key="modalidade").select("INDEP").run()
    preencher_notas(app)
    app.button(key="estimar").click().run()
    assert not app.exception
    assert not app.error
    assert [metrica.label for metrica in app.metric] == ["Sua nota calculada"]
    assert not diagramas(app)
    assert app.warning[0].value == AVISO_SEM_HISTORICO
