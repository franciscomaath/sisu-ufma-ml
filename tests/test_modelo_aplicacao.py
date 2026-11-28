import json

import numpy as np
import pandas as pd
import pytest

from src import avaliacao as av
from src import config
from src import experimentos as ex
from src import modelo_aplicacao as ma
from src.features import COLUNAS_ENTRADA, construir_historico, montar_entrada_inferencia


@pytest.fixture
def aplicacao_ambiente(avaliacao_ambiente, monkeypatch):
    av.etapa_congelar()
    av.etapa_avaliar()
    monkeypatch.setattr(ma, "PIPELINE_APLICACAO", avaliacao_ambiente / "models" / "app.joblib")
    monkeypatch.setattr(ma, "METADADOS_APLICACAO", avaliacao_ambiente / "models" / "meta_app.json")
    return avaliacao_ambiente


def test_prepara_copia_sem_treino_e_preserva_o_modelo_cientifico(aplicacao_ambiente):
    antes = {c: c.read_bytes() for c in [ex.PIPELINE_FINAL, ex.METADADOS, av.MANIFESTO, av.RESULTADOS]}
    meta = ma.preparar_artefatos()
    manifesto = json.loads(av.MANIFESTO.read_text(encoding="utf-8"))
    assert av.sha256_arquivo(ma.PIPELINE_APLICACAO) == manifesto["sha256"]["logistica_sem_recalibracao"]
    assert ma.PIPELINE_APLICACAO.read_bytes() == ex.MODELO_SELECIONADO.read_bytes()
    assert {c: c.read_bytes() for c in antes} == antes
    assert meta["limiar"] == 0.5 and meta["modelo"]["recalibracao"] == "nenhuma"
    assert meta["decisao"]["tipo"] == "posterior ao teste"
    assert meta["atributos"] == config.ATRIBUTOS and meta["colunas_entrada"] == COLUNAS_ENTRADA
    texto = ma.METADADOS_APLICACAO.read_text(encoding="utf-8")
    assert "participaram" in texto and "Isotônica" not in texto and "isotonic" not in texto
    resultado = pd.read_csv(av.RESULTADOS).set_index("abordagem").loc[av.LOGISTICA]
    assert meta["metricas_2023_que_participaram_da_decisao"]["ap"] == resultado["ap"]


def test_recusa_origem_com_hash_diferente(aplicacao_ambiente):
    ex.MODELO_SELECIONADO.write_bytes(ex.MODELO_SELECIONADO.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="difere do hash"):
        ma.preparar_artefatos()
    assert not ma.PIPELINE_APLICACAO.exists() and not ma.METADADOS_APLICACAO.exists()


def test_recusa_sobrescrever(aplicacao_ambiente):
    ma.preparar_artefatos()
    original = ma.METADADOS_APLICACAO.read_bytes()
    with pytest.raises(SystemExit, match="não é sobrescrito"):
        ma.preparar_artefatos()
    assert ma.METADADOS_APLICACAO.read_bytes() == original


def test_recusa_antes_da_rodada_oficial(avaliacao_ambiente, monkeypatch):
    av.etapa_congelar()
    monkeypatch.setattr(ma, "PIPELINE_APLICACAO", avaliacao_ambiente / "models" / "app.joblib")
    monkeypatch.setattr(ma, "METADADOS_APLICACAO", avaliacao_ambiente / "models" / "meta_app.json")
    with pytest.raises(SystemExit, match="posterior ao teste"):
        ma.preparar_artefatos()


def test_estimar_usa_a_montagem_e_esconde_sem_historico(aplicacao_ambiente, df_limpo_sintetico):
    ma.preparar_artefatos()
    modelo, meta, historico = ma.carregar_aplicacao()
    entrada = df_limpo_sintetico[df_limpo_sintetico["ANO"] == 2023][COLUNAS_ENTRADA].head(6).copy()
    entrada.iloc[0, entrada.columns.get_loc("MODALIDADE")] = "MODALIDADE NOVA"
    saida = ma.estimar(entrada, modelo, historico, ano_alvo=2024)
    assert saida["estimativa_disponivel"].tolist() == [False] + [True] * 5
    assert pd.isna(saida["probabilidade"].iloc[0]) and pd.isna(saida["nota_suficiente_prevista"].iloc[0])
    assert saida["mensagem"].iloc[0] == ma.AVISO_SEM_HISTORICO
    direto = modelo.predict_proba(montar_entrada_inferencia(entrada, historico, 2024))[:, 1]
    np.testing.assert_array_equal(saida["probabilidade"].iloc[1:].to_numpy(), direto[1:])
    assert (saida["nota_suficiente_prevista"].iloc[1:] == (direto[1:] >= 0.5)).all()


def test_carregar_confere_o_hash(aplicacao_ambiente):
    ma.preparar_artefatos()
    ma.PIPELINE_APLICACAO.write_bytes(ma.PIPELINE_APLICACAO.read_bytes() + b"\0")
    with pytest.raises(RuntimeError, match="não corresponde"):
        ma.carregar_aplicacao()
