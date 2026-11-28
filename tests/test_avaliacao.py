import json

import numpy as np
import pandas as pd
import pytest

from src import avaliacao as av
from src import config
from src import experimentos as ex
from src import particoes as pt


class SemAjuste:
    """Modelo de mentira: prevê, mas falha se alguém tentar ajustá-lo."""

    def __init__(self, p):
        self.p = np.asarray(p, dtype=float)

    def fit(self, *args, **kwargs):
        raise AssertionError("A avaliação não pode ajustar modelos.")

    def predict_proba(self, x):
        return np.column_stack([1 - self.p, self.p])


def test_avaliar_probabilidades_com_limiar_dado():
    y = [0, 0, 1, 1]
    r = av.avaliar_probabilidades(y, [0.1, 0.4, 0.35, 0.9], limiar=0.3)
    assert (r["vp"], r["fp"], r["fn"], r["vn"]) == (2, 1, 0, 1)
    assert r["precisao"] == pytest.approx(2 / 3) and r["revocacao"] == 1.0
    assert r["brier"] == pytest.approx((0.01 + 0.16 + 0.4225 + 0.01) / 4)
    assert av.avaliar_probabilidades(y, [0.1, 0.4, 0.35, 0.9], limiar=0.5)["vp"] == 1


def test_regra_separa_escore_e_decisao_e_nao_tem_brier():
    x = pd.DataFrame({"NOTA_CANDIDATO": [700.0, 600.0, 650.0, 500.0],
                      "CORTE_ANO_ANTERIOR": [650.0, 650.0, 650.0, np.nan],
                      "DIF_CORTE_ANTERIOR": [50.0, -50.0, 0.0, np.nan]})
    r = av.avaliar_regra(x, [1, 0, 1, 1])
    assert np.isnan(r["brier"]) and np.isnan(r["media_prevista"])
    assert "não é probabilidade" in r["escore"]
    assert (r["vp"], r["fn"]) == (2, 1)  # sem histórico vira 0 na decisão


def test_faixas_e_grupos():
    f = av.faixa_diferenca(pd.Series([-60.0, -20.0, -0.01, 0.0, 25.0, np.nan]))
    assert f.tolist() == ["< −50", "−20 a 0", "−20 a 0", "0 a 20", "≥ 20", "Sem histórico"]
    g = av.grupo_modalidade(pd.Series(["AC", "BONUS_MA", "AC_MEDICINA_REGIONAL", "PP_RENDA"]))
    assert g.tolist() == ["Ampla concorrência", "Bônus Maranhão", "Medicina regional", "Cotas"]


def test_analise_de_erros_soma_as_linhas(df_limpo_sintetico):
    teste = df_limpo_sintetico[df_limpo_sintetico["ANO"] == 2023].dropna(subset=[config.ALVO])
    x = pd.DataFrame({"CORTE_ANO_ANTERIOR": np.where(teste["MODALIDADE"] == "AC", 600.0, np.nan),
                      "DIF_CORTE_ANTERIOR": np.where(teste["MODALIDADE"] == "AC", 10.0, np.nan)},
                     index=teste.index)
    y = teste[config.ALVO].astype(int)
    p = np.linspace(0, 1, len(y))
    erros = av.analise_erros(teste, x, y, p, limiar=0.5)
    for _, g in erros.groupby("dimensao"):
        assert g["linhas"].sum() == len(y)
        assert g["positivos"].sum() == y.sum()
    hist = erros[erros["dimensao"] == "Histórico de N−1"].set_index("valor")
    assert hist.loc["Sem histórico", "linhas"] == (teste["MODALIDADE"] != "AC").sum()


@pytest.fixture
def avaliacao_ambiente(ambiente, monkeypatch):
    """Executa a divisão e os experimentos sintéticos e redireciona os arquivos da avaliação."""
    pt.main()
    ex.main(["--etapa", "tudo"])
    destino = ambiente / "avaliacao"
    for nome, caminho in {"DIR_AVALIACAO": destino, "MANIFESTO": destino / "congelamento.json",
                          "RESULTADOS": destino / "resultados_2023.csv",
                          "MODELO_LIGHTGBM": ambiente / "models" / "lgbm.joblib",
                          "MODELO_MLP": ambiente / "models" / "mlp.joblib"}.items():
        monkeypatch.setattr(av, nome, caminho)
    monkeypatch.setattr(config, "DIR_FIGURAS", ambiente / "figuras")
    return ambiente


def test_congelar_nao_le_2023_e_registra_hashes(avaliacao_ambiente, monkeypatch):
    lidos, original = [], pd.read_parquet

    def espiao(*args, **kwargs):
        resultado = original(*args, **kwargs)
        lidos.append(set(resultado["ANO"]))
        return resultado

    monkeypatch.setattr(pd, "read_parquet", espiao)
    manifesto = av.etapa_congelar()
    assert not set().union(*lidos) & set(config.ANOS_TESTE)
    assert set(manifesto["sha256"]) == {"pipeline_final", "logistica_sem_recalibracao", "lightgbm", "mlp", "metadados"}
    assert manifesto["verificacoes"]["final_contem_a_logistica_selecionada"] is True
    assert manifesto["verificacoes"]["lightgbm_ap_A_diferenca"] <= av.TOLERANCIA_AP
    meta = json.loads(ex.METADADOS.read_text(encoding="utf-8"))
    assert manifesto["limiar_final_repr"] == repr(meta["limiar"])


def test_avaliar_recusa_sem_congelamento(avaliacao_ambiente):
    with pytest.raises(SystemExit, match="congelamento"):
        av.etapa_avaliar()


def test_avaliar_recusa_modelo_alterado(avaliacao_ambiente):
    av.etapa_congelar()
    av.MODELO_MLP.write_bytes(av.MODELO_MLP.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="diferentes do congelamento"):
        av.etapa_avaliar()
    assert not av.RESULTADOS.exists()


def test_rodada_oficial_unica_sem_ajuste(avaliacao_ambiente, monkeypatch, df_limpo_sintetico):
    av.etapa_congelar()
    meta_antes = json.loads(ex.METADADOS.read_text(encoding="utf-8"))
    carregar = __import__("joblib").load

    def carregar_sem_ajuste(caminho):
        objeto = carregar(caminho)
        objeto.fit = SemAjuste([0.5]).fit  # qualquer ajuste durante a avaliação falha
        return objeto

    monkeypatch.setattr(av.joblib, "load", carregar_sem_ajuste)
    resultados = av.etapa_avaliar()
    esperado = df_limpo_sintetico.query("ANO == 2023")[config.ALVO].notna().sum()
    assert resultados["linhas"].iloc[0] == esperado
    assert resultados["abordagem"].tolist() == [av.REGRA, av.LOGISTICA, av.LIGHTGBM, av.MLP, av.FINAL]
    por = resultados.set_index("abordagem")
    assert np.isnan(por.loc[av.REGRA, "brier"])
    assert por.loc[av.LOGISTICA, "limiar"] == av.LIMIAR_PADRAO
    assert por.loc[av.FINAL, "limiar"] == meta_antes["limiar"]
    assert (por[["vp", "fp", "fn", "vn"]].sum(axis=1) == esperado).all()

    meta = json.loads(ex.METADADOS.read_text(encoding="utf-8"))
    assert meta["metricas_teste"]["status"] == "avaliado"
    assert meta["limiar"] == meta_antes["limiar"]
    assert {k: v for k, v in meta.items() if k != "metricas_teste"} == {
        k: v for k, v in meta_antes.items() if k != "metricas_teste"}
    for nome in ["teste_2023_precisao_revocacao.png", "teste_2023_calibracao.png",
                 "teste_2023_erros_por_modalidade.png"]:
        assert (config.DIR_FIGURAS / nome).is_file()
    with pytest.raises(SystemExit, match="já foi feita"):
        av.etapa_avaliar()


def test_teste_consulta_so_o_corte_de_2022(avaliacao_ambiente, df_limpo_sintetico):
    teste, x, y = av.carregar_teste()
    assert set(teste["ANO"]) == {2023}
    df = df_limpo_sintetico
    cortes_2022 = df[df["ANO"] == 2022].groupby(config.CHAVE_HISTORICO)["NOTA_CORTE"].max()
    chaves = pd.MultiIndex.from_frame(teste[config.CHAVE_HISTORICO])
    esperado = cortes_2022.reindex(chaves).to_numpy()
    np.testing.assert_array_equal(x["CORTE_ANO_ANTERIOR"].to_numpy(), esperado)


def test_estimador_base_do_objeto_calibrado(df_limpo_sintetico):
    from src.features import construir_historico, montar_entrada_treino
    df = df_limpo_sintetico.dropna(subset=[config.ALVO])
    x = montar_entrada_treino(df, construir_historico(df))
    y = df[config.ALVO].astype(int)
    modelo, _, _ = ex.ajustar("logistica", {"C": 1.0, "peso": None}, x, y)
    calibrado = ex.ajustar_calibradores(modelo, x, y)["Isotônica"]
    np.testing.assert_array_equal(av.estimador_base(calibrado).predict_proba(x), modelo.predict_proba(x))
    assert av.estimador_base(modelo) is modelo


def test_variacao_dos_cortes():
    base = {"CODIGO_CAMPUS": 1, "NOME_CURSO_NORM": "X", "GRAU": "B", "TURNO": "N", "EDICAO": 1}
    h = pd.DataFrame([
        {**base, "MODALIDADE": "AC", "ANO": 2021, "CORTE_ANO_ANTERIOR": 600.0},
        {**base, "MODALIDADE": "AC", "ANO": 2022, "CORTE_ANO_ANTERIOR": 590.0},
        {**base, "MODALIDADE": "AC", "ANO": 2023, "CORTE_ANO_ANTERIOR": 610.0},
        {**base, "MODALIDADE": "PP", "ANO": 2022, "CORTE_ANO_ANTERIOR": 500.0},
        {**base, "MODALIDADE": "PP", "ANO": 2023, "CORTE_ANO_ANTERIOR": np.nan},
    ])
    t = av.variacao_dos_cortes(h).set_index("ANO")
    assert list(t.index) == [2022, 2023]
    assert t.loc[2022, "mediana"] == -10.0 and t.loc[2022, "caiu_pct"] == 100.0
    assert t.loc[2023, ["chaves", "mediana", "subiu_pct"]].tolist() == [1, 20.0, 100.0]


def test_explicar_exige_rodada_oficial(avaliacao_ambiente):
    with pytest.raises(SystemExit, match="depois da rodada oficial"):
        av.etapa_explicar()


@pytest.mark.parametrize("existente", ["MANIFESTO", "RESULTADOS"])
def test_congelar_recusa_sobrescrever_e_nao_reconstroi(avaliacao_ambiente, existente):
    arquivo = getattr(av, existente)
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    arquivo.write_text("conteúdo original\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Nada foi alterado"):
        av.etapa_congelar()
    assert arquivo.read_text(encoding="utf-8") == "conteúdo original\n"
    assert not av.MODELO_LIGHTGBM.exists() and not av.MODELO_MLP.exists()  # nada reconstruído


def test_congelar_depois_da_rodada_preserva_tudo(avaliacao_ambiente):
    av.etapa_congelar()
    av.etapa_avaliar()
    antes = {c.name: c.read_bytes() for c in [av.MANIFESTO, av.RESULTADOS, av.MODELO_LIGHTGBM, av.MODELO_MLP]}
    with pytest.raises(SystemExit, match="Nada foi alterado"):
        av.etapa_congelar()
    assert {c.name: c.read_bytes() for c in [av.MANIFESTO, av.RESULTADOS, av.MODELO_LIGHTGBM, av.MODELO_MLP]} == antes


def test_figuras_exige_rodada_oficial(avaliacao_ambiente):
    with pytest.raises(SystemExit, match="depois da rodada oficial"):
        av.etapa_figuras()


def test_figuras_reproduz_resultados_sem_ajustar_nem_alterar_a_rodada(avaliacao_ambiente, monkeypatch):
    av.etapa_congelar()
    av.etapa_avaliar()
    antes = {n: (av.DIR_AVALIACAO / n).read_bytes() for n in av.ARQUIVOS_DA_RODADA}
    carregar = av.joblib.load

    def carregar_sem_ajuste(caminho):
        objeto = carregar(caminho)
        objeto.fit = SemAjuste([0.5]).fit
        return objeto

    monkeypatch.setattr(av.joblib, "load", carregar_sem_ajuste)
    conferencia = av.etapa_figuras()
    assert conferencia["maior_diferenca"].max() <= av.TOLERANCIA_FIGURA
    assert len(conferencia) == 5
    assert {n: (av.DIR_AVALIACAO / n).read_bytes() for n in av.ARQUIVOS_DA_RODADA} == antes
    assert (config.DIR_FIGURAS / "teste_2023_precisao_revocacao.png").is_file()


def test_figuras_recusa_modelo_alterado(avaliacao_ambiente):
    av.etapa_congelar()
    av.etapa_avaliar()
    av.MODELO_LIGHTGBM.write_bytes(av.MODELO_LIGHTGBM.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="diferentes do congelamento"):
        av.etapa_figuras()
