"""Avaliação final em 2023 com os modelos congelados (D14).

Duas etapas:
    python -m src.avaliacao --etapa congelar   # não lê 2023: confere e registra os modelos
    python -m src.avaliacao --etapa avaliar    # rodada oficial única em 2023

Nada é ajustado na etapa `avaliar`: só predict_proba e a regra.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from src import config
from src import experimentos as ex
from src import modelos
from src.baselines import escore_regra_corte_anterior, prever_regra_corte_anterior
from src.features import construir_historico, montar_entrada_treino

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIR_AVALIACAO = config.RAIZ / "reports" / "avaliacao_2023"
MANIFESTO = DIR_AVALIACAO / "congelamento.json"
RESULTADOS = DIR_AVALIACAO / "resultados_2023.csv"
MODELO_LIGHTGBM = config.DIR_MODELOS / "avaliacao_lightgbm.joblib"
MODELO_MLP = config.DIR_MODELOS / "avaliacao_mlp.joblib"
LIMIAR_PADRAO = 0.5
TOLERANCIA_AP = 1e-9

REGRA = "Regra histórica (>=)"
LOGISTICA = "Logística sem recalibração"
LIGHTGBM = "LightGBM sem recalibração"
MLP = "MLP sem recalibração"
FINAL = "Modelo final (logística + isotônica)"
CORES = {REGRA: "#257de0", LOGISTICA: "#f47230", LIGHTGBM: "#00b894", MLP: "#f2a600", FINAL: "#ee7fac"}
MARCADORES = {REGRA: "o", LOGISTICA: "s", LIGHTGBM: "^", MLP: "D", FINAL: "v"}


def sha256_arquivo(caminho) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- métricas

def avaliar_probabilidades(y, p, limiar: float) -> dict:
    """Ranking (AP, ROC-AUC), Brier e decisão com o limiar dado, com a matriz de confusão."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    previsao = (p >= limiar).astype(int)
    vn, fp, fn, vp = confusion_matrix(y, previsao, labels=[0, 1]).ravel()
    return {
        "limiar": limiar, "escore": "probabilidade",
        "ap": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
        "precisao": precision_score(y, previsao, zero_division=0),
        "revocacao": recall_score(y, previsao, zero_division=0),
        "f1": f1_score(y, previsao, zero_division=0),
        "vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp),
        "media_prevista": float(p.mean()), "taxa_observada": float(y.mean()),
    }


def avaliar_regra(x: pd.DataFrame, y) -> dict:
    """Regra: AUCs com o escore contínuo (não é probabilidade, sem Brier); decisão binária à parte."""
    y = np.asarray(y).astype(int)
    escore = escore_regra_corte_anterior(x).to_numpy()
    previsao = prever_regra_corte_anterior(x).to_numpy()
    vn, fp, fn, vp = confusion_matrix(y, previsao, labels=[0, 1]).ravel()
    return {
        "limiar": np.nan, "escore": "DIF_CORTE_ANTERIOR (não é probabilidade)",
        "ap": average_precision_score(y, escore), "roc_auc": roc_auc_score(y, escore), "brier": np.nan,
        "precisao": precision_score(y, previsao, zero_division=0),
        "revocacao": recall_score(y, previsao, zero_division=0),
        "f1": f1_score(y, previsao, zero_division=0),
        "vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp),
        "media_prevista": np.nan, "taxa_observada": float(y.mean()),
    }


# ----------------------------------------------------------------------------- congelamento

def estimador_base(final):
    """Modelo sem recalibração contido no objeto final (o próprio objeto, se não houver calibrador)."""
    if hasattr(final, "calibrated_classifiers_"):
        if len(final.calibrated_classifiers_) != 1:
            raise RuntimeError("Esperava um único calibrador (D8).")
        return final.calibrated_classifiers_[0].estimator
    return final


def melhor_configuracao(busca: pd.DataFrame, familia: str) -> dict:
    """Parâmetros da configuração de maior AP da família em A, recuperados da grade da D5."""
    linha = busca[busca["familia"] == familia].sort_values("ap", ascending=False, kind="stable").iloc[0]
    candidatos = [p for p in modelos.GRADE[familia] if modelos.descrever(p) == linha["configuracao"]]
    if len(candidatos) != 1:
        raise RuntimeError(f"Configuração de {familia} não encontrada na grade: {linha['configuracao']}")
    return {"parametros": candidatos[0], "ap_A": float(linha["ap"]), "roc_auc_A": float(linha["roc_auc"])}


def etapa_congelar() -> dict:
    """Confere e registra os objetos a avaliar, sem ler 2023 (D14).

    Recusa rodar, antes de reconstruir qualquer modelo, se o manifesto ou a rodada oficial já existirem.
    """
    existentes = [str(c) for c in (MANIFESTO, RESULTADOS) if c.exists()]
    if existentes:
        raise SystemExit(f"Congelamento já registrado ou rodada oficial já feita: {existentes}. Nada foi alterado.")
    metadados = json.loads(ex.METADADOS.read_text(encoding="utf-8"))
    selecao = json.loads(ex.ARQUIVO_SELECAO.read_text(encoding="utf-8"))
    busca = pd.read_csv(ex.ARQUIVO_BUSCA)
    dados = ex.carregar_dados()  # lê só 2017–2022
    x_treino, y_treino = dados["treino"]
    x_a, y_a = dados["A"]
    x_c, y_c = dados["C"]
    verificacoes = {}

    final = joblib.load(ex.PIPELINE_FINAL)
    logistica = joblib.load(ex.MODELO_SELECIONADO)
    base = estimador_base(final)
    verificacoes["final_contem_a_logistica_selecionada"] = bool(np.array_equal(
        base.predict_proba(x_a), logistica.predict_proba(x_a)))
    ap_logistica = average_precision_score(y_a, logistica.predict_proba(x_a)[:, 1])
    verificacoes["logistica_ap_A_diferenca"] = abs(ap_logistica - selecao["ap_A"])
    brier_c = brier_score_loss(y_c, final.predict_proba(x_c)[:, 1])
    verificacoes["final_brier_C_diferenca"] = abs(brier_c - metadados["metricas_validacao"]["C_escolha"]["brier"])

    reconstruidos = {}
    for familia, caminho in [("lightgbm", MODELO_LIGHTGBM), ("mlp", MODELO_MLP)]:
        escolha = melhor_configuracao(busca, familia)
        modelo, segundos, avisos = ex.ajustar(familia, escolha["parametros"], x_treino, y_treino)
        ap = average_precision_score(y_a, modelo.predict_proba(x_a)[:, 1])
        verificacoes[f"{familia}_ap_A_diferenca"] = abs(ap - escolha["ap_A"])
        joblib.dump(modelo, caminho)
        reconstruidos[familia] = {"configuracao": modelos.descrever(escolha["parametros"]),
                                  "ap_A_registrada": escolha["ap_A"], "ap_A_reconstruida": ap,
                                  "segundos_ajuste": round(segundos, 1), "avisos": avisos}

    problemas = [nome for nome, valor in verificacoes.items()
                 if (valor is False) or (isinstance(valor, float) and valor > TOLERANCIA_AP)]
    if problemas:
        raise RuntimeError(f"Congelamento interrompido antes de 2023: {problemas} {verificacoes}")

    arquivos = {"pipeline_final": ex.PIPELINE_FINAL, "logistica_sem_recalibracao": ex.MODELO_SELECIONADO,
                "lightgbm": MODELO_LIGHTGBM, "mlp": MODELO_MLP, "metadados": ex.METADADOS}
    manifesto = {
        "registrado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "codigo": ex.versao_do_codigo(),
        "versoes": metadados["versoes"],
        "limiar_final": metadados["limiar"],
        "limiar_final_repr": repr(metadados["limiar"]),
        "limiar_padrao_sem_recalibracao": LIMIAR_PADRAO,
        "modelo_final": {"familia": metadados["modelo"]["familia"], "parametros": metadados["modelo"]["parametros"],
                         "calibracao": metadados["calibracao"]["opcao"]},
        "reconstruidos": reconstruidos,
        "verificacoes": verificacoes,
        "sha256": {nome: sha256_arquivo(caminho) for nome, caminho in arquivos.items()},
        "arquivos": {nome: ex.caminho_relativo(caminho) for nome, caminho in arquivos.items()},
    }
    DIR_AVALIACAO.mkdir(parents=True, exist_ok=True)
    MANIFESTO.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(manifesto, ensure_ascii=False, indent=2, default=str))
    return manifesto


# ----------------------------------------------------------------------------- avaliação

def carregar_teste() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Inscrições rotuladas de 2023 e suas entradas, consultando só o corte de 2022."""
    anos_historico = [min(config.ANOS_TESTE) - 1]
    df = pd.read_parquet(config.PARQUET_LIMPO, filters=[("ANO", "in", anos_historico + config.ANOS_TESTE)])
    historico = construir_historico(df[df["ANO"].isin(anos_historico)])
    if historico["ANO"].max() >= min(config.ANOS_TESTE):
        raise RuntimeError("O histórico não pode conter o ano avaliado.")
    teste = df[df["ANO"].isin(config.ANOS_TESTE)].dropna(subset=[config.ALVO])
    return teste, montar_entrada_treino(teste, historico), teste[config.ALVO].astype("int8")


def grupo_modalidade(modalidade: pd.Series) -> pd.Series:
    nomes = {"AC": "Ampla concorrência", "BONUS_MA": "Bônus Maranhão",
             "AC_MEDICINA_REGIONAL": "Medicina regional"}
    return modalidade.map(nomes).fillna("Cotas")


def faixa_diferenca(dif: pd.Series) -> pd.Series:
    rotulos = ["< −50", "−50 a −20", "−20 a 0", "0 a 20", "≥ 20"]
    faixa = pd.cut(dif, [-np.inf, -50, -20, 0, 20, np.inf], right=False, labels=rotulos).astype("object")
    return faixa.where(dif.notna(), "Sem histórico")


def analise_erros(teste: pd.DataFrame, x: pd.DataFrame, y, p, limiar: float) -> pd.DataFrame:
    """Erros do modelo final por recorte. Só descritiva: não realimenta o modelo."""
    y = np.asarray(y).astype(int)
    previsto = (np.asarray(p) >= limiar).astype(int)
    base = pd.DataFrame({
        "y": y, "p": np.asarray(p, dtype=float), "previsto": previsto,
        "Grupo de modalidade": grupo_modalidade(teste["MODALIDADE"]).to_numpy(),
        "Histórico de N−1": np.where(x["CORTE_ANO_ANTERIOR"].isna(), "Sem histórico", "Com histórico"),
        "Edição": teste["EDICAO"].astype(str).to_numpy(),
        "Nota − corte anterior": faixa_diferenca(x["DIF_CORTE_ANTERIOR"]).to_numpy(),
        "Opção": teste["OPCAO"].astype(str).to_numpy(),
    })
    linhas = []
    for dimensao in ["Grupo de modalidade", "Histórico de N−1", "Edição", "Nota − corte anterior", "Opção"]:
        for valor, g in base.groupby(dimensao, sort=True):
            vp = int(((g.y == 1) & (g.previsto == 1)).sum())
            fp = int(((g.y == 0) & (g.previsto == 1)).sum())
            fn = int(((g.y == 1) & (g.previsto == 0)).sum())
            linhas.append({
                "dimensao": dimensao, "valor": valor, "linhas": len(g), "positivos": int(g.y.sum()),
                "vp": vp, "fp": fp, "fn": fn,
                "precisao": vp / (vp + fp) if vp + fp else np.nan,
                "revocacao": vp / (vp + fn) if vp + fn else np.nan,
                "taxa_observada": g.y.mean(), "media_prevista": g.p.mean(),
                "brier": float(((g.p - g.y) ** 2).mean()),
            })
    return pd.DataFrame(linhas)


def comparacao_com_validacao(resultados: pd.DataFrame) -> pd.DataFrame:
    """Põe lado a lado a validação (A para os modelos, C para o final) e 2023."""
    busca = pd.read_csv(ex.ARQUIVO_BUSCA)
    melhor = {f: busca[busca["familia"] == f].sort_values("ap", ascending=False, kind="stable").iloc[0]
              for f in ["regra", "logistica", "lightgbm", "mlp"]}
    calibracao = pd.read_csv(ex.DIR_EXPERIMENTOS / "calibracao_C.csv").set_index("opcao")
    limiar_c = pd.read_csv(ex.DIR_EXPERIMENTOS / "limiar_C.csv").iloc[0]
    opcao_final = limiar_c["opcao"]
    validacao = {
        REGRA: ("A", melhor["regra"]), LOGISTICA: ("A", melhor["logistica"]),
        LIGHTGBM: ("A", melhor["lightgbm"]), MLP: ("A", melhor["mlp"]),
        FINAL: ("C", {"ap": calibracao.loc[opcao_final, "ap"], "roc_auc": calibracao.loc[opcao_final, "roc_auc"],
                      "brier": calibracao.loc[opcao_final, "brier"], "precisao": limiar_c["precisao"],
                      "revocacao": limiar_c["revocacao"], "f1": limiar_c["f1"]}),
    }
    linhas = []
    for _, r in resultados.iterrows():
        parte, v = validacao[r["abordagem"]]
        for metrica in ["ap", "roc_auc", "brier", "precisao", "revocacao", "f1"]:
            valor_v = float(v[metrica]) if pd.notna(v[metrica]) else np.nan
            linhas.append({"abordagem": r["abordagem"], "metrica": metrica, "parte_validacao": parte,
                           "validacao": valor_v, "teste_2023": r[metrica], "diferenca": r[metrica] - valor_v})
    return pd.DataFrame(linhas)


def _eixo_limpo(eixo) -> None:
    eixo.grid(color="#e6e6e6", linewidth=0.8)
    eixo.set_axisbelow(True)
    for lado in ("top", "right"):
        eixo.spines[lado].set_visible(False)


def figura_pr(y, escores: dict, caminho) -> None:
    fig, eixo = plt.subplots(figsize=(7.2, 5.4))
    for nome, s in escores.items():
        precisao, revocacao, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        rotulo = f"{nome}, AP {ap:.4f}".replace(".", ",")
        if nome == REGRA:
            rotulo += " (escore: nota − corte)"
        eixo.plot(revocacao, precisao, linewidth=2, color=CORES[nome], label=rotulo)
    eixo.axhline(np.mean(y), color="#666666", linestyle="--", linewidth=1, label="Taxa de positivos")
    eixo.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Revocação", ylabel="Precisão",
             title="Curvas precisão–revocação no teste (2023)")
    # Legenda abaixo do gráfico, para não cobrir a linha da taxa de positivos.
    eixo.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    _eixo_limpo(eixo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figura_calibracao(y, probabilidades: dict, caminho) -> pd.DataFrame:
    fig, eixo = plt.subplots(figsize=(6.4, 5.2))
    pontos = []
    for nome, p in probabilidades.items():
        t = ex.pontos_de_calibracao(y, p)
        rotulo = f"{nome} (Brier {brier_score_loss(y, p):.4f})".replace(".", ",")
        eixo.plot(t["media_prevista"], t["fracao_observada"], marker=MARCADORES[nome], markersize=8,
                  linewidth=2, color=CORES[nome], label=rotulo)
        pontos.append(t.assign(abordagem=nome))
    eixo.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="#666666", label="Calibração perfeita")
    eixo.set(xlim=(0, 1), ylim=(0, 1), xlabel="Probabilidade média prevista na faixa (faixas de 0,1)",
             ylabel="Fração observada de nota suficiente", title="Curva de calibração no teste (2023)")
    eixo.legend(frameon=False, loc="upper left", fontsize=8)
    _eixo_limpo(eixo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)
    return pd.concat(pontos, ignore_index=True)


def figura_erros(erros: pd.DataFrame, caminho) -> None:
    t = erros[erros["dimensao"] == "Grupo de modalidade"].reset_index(drop=True)
    fig, eixos = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for eixo, metrica, titulo in [(eixos[0], "revocacao", "Revocação"), (eixos[1], "precisao", "Precisão")]:
        eixo.barh(t["valor"], t[metrica], color="#257de0", height=0.6)
        for i, v in enumerate(t[metrica]):
            texto = "–" if np.isnan(v) else f"{v:.2f}".replace(".", ",")
            eixo.text(0 if np.isnan(v) else v, i, f" {texto}", va="center", color="#191919", fontsize=9)
        eixo.set(xlim=(0, 1.1), title=titulo, xlabel=titulo)
        _eixo_limpo(eixo)
    fig.suptitle("Modelo final no teste (2023), por grupo de modalidade", color="#191919")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def tabela_markdown(t: pd.DataFrame, casas: int = 4) -> str:
    def texto(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.{casas}f}"
        return str(v)
    linhas = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    linhas += ["| " + " | ".join(texto(v) for v in r) + " |" for r in t.itertuples(index=False, name=None)]
    return "\n".join(linhas)


def etapa_avaliar() -> pd.DataFrame:
    """Rodada oficial única em 2023 (D14)."""
    if RESULTADOS.exists():
        raise SystemExit(f"A rodada oficial já foi feita ({RESULTADOS}). Ela não é repetida.")
    if not MANIFESTO.is_file():
        raise SystemExit("Execute antes a etapa de congelamento.")
    manifesto = json.loads(MANIFESTO.read_text(encoding="utf-8"))
    caminhos = {"pipeline_final": ex.PIPELINE_FINAL, "logistica_sem_recalibracao": ex.MODELO_SELECIONADO,
                "lightgbm": MODELO_LIGHTGBM, "mlp": MODELO_MLP, "metadados": ex.METADADOS}
    divergentes = [n for n, c in caminhos.items() if sha256_arquivo(c) != manifesto["sha256"][n]]
    if divergentes:
        raise SystemExit(f"Arquivos diferentes do congelamento: {divergentes}. Avaliação não executada.")
    metadados = json.loads(ex.METADADOS.read_text(encoding="utf-8"))
    limiar_final = metadados["limiar"]
    if repr(limiar_final) != manifesto["limiar_final_repr"]:
        raise SystemExit("O limiar dos metadados difere do congelado.")

    objetos = {LOGISTICA: joblib.load(ex.MODELO_SELECIONADO), LIGHTGBM: joblib.load(MODELO_LIGHTGBM),
               MLP: joblib.load(MODELO_MLP), FINAL: joblib.load(ex.PIPELINE_FINAL)}
    teste, x, y = carregar_teste()
    probabilidades = {nome: objeto.predict_proba(x)[:, 1] for nome, objeto in objetos.items()}

    linhas = [{"abordagem": REGRA, **avaliar_regra(x, y)}]
    for nome in [LOGISTICA, LIGHTGBM, MLP]:
        linhas.append({"abordagem": nome, **avaliar_probabilidades(y, probabilidades[nome], LIMIAR_PADRAO)})
    linhas.append({"abordagem": FINAL, **avaliar_probabilidades(y, probabilidades[FINAL], limiar_final)})
    resultados = pd.DataFrame(linhas)
    resultados.insert(1, "linhas", len(y))
    resultados.insert(2, "positivos", int(y.sum()))
    resultados.insert(3, "sem_historico", int(x["CORTE_ANO_ANTERIOR"].isna().sum()))

    erros = analise_erros(teste, x, y, probabilidades[FINAL], limiar_final)
    comparacao = comparacao_com_validacao(resultados)
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    escores = {REGRA: escore_regra_corte_anterior(x).to_numpy(), **probabilidades}
    figura_pr(y, escores, config.DIR_FIGURAS / "teste_2023_precisao_revocacao.png")
    pontos = figura_calibracao(y, {LOGISTICA: probabilidades[LOGISTICA], FINAL: probabilidades[FINAL]},
                               config.DIR_FIGURAS / "teste_2023_calibracao.png")
    figura_erros(erros, config.DIR_FIGURAS / "teste_2023_erros_por_modalidade.png")

    sha_depois = {n: sha256_arquivo(c) for n, c in caminhos.items() if n != "metadados"}
    if any(sha_depois[n] != manifesto["sha256"][n] for n in sha_depois):
        raise RuntimeError("Um modelo mudou durante a avaliação.")

    DIR_AVALIACAO.mkdir(parents=True, exist_ok=True)
    erros.to_csv(DIR_AVALIACAO / "erros_modelo_final_2023.csv", index=False, lineterminator="\n")
    comparacao.to_csv(DIR_AVALIACAO / "validacao_x_teste.csv", index=False, lineterminator="\n")
    pontos.to_csv(DIR_AVALIACAO / "curva_calibracao_2023.csv", index=False, lineterminator="\n")
    colunas = ["abordagem", "limiar", "ap", "roc_auc", "brier", "precisao", "revocacao", "f1",
               "vp", "fp", "fn", "vn", "media_prevista", "taxa_observada"]
    (DIR_AVALIACAO / "resultados_2023.md").write_text(
        "# Resultados no teste (2023)\n\nGerado por `python -m src.avaliacao --etapa avaliar`.\n"
        f"Inscrições com alvo: {len(y)}; positivas: {int(y.sum())}; sem corte de 2022: "
        f"{int(x['CORTE_ANO_ANTERIOR'].isna().sum())}.\n\n"
        "A regra não tem Brier: seu escore (nota − corte anterior) não é probabilidade. Os modelos sem\n"
        f"recalibração usam o limiar padrão {LIMIAR_PADRAO}; o modelo final, {repr(limiar_final)}.\n\n"
        + tabela_markdown(resultados[colunas]) + "\n", encoding="utf-8", newline="\n")
    resultados.to_csv(RESULTADOS, index=False, lineterminator="\n")  # por último: marca a rodada como feita

    final = resultados.set_index("abordagem").loc[FINAL]
    metadados["metricas_teste"] = {
        "status": "avaliado", "ano": config.ANOS_TESTE,
        "avaliado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "linhas": len(y), "positivos": int(y.sum()), "limiar": limiar_final,
        **{m: float(final[m]) for m in ["ap", "roc_auc", "brier", "precisao", "revocacao", "f1"]},
        "matriz_confusao": {m: int(final[m]) for m in ["vn", "fp", "fn", "vp"]},
        "tabelas": "reports/avaliacao_2023/",
        "congelamento_sha256": sha256_arquivo(MANIFESTO),
    }
    ex.METADADOS.write_text(json.dumps(metadados, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(resultados[colunas].to_string(index=False))
    return resultados


def variacao_dos_cortes(historico: pd.DataFrame) -> pd.DataFrame:
    """Para cada ano N, variação do corte em relação a N−1 nas chaves presentes nos dois anos."""
    chave = config.CHAVE_HISTORICO
    h = historico.dropna(subset=["CORTE_ANO_ANTERIOR"])
    anterior = h.assign(ANO=h["ANO"] + 1).rename(columns={"CORTE_ANO_ANTERIOR": "corte_anterior"})
    pares = h.merge(anterior, on=chave + ["ANO"], how="inner", validate="1:1")
    pares["variacao"] = pares["CORTE_ANO_ANTERIOR"] - pares["corte_anterior"]
    t = pares.groupby("ANO")["variacao"].agg(
        chaves="size", media="mean", mediana="median",
        subiu_pct=lambda s: 100 * (s > 0).mean(), caiu_pct=lambda s: 100 * (s < 0).mean())
    return t.reset_index()


def figura_variacao(variacao: pd.DataFrame, caminho) -> None:
    fig, eixo = plt.subplots(figsize=(7.5, 4.2))
    anos = variacao["ANO"].astype(str)
    eixo.bar(anos, variacao["mediana"], color="#257de0", width=0.6)
    for i, v in enumerate(variacao["mediana"]):
        eixo.text(i, v, f"{v:+.1f}".replace(".", ","), ha="center", va="bottom" if v >= 0 else "top",
                  color="#191919", fontsize=9)
    eixo.axhline(0, color="#191919", linewidth=0.8)
    eixo.set(xlabel="Ano N", ylabel="Mediana de corte(N) − corte(N−1), em pontos",
             title="Variação do corte em relação ao ano anterior (mesma oferta e modalidade)")
    _eixo_limpo(eixo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def etapa_explicar() -> pd.DataFrame:
    """Análise descritiva posterior à rodada oficial: não carrega nem altera modelos."""
    if not RESULTADOS.exists():
        raise SystemExit("A explicação só roda depois da rodada oficial.")
    variacao = variacao_dos_cortes(pd.read_parquet(config.HISTORICO_CORTES))
    variacao.to_csv(DIR_AVALIACAO / "variacao_dos_cortes.csv", index=False, lineterminator="\n")
    figura_variacao(variacao, config.DIR_FIGURAS / "variacao_dos_cortes.png")
    print(variacao.round(2).to_string(index=False))
    return variacao


ARQUIVOS_DA_RODADA = ["resultados_2023.csv", "resultados_2023.md", "erros_modelo_final_2023.csv",
                      "validacao_x_teste.csv", "curva_calibracao_2023.csv", "congelamento.json"]
MODELOS_CONGELADOS = {LOGISTICA: "logistica_sem_recalibracao", LIGHTGBM: "lightgbm", MLP: "mlp",
                      FINAL: "pipeline_final"}
TOLERANCIA_FIGURA = 1e-12


def etapa_figuras() -> pd.DataFrame:
    """Refaz a figura de precisão–revocação sem repetir a rodada oficial (só apresentação).

    Não há escores salvos: as previsões são repetidas com os mesmos objetos congelados, depois de
    conferir os hashes, sem fit nem escolhas novas. AP e ROC-AUC são conferidas contra
    resultados_2023.csv antes de gravar a figura. Os arquivos da rodada não são alterados.
    """
    if not RESULTADOS.exists() or not MANIFESTO.is_file():
        raise SystemExit("A etapa de figuras só roda depois da rodada oficial.")
    manifesto = json.loads(MANIFESTO.read_text(encoding="utf-8"))
    caminhos = {LOGISTICA: ex.MODELO_SELECIONADO, LIGHTGBM: MODELO_LIGHTGBM, MLP: MODELO_MLP,
                FINAL: ex.PIPELINE_FINAL}
    divergentes = [n for n, c in caminhos.items() if sha256_arquivo(c) != manifesto["sha256"][MODELOS_CONGELADOS[n]]]
    if divergentes:
        raise SystemExit(f"Modelos diferentes do congelamento: {divergentes}. Figura não gerada.")
    antes = {n: sha256_arquivo(DIR_AVALIACAO / n) for n in ARQUIVOS_DA_RODADA}

    registrados = pd.read_csv(RESULTADOS).set_index("abordagem")
    _, x, y = carregar_teste()
    escores = {REGRA: escore_regra_corte_anterior(x).to_numpy()}
    escores |= {n: joblib.load(c).predict_proba(x)[:, 1] for n, c in caminhos.items()}
    conferencia = pd.DataFrame([{
        "abordagem": n, "ap_registrada": registrados.loc[n, "ap"], "ap_refeita": average_precision_score(y, s),
        "roc_auc_registrada": registrados.loc[n, "roc_auc"], "roc_auc_refeita": roc_auc_score(y, s),
    } for n, s in escores.items()])
    diferenca = np.maximum((conferencia["ap_refeita"] - conferencia["ap_registrada"]).abs(),
                           (conferencia["roc_auc_refeita"] - conferencia["roc_auc_registrada"]).abs())
    conferencia["maior_diferenca"] = diferenca
    if (diferenca > TOLERANCIA_FIGURA).any():
        raise RuntimeError(f"As previsões refeitas não reproduzem os resultados registrados:\n{conferencia}")

    figura_pr(y, escores, config.DIR_FIGURAS / "teste_2023_precisao_revocacao.png")
    if any(sha256_arquivo(DIR_AVALIACAO / n) != h for n, h in antes.items()):
        raise RuntimeError("Um arquivo da rodada oficial mudou durante a etapa de figuras.")
    print(conferencia.to_string(index=False))
    return conferencia


def main(argumentos=None) -> None:
    analisador = argparse.ArgumentParser()
    analisador.add_argument("--etapa", choices=["congelar", "avaliar", "explicar", "figuras"], required=True)
    etapa = analisador.parse_args(argumentos).etapa
    {"congelar": etapa_congelar, "avaliar": etapa_avaliar, "explicar": etapa_explicar,
     "figuras": etapa_figuras}[etapa]()


if __name__ == "__main__":
    main()
