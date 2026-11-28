"""Modelo da aplicação (D15): logística sem recalibração, adotada depois do teste.

Não treina nada. Copia o objeto já congelado (`models/modelo_selecionado_A.joblib`), confere o
hash pelo manifesto da avaliação e grava `models/pipeline_aplicacao.joblib` e
`models/metadados_aplicacao.json`. O modelo científico registrado (`pipeline_final.joblib`) e seus
metadados não são alterados.

Uso: python -m src.modelo_aplicacao
"""
import json
import shutil
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src import avaliacao as av
from src import config
from src import experimentos as ex
from src.features import COLUNAS_ENTRADA, montar_entrada_inferencia

PIPELINE_APLICACAO = config.DIR_MODELOS / "pipeline_aplicacao.joblib"
METADADOS_APLICACAO = config.DIR_MODELOS / "metadados_aplicacao.json"
LIMIAR_APLICACAO = 0.5
CHAVE_NO_MANIFESTO = "logistica_sem_recalibracao"
AVISO_DEMONSTRACAO = (
    "Demonstração acadêmica (UFMA, Inteligência Artificial 2026.2) com dados históricos do SISU da UFMA "
    "até 2023. Não é uma previsão oficial nem garante aprovação."
)
AVISO_SEM_HISTORICO = (
    "Estimativa indisponível: não há corte do ano anterior para este curso, modalidade e edição. "
    "Sem esse dado, o modelo não dá uma estimativa confiável."
)


def preparar_artefatos() -> dict:
    """Copia a logística congelada para o arquivo da aplicação e grava seus metadados."""
    manifesto = json.loads(av.MANIFESTO.read_text(encoding="utf-8"))
    esperado = manifesto["sha256"][CHAVE_NO_MANIFESTO]
    if av.sha256_arquivo(ex.MODELO_SELECIONADO) != esperado:
        raise SystemExit("A logística congelada difere do hash do manifesto. Nada foi gravado.")
    for caminho in (PIPELINE_APLICACAO, METADADOS_APLICACAO):
        if caminho.exists() and not (caminho == PIPELINE_APLICACAO and av.sha256_arquivo(caminho) == esperado):
            raise SystemExit(f"{caminho} já existe e não é sobrescrito.")
    if not av.RESULTADOS.exists():
        raise SystemExit("A decisão é posterior ao teste: execute antes a rodada oficial.")

    shutil.copyfile(ex.MODELO_SELECIONADO, PIPELINE_APLICACAO)
    if av.sha256_arquivo(PIPELINE_APLICACAO) != esperado:
        raise RuntimeError("A cópia não preservou o hash.")
    modelo = joblib.load(PIPELINE_APLICACAO)
    if hasattr(modelo, "calibrated_classifiers_"):
        raise RuntimeError("O modelo da aplicação não deve ter recalibração.")

    linha = pd.read_csv(av.RESULTADOS).set_index("abordagem").loc[av.LOGISTICA]
    historico = pd.read_parquet(config.HISTORICO_CORTES)
    ultimo_ano = int(historico["ANO"].max())
    metadados = {
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "codigo": ex.versao_do_codigo(),
        "versoes": manifesto["versoes"],
        "arquivo_modelo": PIPELINE_APLICACAO.name,
        "sha256_modelo": esperado,
        "uso": "src.modelo_aplicacao.estimar(entrada, modelo, historico, ano_alvo)",
        "modelo": {
            "familia": "logistica", "parametros": {"C": 10.0, "peso": None},
            "recalibracao": "nenhuma",
            "anos_treino": config.ANOS_TREINO,
            "historico_de_cortes_no_treino": config.ANOS_HISTORICO + config.ANOS_TREINO,
            "origem": {
                "arquivo": ex.caminho_relativo(ex.MODELO_SELECIONADO),
                "descricao": "logística selecionada em A (D5), sem recalibração; mesmo objeto, sem novo treinamento",
                "manifesto": ex.caminho_relativo(av.MANIFESTO),
                "manifesto_sha256": av.sha256_arquivo(av.MANIFESTO),
            },
        },
        "limiar": LIMIAR_APLICACAO,
        "limiar_criterio": "limiar padrão 0,5; não foi otimizado",
        "atributos": config.ATRIBUTOS,
        "atributos_numericos": config.ATRIBUTOS_NUMERICOS,
        "atributos_categoricos": config.ATRIBUTOS_CATEGORICOS,
        "colunas_entrada": COLUNAS_ENTRADA,
        "montagem": "src.features.montar_entrada_inferencia (a mesma montagem do treino, D13)",
        "historico_aplicacao": {"arquivo": "historico_cortes.parquet", "ultimo_ano": ultimo_ano,
                                "ano_alvo": ultimo_ano + 1},
        "decisao": {
            "id": "D15 (resolve a P5)", "data": "2026-11-28", "tipo": "posterior ao teste",
            "texto": ("A aplicação usa a logística sem recalibração no lugar do modelo final registrado "
                      "(logística + isotônica). A escolha foi feita depois de ver os resultados de 2023."),
            "modelo_cientifico_registrado": "pipeline_final.joblib (inalterado)",
        },
        "metricas_2023_que_participaram_da_decisao": {
            "aviso": ("Estas métricas foram vistas antes da decisão e participaram dela. Não são uma "
                      "estimativa sem viés do desempenho deste modelo."),
            "limiar": float(linha["limiar"]),
            **{m: float(linha[m]) for m in ["ap", "roc_auc", "brier", "precisao", "revocacao", "f1",
                                             "media_prevista", "taxa_observada"]},
        },
        "contexto": AVISO_DEMONSTRACAO,
        "limitacoes": [
            "Dados históricos do SISU da UFMA de 2017 a 2023; a estimativa para o ano-alvo "
            f"{ultimo_ano + 1} usa o corte de {ultimo_ano} e não foi validada para edições posteriores.",
            "A probabilidade depende da direção dos cortes no ano: em 2022 o modelo subestimou "
            "(média prevista de 2,55% na parte C, contra 7,79% observados).",
            "Sem corte do ano anterior não há estimativa confiável: a aplicação mostra indisponibilidade.",
            "Modalidades ou cursos novos, como a Medicina regional de 2023, não têm histórico.",
            "As duas opções de uma mesma pessoa e inscrições em anos diferentes não são independentes (D9).",
            "A decisão de usar este modelo foi tomada depois do teste (D15).",
        ],
    }
    METADADOS_APLICACAO.write_text(json.dumps(metadados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadados, ensure_ascii=False, indent=2))
    return metadados


def carregar_aplicacao():
    """(modelo, metadados, histórico) para a interface, conferindo o hash do modelo."""
    metadados = json.loads(METADADOS_APLICACAO.read_text(encoding="utf-8"))
    if av.sha256_arquivo(PIPELINE_APLICACAO) != metadados["sha256_modelo"]:
        raise RuntimeError("O modelo da aplicação não corresponde aos metadados.")
    return joblib.load(PIPELINE_APLICACAO), metadados, pd.read_parquet(config.HISTORICO_CORTES)


def estimar(entrada: pd.DataFrame, modelo, historico: pd.DataFrame, ano_alvo: int,
            limiar: float = LIMIAR_APLICACAO) -> pd.DataFrame:
    """Probabilidade e decisão por inscrição; sem corte do ano anterior, a estimativa fica indisponível.

    Usa a montagem compartilhada (D13). A validação das notas e das opções é da interface.
    """
    x = montar_entrada_inferencia(entrada, historico, ano_alvo)
    disponivel = x["CORTE_ANO_ANTERIOR"].notna()
    p = pd.Series(modelo.predict_proba(x)[:, 1], index=x.index).where(disponivel)
    return pd.DataFrame({
        "estimativa_disponivel": disponivel,
        "probabilidade": p,
        "nota_suficiente_prevista": (p >= limiar).astype("boolean").where(disponivel, pd.NA),
        "nota_candidato": x["NOTA_CANDIDATO"],
        "corte_ano_anterior": x["CORTE_ANO_ANTERIOR"],
        "mensagem": np.where(disponivel, "", AVISO_SEM_HISTORICO),
    }, index=x.index)


if __name__ == "__main__":
    preparar_artefatos()
