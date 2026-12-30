"""Compara o modelo base com o ajustado: python -m ajuste.avaliar"""

import argparse
import json
from pathlib import Path

from .dados import CAMPOS, ler
from .inferencia import Extrator, interpretar, valido
from .treinar import MODELO_PADRAO


def medir(saidas: list[str], esperados: list[dict]) -> dict:
    total = len(esperados)
    if not total or len(saidas) != total:
        raise ValueError("Informe uma saída para cada exemplo.")
    lidos = [interpretar(s) for s in saidas]
    pares = list(zip(lidos, esperados, strict=True))
    metricas = {
        "json_valido": sum(valido(d) for d in lidos) / total,
        "tudo_certo": sum(d == e for d, e in pares) / total,
    }
    for campo in CAMPOS:
        certos = sum(d is not None and campo in d and d[campo] == e[campo] for d, e in pares)
        metricas[campo] = certos / total
    return {nome: round(valor, 3) for nome, valor in metricas.items()}


def avaliar(extrator: Extrator, exemplos: list[dict], lote: int) -> dict:
    mensagens = [e["prompt"][-1]["content"] for e in exemplos]
    esperados = [json.loads(e["completion"][0]["content"]) for e in exemplos]
    saidas = []
    for inicio in range(0, len(mensagens), lote):
        saidas += extrator.gerar(mensagens[inicio : inicio + lote])
    return medir(saidas, esperados)


def main() -> None:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("--modelo", default=MODELO_PADRAO)
    analisador.add_argument("--adaptador", type=Path, default=Path("saida/adaptador"))
    analisador.add_argument("--dados", type=Path, default=Path("dados/teste.jsonl"))
    analisador.add_argument("--lote", type=int, default=16)
    analisador.add_argument("--resultado", type=Path, default=Path("saida/avaliacao.json"))
    args = analisador.parse_args()
    exemplos = ler(args.dados)
    resultado = {
        "exemplos": len(exemplos),
        "base": avaliar(Extrator(args.modelo), exemplos, args.lote),
        "ajustado": avaliar(Extrator(args.modelo, args.adaptador), exemplos, args.lote),
    }
    args.resultado.parent.mkdir(parents=True, exist_ok=True)
    args.resultado.write_text(json.dumps(resultado, indent=2), encoding="utf-8")
    print("| Métrica | Base | Ajustado |\n| --- | --- | --- |")
    for nome, valor in resultado["base"].items():
        print(f"| {nome} | {valor:.1%} | {resultado['ajustado'][nome]:.1%} |")


if __name__ == "__main__":
    main()
