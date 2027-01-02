"""Transforma o relatório do pip-audit no texto de uma issue. Sem alertas, não imprime nada."""

import json
import sys


def resumir(relatorio: dict) -> str:
    linhas = set()
    for pacote in relatorio["dependencies"]:
        for falha in pacote.get("vulns", []):
            correcao = ", ".join(falha["fix_versions"]) or "ainda não há / none yet"
            linhas.add(f"| {pacote['name']} | {pacote['version']} | {falha['id']} | {correcao} |")
    if not linhas:
        return ""
    return "\n".join(
        [
            "Bibliotecas deste projeto com falhas de segurança conhecidas. "
            "/ Libraries in this project with known security flaws.",
            "",
            "| Biblioteca / Library | Versão / Version | Falha / Flaw | Corrigida em / Fixed in |",
            "| --- | --- | --- | --- |",
            *sorted(linhas),
            "",
            "Esta issue é atualizada toda semana e fecha sozinha quando não houver mais alertas. "
            "/ This issue is updated weekly and closes itself once there are no alerts left.",
        ]
    )


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as arquivo:
        print(resumir(json.load(arquivo)), end="")
