"""Confere a resposta do modelo com a mensagem original.

A placa é o campo em que o modelo mais erra. Como ela segue um padrão fixo, o código a
procura na mensagem e corrige o modelo. O que não dá para corrigir vira um aviso.
"""

import re
import unicodedata

# ABC1D23 ou ABC1234, com ou sem hífen. Com espaço, só depois da palavra "placa":
# sem essa regra, "por 1500 reais" viraria uma placa.
_JUNTA = re.compile(r"\b([A-Z]{3})-?(\d[A-Z0-9]\d{2})\b", re.IGNORECASE)
_SEPARADA = re.compile(r"\b(?:placa|plate)\W+([A-Z]{3})\s(\d[A-Z0-9]\d{2})\b", re.IGNORECASE)
# "Gol-2015" é um carro e um ano, não uma placa.
_CARROS_CURTOS = {"GOL", "UNO", "FOX"}


def achar_placas(mensagem: str) -> list[str]:
    placas = []
    for padrao in (_JUNTA, _SEPARADA):
        for letras, numeros in padrao.findall(mensagem):
            letras, numeros = letras.upper(), numeros.upper()
            ano = re.fullmatch(r"(19|20)\d{2}", numeros)
            if letras in _CARROS_CURTOS and ano:
                continue
            if letras + numeros not in placas:
                placas.append(letras + numeros)
    return placas


def _simples(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", sem_acento.lower())


def conferir(mensagem: str, dados: dict) -> tuple[dict, list[str]]:
    """Devolve os dados corrigidos e os avisos para quem vai revisar."""
    dados, avisos = dict(dados), []
    placas = achar_placas(mensagem)
    do_modelo = re.sub(r"\W", "", dados["placa"] or "").upper() or None
    if len(placas) == 1:
        dados["placa"] = placas[0]
    elif not placas:
        dados["placa"] = None
        avisos.append("Não encontrei uma placa na mensagem. Peça ao cliente.")
    else:
        dados["placa"] = do_modelo if do_modelo in placas else placas[0]
        avisos.append(f"Há mais de uma placa na mensagem: {', '.join(placas)}.")
    veiculo = _simples(dados["veiculo"])
    if not veiculo or veiculo not in _simples(mensagem):
        avisos.append("Confira o veículo: ele não aparece assim na mensagem.")
    return dados, avisos
