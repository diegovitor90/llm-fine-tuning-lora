"""Testes da conferência e da página, sem baixar o modelo."""

import json

import pytest

from ajuste.conferencia import achar_placas, conferir
from ajuste.dados import SERVICOS, URGENCIAS
from ajuste.tela import NOMES_SERVICO, NOMES_URGENCIA, organizar

DADOS = {"servico": "freios", "veiculo": "Gol", "placa": "ABC1D23", "urgencia": "alta"}


class Falso:
    def __init__(self, saida):
        self.saida = saida

    def gerar(self, mensagens):
        return [self.saida]


@pytest.mark.parametrize(
    ("mensagem", "placas"),
    [
        ("Gol placa ABC1D23.", ["ABC1D23"]),
        ("gol abc-1234", ["ABC1234"]),
        ("placa: abc 1d23", ["ABC1D23"]),
        ("ABC1D23, repito, abc1d23", ["ABC1D23"]),
        ("ABC1D23 e XYZ9876", ["ABC1D23", "XYZ9876"]),
        ("consigo pagar por 1500 reais", []),
        ("meu Gol 2015 e um gol-2015", []),
        ("liga no 98999991234", []),
        ("não lembro a placa", []),
    ],
)
def test_acha_placas(mensagem, placas):
    assert achar_placas(mensagem) == placas


def test_corrige_placa_errada_do_modelo():
    dados, avisos = conferir("freio do Gol, placa ABC1D28", DADOS)
    assert dados["placa"] == "ABC1D28" and avisos == []
    assert DADOS["placa"] == "ABC1D23"  # não altera a entrada


def test_remove_placa_inventada():
    dados, avisos = conferir("freio do Gol", DADOS)
    assert dados["placa"] is None and "Peça ao cliente" in avisos[0]


def test_avisa_quando_ha_duvida():
    dados, avisos = conferir("troquei o Uno XYZ9876 pelo ABC1D23", DADOS)
    assert dados["placa"] == "ABC1D23"
    assert "mais de uma placa" in avisos[0] and "Confira o veículo" in avisos[1]


def test_veiculo_ignora_acento_e_maiuscula():
    assert conferir("hb-20 ABC1D23", {**DADOS, "veiculo": "HB20"})[1] == []


def test_nomes_cobrem_todos_os_valores():
    assert NOMES_SERVICO.keys() == SERVICOS["pt"].keys()
    assert NOMES_URGENCIA.keys() == URGENCIAS["pt"].keys()


def test_organizar():
    saida = organizar("Freio do Gol, placa ABC1D23, urgente", Falso(json.dumps(DADOS)))
    assert saida == ("Freios", "Gol", "ABC1D23", "Alta", "Confira os campos antes de usar.")


@pytest.mark.parametrize(
    ("mensagem", "trecho"),
    [("", "Escreva"), (None, "Escreva"), ("x" * 1001, "1000"), ("oi, tudo bem?", "à mão")],
)
def test_organizar_sem_resultado(mensagem, trecho):
    saida = organizar(mensagem, Falso("nada"))
    assert saida[:4] == ("", "", "", "") and trecho in saida[4]
