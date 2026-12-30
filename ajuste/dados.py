"""Gera um conjunto de dados sintético: mensagem de cliente de oficina -> JSON.

Os modelos de frase do teste nunca aparecem no treino. Assim, a avaliação mede se o
modelo generaliza, e não se decorou as frases.
"""

import argparse
import json
import random
import string
from pathlib import Path

SERVICOS = {
    "troca_oleo": ["trocar o óleo", "fazer a troca de óleo", "trocar óleo e filtro"],
    "freios": ["ver o freio", "trocar as pastilhas de freio", "revisar os freios"],
    "suspensao": ["arrumar a suspensão", "trocar os amortecedores", "ver a suspensão"],
    "ar_condicionado": ["consertar o ar-condicionado", "recarregar o gás do ar"],
    "eletrica": ["ver a parte elétrica", "trocar a bateria", "arrumar o alternador"],
    "revisao": ["fazer a revisão", "fazer uma revisão geral", "revisar para viagem"],
}
VEICULOS = [
    "Gol", "Onix", "HB20", "Corolla", "Civic", "Strada", "Palio", "Uno", "Fiesta", "Ka",
    "Hilux", "Saveiro", "Argo", "Mobi", "Kwid", "Sandero", "Renegade", "Compass", "Fox", "Polo",
]  # fmt: skip
URGENCIAS = {
    "alta": ["é urgente", "preciso para hoje", "não posso ficar sem o carro"],
    "normal": ["pode ser esta semana", "quando tiver vaga", "sem pressa", ""],
}
FRASES_TREINO = [
    "Oi, quero {servico} do meu {veiculo}, placa {placa}. {urgencia}",
    "Bom dia! Preciso {servico}. É um {veiculo} {placa}. {urgencia}",
    "{urgencia} Dá para {servico} no {veiculo}? A placa é {placa}",
    "Tenho um {veiculo} ({placa}) e gostaria de {servico}. {urgencia}",
    "Quanto custa {servico} num {veiculo}? Placa {placa}. {urgencia}",
    "Meu {veiculo} de placa {placa} precisa de atenção: quero {servico}. {urgencia}",
    "Vocês conseguem {servico}? {urgencia} Carro: {veiculo}, {placa}",
    "Boa tarde, queria agendar para {servico}, {veiculo} placa {placa}. {urgencia}",
]
FRASES_TESTE = [
    "E aí, beleza? O {veiculo} aqui tá pedindo pra {servico}. {urgencia} Anota a placa: {placa}",
    "{placa}, {veiculo}. Marca pra mim: {servico}. {urgencia}",
    "Minha esposa pediu pra levar o {veiculo} dela aí pra {servico}, placa {placa}. {urgencia}",
]
CAMPOS = ("servico", "veiculo", "placa", "urgencia")
INSTRUCAO = (
    "Extraia os dados da mensagem e responda só com um JSON com os campos "
    "servico, veiculo, placa e urgencia. "
    f"Valores de servico: {', '.join(SERVICOS)}. "
    "Valores de urgencia: alta, normal. Use null quando não houver placa."
)


def _placa(sorteio: random.Random) -> str:
    letras = "".join(sorteio.choices(string.ascii_uppercase, k=3))
    return f"{letras}{sorteio.randint(0, 9)}{sorteio.choice('ABCDEFGHIJ')}{sorteio.randint(10, 99)}"


def montar_prompt(mensagem: str) -> list[dict]:
    return [{"role": "system", "content": INSTRUCAO}, {"role": "user", "content": mensagem}]


def gerar_exemplo(sorteio: random.Random, frases: list[str]) -> dict:
    servico = sorteio.choice(list(SERVICOS))
    urgencia = sorteio.choice(list(URGENCIAS))
    veiculo = sorteio.choice(VEICULOS)
    placa = _placa(sorteio) if sorteio.random() > 0.15 else None
    mensagem = sorteio.choice(frases).format(
        servico=sorteio.choice(SERVICOS[servico]),
        veiculo=veiculo,
        placa=placa or "não lembro",
        urgencia=sorteio.choice(URGENCIAS[urgencia]),
    )
    esperado = {"servico": servico, "veiculo": veiculo, "placa": placa, "urgencia": urgencia}
    return {
        "prompt": montar_prompt(" ".join(mensagem.split())),
        "completion": [{"role": "assistant", "content": json.dumps(esperado, ensure_ascii=False)}],
    }


def gerar(quantidade: int, frases: list[str], semente: int) -> list[dict]:
    """Gera exemplos sem mensagens repetidas."""
    sorteio, vistos, exemplos = random.Random(semente), set(), []
    while len(exemplos) < quantidade:
        exemplo = gerar_exemplo(sorteio, frases)
        mensagem = exemplo["prompt"][-1]["content"]
        if mensagem not in vistos:
            vistos.add(mensagem)
            exemplos.append(exemplo)
    return exemplos


def ler(caminho: Path) -> list[dict]:
    with open(caminho, encoding="utf-8") as arquivo:
        return [json.loads(linha) for linha in arquivo if linha.strip()]


def main() -> None:
    analisador = argparse.ArgumentParser()
    analisador.add_argument("--saida", type=Path, default=Path("dados"))
    analisador.add_argument("--treino", type=int, default=1200)
    analisador.add_argument("--teste", type=int, default=150)
    args = analisador.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    partes = {
        "treino": gerar(args.treino, FRASES_TREINO, 1),
        "validacao": gerar(max(args.treino // 10, 1), FRASES_TREINO, 2),
        "teste": gerar(args.teste, FRASES_TESTE, 3),
    }
    for nome, exemplos in partes.items():
        with open(args.saida / f"{nome}.jsonl", "w", encoding="utf-8") as arquivo:
            arquivo.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in exemplos)
        print(f"{nome}: {len(exemplos)} exemplos")


if __name__ == "__main__":
    main()
