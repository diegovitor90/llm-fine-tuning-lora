"""Gera dados sintéticos em português e inglês: mensagem de cliente de oficina -> JSON.

Os modelos de frase do teste nunca aparecem no treino. Assim, a avaliação mede se o
modelo generaliza, e não se decorou as frases.
"""

import argparse
import json
import random
import string
from pathlib import Path

IDIOMAS = ("pt", "en")
SERVICOS = {
    "pt": {
        "troca_oleo": ["trocar o óleo", "fazer a troca de óleo", "trocar óleo e filtro"],
        "freios": ["ver o freio", "trocar as pastilhas de freio", "revisar os freios"],
        "suspensao": ["arrumar a suspensão", "trocar os amortecedores", "ver a suspensão"],
        "ar_condicionado": ["consertar o ar-condicionado", "recarregar o gás do ar"],
        "eletrica": ["ver a parte elétrica", "trocar a bateria", "arrumar o alternador"],
        "revisao": ["fazer a revisão", "fazer uma revisão geral", "revisar para viagem"],
    },
    "en": {
        "troca_oleo": ["change the oil", "get an oil change", "replace the oil and filter"],
        "freios": ["check the brakes", "replace the brake pads", "fix the brakes"],
        "suspensao": ["fix the suspension", "replace the shock absorbers"],
        "ar_condicionado": ["fix the air conditioning", "recharge the AC gas"],
        "eletrica": ["check the electrical system", "replace the battery", "fix the alternator"],
        "revisao": ["do a full service", "get a general checkup", "check it before a trip"],
    },
}
VEICULOS = [
    "Gol", "Onix", "HB20", "Corolla", "Civic", "Strada", "Palio", "Uno", "Fiesta", "Ka",
    "Hilux", "Saveiro", "Argo", "Mobi", "Kwid", "Sandero", "Renegade", "Compass", "Fox", "Polo",
]  # fmt: skip
URGENCIAS = {
    "pt": {
        "alta": ["é urgente", "preciso para hoje", "não posso ficar sem o carro"],
        "normal": ["pode ser esta semana", "quando tiver vaga", "sem pressa", ""],
    },
    "en": {
        "alta": ["it's urgent", "I need it today", "I can't be without the car"],
        "normal": ["any day this week works", "whenever you have a slot", "no rush", ""],
    },
}
SEM_PLACA = {"pt": "não lembro", "en": "I don't remember"}
FRASES_TREINO = {
    "pt": [
        "Oi, quero {servico} do meu {veiculo}, placa {placa}. {urgencia}",
        "Bom dia! Preciso {servico}. É um {veiculo} {placa}. {urgencia}",
        "{urgencia} Dá para {servico} no {veiculo}? A placa é {placa}",
        "Tenho um {veiculo} ({placa}) e gostaria de {servico}. {urgencia}",
        "Quanto custa {servico} num {veiculo}? Placa {placa}. {urgencia}",
        "Meu {veiculo} de placa {placa} precisa de atenção: quero {servico}. {urgencia}",
        "Vocês conseguem {servico}? {urgencia} Carro: {veiculo}, {placa}",
        "Boa tarde, queria agendar para {servico}, {veiculo} placa {placa}. {urgencia}",
    ],
    "en": [
        "Hi, I want to {servico} on my {veiculo}, plate {placa}. {urgencia}",
        "Good morning! I need to {servico}. It's a {veiculo} {placa}. {urgencia}",
        "{urgencia} Can you {servico} on the {veiculo}? The plate is {placa}",
        "I have a {veiculo} ({placa}) and would like to {servico}. {urgencia}",
        "How much is it to {servico} on a {veiculo}? Plate {placa}. {urgencia}",
        "My {veiculo}, plate {placa}, needs attention: I want to {servico}. {urgencia}",
        "Could you {servico}? {urgencia} Car: {veiculo}, {placa}",
        "Good afternoon, I'd like a slot to {servico}, {veiculo} plate {placa}. {urgencia}",
    ],
}
FRASES_TESTE = {
    "pt": [
        "E aí, beleza? O {veiculo} tá pedindo pra {servico}. {urgencia} Anota a placa: {placa}",
        "{placa}, {veiculo}. Marca pra mim: {servico}. {urgencia}",
        "Minha esposa pediu pra levar o {veiculo} dela aí pra {servico}, placa {placa}. {urgencia}",
    ],
    "en": [
        "Hey there! The {veiculo} is due, gotta {servico}. {urgencia} Here's the plate: {placa}",
        "{placa}, {veiculo}. Put me down for this: {servico}. {urgencia}",
        "My wife asked me to bring her {veiculo} in to {servico}, plate {placa}. {urgencia}",
    ],
}
CAMPOS = ("servico", "veiculo", "placa", "urgencia")
INSTRUCAO = (
    "Extraia os dados da mensagem, escrita em português ou inglês. "
    "Responda só com um JSON com os campos "
    "servico, veiculo, placa e urgencia. "
    f"Valores de servico: {', '.join(SERVICOS['pt'])}. "
    "Valores de urgencia: alta, normal. Use null quando não houver placa."
)


def _placa(sorteio: random.Random) -> str:
    letras = "".join(sorteio.choices(string.ascii_uppercase, k=3))
    return f"{letras}{sorteio.randint(0, 9)}{sorteio.choice('ABCDEFGHIJ')}{sorteio.randint(10, 99)}"


def montar_prompt(mensagem: str) -> list[dict]:
    return [{"role": "system", "content": INSTRUCAO}, {"role": "user", "content": mensagem}]


def gerar_exemplo(sorteio: random.Random, frases: dict[str, list[str]], idioma: str) -> dict:
    servico = sorteio.choice(list(SERVICOS[idioma]))
    urgencia = sorteio.choice(list(URGENCIAS[idioma]))
    veiculo = sorteio.choice(VEICULOS)
    placa = _placa(sorteio) if sorteio.random() > 0.15 else None
    mensagem = sorteio.choice(frases[idioma]).format(
        servico=sorteio.choice(SERVICOS[idioma][servico]),
        veiculo=veiculo,
        placa=placa or SEM_PLACA[idioma],
        urgencia=sorteio.choice(URGENCIAS[idioma][urgencia]),
    )
    esperado = {"servico": servico, "veiculo": veiculo, "placa": placa, "urgencia": urgencia}
    return {
        "prompt": montar_prompt(" ".join(mensagem.split())),
        "completion": [{"role": "assistant", "content": json.dumps(esperado, ensure_ascii=False)}],
    }


def gerar(
    quantidade: int,
    frases: dict[str, list[str]],
    semente: int,
    idiomas: tuple[str, ...] = IDIOMAS,
) -> list[dict]:
    """Gera exemplos sem mensagens repetidas, alternando os idiomas."""
    sorteio, vistos, exemplos = random.Random(semente), set(), []
    while len(exemplos) < quantidade:
        exemplo = gerar_exemplo(sorteio, frases, idiomas[len(exemplos) % len(idiomas)])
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
    analisador.add_argument("--treino", type=int, default=2400)
    analisador.add_argument("--teste", type=int, default=150)
    args = analisador.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    partes = {
        "treino": gerar(args.treino, FRASES_TREINO, 1),
        "validacao": gerar(max(args.treino // 10, 1), FRASES_TREINO, 2),
        # Um arquivo por idioma, para medir cada um em separado.
        "teste_pt": gerar(args.teste, FRASES_TESTE, 3, ("pt",)),
        "teste_en": gerar(args.teste, FRASES_TESTE, 4, ("en",)),
    }
    for nome, exemplos in partes.items():
        with open(args.saida / f"{nome}.jsonl", "w", encoding="utf-8") as arquivo:
            arquivo.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in exemplos)
        print(f"{nome}: {len(exemplos)}")


if __name__ == "__main__":
    main()
