"""Página de demonstração: python -m ajuste.tela --link"""

import argparse
import os
from pathlib import Path

from .conferencia import conferir
from .inferencia import Extrator, interpretar, valido
from .treinar import MODELO_PADRAO

NOMES_SERVICO = {
    "troca_oleo": "Troca de óleo",
    "freios": "Freios",
    "suspensao": "Suspensão",
    "ar_condicionado": "Ar-condicionado",
    "eletrica": "Parte elétrica",
    "revisao": "Revisão",
}
NOMES_URGENCIA = {"alta": "Alta", "normal": "Normal"}
LIMITE = 1000
EXEMPLOS = [
    "Oi, preciso ver o freio do meu Gol, placa ABC1D23. É urgente.",
    "Bom dia! Quanto fica a troca de óleo do Onix? Placa QRS2B34, sem pressa.",
    "Meu HB20 tá sem ar gelado, consegue olhar essa semana?",
]


def organizar(mensagem: str, extrator) -> tuple[str, str, str, str, str]:
    """Devolve serviço, veículo, placa, urgência e o aviso para a equipe."""
    mensagem = (mensagem or "").strip()
    if len(mensagem) < 3:
        return "", "", "", "", "Escreva ou cole a mensagem do cliente."
    if len(mensagem) > LIMITE:
        return "", "", "", "", f"A mensagem passa de {LIMITE} caracteres. Cole um pedido por vez."
    dados = interpretar(extrator.gerar([mensagem])[0])
    if not valido(dados):
        return "", "", "", "", "Não consegui entender esta mensagem. Preencha à mão."
    dados, avisos = conferir(mensagem, dados)
    return (
        NOMES_SERVICO[dados["servico"]],
        dados["veiculo"],
        dados["placa"] or "",
        NOMES_URGENCIA[dados["urgencia"]],
        " ".join(avisos) or "Confira os campos antes de usar.",
    )


def criar_tela(extrator):
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    with gr.Blocks(title="Pedidos da oficina") as tela:
        gr.Markdown(
            "# Pedidos da oficina\n"
            "Cole a mensagem do cliente e veja o pedido organizado. "
            "Nesta demonstração, use só mensagens inventadas."
        )
        mensagem = gr.Textbox(label="Mensagem do cliente", lines=4, max_length=LIMITE)
        botao = gr.Button("Organizar pedido", variant="primary")
        aviso = gr.Markdown()
        with gr.Row():
            servico = gr.Dropdown(
                ["", *NOMES_SERVICO.values()], label="Serviço", value="", interactive=True
            )
            urgencia = gr.Dropdown(
                ["", *NOMES_URGENCIA.values()], label="Urgência", value="", interactive=True
            )
        with gr.Row():
            veiculo = gr.Textbox(label="Veículo", interactive=True)
            placa = gr.Textbox(label="Placa", interactive=True)
        gr.Examples(EXEMPLOS, inputs=mensagem, label="Experimente com um destes")
        botao.click(
            lambda texto: organizar(texto, extrator),
            inputs=mensagem,
            outputs=[servico, veiculo, placa, urgencia, aviso],
            concurrency_limit=1,
        )
    return tela


def main() -> None:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("--modelo", default=MODELO_PADRAO)
    analisador.add_argument("--adaptador", type=Path, default=Path("saida/adaptador"))
    analisador.add_argument("--link", action="store_true", help="cria um link público temporário")
    args = analisador.parse_args()
    if not (args.adaptador / "adapter_config.json").exists():
        raise SystemExit(f"Modelo treinado não encontrado em {args.adaptador}.")
    criar_tela(Extrator(args.modelo, args.adaptador)).launch(share=args.link, footer_links=[])


if __name__ == "__main__":
    main()
