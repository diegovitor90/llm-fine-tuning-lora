"""Carrega o modelo, com ou sem adaptador, e extrai os dados de uma mensagem."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .dados import CAMPOS, SERVICOS, URGENCIAS, montar_prompt


def interpretar(texto: str) -> dict | None:
    """Lê o primeiro objeto JSON do texto. Devolve None se for inválido."""
    inicio = texto.find("{")
    if inicio == -1:
        return None
    try:
        dados, _ = json.JSONDecoder().raw_decode(texto[inicio:])
    except json.JSONDecodeError:
        return None
    return dados if isinstance(dados, dict) else None


def valido(dados: dict | None) -> bool:
    return (
        dados is not None
        and set(dados) == set(CAMPOS)
        and isinstance(dados["servico"], str)
        and dados["servico"] in SERVICOS["pt"]
        and isinstance(dados["urgencia"], str)
        and dados["urgencia"] in URGENCIAS["pt"]
        and isinstance(dados["veiculo"], str)
        and (dados["placa"] is None or isinstance(dados["placa"], str))
    )


class Extrator:
    def __init__(self, modelo: str, adaptador: Path | None = None):
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizador = AutoTokenizer.from_pretrained(modelo, padding_side="left")
        if self.tokenizador.pad_token is None:
            self.tokenizador.pad_token = self.tokenizador.eos_token
        # Sem bfloat16 nativo, usa precisão cheia: float16 pode estourar em alguns modelos.
        nativo = self.dispositivo == "cuda" and torch.cuda.is_bf16_supported(
            including_emulation=False
        )
        tipo = torch.bfloat16 if nativo else torch.float32
        self.modelo = AutoModelForCausalLM.from_pretrained(modelo, dtype=tipo)
        if adaptador:
            from peft import PeftModel

            self.modelo = PeftModel.from_pretrained(self.modelo, str(adaptador))
            # Funde o LoRA nos pesos: a inferência fica tão rápida quanto a do modelo base.
            self.modelo = self.modelo.merge_and_unload()
        self.modelo.to(self.dispositivo).eval()

    @torch.inference_mode()
    def gerar(self, mensagens: list[str], limite: int = 96) -> list[str]:
        textos = [
            self.tokenizador.apply_chat_template(
                montar_prompt(m), tokenize=False, add_generation_prompt=True
            )
            for m in mensagens
        ]
        entrada = self.tokenizador(
            textos, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.dispositivo)
        saida = self.modelo.generate(
            input_ids=entrada["input_ids"],
            attention_mask=entrada["attention_mask"],
            max_new_tokens=limite,
            do_sample=False,
            pad_token_id=self.tokenizador.pad_token_id,
        )
        novos = saida[:, entrada["input_ids"].shape[1] :]
        return self.tokenizador.batch_decode(novos, skip_special_tokens=True)
