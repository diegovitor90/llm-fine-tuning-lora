"""Ajuste fino com LoRA ou QLoRA: python -m ajuste.treinar --qlora"""

import argparse
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from .dados import ler

MODELO_PADRAO = "Qwen/Qwen2.5-0.5B-Instruct"


def tipo_numerico() -> torch.dtype:
    if torch.cuda.is_available():
        # Placas como a T4 só emulam bfloat16, então usam float16.
        nativo = torch.cuda.is_bf16_supported(including_emulation=False)
        return torch.bfloat16 if nativo else torch.float16
    return torch.float32


def carregar_modelo(nome: str, qlora: bool):
    if not qlora:
        # Pesos em float32: com fp16, os adaptadores precisam de precisão cheia.
        return AutoModelForCausalLM.from_pretrained(nome, dtype=torch.float32)
    if not torch.cuda.is_available():
        raise SystemExit("QLoRA precisa de GPU NVIDIA. Sem GPU, rode sem --qlora.")
    quantizacao = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=tipo_numerico(),
    )
    return AutoModelForCausalLM.from_pretrained(
        nome, quantization_config=quantizacao, dtype=tipo_numerico(), device_map={"": 0}
    )


def treinar(args: argparse.Namespace):
    tokenizador = AutoTokenizer.from_pretrained(args.modelo)
    if tokenizador.pad_token is None:
        tokenizador.pad_token = tokenizador.eos_token
    tipo = tipo_numerico()
    config = SFTConfig(
        output_dir=str(args.saida / "checkpoints"),
        num_train_epochs=args.epocas,
        max_steps=args.passos,
        per_device_train_batch_size=args.lote,
        per_device_eval_batch_size=args.lote,
        gradient_accumulation_steps=args.acumular,
        learning_rate=args.taxa,
        lr_scheduler_type="cosine",
        max_length=512,
        bf16=tipo == torch.bfloat16,
        fp16=tipo == torch.float16,
        use_cpu=not torch.cuda.is_available(),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=42,
    )
    treinador = SFTTrainer(
        model=carregar_modelo(args.modelo, args.qlora),
        args=config,
        train_dataset=Dataset.from_list(ler(args.dados / "treino.jsonl")),
        eval_dataset=Dataset.from_list(ler(args.dados / "validacao.jsonl")),
        processing_class=tokenizador,
        peft_config=LoraConfig(
            r=args.posto,
            lora_alpha=args.posto * 2,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    treinador.model.print_trainable_parameters()
    treinador.train()
    destino = args.saida / "adaptador"
    treinador.save_model(str(destino))
    tokenizador.save_pretrained(str(destino))
    print(f"Adaptador salvo em {destino}")
    return treinador


def criar_analisador() -> argparse.ArgumentParser:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("--modelo", default=MODELO_PADRAO)
    analisador.add_argument("--dados", type=Path, default=Path("dados"))
    analisador.add_argument("--saida", type=Path, default=Path("saida"))
    analisador.add_argument("--qlora", action="store_true", help="modelo base em 4 bits (GPU)")
    analisador.add_argument("--epocas", type=float, default=3)
    analisador.add_argument("--passos", type=int, default=-1, help="limita o treino (teste rápido)")
    analisador.add_argument("--lote", type=int, default=8)
    analisador.add_argument("--acumular", type=int, default=2)
    analisador.add_argument("--taxa", type=float, default=2e-4)
    analisador.add_argument("--posto", type=int, default=16, help="posto (r) do LoRA")
    return analisador


if __name__ == "__main__":
    treinar(criar_analisador().parse_args())
