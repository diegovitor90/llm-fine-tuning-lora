"""Testes sem GPU e sem download: o treino roda de verdade num modelo minúsculo."""

import json

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config

from ajuste.avaliar import avaliar, medir
from ajuste.avaliar import main as comparar
from ajuste.dados import FRASES_TESTE, FRASES_TREINO, IDIOMAS, SERVICOS, URGENCIAS, gerar
from ajuste.inferencia import Extrator, interpretar, valido
from ajuste.servidor import criar_app
from ajuste.treinar import criar_analisador, treinar
from gerar_notebook import DESTINO, serializar

CERTO = {"servico": "freios", "veiculo": "Gol", "placa": None, "urgencia": "alta"}
MODELO_DE_CONVERSA = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(scope="module")
def ambiente(tmp_path_factory):
    """Cria um Qwen2 aleatório minúsculo, com tokenizador próprio, e um conjunto pequeno."""
    raiz = tmp_path_factory.mktemp("ajuste")
    exemplos = gerar(24, FRASES_TREINO, 1)
    for nome in ("treino", "validacao"):
        with open(raiz / f"{nome}.jsonl", "w", encoding="utf-8") as arquivo:
            arquivo.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in exemplos)
    bruto = Tokenizer(models.BPE())
    bruto.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bruto.decoder = decoders.ByteLevel()
    bruto.train_from_iterator(
        [json.dumps(e, ensure_ascii=False) for e in exemplos],
        trainers.BpeTrainer(
            vocab_size=600,
            special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tokenizador = PreTrainedTokenizerFast(
        tokenizer_object=bruto, eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )
    tokenizador.chat_template = MODELO_DE_CONVERSA
    torch.manual_seed(0)
    modelo = AutoModelForCausalLM.from_config(
        Qwen2Config(
            vocab_size=len(tokenizador),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            eos_token_id=tokenizador.eos_token_id,
            pad_token_id=tokenizador.pad_token_id,
            bos_token_id=None,
        )
    )
    modelo.save_pretrained(raiz / "base")
    tokenizador.save_pretrained(raiz / "base")
    return raiz, exemplos


def test_dados_sem_vazamento_e_reproduziveis():
    treino, teste = gerar(300, FRASES_TREINO, 1), gerar(60, FRASES_TESTE, 3)
    assert treino == gerar(300, FRASES_TREINO, 1)
    for idioma in IDIOMAS:
        assert not set(FRASES_TREINO[idioma]) & set(FRASES_TESTE[idioma])
    mensagens = [e["prompt"][-1]["content"] for e in treino + teste]
    assert len(set(mensagens)) == len(mensagens)


def test_gabaritos_sao_validos_e_coerentes():
    for exemplo in gerar(200, FRASES_TREINO, 5):
        dados = json.loads(exemplo["completion"][0]["content"])
        mensagem = exemplo["prompt"][-1]["content"]
        assert valido(dados)
        assert dados["veiculo"] in mensagem
        assert dados["placa"] is None or dados["placa"] in mensagem


@pytest.mark.parametrize("texto", ["", "sem json", "{quebrado", "[1, 2]", '{"servico": 1}'])
def test_saidas_invalidas(texto):
    assert not valido(interpretar(texto))


def test_metricas():
    errado = {**CERTO, "placa": "ABC1D23"}
    saidas = [f"Claro: {json.dumps(CERTO)} fim", json.dumps(errado), "nada"]
    resultado = medir(saidas, [CERTO] * 3)
    assert resultado["tudo_certo"] == 0.333
    assert resultado["json_valido"] == 0.667
    assert resultado["placa"] == 0.333
    assert resultado["servico"] == 0.667


def test_treino_lora_de_ponta_a_ponta(ambiente, monkeypatch, capsys):
    raiz, exemplos = ambiente
    args = criar_analisador().parse_args(
        ["--modelo", str(raiz / "base"), "--dados", str(raiz), "--saida", str(raiz / "saida")]
        + ["--passos", "30", "--lote", "8", "--acumular", "1", "--taxa", "0.01", "--posto", "8"]
    )
    treinador = treinar(args)
    perdas = [r["loss"] for r in treinador.state.log_history if "loss" in r]
    assert perdas[-1] < perdas[0]
    treinaveis = [n for n, p in treinador.model.named_parameters() if p.requires_grad]
    assert treinaveis and all("lora_" in n for n in treinaveis)

    adaptador = raiz / "saida" / "adaptador"
    assert (adaptador / "adapter_model.safetensors").exists()
    base, ajustado = Extrator(str(raiz / "base")), Extrator(str(raiz / "base"), adaptador)
    mensagem = exemplos[0]["prompt"][-1]["content"]
    assert base.gerar([mensagem]) != ajustado.gerar([mensagem])
    assert set(avaliar(ajustado, exemplos[:4], 2)) >= {"json_valido", "tudo_certo"}

    # O comando completo, como o README ensina.
    for idioma in IDIOMAS:
        with open(raiz / f"teste_{idioma}.jsonl", "w", encoding="utf-8") as arquivo:
            arquivo.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in exemplos[:2])
    argumentos = ["--modelo", str(raiz / "base"), "--adaptador", str(adaptador)]
    argumentos += ["--dados", str(raiz), "--resultado", str(raiz / "avaliacao.json")]
    monkeypatch.setattr("sys.argv", ["avaliar", *argumentos])
    comparar()
    assert "| tudo_certo |" in capsys.readouterr().out
    resultado = json.loads((raiz / "avaliacao.json").read_text(encoding="utf-8"))
    assert all({"base", "ajustado"} <= resultado[idioma].keys() for idioma in IDIOMAS)


@pytest.mark.parametrize(("saida", "status"), [(json.dumps(CERTO), 200), ("lixo", 502)])
def test_servidor(saida, status):
    class Falso:
        def gerar(self, mensagens):
            return [saida]

    with TestClient(criar_app(Falso)) as cliente:
        resposta = cliente.post("/extrair", json={"mensagem": "ver o freio do Gol, urgente"})
        assert resposta.status_code == status
        assert cliente.post("/extrair", json={"mensagem": ""}).status_code == 422


def test_idiomas_tem_os_mesmos_rotulos():
    assert SERVICOS["pt"].keys() == SERVICOS["en"].keys()
    assert URGENCIAS["pt"].keys() == URGENCIAS["en"].keys()
    mensagens = [e["prompt"][-1]["content"] for e in gerar(20, FRASES_TESTE, 1, ("en",))]
    assert all("placa" not in m and "plate" in m or "Put me down" in m for m in mensagens)


def test_erro_do_servidor_em_ingles():
    class Falso:
        def gerar(self, mensagens):
            return ["lixo"]

    with TestClient(criar_app(Falso)) as cliente:
        resposta = cliente.post(
            "/extrair", json={"mensagem": "brakes"}, headers={"Accept-Language": "en-US"}
        )
        assert resposta.json()["detail"] == "The model did not return valid JSON."


def test_notebook_tem_o_codigo_atual():
    """Se falhar, rode: python gerar_notebook.py"""
    assert DESTINO.read_text(encoding="utf-8") == serializar()
