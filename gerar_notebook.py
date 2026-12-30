"""Gera treino_colab.ipynb com o código atual do projeto: python gerar_notebook.py"""

import json
from pathlib import Path

RAIZ = Path(__file__).parent
DESTINO = RAIZ / "treino_colab.ipynb"
MODULOS = ("dados", "inferencia", "treinar", "avaliar")
# O Colab já traz o torch certo para a GPU dele. FastAPI e uvicorn só servem à API.
FORA_DO_COLAB = ("torch", "fastapi", "uvicorn")


def pacotes() -> list[str]:
    linhas = []
    for nome in ("requirements.txt", "requirements-gpu.txt"):
        linhas += (RAIZ / nome).read_text(encoding="utf-8").split()
    return [linha for linha in linhas if linha.split("~=")[0] not in FORA_DO_COLAB]


def montar() -> dict:
    celulas = []

    def texto(conteudo: str) -> None:
        celulas.append(("markdown", conteudo))

    def codigo(conteudo: str) -> None:
        celulas.append(("code", conteudo))

    texto("""# Ajuste fino com QLoRA no Colab

Treina o Qwen2.5 0.5B para transformar mensagens de clientes de uma oficina, em português ou inglês, em JSON. Depois compara o modelo original com o ajustado.

*Fine-tunes Qwen2.5 0.5B to turn repair shop messages, in Portuguese or English, into JSON, then compares the original and tuned models.*

**Como usar**

1. No menu **Ambiente de execução > Alterar o tipo de ambiente de execução**, escolha **GPU T4** e salve.
2. No mesmo menu, clique em **Executar tudo**.
3. Mantenha a aba aberta até o fim. A tabela de resultados aparece no passo 5.

Não precisa de chave nem de conta em outro serviço.""")

    texto("## 1. Conferir a GPU e instalar as bibliotecas")
    codigo("""import torch

if not torch.cuda.is_available():
    raise SystemExit("Sem GPU. Escolha GPU T4 em 'Alterar o tipo de ambiente de execução'.")
print("GPU:", torch.cuda.get_device_name(0))""")
    lista = " ".join(f'"{p}"' for p in pacotes())
    codigo(f"%pip install -q {lista}")

    texto("""## 2. Código do projeto

Estas células gravam os mesmos arquivos do repositório. Não é preciso mudar nada.""")
    codigo(
        'from pathlib import Path\n\nPath("ajuste").mkdir(exist_ok=True)\nPath("ajuste/__init__.py").touch()'
    )
    for modulo in MODULOS:
        conteudo = (RAIZ / "ajuste" / f"{modulo}.py").read_text(encoding="utf-8")
        codigo(f"%%writefile ajuste/{modulo}.py\n{conteudo}")

    texto("## 3. Gerar os dados")
    codigo("""!python -m ajuste.dados
assert _exit_code == 0, "A geração dos dados falhou."

import json

for idioma in ("pt", "en"):
    exemplo = json.loads(open(f"dados/teste_{idioma}.jsonl", encoding="utf-8").readline())
    print("\\nMensagem:", exemplo["prompt"][-1]["content"])
    print("Esperado:", exemplo["completion"][0]["content"])""")

    texto("""## 4. Treinar

O valor `loss` deve cair ao longo do treino. O `eval_loss`, medido no fim de cada época, também.""")
    codigo(
        """!python -m ajuste.treinar --qlora
assert _exit_code == 0, "O treino falhou. Veja a mensagem acima." """.rstrip()
    )

    texto("""## 5. Comparar o modelo original com o ajustado

As frases do teste não aparecem no treino.""")
    codigo("""!python -m ajuste.avaliar
assert _exit_code == 0, "A avaliação falhou. Veja a mensagem acima."

from IPython.display import Markdown, display

resultado = json.load(open("saida/avaliacao.json"))
linhas = [
    "| Métrica | Original (pt) | Ajustado (pt) | Original (en) | Ajustado (en) |",
    "| --- | --- | --- | --- | --- |",
]
for metrica in resultado["pt"]["base"]:
    valores = [resultado[i][m][metrica] for i in ("pt", "en") for m in ("base", "ajustado")]
    linhas.append(f"| `{metrica}` | " + " | ".join(f"{v:.1%}" for v in valores) + " |")
tabela = "\\n".join(linhas)
display(Markdown(tabela))
print("Copie daqui para o README:\\n")
print(tabela)""")

    texto("## 6. Testar com a sua mensagem\n\nMude os textos e execute a célula de novo.")
    codigo("""from ajuste.inferencia import Extrator
from ajuste.treinar import MODELO_PADRAO

if "extrator" not in globals():
    extrator = Extrator(MODELO_PADRAO, "saida/adaptador")

mensagens = [
    "Oi, meu Onix tá sem ar gelado, placa QRS2B34, dá pra ver hoje?",
    "Hello, my Civic needs new brake pads. No rush. Plate ABC1D23",
]
for mensagem, resposta in zip(mensagens, extrator.gerar(mensagens)):
    print(mensagem, "\\n  →", resposta, "\\n")""")

    texto("""## 7. Baixar o adaptador e os resultados

O Colab apaga os arquivos quando a sessão termina.""")
    codigo("""import shutil

Path("entrega").mkdir(exist_ok=True)
shutil.copytree("saida/adaptador", "entrega/adaptador", dirs_exist_ok=True)
shutil.copy("saida/avaliacao.json", "entrega/")
arquivo = shutil.make_archive("resultado-fine-tuning", "zip", "entrega")
try:
    from google.colab import files

    files.download(arquivo)
except ImportError:
    print("Arquivo salvo em", arquivo)""")

    return {
        "cells": [
            {
                "id": f"celula-{n}",
                "cell_type": tipo,
                "metadata": {},
                "source": conteudo.splitlines(keepends=True),
                **({"execution_count": None, "outputs": []} if tipo == "code" else {}),
            }
            for n, (tipo, conteudo) in enumerate(celulas)
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def serializar() -> str:
    return json.dumps(montar(), ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    DESTINO.write_text(serializar(), encoding="utf-8")
    print(f"{DESTINO.name} atualizado")
