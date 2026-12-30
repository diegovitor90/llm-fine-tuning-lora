# Ajuste fino de LLM com LoRA e QLoRA

[English](README.en.md) · **Português**

Ajusta um modelo aberto (Qwen2.5 0.5B) para transformar mensagens de clientes de uma oficina, em português ou inglês, em dados estruturados, compara o resultado com o modelo original e publica o modelo numa API.

**Entrada:** `Meu Gol de placa ABC1D23 precisa de atenção: quero ver o freio. é urgente`

**Saída:** `{"servico": "freios", "veiculo": "Gol", "placa": "ABC1D23", "urgencia": "alta"}`

```mermaid
flowchart LR
    G[Gerar dados] --> T[Treinar LoRA ou QLoRA] --> A[Avaliar base x ajustado] --> S[API FastAPI]
```

## Treinar no Google Colab

[Abra o notebook no Colab](https://colab.research.google.com/github/diegovitor90/llm-fine-tuning-lora/blob/main/treino_colab.ipynb), escolha a GPU T4 e clique em **Executar tudo**. Ele instala tudo, treina, compara os modelos e mostra a tabela de resultados. Enquanto o repositório for privado, o Colab pede acesso ao seu GitHub.

## Como rodar no seu computador

Requer Python 3.11 ou mais novo. Para o treino completo, use uma GPU NVIDIA.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-gpu.txt       # só para QLoRA

python -m ajuste.dados                    # gera dados/ (2400 treino, 240 validação, 150 teste por idioma)
python -m ajuste.treinar --qlora          # sem GPU, tire --qlora (bem mais lento)
python -m ajuste.avaliar                  # compara base e ajustado
uvicorn ajuste.servidor:app               # API em http://localhost:8000/docs
```

Para um teste rápido do fluxo, use `python -m ajuste.treinar --passos 5`.

## Resultados

O treino completo ainda não foi executado. O notebook do Colab imprime a tabela pronta para colar aqui.

| Métrica | Significado |
| --- | --- |
| `json_valido` | Saídas com todos os campos e valores permitidos |
| `tudo_certo` | Saídas com os quatro campos corretos |
| `servico`, `veiculo`, `placa`, `urgencia` | Acerto por campo |

A avaliação separa português e inglês. Os campos e valores do JSON são os mesmos nos dois idiomas, para o sistema que recebe os dados não depender da língua do cliente. As mensagens de erro da API seguem o cabeçalho `Accept-Language`.

## LoRA e QLoRA

- **LoRA** congela o modelo e treina só pequenas matrizes adicionais. O resultado é um adaptador de poucos megabytes.
- **QLoRA** faz o mesmo com o modelo base em 4 bits, o que reduz a memória de vídeo necessária.

## Decisões de projeto

- **Teste com frases inéditas:** os modelos de frase do teste não aparecem no treino, para medir generalização e não memória.
- **Perda só na resposta:** o modelo aprende a gerar o JSON, não a repetir a instrução.
- **Saída conferida:** a API devolve erro 502 se o modelo gerar um JSON fora do formato.

## Testes

```bash
pip install -r requirements-dev.txt
pytest
```

Os testes treinam um modelo minúsculo na CPU, de ponta a ponta, sem baixar nada. Eles provam que o código funciona, não que o modelo real fica bom.

O notebook é gerado a partir dos arquivos do projeto. Depois de mudar o código, rode `python gerar_notebook.py`.

## Limitações

- Os dados são sintéticos. Antes de uso real, treine e avalie com mensagens verdadeiras e anonimizadas.
- Os carros e os serviços do teste também aparecem no treino. Só as frases são novas.
- A API não tem autenticação. Coloque-a atrás de um serviço que tenha.
