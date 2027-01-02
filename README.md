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

O modelo ajustado acertou os quatro campos em 93,3% das mensagens em português e 96,7% em inglês. O original acertou 19,3% e 10,7%.

| Métrica | Original (pt) | Ajustado (pt) | Original (en) | Ajustado (en) |
| --- | --- | --- | --- | --- |
| JSON válido | 88,7% | 100,0% | 78,7% | 100,0% |
| **Tudo certo** | 19,3% | 93,3% | 10,7% | 96,7% |
| Serviço | 58,0% | 100,0% | 30,0% | 100,0% |
| Veículo | 70,0% | 94,0% | 82,7% | 99,3% |
| Placa | 70,0% | 93,3% | 79,3% | 96,7% |
| Urgência | 48,0% | 100,0% | 51,3% | 100,0% |

"Tudo certo" conta só as mensagens com os quatro campos corretos. "JSON válido" exige todos os campos e valores permitidos.

**Como foi medido:** QLoRA com 3 épocas (450 passos) numa GPU T4 do Google Colab. O teste tem 150 mensagens por idioma, com frases que não aparecem no treino. Os números estão em [`resultados/avaliacao.json`](resultados/avaliacao.json).

**O que ainda erra:** a placa. As 10 mensagens com erro em português e as 5 em inglês têm a placa errada, e todos os erros de veículo estão entre elas. Serviço e urgência não tiveram erros.

**Como ler estes números:** os dados são sintéticos, então o acerto com mensagens reais deve ser menor. Foi um único treino. O modelo original recebeu a mesma instrução, mas nenhum exemplo, e poderia ir melhor com alguns no prompt.

A avaliação separa português e inglês. Os campos e valores do JSON são os mesmos nos dois idiomas, para o sistema que recebe os dados não depender da língua do cliente. As mensagens de erro da API seguem o cabeçalho `Accept-Language`.

## Demonstração no celular

[Abra o notebook da demonstração](https://colab.research.google.com/github/diegovitor90/llm-fine-tuning-lora/blob/main/demo_colab.ipynb), clique em **Executar tudo** e envie o `resultado-fine-tuning.zip` gerado no treino. Ele cria um link temporário com uma página em que você cola a mensagem e vê o pedido organizado.

No computador: `pip install -r requirements-demo.txt` e `python -m ajuste.tela`.

Na página, o código confere a placa com a mensagem original, porque é o campo em que o modelo mais erra. Os resultados acima medem só o modelo, sem essa conferência.

## LoRA e QLoRA

- **LoRA** congela o modelo e treina só pequenas matrizes adicionais. O adaptador deste projeto tem 35 MB; o modelo base tem quase 1 GB.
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

## Segurança

**Protegido**

- **Dados de treino:** são gerados pelo próprio projeto, sem mensagens de pessoas reais e sem fontes externas.
- **Saída conferida:** a API só aceita respostas com os quatro campos e valores previstos.
- **Bibliotecas:** toda semana o GitHub procura falhas conhecidas e abre uma issue se achar alguma.

**Risco que continua**

- **Sem login na API:** coloque-a atrás de um serviço com autenticação e limite de uso.
- **Página de demonstração:** o link é público e passa pelos servidores do Gradio. Use só mensagens inventadas.
- **Campos livres:** veículo e placa são texto copiado da mensagem. Trate-os como dados não confiáveis ao gravar num banco ou mostrar numa página.
- **Dados reais:** o modelo pode memorizar o que vê no treino. Remova nomes, telefones e placas verdadeiras antes de treinar.

## Limitações

- Os dados são sintéticos. Antes de uso real, treine e avalie com mensagens verdadeiras e anonimizadas.
- Os carros e os serviços do teste também aparecem no treino. Só as frases são novas.
- A API não tem autenticação. Coloque-a atrás de um serviço que tenha.

## Licença

[MIT](LICENSE): você pode usar, modificar e distribuir o código, desde que mantenha o aviso de autoria.
