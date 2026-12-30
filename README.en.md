# LLM fine-tuning with LoRA and QLoRA

**English** · [Português](README.md)

Fine-tunes an open model (Qwen2.5 0.5B) to turn customer messages to a car repair shop, in Portuguese or English, into structured data. It then compares the result with the original model and serves the tuned model through an API.

**Input:** `My Gol, plate ABC1D23, needs attention: I want to check the brakes. it's urgent`

**Output:** `{"servico": "freios", "veiculo": "Gol", "placa": "ABC1D23", "urgencia": "alta"}`

The JSON fields and values are the same in both languages, so the system receiving the data does not depend on the customer's language.

```mermaid
flowchart LR
    G[Generate data] --> T[Train LoRA or QLoRA] --> A[Evaluate base vs tuned] --> S[FastAPI service]
```

## Train on Google Colab

[Open the notebook in Colab](https://colab.research.google.com/github/diegovitor90/llm-fine-tuning-lora/blob/main/treino_colab.ipynb), choose the T4 GPU and click **Run all**. It installs everything, trains, compares the models and shows the results table. While the repository is private, Colab asks for access to your GitHub.

## Running on your computer

Requires Python 3.11 or later. Use an NVIDIA GPU for the full training run.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-gpu.txt       # QLoRA only

python -m ajuste.dados                    # creates dados/ (2400 training, 240 validation, 150 test per language)
python -m ajuste.treinar --qlora          # without a GPU, drop --qlora (much slower)
python -m ajuste.avaliar                  # compares base and tuned models
uvicorn ajuste.servidor:app               # API at http://localhost:8000/docs
```

For a quick check of the whole flow, use `python -m ajuste.treinar --passos 5`.

## Results

The full training run has not been done yet. The Colab notebook prints a table ready to paste here. Portuguese and English are measured separately.

| Metric | Meaning |
| --- | --- |
| `json_valido` | Outputs with every field and only allowed values |
| `tudo_certo` | Outputs with all four fields correct |
| `servico`, `veiculo`, `placa`, `urgencia` | Accuracy per field: service, vehicle, plate, urgency |

## LoRA and QLoRA

- **LoRA** freezes the model and trains only small additional matrices. The result is an adapter of a few megabytes.
- **QLoRA** does the same with the base model in 4 bits, which reduces the video memory needed.

## Design decisions

- **Unseen test sentences:** the test sentence templates never appear in training, to measure generalization rather than memory.
- **Loss on the answer only:** the model learns to produce the JSON, not to repeat the instruction.
- **Checked output:** the API returns a 502 error if the model produces JSON in the wrong format. Error messages follow the `Accept-Language` header.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests train a tiny model on the CPU, end to end, without downloading anything. They prove the code works, not that the real model performs well.

The notebook is generated from the project files. After changing the code, run `python gerar_notebook.py`.

## Limitations

- The data is synthetic. Before real use, train and evaluate with real, anonymized messages.
- The cars and services in the test set also appear in training. Only the sentences are new.
- The API has no authentication. Put it behind a service that does.
