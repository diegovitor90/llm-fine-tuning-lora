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

The tuned model got all four fields right in 93.3% of the Portuguese messages and 96.7% of the English ones. The original model managed 19.3% and 10.7%.

| Metric | Original (pt) | Tuned (pt) | Original (en) | Tuned (en) |
| --- | --- | --- | --- | --- |
| Valid JSON | 88.7% | 100.0% | 78.7% | 100.0% |
| **All correct** | 19.3% | 93.3% | 10.7% | 96.7% |
| Service | 58.0% | 100.0% | 30.0% | 100.0% |
| Vehicle | 70.0% | 94.0% | 82.7% | 99.3% |
| Plate | 70.0% | 93.3% | 79.3% | 96.7% |
| Urgency | 48.0% | 100.0% | 51.3% | 100.0% |

"All correct" counts only messages with all four fields right. "Valid JSON" requires every field and only allowed values.

**How it was measured:** QLoRA for 3 epochs (450 steps) on a Google Colab T4 GPU. The test set has 150 messages per language, with sentences that never appear in training. The figures are in [`resultados/avaliacao.json`](resultados/avaliacao.json).

**What still fails:** the plate. The 10 Portuguese messages and 5 English messages with errors all have the wrong plate, and every vehicle error is among them. Service and urgency had no errors.

**How to read these numbers:** the data is synthetic, so accuracy on real messages is likely to be lower. This was a single training run. The original model got the same instruction but no examples, and could do better with a few in the prompt.

## LoRA and QLoRA

- **LoRA** freezes the model and trains only small additional matrices. This project's adapter is 35 MB; the base model is almost 1 GB.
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

## License

[MIT](LICENSE): you may use, modify and distribute the code as long as you keep the copyright notice.
