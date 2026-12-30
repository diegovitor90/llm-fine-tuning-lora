"""API do modelo ajustado: uvicorn ajuste.servidor:app"""

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from .inferencia import Extrator, interpretar, valido
from .treinar import MODELO_PADRAO

INVALIDO = {
    "pt": "O modelo não devolveu um JSON válido.",
    "en": "The model did not return valid JSON.",
}


class Pedido(BaseModel):
    mensagem: str = Field(min_length=3, max_length=1000)


class Extracao(BaseModel):
    servico: str
    veiculo: str
    placa: str | None
    urgencia: str


def carregar() -> Extrator:
    pasta = Path(os.getenv("ADAPTADOR", "saida/adaptador"))
    if not (pasta / "adapter_config.json").exists():
        raise RuntimeError(f"Adaptador não encontrado em {pasta}. Treine o modelo antes.")
    return Extrator(os.getenv("MODELO", MODELO_PADRAO), pasta)


def criar_app(carregador=carregar) -> FastAPI:
    @asynccontextmanager
    async def ciclo(app: FastAPI):
        app.state.extrator = carregador()
        app.state.trava = threading.Lock()  # uma geração por vez
        yield

    app = FastAPI(title="Extrator de pedidos / Request extractor", lifespan=ciclo)

    @app.get("/saude")
    def saude():
        return {"status": "ok"}

    @app.post("/extrair", response_model=Extracao)
    def extrair(pedido: Pedido, request: Request, accept_language: Annotated[str, Header()] = "pt"):
        idioma = "en" if accept_language.strip().lower().startswith("en") else "pt"
        with request.app.state.trava:
            saida = request.app.state.extrator.gerar([pedido.mensagem])[0]
        dados = interpretar(saida)
        if not valido(dados):
            raise HTTPException(502, INVALIDO[idioma])
        return dados

    return app


app = criar_app()
