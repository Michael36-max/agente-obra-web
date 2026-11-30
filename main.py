import os
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.obra_agent import ejecutar_agente_obra
from tools.obra_tools import consultar_materiales_github, consultar_seguridad_buenas_practicas

load_dotenv()

app = FastAPI(
    title="Agente Técnico de Obra IA",
    description="API FastAPI con herramientas deterministas para cubicaciones, materiales en GitHub y seguridad en obra.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MensajeHistorial(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    mensaje: str = Field(..., min_length=1)
    historial: Optional[List[MensajeHistorial]] = None


class ChatResponse(BaseModel):
    respuesta: str
    herramientas_usadas: List[str]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "servicio": "agente-obra-ia",
        "groq_configurado": bool(os.getenv("GROQ_API_KEY", "").strip()),
    }


@app.get("/materiales")
def obtener_materiales(busqueda: Optional[str] = None) -> dict:
    try:
        return consultar_materiales_github(busqueda=busqueda)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error consultando materiales: {exc}") from exc


@app.get("/guias")
def obtener_guias(tema: Optional[str] = None) -> dict:
    try:
        return consultar_seguridad_buenas_practicas(tema=tema)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error consultando guías: {exc}") from exc


@app.post("/chat", response_model=ChatResponse)
def chat_agente(payload: ChatRequest) -> ChatResponse:
    try:
        historial_dict = (
            [{"role": m.role, "content": m.content} for m in payload.historial]
            if payload.historial
            else None
        )
        resultado = ejecutar_agente_obra(mensaje=payload.mensaje, historial=historial_dict)
        return ChatResponse(**resultado)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error ejecutando el agente: {exc}") from exc