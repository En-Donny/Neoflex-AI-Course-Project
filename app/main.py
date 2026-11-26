from pathlib import Path
from typing import Literal

import aiohttp
import json
from fastapi import FastAPI, Form, Request, Response
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from llm_utils.llm_main import (OllamaManualLLMConnector,
                                AsyncOpenAIAPIConnector)

session: aiohttp.ClientSession
BASE_DIR = Path(__file__).resolve().parent

@asynccontextmanager
async def lifespan(app: FastAPI):
    global session
    session = aiohttp.ClientSession()
    yield
    await session.close()

app = FastAPI(lifespan=lifespan)


# Главная страница
@app.get("/")
async def read_root():
    return FileResponse(BASE_DIR / "index.html")

# Запрос к выбранной LLM
@app.post("/{provider}/{model}")
async def generate(
    provider: Literal["ollama", "openai"],
    model: str,
    prompt: str = Form(...),
    temperature: float = Form(...)
):
    global session
    if provider == "ollama":
        llm_connector = OllamaManualLLMConnector(session,
                                          system_prompt_dir="./llm_utils/")

    elif provider == "openai":
        llm_connector = AsyncOpenAIAPIConnector(None,
                                            system_prompt_dir="./llm_utils/")
    try:
        check = await llm_connector.connect()
        return await llm_connector.generate(model, prompt, temperature)
    except:
        return {"error": "Something went wrong!"}
    finally:
        del llm_connector