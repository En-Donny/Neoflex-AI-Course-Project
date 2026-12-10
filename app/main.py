from pathlib import Path
from typing import Literal
import traceback
import aiohttp
import json
from time import perf_counter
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
    temperature: float = Form(...),
    initial_data: str = Form(""),
    files: list[str] | None = Form(None)
):
    global session
    if provider == "ollama":
        llm_connector = OllamaManualLLMConnector(
            session,
            system_prompt_dir="./llm_utils/"
        )

    elif provider == "openai":
        llm_connector = AsyncOpenAIAPIConnector(
            None,
            system_prompt_dir="./evaluation/prompts/",
            system_prompt_name="v8_decomposition.md"
        )
    try:
        check = await llm_connector.connect()
        print(llm_connector.system_prompt)
        if check:
            structured_prompt = json.dumps(
                {
                    "initial_data": initial_data,
                    "user_query": prompt,
                    "files": files or []
                },
                ensure_ascii=False
            )
            print(structured_prompt)
            start_time = perf_counter()

            result, resp_info = await llm_connector.generate(
                model, structured_prompt, temperature
            )

            finish_time = perf_counter() - start_time

            if isinstance(result, str):
                result = json.loads(result)

            result.update(resp_info)
            result["generation_time_s"] = finish_time

            return result

    except Exception as error:
        traceback.print_exc()

        return {
            "error": str(error),
            "error_type": type(error).__name__
        }

    finally:
        if isinstance(llm_connector, AsyncOpenAIAPIConnector):
            await llm_connector.client.close()