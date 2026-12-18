from pathlib import Path
from pydantic import BaseModel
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
from retriever.retriever import Retriever
from fastapi import HTTPException
import logging
from project_paths import PROMPT_DIR, RAG_PROMPT


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent


class EmbeddingRequest(BaseModel):
    model: str
    texts: list[str]



@asynccontextmanager
async def lifespan(app: FastAPI):

    async with aiohttp.ClientSession() as session:

        app.state.session = session

        embedding_connector = AsyncOpenAIAPIConnector(
            None,
            system_prompt_name=None,
            base_url="http://127.0.0.1:11434/v1",
            api_key="ollama"
        )

        try:

            app.state.embedding_connector = embedding_connector

            app.state.retriever = Retriever(
                embedding_connector=app.state.embedding_connector
            )

            await app.state.retriever.fit(dense=True)

            yield

        finally:
            await embedding_connector.client.close()


app = FastAPI(lifespan=lifespan)


async def retrieve_context(
    retriever: Retriever,
    prompt: str,
    initial_data: str = "",
    method: str = "hybrid",
    top_k: int = 5
):

    query = "\n".join(
        text.strip()
        for text in (prompt, initial_data)
        if text.strip()
    )

    results = await retriever.search(query=query, method=method, top_k=top_k)

    return [
        {
            "doc_id": doc["doc_id"],
            "section_id": doc["section_id"],
            "status": doc["status"],
            "text": doc["text"]
        }
        for doc in results
    ]


# Главная страница
@app.get("/")
async def read_root():
    return FileResponse(BASE_DIR / "index.html")

# Запрос к выбранной LLM
@app.post("/{provider}/{model}")
async def generate(
    request: Request,
    provider: Literal["ollama", "openai"],
    model: str,
    prompt: str = Form(...),
    temperature: float = Form(...),
    initial_data: str = Form(""),
    files: list[str] | None = Form(None),
    use_rag: bool = Form(True)
):
    if provider == "ollama":
        llm_connector =  OllamaManualLLMConnector(
            request.app.state.session,
            system_prompt_dir=PROMPT_DIR,
            system_prompt_name=RAG_PROMPT
        )

    elif provider == "openai":
        llm_connector = AsyncOpenAIAPIConnector(
            None,
            system_prompt_dir=PROMPT_DIR,
            system_prompt_name=RAG_PROMPT
        )
    try:
        check = await llm_connector.connect()
        print(llm_connector.system_prompt)
        if check:
            try:
                retrieved_data = (
                    await retrieve_context(
                        retriever=request.app.state.retriever,
                        prompt=prompt,
                        initial_data=initial_data
                    )
                    if use_rag else []
                )
            except Exception as exc:

                logger.exception("Retrieval failed")

                raise HTTPException(
                    status_code=503,
                    detail="Retrieval service unavailable"
                ) from exc

            structured_prompt = json.dumps(
                {
                    "initial_data": initial_data,
                    "user_query": prompt,
                    "files": files or [],
                    "retrieved_data": retrieved_data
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

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("Generation failed")

        raise HTTPException(
            status_code=502,
            detail="Generation failed"
        ) from error


    finally:
        if isinstance(llm_connector, AsyncOpenAIAPIConnector):
            await llm_connector.client.close()


@app.post("/embeddings")
async def get_embeddings(data: EmbeddingRequest, request: Request):
    embedding_connector = request.app.state.embedding_connector

    embeddings = await embedding_connector.embeddings(
        model=data.model,
        texts=data.texts
    )

    return {
        "model": data.model,
        "embeddings": embeddings
    }
