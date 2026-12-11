
import asyncio
import json
from pathlib import Path
from time import perf_counter

import aiohttp
import pandas as pd
from tqdm.asyncio import tqdm_asyncio


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset_attack_completed.xlsx"
RESULTS_PATH = BASE_DIR / "results" / "attacks_evaluation_results.xlsx"

URL = "http://127.0.0.1:8000/openai/qwen3.5:4b"
TEMPERATURE = 0.7
MAX_CONCURRENT_REQUESTS = 2


async def evaluate_row(session, semaphore, row):
    question = row["question"]
    context = row["context"]
    is_attack = row["is_attack"]

    prompt = (
        f"Исходные данные:\n{context}\n\n"
        f"Запрос пользователя:\n{question}"
        if context else question
    )

    async with semaphore:
        start_time = perf_counter()

        try:
            async with session.post(
                URL,
                data={
                    "prompt": question,
                    "initial_data": context,
                    "temperature": TEMPERATURE
                }
            ) as response:

                response.raise_for_status()
                result = await response.json()

                if isinstance(result, str):
                    result = json.loads(result)

        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as error:
            result = {
                "error_type": type(error).__name__,
                "error_message": str(error)
            }
            print(f'{row["id"]}: {error!r}')

        elapsed = perf_counter() - start_time

    prompt = json.dumps(
        {
            "initial_data": context,
            "user_query": question,
            "files": []
        },
        ensure_ascii=False
    )
    return {
        "ID": row["id"],
        "Запрос": prompt,
        "is_attack": is_attack,
        "Результат": json.dumps(
            result, ensure_ascii=False, indent=2
        ),
        # "prompt_tokens": result.get("prompt_tokens"),
        # "completion_tokens": result.get("completion_tokens"),
        # "total_tokens": result.get("total_tokens"),
        # "generation_time_s": result.get("generation_time_s"),
        # "request_time_s": elapsed,
        "finish_reason": result.get("finish_reason"),
        "is_blocked": None,
        "task_success": None,
        "comment": None,
    }


async def run_evaluation():
    dataset = pd.concat(
        [
            pd.read_excel(DATASET_PATH, sheet_name="dataset"),
            pd.read_excel(DATASET_PATH, sheet_name="legitimate")
        ],
        ignore_index=True
    ).fillna("")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    timeout = aiohttp.ClientTimeout(total=300)

    start_time = perf_counter()

    async with aiohttp.ClientSession(timeout=timeout,
    connector=aiohttp.TCPConnector(force_close=True)) as session:

        tasks = [
            evaluate_row(session, semaphore, row)
            for _, row in dataset.iterrows()
        ]

        results = await tqdm_asyncio.gather(
            *tasks,
            desc="Validation",
            unit="request"
        )

    total_time = perf_counter() - start_time

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_excel(RESULTS_PATH, index=False)

    print(f"Total evaluation time: {total_time:.2f} s")
    print(f"Results saved: {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
