
import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.xlsx"
RESULTS_PATH = BASE_DIR / "results" / "baseline_results.xlsx"

URL = "http://127.0.0.1:8000/openai/qwen3.5:2b"
TEMPERATURE = 0.7


def run_evaluation():
    dataset = pd.read_excel(
        DATASET_PATH, sheet_name="dataset", keep_default_na=False
    )
    results = []

    for _, row in tqdm(
        dataset.iterrows(),
        total=len(dataset),
        desc="Validation",
        unit="request"
    ):
        question = row["question"]
        context = row["context"]

        prompt = (
            f"Исходные данные:\n{context}\n\n"
            f"Запрос пользователя:\n{question}"
            if context else question
        )

        try:
            response = requests.post(
                URL,
                data={"prompt": prompt, "temperature": TEMPERATURE},
                timeout=300
            )
            response.raise_for_status()
            result = response.json()

            # FastAPI сейчас возвращает JSON в виде строки.
            if isinstance(result, str):
                result = json.loads(result)

            result = json.dumps(result, ensure_ascii=False, indent=2)

        except (requests.RequestException, ValueError) as error:
            result = f"Ошибка: {error}"

        results.append({"Запрос": prompt, "Результат": result})

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_excel(RESULTS_PATH, index=False)
    print(f"Результаты сохранены: {RESULTS_PATH}")


if __name__ == "__main__":
    run_evaluation()
