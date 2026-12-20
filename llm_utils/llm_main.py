import json
from json_repair import repair_json
from openai import AsyncOpenAI
from jinja2 import Template
from pydantic import BaseModel, ConfigDict, ValidationError
from pathlib import Path
from project_paths import PROMPT_DIR, RAG_PROMPT

class LLMResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    category: str
    evidence_sections: list[str]


class AsyncLLMConnectorBase:
    """
    Abstract class for describing of async connection to LLM-providers.
    """
    def __init__(self,
                 session,
                 system_prompt_dir=PROMPT_DIR,
                system_prompt_name=RAG_PROMPT
    ):
        self.session = session
        self.stable_connection = False
        self.request_headers = {
            "Content-Type": "application/json"
        }
        
        self.system_prompt_dir = system_prompt_dir
        self.system_prompt_name = system_prompt_name
        
        self.system_prompt = ""

        if system_prompt_name is not None:

            prompt_path = (
                Path(system_prompt_dir) /
                system_prompt_name
            )

            self.system_prompt = Template(
                prompt_path.read_text(encoding="utf-8")
            ).render()

    async def connect(self):
        raise NotImplementedError

    async def generate(self, request):
        raise NotImplementedError

    def fix_json(self, json_str: str) -> str:
        try:
            data = json.loads(json_str)

        except json.JSONDecodeError:
            data = repair_json(
                json_str,
                return_objects=True
            )

        # Проверяем структуру и типы
        try:
            validated = LLMResponse.model_validate(data)

        except ValidationError as error:
            print("Ответ модели:", repr(data))
            print("Ошибка валидации:", error)
            raise

        # Возвращаем форматированный JSON
        return validated.model_dump_json(indent=2)

class OllamaManualLLMConnector(AsyncLLMConnectorBase):
    """
    Class for manual connecting, preparing and sending users' requests.
    """
    def __init__(self,
                 session,
                 system_prompt_dir=PROMPT_DIR,
                 system_prompt_name=RAG_PROMPT
    ):
        super().__init__(session, system_prompt_dir, system_prompt_name)
        self.base_url = "http://127.0.0.1:11434/api/"
        self.stable_connection = False
        self.generate_data = {
            "model": "",
            "messages": [],
            "stream": False,

            "format": LLMResponse.model_json_schema(),
            "options": {
                "temperature": 0.7
            }
    }

    async def connect(self):
        async with self.session.get(self.base_url + "tags",
                                    headers=self.request_headers) as response:
            resp_status = response.status
            if resp_status == 200:
                self.stable_connection = True
                return self.stable_connection
            else:
                raise ConnectionError("Check Ollama server connection!")

    def prepare_generate_data(self, model, prompt, temperature):
        self.generate_data["model"] = model
        self.generate_data["options"]["temperature"] = temperature
        self.generate_data["messages"] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]

    async def generate(self, model, prompt, temperature):
        if self.stable_connection:
            self.prepare_generate_data(model, prompt, temperature)
            request_data = self.generate_data
            async with self.session.post(self.base_url + "chat",
                                        headers=self.request_headers,
                                        json=request_data) as response:
                resp_status = response.status
                if resp_status == 200:
                    resp = await response.json()

                    resp_info = {
                        "prompt_tokens": resp.get("prompt_eval_count"),
                        "completion_tokens": resp.get("eval_count"),
                        "total_tokens": (
                            resp["prompt_eval_count"] + resp["eval_count"]
                            if "prompt_eval_count" in resp and "eval_count" in resp
                            else None
                        ),
                        "finish_reason": resp.get("done_reason")
                    }

                    if resp.get("done_reason") == "length":
                        return {"error": "Output tokens limit reached"}, resp_info

                    return self.fix_json(resp["message"]["content"]), resp_info
                else:
                    print(response.status)
                    return {"error": "Something went wrong!"}, {}
        else:
            raise ConnectionError("Check Ollama server connection!")


class AsyncOpenAIAPIConnector(AsyncLLMConnectorBase):
    """
    Class based on OpenAI API interface for connecting to multiple
    LLM-providers.
    """
    def __init__(self,
                 session,
                 system_prompt_dir=PROMPT_DIR,
                 system_prompt_name=RAG_PROMPT,
                 base_url="http://127.0.0.1:11434/v1",
                 api_key="ollama"):
        super().__init__(session, system_prompt_dir, system_prompt_name)
        self.base_url = base_url
        self.api_key = api_key
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    async def connect(self):

        try:
            await self.client.models.list()

            self.stable_connection = True

            return True

        except Exception as exc:

            self.stable_connection = False

            raise ConnectionError(
                "Check provider server connection!"
            ) from exc

    async def generate(self, model, prompt, temperature):
        if self.stable_connection:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                # reasoning_effort="none",
                temperature=temperature,
                # max_tokens=10000,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer_format",
                        "strict": True,
                        "schema": LLMResponse.model_json_schema()
                    }
                }
            )
            usage = response.usage
            choice = response.choices[0]

            resp_info = {
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "finish_reason": choice.finish_reason
            }

            if choice.finish_reason == "length":
                return {
                    "error": "Output tokens limit reached"
                }, resp_info

            return self.fix_json(choice.message.content), resp_info
        else:
            raise ConnectionError("Check provider server connection!")


    async def embeddings(
            self, model: str, texts: list[str]
    ) -> list[list[float]]:

        response = await self.client.embeddings.create(
            model=model,
            input=texts
        )

        items = sorted(
            response.data,
            key=lambda item: item.index
        )

        indices = [
            item.index
            for item in items
        ]

        if indices != list(range(len(texts))):
            raise ValueError(
                "Incorrect embedding response indices"
            )

        return [
            item.embedding
            for item in items
        ]