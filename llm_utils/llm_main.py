import os
import json
from json_repair import repair_json
from openai import AsyncOpenAI
from jinja2 import Template
from pydantic import BaseModel, ConfigDict


class LLMResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    category: str
    time: str


class AsyncLLMConnectorBase:
    """
    Abstract class for describing of async connection to LLM-providers.
    """
    def __init__(self, session, system_prompt_dir="./"):
        self.session = session
        self.request_headers = {
            "Content-Type": "application/json"
        }
        
        self.system_prompt_dir = system_prompt_dir
        self.system_prompt_name = "SYSTEM_PROMPT.md"
        prompt = ""
        if os.path.exists(os.path.join(self.system_prompt_dir,
                                self.system_prompt_name)):
            with open(
                os.path.join(self.system_prompt_dir,
                            self.system_prompt_name), "r", encoding="utf-8"
            ) as file:
                prompt = file.read()
        self.system_prompt = Template(prompt).render()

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
        validated = LLMResponse.model_validate(data)

        # Возвращаем форматированный JSON
        return validated.model_dump_json(indent=2)

class OllamaManualLLMConnector(AsyncLLMConnectorBase):
    """
    Class for manual connecting, preparing and sending users' requests.
    """
    def __init__(self, session, system_prompt_dir="./"):
        super().__init__(session, system_prompt_dir)
        self.base_url = "http://127.0.0.1:11434/api/"
        self.stable_connection = False
        self.generate_data = {
            "model": "",
            "messages": [],
            "stream": False,

            "format": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "answer": {"type": "string"},
                "category": {"type": "string"},
                "time": {"type": "string"}
            },
            "required": ["question", "answer", "category", "time"],
            "additionalProperties": False
        },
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
                return await response.json()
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
                    return self.fix_json(resp['message']['content'])
                else:
                    print(response.status)
                    return {"error": "Something went wrong!"}
        else:
            raise ConnectionError("Check Ollama server connection!")


class AsyncOpenAIAPIConnector(AsyncLLMConnectorBase):
    """
    Class based on OpenAI API interface for connecting to multiple
    LLM-providers.
    """
    def __init__(self,
                 session,
                 system_prompt_dir="./",
                 base_url="http://127.0.0.1:11434/v1",
                 api_key="ollama"):
        super().__init__(session, system_prompt_dir)
        self.base_url = base_url
        self.api_key = api_key
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    async def connect(self):
        try:
            res = await self.client.models.list()
            self.stable_connection = True
        except:
            raise ConnectionError("Check provider server connection!")

    async def generate(self, model, prompt, temperature):
        if self.stable_connection:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=5000,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer_format",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "question": {"type": "string"},
                                "answer": {"type": "string"},
                                "category": {"type": "string"},
                                "time": {"type": "string"}
                            },
                            "required": ["question", "answer", "category", "time"],
                            "additionalProperties": False
                        }
                    }
                }
            )
            if response.choices[0].finish_reason == "length":
                return {"text": "Too complicated question! Model bumped into upper output tokens limit!"}
            return self.fix_json(response.choices[0].message.content)
        else:
            raise ConnectionError("Check provider server connection!")