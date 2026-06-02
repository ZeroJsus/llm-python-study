import os

import uvicorn
from fastapi import FastAPI
from fastapi import HTTPException
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from llama_model.parse.mogoDb_persist import query

app = FastAPI()
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5.5")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://aihao.lvk657.xyz/v1")


def build_model() -> OpenAIChatModel:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured")

    return OpenAIChatModel(
        MODEL_NAME,
        provider=OpenAIProvider(
            api_key=api_key,
            base_url=OPENAI_BASE_URL,
        ),
    )

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}

@app.get("/info/{message}")
def read_info(message: str):
    agent = Agent(
        build_model(),
        instructions="Be concise, reply with one sentence.",
    )
    try:
        result = agent.run_sync(message)
    except ModelHTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Model provider request failed: status_code={exc.status_code}, model={exc.model_name}",
        ) from exc

    return {"answer": result.output}

@app.get("/self/{message}")
def read_self(message: str):
    agent = query(message)
    return {"answer": agent}

def main():
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "0") == "1",
    )



if __name__ == "__main__":
    main()
