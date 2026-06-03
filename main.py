import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
# from llama_model.parse.mogoDb_persist import query
from llama_model.parse.markdown_parse_md import query_steam
from fastapi.sse import EventSourceResponse, ServerSentEvent


app = FastAPI()
BASE_DIR = Path(__file__).resolve().parent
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

@app.get("/demo.html")
def read_demo():
    return FileResponse(BASE_DIR / "demo.html")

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

@app.get("/self/", response_class=EventSourceResponse)
def read_self(message: str):
    # for token in query(message):
    for token in query_steam(message):
        print(f"token: {token}")
        yield ServerSentEvent(data=token, event="token")
    yield ServerSentEvent(data="[DONE]", event="done")

def main():
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "0") == "1",
    )



if __name__ == "__main__":
    main()
