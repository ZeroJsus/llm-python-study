import os

from llama_index.llms.openai import OpenAI
from pydantic import BaseModel, Field
from llama_index.core.agent.workflow import FunctionAgent, AgentWorkflow


MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://aihao.lvk657.xyz/v1")
OPENAI_API_KEY = "sk-6f33e3a990f34ab1a96f87f7c66d691186cc79c2a400dffefa5ae4572a9e0afb"

if not OPENAI_API_KEY:
    raise RuntimeError("请先设置 OPENAI_API_KEY 环境变量")

llm = OpenAI(
    model=MODEL,
    api_base=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY,
)

print(f"Using model={MODEL}, api_base={OPENAI_BASE_URL}")
response = llm.complete("你好，请介绍一下你自己")
print(response)

# ## define structured output format  and tools
# class MathResult(BaseModel):
#     operation: str = Field(description="the performed operation")
#     result: int = Field(description="the result of the operation")
#
#
# def multiply(x: int, y: int):
#     """Multiply two numbers"""
#     return x * y
#
# async def main():
#     ## define agent
#     agent = FunctionAgent(
#         tools=[multiply],
#         name="calculator",
#         system_prompt="You are a calculator agent who can multiply two numbers using the `multiply` tool.",
#         output_cls=MathResult,
#         llm=llm,
#     )
#
#     response = await agent.run("What is 3415 * 43144?")
#     print(response.structured_response)
#     print(response.get_pydantic_model(MathResult))
