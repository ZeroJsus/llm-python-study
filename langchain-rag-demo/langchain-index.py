import os
import tomllib
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAI, OpenAIEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_INDEX_PATH = PROJECT_ROOT / "langchain-rag-demo" / "faiss-demo-index"
DEMO_DOCS = [
    "LangChain 是一个用于开发大语言模型应用的框架，常用于编排提示词、模型调用和工具调用。",
    "RAG 是检索增强生成。它会先从文档库检索相关上下文，再把上下文和问题一起交给 LLM。",
    "FAISS 是一个向量检索库，可以把文本 embedding 存成索引，并快速查找相似内容。",
    "PromptTemplate 用来把变量填入提示词模板，比如把 context 和 question 组合成最终提示词。",
]
KEYWORDS = [
    "langchain-rag-demo",
    "rag",
    "faiss",
    "embedding",
    "向量",
    "检索",
    "提示词",
    "模型",
    "文档",
    "上下文",
    "问题",
]


class KeywordEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        normalized = text.lower()
        return [float(normalized.count(keyword)) for keyword in KEYWORDS]


def build_prompt() -> PromptTemplate:
    return PromptTemplate.from_template("根据以下内容回答问题。\n\n 上下文：{context}\n\n 问题: {question} \n\n 回答:")


def get_openai_base_url() -> str | None:
    if base_url := os.getenv("OPENAI_BASE_URL"):
        return base_url

    config_path = PROJECT_ROOT / ".codex-home" / "config.toml"
    if not config_path.exists():
        return None

    config = tomllib.loads(config_path.read_text())
    provider_name = config.get("model_provider")
    provider = config.get("model_providers", {}).get(provider_name, {})
    return provider.get("base_url")


def build_llm() -> OpenAI:
    return OpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo-instruct"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=get_openai_base_url(),
        timeout=30,
    )


def build_openai_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=get_openai_base_url(),
        timeout=30,
    )


def build_demo_llm() -> FakeListLLM:
    return FakeListLLM(
        responses=[
            "本地演示回答：LangChain 可以把提示词、LLM 和检索结果串起来，RAG 会先用 FAISS 检索相关文档，再让模型基于上下文回答。"
        ]
    )


def build_vector_store(embeddings: Embeddings, index_path: Path) -> FAISS:
    if (index_path / "index.faiss").exists() and (index_path / "index.pkl").exists():
        return FAISS.load_local(
            str(index_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    vector_store = FAISS.from_texts(DEMO_DOCS, embeddings)
    vector_store.save_local(str(index_path))
    return vector_store


def rag_system(question, chain, vector_store):
    # 检索相关文档
    docs = vector_store.similarity_search(question, k=5)
    context = "\n".join([doc.page_content for doc in docs])

    # 生成回答
    return chain.invoke({"context": context, "question": question})


if __name__ == "__main__":
    use_openai = os.getenv("RAG_DEMO_USE_OPENAI") == "1"
    llm = build_llm() if use_openai else build_demo_llm()
    embeddings = build_openai_embeddings() if use_openai else KeywordEmbeddings()
    prompt = build_prompt()

    index_path = Path(os.getenv("FAISS_INDEX_PATH", str(DEMO_INDEX_PATH)))
    vector_store = build_vector_store(embeddings, index_path)

    # 创建 LLM 链
    chain = prompt | llm

    question = "LangChain 不是什么"
    print(f"FAISS index path: {index_path}")
    print(f"Question: {question}")
    print("Top documents:")
    for doc in vector_store.similarity_search(question, k=2):
        print(f"- {doc.page_content}")

    answer = rag_system(question, chain, vector_store)
    print("Answer:")
    print(answer)
