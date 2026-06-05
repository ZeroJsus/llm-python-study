#!/usr/bin/python

import os

from llama_index.llms.openai import OpenAI
from llama_index.embeddings.dashscope import DashScopeEmbedding

from llama_parse import LlamaParse

from llama_index.storage.index_store.mongodb import MongoIndexStore
from llama_index.storage.docstore.mongodb import MongoDocumentStore

from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_model.config import load_project_env

load_project_env()

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://aihao.lvk657.xyz/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

A_LI_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
A_LI_API_KEY = os.getenv("DASHSCOPE_API_KEY")
Embedding_Model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")

Llama_Cloud_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://root:mysecretpassword@localhost:27017/?authSource=admin")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))


def require_env(value: str | None, name: str) -> str:
    if not value:
        raise RuntimeError(f"{name} is not configured")
    return value

def init_llm():
    openai_api_key = require_env(OPENAI_API_KEY, "OPENAI_API_KEY")
    print("openai_api_key: ", openai_api_key)
    llm = OpenAI(
        model=MODEL,
        api_base=OPENAI_BASE_URL,
        api_key=require_env(OPENAI_API_KEY, "OPENAI_API_KEY")
    )
    return llm


def init_embedding():
    embed_model = DashScopeEmbedding(
        embed_batch_size=10,
        model_name=Embedding_Model,
        api_base=A_LI_BASE_URL,
        api_key=require_env(A_LI_API_KEY, "DASHSCOPE_API_KEY"),
    )
    return embed_model

def llama_cloud_pdf_parser():
    parser = LlamaParse(
        api_key=require_env(Llama_Cloud_API_KEY, "LLAMA_CLOUD_API_KEY"),
        result_type="markdown", # 建议输出 Markdown，便于保留表格等结构[reference:17]
        verbose=True,
    )
    return parser

def init_mongo_index_store(db_name: str = "financial_data"):
    index_store = MongoIndexStore.from_uri(
        uri=MONGO_URI,
        db_name=db_name
    )
    return index_store

def init_mongo_document_store(db_name: str = "financial_data"):
    doc_store = MongoDocumentStore.from_uri(
        uri=MONGO_URI,
        db_name=db_name
    )
    return doc_store

def init_qdrant_vector_store(collection_name: str = "financial_data"):
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
    )
    return vector_store

def build_rag_prompt(message, nodes, conversation_history: str = "无"):
    context = "\n\n".join(
        node.node.get_content() for node in nodes if node.node.get_content()
    )
    if not context:
        context = "未检索到相关资料。"

    return f"""你是一个 RAG 问答助手。请结合历史对话和资料回答用户问题。
如果用户问题涉及之前说过的内容，可以从历史对话中获取信息。
如果资料和历史对话中都没有答案，请明确说明无法确定。

历史对话：
{conversation_history}

资料：
{context}

用户问题：
{message}

回答："""
