#!/usr/bin/python


from llama_index.llms.openai import OpenAI
from llama_index.embeddings.dashscope import DashScopeEmbedding

from llama_parse import LlamaParse

from llama_index.storage.index_store.mongodb import MongoIndexStore
from llama_index.storage.docstore.mongodb import MongoDocumentStore

from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

MODEL = "gpt-5.5"
OPENAI_BASE_URL = "https://aihao.lvk657.xyz/v1"
OPENAI_API_KEY = "sk-6f33e3a990f34ab1a96f87f7c66d691186cc79c2a400dffefa5ae4572a9e0afb"

A_LI_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
A_LI_API_KEY = "sk-4d7c4f8b93e24a16a6106eaadbe8e69f"
Embedding_Model = "text-embedding-v4"

Llama_Cloud_API_KEY = "llx-AG4OjO1b2oPvxBeTBV9qAKkFtdoqbVineYy5gWi2r9hSS69Q"

def init_llm():
    llm = OpenAI(
        model=MODEL,
        api_base=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY
    )
    return llm


def init_embedding():
    embed_model = DashScopeEmbedding(
        embed_batch_size=10,
        model_name=Embedding_Model,
        api_base=A_LI_BASE_URL,
        api_key=A_LI_API_KEY,
    )
    return embed_model

def llama_cloud_pdf_parser():
    parser = LlamaParse(
        api_key=Llama_Cloud_API_KEY,  # 或者设置环境变量 LLAMA_CLOUD_API_KEY
        result_type="markdown", # 建议输出 Markdown，便于保留表格等结构[reference:17]
        verbose=True,
    )
    return parser

def init_mongo_index_store(db_name: str = "financial_data"):
    uri = f"mongodb://root:mysecretpassword@localhost:27017"
    index_store = MongoIndexStore.from_uri(
        uri=uri,
        db_name=db_name
    )
    return index_store

def init_mongo_document_store(db_name: str = "financial_data"):
    uri = f"mongodb://root:mysecretpassword@localhost:27017"
    doc_store = MongoDocumentStore.from_uri(
        uri=uri,
        db_name=db_name
    )
    return doc_store

def init_qdrant_vector_store(collection_name: str = "financial_data"):
    client = QdrantClient(host="localhost", port=6333)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
    )
    return vector_store

def build_rag_prompt(message, nodes):
    context = "\n\n".join(
        node.node.get_content() for node in nodes if node.node.get_content()
    )
    if not context:
        context = "未检索到相关资料。"

    return f"""你是一个 RAG 问答助手。请只根据下面的资料回答用户问题。
如果资料中没有答案，请明确说明无法从资料中确定。

资料：
{context}

用户问题：
{message}

回答："""