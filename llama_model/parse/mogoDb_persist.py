#!/usr/bin/python3
# Filename: mogoDb_persist.py

# 用于将 Document 的 node 数据同步到 mogo
# 需要下载相关的依赖 llama-index-storage-docstore-mongodb
# llama-index-storage-index-store-mongodb
import os
import logging
import sys

from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.storage.docstore.mongodb import MongoDocumentStore
from llama_index.storage.index_store.mongodb import MongoIndexStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import SimpleDirectoryReader
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch
from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_parse import LlamaParse
from pathlib import Path


MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://aihao.lvk657.xyz/v1")
OPENAI_API_KEY = "sk-6f33e3a990f34ab1a96f87f7c66d691186cc79c2a400dffefa5ae4572a9e0afb"
A_LI_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
A_LI_API_KEY = "sk-4d7c4f8b93e24a16a6106eaadbe8e69f"
Embedding_Model = "text-embedding-v4"
Llama_Cloud_API_KEY = "llx-OnHYPVyBk56Q11rf6DWKWEXOWxzlNRRR1xZz3Xau7NouaYgy"
BASE_DIR = Path(__file__).resolve().parent.parent

def debugger_on():
    logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
    logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

debugger_on()

llm = OpenAI(
    model=MODEL,
    api_base=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY,
)

embed_model = DashScopeEmbedding(
    embed_batch_size=10,
    model_name="text-embedding-v4",
    api_base=A_LI_BASE_URL,
    api_key=A_LI_API_KEY,
)

parser = LlamaParse(
    api_key=Llama_Cloud_API_KEY,  # 或者设置环境变量 LLAMA_CLOUD_API_KEY
    result_type="markdown", # 建议输出 Markdown，便于保留表格等结构[reference:17]
    verbose=True,
)

file_extractor = {".pdf": parser}

reader = SimpleDirectoryReader(
    # input_dir="../assets",
    # required_exts=[".pdf"],
    input_files=[BASE_DIR / "assets/架构师考前几页纸.pdf"],
    file_extractor=file_extractor
)

# chroma_client = chromadb.HttpClient(host='localhost', port=8000)
client = QdrantClient(host="localhost", port=6333)

documents = reader.load_data()
parser = SentenceSplitter()
nodes = parser.get_nodes_from_documents(documents)

# Settings.embed_model = MockEmbedding(embed_dim=384)
Settings.embed_model = embed_model
Settings.llm = llm

uri = f"mongodb://root:mysecretpassword@localhost:27017"

# 这个方法不支持使用账户密码登陆
# docStore = MongoDocumentStore.from_host_and_port(
#     host="localhost",
#     port=27017,
#     db_name="financial_data"
# )
# 存储对应的 document 和 index 进入 mongodb 中
docStore = MongoDocumentStore.from_uri(
    uri=uri,
    db_name="financial_data"
)
# 创建索引缓存
indexStore = MongoIndexStore.from_uri(
    uri=uri,
    db_name="financial_data"
)
# 创建向量缓存
# vectorStore = MongoDBAtlasVectorSearch(
#     uri=uri,
#     db_name="financial_data",
#     collection_name="vector_embeddings",  # 用于存储向量的集合
#     index_name="vector_index",            # Atlas Vector Search 索引名（需提前创建）
#     embedding_key="embedding",            # 向量字段名
#     id_key="_id",
# )

vector_store = QdrantVectorStore(
    client=client,
    collection_name="financial_data",
    # 可选：设置向量维度，与你的 embed_model 输出维度一致
    # 如果 Qdrant 中不存在该 collection，会自动创建
)

# docStore.add_documents(nodes)
storage_context = StorageContext.from_defaults(
    vector_store=vector_store,
    index_store=indexStore,
    docstore=docStore
)
vectorIndex = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
)



query_engine = vectorIndex.as_query_engine()

def query(message):
    response = query_engine.query(message)
    print(f"response: {response}")
    return response
