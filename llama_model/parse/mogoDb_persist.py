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
BASE_DIR = Path(__file__).resolve().parent.parent

def require_env(value: str | None, name: str) -> str:
    if not value:
        raise RuntimeError(f"{name} is not configured")
    return value

def debugger_on():
    logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
    logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

# debugger_on()

llm = OpenAI(
    model=MODEL,
    api_base=OPENAI_BASE_URL,
    api_key=require_env(OPENAI_API_KEY, "OPENAI_API_KEY"),
    streaming=True
)

embed_model = DashScopeEmbedding(
    embed_batch_size=10,
    model_name="text-embedding-v4",
    api_base=A_LI_BASE_URL,
    api_key=require_env(A_LI_API_KEY, "DASHSCOPE_API_KEY"),
)

parser = LlamaParse(
    api_key=require_env(Llama_Cloud_API_KEY, "LLAMA_CLOUD_API_KEY"),
    result_type="markdown", # 建议输出 Markdown，便于保留表格等结构[reference:17]
    verbose=True,
)

file_extractor = {".pdf": parser}

reader = SimpleDirectoryReader(
    input_dir=f"{BASE_DIR}/assets",
    required_exts=[".pdf"],
    file_extractor=file_extractor
)

# chroma_client = chromadb.HttpClient(host='localhost', port=8000)
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

# documents = reader.load_data()
# nodes = parser.get_nodes_from_documents(documents)

# Settings.embed_model = MockEmbedding(embed_dim=384)
Settings.embed_model = embed_model
Settings.llm = llm


# 这个方法不支持使用账户密码登陆
# docStore = MongoDocumentStore.from_host_and_port(
#     host="localhost",
#     port=27017,
#     db_name="financial_data"
# )

# 创建向量缓存
# vectorStore = MongoDBAtlasVectorSearch(
#     uri=uri,
#     db_name="financial_data",
#     collection_name="vector_embeddings",  # 用于存储向量的集合
#     index_name="vector_index",            # Atlas Vector Search 索引名（需提前创建）
#     embedding_key="embedding",            # 向量字段名
#     id_key="_id",
# )

# 创建索引缓存
indexStore = MongoIndexStore.from_uri(
    uri=MONGO_URI,
    db_name="financial_data"
)
# 存储对应的 document 和 index 进入 mongodb 中
docStore = MongoDocumentStore.from_uri(
    uri=MONGO_URI,
    db_name="financial_data"
)
vector_store = QdrantVectorStore(
    client=client,
    collection_name="financial_data",
)
storage_context = StorageContext.from_defaults(
    vector_store=vector_store,
    index_store=indexStore,
    docstore=docStore
)

# 从docStore中获取所有已经存储的nodes
existing_nodes = list(docStore.get_all_ref_doc_info())
if existing_nodes:
    print(f"✅ 从 docStore 加载了 {len(existing_nodes)} 个节点，跳过 PDF 解析")
    nodes = existing_nodes
else:
    print("📄 docStore 为空，开始解析 PDF...")
    documents = reader.load_data()
    word_parser = SentenceSplitter()
    nodes = word_parser.get_nodes_from_documents(documents)
    docStore.add_documents(nodes)
    print(f"成功加载 {len(documents)} 个文档")
    print(f"✅ 解析完成，共生成 {len(nodes)} 个节点并存入 docStore")

# vectorIndex = VectorStoreIndex.from_documents(
#     documents,
#     storage_context=storage_context,
# )

try:
    # 尝试直接加载索引（前提是 Qdrant 中已有数据，且 indexStore 中存有索引元信息）
    vector_index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context
    )
    print("✅ 从 Qdrant 加载已有向量索引，无需重新计算 embedding")
except ValueError:
    # 索引不存在，则从节点创建新索引
    print("🔄 Qdrant 中未找到索引，开始创建新索引...")
    # 注意：这里使用 nodes 而不是 documents，避免重复解析
    vector_index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True
    )
    print("✅ 新索引创建完成，已存入 Qdrant")

# 块式数据返回
# query_engine = vector_index.as_query_engine(streaming=True)
# def query(message):
#     return query_engine.query(message)
retriever = vector_index.as_retriever(similarity_top_k=3)

# 流式数据返回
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

def query(message):
    nodes = retriever.retrieve(message)
    prompt = build_rag_prompt(message, nodes)

    for chunk in llm.stream_complete(prompt):
        token = getattr(chunk, "delta", None) or getattr(chunk, "text", "")
        if token:
            yield token
