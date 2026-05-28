"""FAISS-backed LlamaIndex example.

Newer LlamaIndex versions no longer expose ``FAISSIndex`` from
``llama_index.core.indices``. FAISS is used as a vector store underneath a
regular ``VectorStoreIndex``.
"""

from pathlib import Path

import faiss
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.faiss import FaissVectorStore


BASE_DIR = Path(__file__).resolve().parent
# 本地文件路径
README_FILE = BASE_DIR / "README.md"
# mockEmbedding 调试参数
EMBED_DIM = 384

# 使用 faiss 向量化当前的数据 -> 返回向量化之后的数据
def build_faiss_index() -> VectorStoreIndex:
    """Build a LlamaIndex VectorStoreIndex backed by a FAISS index."""

    # 设置使用 mockEmbedding 正式环境应该使用一个 embedding 的模型
    Settings.embed_model = MockEmbedding(embed_dim=EMBED_DIM)
    # 使用一个 mockLLM 可以参考 llama-index 更换为一个本地的模型
    Settings.llm = MockLLM(max_tokens=256)
    # 配置分词器
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

    # 加载本地文档
    documents = SimpleDirectoryReader(input_files=[README_FILE]).load_data()

    # 加载 faiss
    faiss_index = faiss.IndexFlatL2(EMBED_DIM)
    # 加载向量库 通过 faiss 调整向量数据
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    # 从向量库中获取存储的上下文
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 将已有的文档数据向量化
    return VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
    )


def main() -> None:
    index = build_faiss_index()
    query = "llama-index 的场景是什么？"

    # 使用 retrieve 查询返回相关的库
    retriever = index.as_retriever(similarity_top_k=2)
    results = retriever.retrieve(query)

    print("FAISS raw retrieval results:")
    if not results:
        print("No results found.")
        return

    for idx, result in enumerate(results, start=1):
        print(f"\n--- Result {idx} | score={result.score} ---")
        print(result.node.get_content())


if __name__ == "__main__":
    main()
