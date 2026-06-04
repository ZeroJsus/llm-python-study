import os
from pathlib import Path

from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core import SimpleDirectoryReader, Settings, VectorStoreIndex, StorageContext

if __name__ == '__main__':
    from models import init_llm, init_embedding, init_mongo_index_store, init_mongo_document_store, init_qdrant_vector_store, build_rag_prompt
else:
    from .models import init_llm, init_embedding, init_mongo_index_store, init_mongo_document_store, init_qdrant_vector_store, build_rag_prompt

llm = init_llm()
embedding = init_embedding()
BASE_DIR = Path(__file__).resolve().parent.parent
db_name = os.getenv("RAG_DB_NAME", "xs-jgs-bf-exam")
index_store = init_mongo_index_store(db_name)
doc_store = init_mongo_document_store(db_name)
vector_store = init_qdrant_vector_store(db_name)

Settings.llm = llm
Settings.embed_model = embedding

try:
    storage_context = StorageContext.from_defaults(
        docstore = doc_store,
        index_store = index_store,
        vector_store = vector_store,
    )
    vector_index = VectorStoreIndex.from_vector_store(
        vector_store = vector_store,
        storage_context = storage_context
    )
    print(f"获取缓存数据成功")
except Exception as e:
    print(f"查找缓存失败 {e}")
    existing_nodes = list(doc_store.get_all_document_hashes())
    if existing_nodes:
        print("从已有节点中获取数据")
        nodes = existing_nodes
    else:
        print("doc_store 数据不存在，重新解析")
        reader = SimpleDirectoryReader(
            input_files=[str(BASE_DIR / "assets" / "info.md")]
        )
        documents = reader.load_data()
        node_parser = MarkdownNodeParser()
        nodes = node_parser.get_nodes_from_documents(documents)
        doc_store.add_documents(documents)
        print("nodes数据重新解析成功")
    vector_index = VectorStoreIndex(
        nodes = nodes,
        storage_context = storage_context,
        show_progress=True
    )
    print("新建缓存成功")

query_engine = vector_index.as_query_engine()
def query(message):
    response = query_engine.query(message)
    print(response)


retriever = vector_index.as_retriever(similarity_top_k=3)

def iter_stream_tokens(response):
    emitted_text = ""

    for chunk in response:
        delta = getattr(chunk, "delta", None)
        if delta:
            emitted_text += delta
            yield delta
            continue

        text = getattr(chunk, "text", "") or ""
        if not text:
            continue

        if text.startswith(emitted_text):
            token = text[len(emitted_text):]
        else:
            token = text

        if token:
            emitted_text += token
            yield token

def query_steam(message: str):
    rank_nodes = retriever.retrieve(message)
    prompt = build_rag_prompt(message, rank_nodes)
    response = llm.stream_complete(prompt)
    yield from iter_stream_tokens(response)

if __name__ == '__main__':
    # query("介绍一下测试的几个阶段")
    # query_steam("介绍一下测试的几个阶段")
    for token in query_steam("介绍一下测试的几个阶段"):
      print(repr(token), flush=True)
else:
    print("外部模块调用")
