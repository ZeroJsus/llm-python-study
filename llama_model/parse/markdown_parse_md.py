import os
from pathlib import Path

from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core import SimpleDirectoryReader, Settings, VectorStoreIndex, StorageContext

if __name__ == '__main__':
    from models import init_llm, init_embedding, init_mongo_index_store, init_mongo_document_store, init_qdrant_vector_store, build_rag_prompt
    from conversation_history import append_exchange, format_history_for_prompt, load_history
else:
    from .models import init_llm, init_embedding, init_mongo_index_store, init_mongo_document_store, init_qdrant_vector_store, build_rag_prompt
    from .conversation_history import append_exchange, format_history_for_prompt, load_history

llm = init_llm()
embedding = init_embedding()
BASE_DIR = Path(__file__).resolve().parent.parent
db_name = os.getenv("RAG_DB_NAME", "xs-jgs-bf-exam")
index_store = init_mongo_index_store(db_name)
doc_store = init_mongo_document_store(db_name)
vector_store = init_qdrant_vector_store(db_name)

Settings.llm = llm
Settings.embed_model = embedding

storage_context = StorageContext.from_defaults(
    docstore=doc_store,
    index_store=index_store,
    vector_store=vector_store,
)
node_parser = MarkdownNodeParser()
MARKDOWN_DOCS_DIR = BASE_DIR / "assets"

def load_markdown_documents():
    reader = SimpleDirectoryReader(
        input_dir=str(MARKDOWN_DOCS_DIR),
        required_exts=[".md"],
        recursive=True,
        # 固定 document.id_ 为文件路径。refresh_ref_docs 会用 id_ + hash 判断新增、变更或跳过。
        filename_as_id=True,
    )
    return reader.load_data()


def load_or_create_vector_index():
    try:
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
            transformations=[node_parser],
        )
        print("获取缓存数据成功")
        return index
    except Exception as e:
        print(f"查找缓存失败 {e}")
        print("未找到可用向量索引，创建空索引")
        return VectorStoreIndex(
            nodes=[],
            storage_context=storage_context,
            transformations=[node_parser],
            show_progress=True,
        )


def sync_markdown_documents(vector_index):
    # SimpleDirectoryReader 会扫描目录下所有 Markdown；真正的增量判断在 refresh_ref_docs。
    # 它会读取 docstore 中已记录的 document hash，只对新增或内容变化的文档写入向量库。
    documents = load_markdown_documents()
    if not documents:
        print("未发现需要同步的 Markdown 文档")
        return

    doc_statuses = []
    for document in documents:
        old_hash = doc_store.get_document_hash(document.id_)
        if old_hash is None:
            status = "新增"
        elif old_hash != document.hash:
            status = "更新"
        else:
            status = "跳过"
        doc_statuses.append(status)

    refreshed = vector_index.refresh_ref_docs(documents)
    refreshed_count = sum(refreshed)
    skipped_count = len(refreshed) - refreshed_count
    print(
        f"Markdown 文档同步完成：扫描 {len(documents)} 个，"
        f"新增/更新 {refreshed_count} 个，跳过未变化 {skipped_count} 个"
    )
    for document, status in zip(documents, doc_statuses):
        print(f"  [{status}] {document.id_}")


vector_index = load_or_create_vector_index()
sync_markdown_documents(vector_index)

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

def query_steam(message: str, session_id: str | None = None):
    rank_nodes = retriever.retrieve(message)
    history = load_history(session_id)
    conversation_history = format_history_for_prompt(history)
    prompt = build_rag_prompt(message, rank_nodes, conversation_history=conversation_history)
    response = llm.stream_complete(prompt)

    answer_parts = []
    for token in iter_stream_tokens(response):
        answer_parts.append(token)
        yield token

    append_exchange(session_id, message, "".join(answer_parts))

if __name__ == '__main__':
    # query("介绍一下测试的几个阶段")
    # query_steam("介绍一下测试的几个阶段")
    for token in query_steam("介绍一下测试的几个阶段", session_id="debug"):
      print(repr(token), flush=True)
else:
    print("外部模块调用")
