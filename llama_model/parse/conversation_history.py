import threading
from datetime import datetime, timezone
from pathlib import Path

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.storage.chat_store import SimpleChatStore
from pymongo import ASCENDING, MongoClient

from .models import MONGO_URI


BASE_DIR = Path(__file__).resolve().parent.parent
LEGACY_CHAT_STORE_PATH = BASE_DIR / "storage" / "simple_chat_store.json"
CHAT_DB_NAME = "rag_chat"
CHAT_COLLECTION_NAME = "messages"
MAX_HISTORY_MESSAGES = 12
_LOCK = threading.Lock()
_CLIENT: MongoClient | None = None


def normalize_session_id(session_id: str | None) -> str:
    """把浏览器传来的 session_id 处理成安全的 Mongo 查询 key。"""
    raw = (session_id or "default").strip() or "default"
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in raw)[:80]


def get_chat_collection():
    """获取用于存储聊天消息的 Mongo 集合。"""
    global _CLIENT
    if _CLIENT is None:
        with _LOCK:
            if _CLIENT is None:
                _CLIENT = MongoClient(MONGO_URI)

    collection = _CLIENT[CHAT_DB_NAME][CHAT_COLLECTION_NAME]
    collection.create_index(
        [("session_id", ASCENDING), ("created_at", ASCENDING)],
        name="session_created_at",
    )
    return collection


def message_role_to_string(role: MessageRole) -> str:
    """把 LlamaIndex 的消息角色转换成便于入库的字符串。"""
    if role == MessageRole.USER:
        return "user"
    if role == MessageRole.ASSISTANT:
        return "assistant"
    return str(role.value if hasattr(role, "value") else role)


def string_to_message_role(role: str) -> MessageRole:
    """把数据库里的角色字符串转换回 LlamaIndex 的消息角色。"""
    if role == "user":
        return MessageRole.USER
    if role == "assistant":
        return MessageRole.ASSISTANT
    return MessageRole.USER


def load_history(session_id: str | None) -> list[ChatMessage]:
    """按 session_id 加载最近的聊天记录，并返回 ChatMessage 对象。"""
    key = normalize_session_id(session_id)
    migrate_legacy_simple_chat_store(key)
    collection = get_chat_collection()
    docs = list(
        collection.find({"session_id": key})
        .sort("created_at", -1)
        .limit(MAX_HISTORY_MESSAGES)
    )
    docs.reverse()

    return [
        ChatMessage(
            role=string_to_message_role(doc.get("role", "user")),
            content=doc.get("content", ""),
        )
        for doc in docs
    ]


def migrate_legacy_simple_chat_store(session_key: str) -> None:
    """把旧 SimpleChatStore 文件里的历史记录按会话迁移到 Mongo。"""
    if not LEGACY_CHAT_STORE_PATH.exists():
        return

    collection = get_chat_collection()
    if collection.count_documents({"session_id": session_key}, limit=1):
        return

    legacy_store = SimpleChatStore.from_persist_path(str(LEGACY_CHAT_STORE_PATH))
    legacy_messages = legacy_store.get_messages(session_key)
    if not legacy_messages:
        return

    now = datetime.now(timezone.utc)
    docs = [
        {
            "session_id": session_key,
            "role": message_role_to_string(message.role),
            "content": message.content or "",
            "created_at": now,
            "migrated_from": "simple_chat_store",
        }
        for message in legacy_messages[-MAX_HISTORY_MESSAGES:]
        if message.content
    ]
    if docs:
        collection.insert_many(docs)


def serialize_history(session_id: str | None) -> list[dict[str, str]]:
    """把聊天历史转换成 demo.html 可以直接渲染的数据结构。"""
    messages = load_history(session_id)
    history = []
    for message in messages[-MAX_HISTORY_MESSAGES:]:
        content = (message.content or "").strip()
        if not content:
            continue

        if message.role == MessageRole.USER:
            role = "user"
        elif message.role == MessageRole.ASSISTANT:
            role = "assistant"
        else:
            continue

        history.append({"role": role, "content": content})

    return history


def append_exchange(session_id: str | None, user_message: str, assistant_message: str) -> None:
    """追加一轮用户与助手的对话，并裁剪过旧的消息。"""
    key = normalize_session_id(session_id)
    collection = get_chat_collection()
    now = datetime.now(timezone.utc)
    collection.insert_many(
        [
            {
                "session_id": key,
                "role": message_role_to_string(MessageRole.USER),
                "content": user_message,
                "created_at": now,
            },
            {
                "session_id": key,
                "role": message_role_to_string(MessageRole.ASSISTANT),
                "content": assistant_message,
                "created_at": datetime.now(timezone.utc),
            },
        ]
    )

    extra_count = collection.count_documents({"session_id": key}) - MAX_HISTORY_MESSAGES
    if extra_count > 0:
        old_docs = (
            collection.find({"session_id": key}, {"_id": 1})
            .sort("created_at", ASCENDING)
            .limit(extra_count)
        )
        collection.delete_many({"_id": {"$in": [doc["_id"] for doc in old_docs]}})


def format_history_for_prompt(history: list[ChatMessage]) -> str:
    """把聊天历史格式化成可插入 RAG prompt 的普通文本。"""
    if not history:
        return "无"

    lines = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        role = "用户" if message.role == MessageRole.USER else "助手"
        content = (message.content or "").strip()
        if content:
            lines.append(f"{role}: {content}")

    return "\n".join(lines) or "无"
