"""A fuller LlamaIndex RAG example.

This file keeps the local demo runnable on this machine, while showing the
missing production pieces:

- load documents from a data directory
- split documents into nodes
- build or reload a persisted vector index
- retrieve relevant context
- ask an LLM to generate the final answer

For a real RAG app, replace MockEmbedding with a real embedding model/API.
"""

from pathlib import Path
from typing import Any

import torch
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.node_parser import SentenceSplitter
from pydantic import PrivateAttr
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PERSIST_DIR = BASE_DIR / "storage-bge-small-zh-cpu"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"


class LocalTransformersLLM(CustomLLM):
    """Adapter that lets LlamaIndex call a local Transformers model as its LLM."""

    model_name: str = MODEL_NAME
    context_window: int = 2048
    num_output: int = 80

    _generator: Any = PrivateAttr()

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, local_files_only=True)
        self._generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=0 if torch.cuda.is_available() else -1,
        )

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.num_output,
            model_name=self.model_name,
        )

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        output = self._generator(
            prompt,
            max_new_tokens=self.num_output,
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            return_full_text=False,
        )[0]["generated_text"]
        return CompletionResponse(text=output.strip())

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        yield self.complete(prompt, formatted=formatted, **kwargs)


class LocalTransformersEmbedding(BaseEmbedding):
    """Use a local Transformers model to create real semantic embeddings.

    MockEmbedding only returns fake vectors, so retrieval quality is not meaningful.
    This adapter loads BAAI/bge-small-zh-v1.5 from Hugging Face and uses mean pooling
    over the last hidden states to produce normalized vectors for LlamaIndex.
    """

    model_name: str = EMBED_MODEL_NAME
    max_length: int = 512

    _tokenizer: Any = PrivateAttr()
    _model: Any = PrivateAttr()
    _device: torch.device = PrivateAttr()

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._device = self._select_device()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self._device)
        self._model.eval()

    def _select_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        # This Intel Mac may report partial MPS support, but it is unstable for
        # this embedding workload. Use CPU unless CUDA is available.
        return torch.device("cpu")

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self._device) for key, value in encoded.items()}

        with torch.no_grad():
            output = self._model(**encoded)

        token_embeddings = output.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1)
        masked_embeddings = token_embeddings * attention_mask
        summed = masked_embeddings.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)
        embeddings = summed / counts
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().tolist()

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed_texts([query])[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed_texts([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed_texts(texts)


def configure_llama_index() -> None:
    """Configure global LlamaIndex components.

    配置Embedding model 以及 LLM

    Settings.embed_model controls retrieval quality. MockEmbedding is only for
    local demos; production RAG should use a real embedding model or API.
    Settings.llm controls final answer generation.
    """

    Settings.embed_model = LocalTransformersEmbedding()
    Settings.llm = LocalTransformersLLM()
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)


def ensure_demo_data() -> None:
    """Create a small local corpus so the example runs without extra files."""

    DATA_DIR.mkdir(exist_ok=True)
    # 检查有没有存储测试数据的文件夹
    demo_file = DATA_DIR / "llama-index-notes.md"
    if demo_file.exists():
        return
    # 如果没有这个文件夹自己写一个进去
    demo_file.write_text(
        """# LlamaIndex RAG Notes

LlamaIndex can be used to build RAG applications.
It helps load documents, split documents into chunks, build vector indexes,
retrieve relevant context, and connect the retrieved context to an LLM.

Typical use cases include enterprise knowledge base Q&A, customer support
assistants, document search, internal policy assistants, and personal note Q&A.

A production RAG system should use a real embedding model, persist indexes,
track document updates, handle permissions, and expose an API or UI.
""",
        encoding="utf-8",
    )


def load_documents():
    """Read all supported files from DATA_DIR."""

    return SimpleDirectoryReader(input_dir=DATA_DIR).load_data()


def build_or_load_index() -> VectorStoreIndex:
    """Load a persisted index if it exists; otherwise build and persist one."""

    if PERSIST_DIR.exists():
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        return load_index_from_storage(storage_context)

    documents = load_documents()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    return index


def query_index(index: VectorStoreIndex, question: str) -> str:
    """Retrieve context from the index and generate a final answer."""

    query_engine = index.as_query_engine(similarity_top_k=3)
    response = query_engine.query(question)
    return str(response)


def inspect_retrieval(index: VectorStoreIndex, question: str) -> None:
    """Optional debug helper: print raw chunks retrieved before LLM generation."""

    retriever = index.as_retriever(similarity_top_k=3)
    results = retriever.retrieve(question)
    print("Retrieved chunks:")
    for idx, result in enumerate(results, start=1):
        print(f"\n--- Chunk {idx} ---")
        print(result.node.get_content())


def main() -> None:
    configure_llama_index()
    ensure_demo_data()

    index = build_or_load_index()
    question = "LlamaIndex 适合用来做哪些 RAG 场景？请给几个现实例子。"

    # Uncomment this when you want to see the raw retrieved chunks.
    # inspect_retrieval(index, question)

    answer = query_index(index, question)
    print(answer)


if __name__ == "__main__":
    main()
