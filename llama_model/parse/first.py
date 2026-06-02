# from llama_cloud import LlamaCloud
#
# client = LlamaCloud()  # reads LLAMA_CLOUD_API_KEY
# file = client.files.create(file="doc.pdf", purpose="parse")
# result = client.parsing.parse(file_id=file.id, tier="agentic", version="latest")
# print(result.markdown.pages[0].markdown)

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.storage import StorageContext
from llama_index.core.storage.docstore import SimpleDocumentStore
from pydantic import PrivateAttr
from typing import Any
import torch

documents = SimpleDirectoryReader(
    input_dir="../assets",
    required_exts=[".pdf"]
).load_data()

print(f"成功加载 {len(documents)} 个文档")

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

class LocalTransformersLLM(CustomLLM):
    """把本地 Transformers 文本生成模型适配成 LlamaIndex 可调用的 LLM。

    LlamaIndex 的 query_engine 在生成最终答案时，会调用 Settings.llm.complete(prompt)。
    默认不配置 Settings.llm 时，它通常会尝试调用 OpenAI；这里显式接入本地
    Qwen2.5-0.5B-Instruct，避免依赖远程 API。
    """

    # LlamaIndex 会读取这些元数据，用于判断提示词上下文长度和最大输出长度。
    model_name: str = MODEL_NAME
    context_window: int = 2048
    num_output: int = 128

    # Transformers pipeline 不是 Pydantic 字段，放到 PrivateAttr 里避免被模型校验/序列化。
    _generator: Any = PrivateAttr()

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        # local_files_only=True 表示只从本地 Hugging Face 缓存加载，不联网下载。
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, local_files_only=True)

        # 创建文本生成 pipeline。当前 Intel Mac 没有 CUDA，所以通常会走 CPU。
        self._generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=0 if torch.cuda.is_available() else -1,
        )

    @property
    def metadata(self) -> LLMMetadata:
        # 让 LlamaIndex 知道这个本地 LLM 的基本能力。
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.num_output,
            model_name=self.model_name,
        )

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        # query_engine 检索到相关文本后，会拼成 prompt 传到这里生成最终回答。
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
        # LlamaIndex 要求自定义 LLM 实现流式接口；这里用非流式结果包装成一次 yield。
        yield self.complete(prompt, formatted=formatted, **kwargs)

Settings.embed_model = MockEmbedding(embed_dim=384)
Settings.llm = LocalTransformersLLM()

parser = SimpleNodeParser.from_defaults(chunk_size=1024, chunk_overlap=20)
nodes = parser.get_nodes_from_documents(documents)

# 创建一个存储 向量索引的上下文 - 这里是指定当前本地的索引文件存储的位置
# storageIndex = StorageContext.from_defaults(
#     persist_dir = "./storage"
# )

docStore = SimpleDocumentStore()
docStore.add_documents(nodes)
docStore.persist(
    persist_path="./storage"
)

index = VectorStoreIndex(nodes)
# index = VectorStoreIndex.from_documents(
#     documents = documents,
#     storage_context = storageIndex,
# )

# query = "根据提供的内容，看一下这里有没有Transformer的知识点？提供一下你找到的知识点的位置"

# query_engine = index.as_query_engine()
# response = query_engine.query(query)
# print(response)

