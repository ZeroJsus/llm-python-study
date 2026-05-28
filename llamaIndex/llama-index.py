# 因为版本的差距 现在最新的版本使用 llama_index.core 而不是书上提供的方式来加载对应的功能

from pathlib import Path
from typing import Any

import torch
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.node_parser import SimpleNodeParser
from pydantic import PrivateAttr
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


BASE_DIR = Path(__file__).resolve().parent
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

# 不配置这个时，LlamaIndex 默认会尝试使用 OpenAI Embedding。
# 这里先用 MockEmbedding 让本地示例能跑通；真实 RAG 建议换成实际 embedding 模型或 API。
Settings.embed_model = MockEmbedding(embed_dim=384)
Settings.llm = LocalTransformersLLM()


# 步骤1: 加载数据
loader = SimpleDirectoryReader(input_files=[BASE_DIR / "README.md"])
documents = loader.load_data()

# 步骤2: 解析文档
parser = SimpleNodeParser.from_defaults(chunk_size=1024, chunk_overlap=20)
nodes = parser.get_nodes_from_documents(documents)

# 步骤3: 创建索引
index = VectorStoreIndex(nodes)

# 步骤4: 查询索引
query = "llama-index 的场景是什么，你能不能根据这个场景 举几个现实生活的例子来看看"
# 从索引里找出最相关的文本块，然后原样返回。所以你看到的是 README 里的完整 chunk，不是“llama-index 的特点是 xxx”这种自然语言答案。
# retriever = index.as_retriever(similarity_top_k=2)
# results = retriever.reieve(query)
# print("查询命中的文本块:")
# for result in results:
#     print(result.node.get_content())
query_engine = index.as_query_engine()
response = query_engine.query(query)
print(response)
