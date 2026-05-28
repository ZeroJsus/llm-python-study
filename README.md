# 设备硬件

2019 macbook pro
处理器是 2.6 GHz 6-Core Intel Core i7。
显卡是 AMD Radeon Pro 5500M 4 GB 以及 Intel UHD Graphics 630 1536 MB。
内存是 32 GB 2667 MHz DDR4。
硬盘是 1TB。


## 依赖版本

我的电脑是老电脑，对应的依赖需要固定为以下版本

"numpy<2"
"torch==2.1.2"
"transformers==4.20.2"

使用 Qwen/Qwen2.5-0.5B-Instruct 模型

## 注意

NVIDIA CUDA 与我当前的 AMD 显卡不兼容，不能使用 这个进行计算

## 扩展

合适。你的 2019 MacBook Pro 做 RAG 开发是够用的，只要“大模型生成”接外部 API，不在本机跑大模型。

  你的电脑适合承担这些部分：

  - 文档解析、切分 chunk
  - embedding 模型，轻量的话可本地跑，也可以直接接 API
  - 向量数据库，比如 Chroma、FAISS、LanceDB、Qdrant 本地版
  - RAG 后端服务，比如 FastAPI
  - 调用 OpenAI / DeepSeek / Qwen / Claude 等大模型 API 做生成

  不建议本机承担：

  - 本地跑 7B/14B/32B 大模型生成
  - 大规模训练或微调
  - 高并发推理服务

  推荐架构：

  你的 Mac
  文档上传 -> 文档切分 -> embedding -> 向量库检索 -> 调用大模型 API -> 返回答案

  如果你想省事，embedding 也可以直接用 API：

  OpenAI text-embedding-3-small / text-embedding-3-large
  或者 DashScope / SiliconFlow / DeepSeek 生态里的 embedding API

  这样你的电脑主要做“编排”和“检索”，压力很小，32GB 内存完全够开发和中小规模本地测试。

  你当前依赖里 torch + transformers 只适合以后做本地 embedding 或小模型实验。如果 RAG 直接接开放 API，甚至可以先不依赖 PyTorch，把重点放在：

  fastapi
  openai
  langchain 或 llama-index
  chromadb 或 faiss-cpu
  python-dotenv
  pypdf / unstructured

  所以结论是：你的电脑适合做 RAG 项目开发，关键是不要把本地大模型推理作为主路线。