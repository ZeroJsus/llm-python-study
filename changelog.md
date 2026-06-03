# Changelog

## 2026-06-02 - 修复 RAG 对话接口的流式返回

### 背景

`demo.html` 通过 `EventSource` 调用后端接口：

```text
GET /self/?message=...
```

预期效果是后端逐 token 返回，前端逐步展示回复。但实际测试时，前端收到的是一个完整答案，看起来不是流式输出。

### 原来的问题

原实现依赖 LlamaIndex 的 query engine：

```python
query_engine = vector_index.as_query_engine(streaming=True)

def query(message):
    response = query_engine.query(message)
    response_gen = getattr(response, "response_gen", None)
    ...
```

虽然 `as_query_engine(streaming=True)` 返回的是 `StreamingResponse`，但实际测试发现：

```text
response_type StreamingResponse
after query 9.542
0 9.542 '完整回答...'
```

也就是说，`query_engine.query()` 等完整结果生成完之后才返回，`response.response_gen` 只 yield 了一个完整字符串。这样后端 SSE 即使逐个 `yield ServerSentEvent(...)`，也只能发出一个完整答案，前端无法看到真正的模型流式输出。

另外，之前如果使用下面写法，也会破坏流式：

```python
print(response)
return f"{response}"
```

原因是 `StreamingResponse.__str__()` 会遍历并消费 `response.response_gen`，把所有 token 拼成完整字符串。

### 修改方式

这次把生成流程从 `query_engine.query()` 改成了更可控的两步：

```text
Qdrant 检索 -> 拼接 RAG prompt -> llm.stream_complete() 逐 token 输出
```

核心代码变为：

```python
retriever = vector_index.as_retriever(similarity_top_k=3)

def query(message):
    nodes = retriever.retrieve(message)
    prompt = build_rag_prompt(message, nodes)

    for chunk in llm.stream_complete(prompt):
        token = getattr(chunk, "delta", None) or getattr(chunk, "text", "")
        if token:
            yield token
```

`main.py` 的 `/self/` 接口保持 SSE 输出：

```python
@app.get("/self/", response_class=EventSourceResponse)
def read_self(message: str):
    for token in query(message):
        yield ServerSentEvent(data=token, event="token")
    yield ServerSentEvent(data="[DONE]", event="done")
```

### 为什么这样改

这样改的核心原因是：`llm.stream_complete()` 是直接调用模型的流式接口，它能更真实地拿到模型生成过程中的 token；而当前项目里的 `query_engine.query(...).response_gen` 在实际运行中没有把底层 token 流透传出来。

手动拆成“检索”和“生成”之后，流式边界更清晰：

- `retriever.retrieve(message)` 只负责从 Qdrant 找相关文档。
- `build_rag_prompt(message, nodes)` 只负责拼接上下文和用户问题。
- `llm.stream_complete(prompt)` 只负责模型流式生成。
- FastAPI SSE 只负责把 token 推给浏览器。

这种实现更容易定位问题：如果以后又不流式，可以直接测试 `llm.stream_complete()`，判断是模型服务不支持流，还是 SSE/前端处理有问题。

### 验证结果

修改后直接测试 `query()`，已经可以看到逐 token 输出：

```text
0 6.746 '无法'
1 6.749 '从'
2 6.756 '资料'
3 6.773 '中'
4 6.791 '确定'
```

说明模型开始生成后，后端已经不是一次性返回完整答案。

需要注意：第一次 token 前仍然会等待几秒，这是正常的，因为前面还有 embedding、Qdrant 检索、prompt 组装和模型首 token 等待时间。这部分不是流式生成阶段。

### 使用提示

修改 Python 代码后需要重启 FastAPI 服务，否则浏览器访问到的还是旧进程里的代码：

```bash
RELOAD=1 python main.py
```

或先停止占用 `8000` 端口的旧进程，再运行：

```bash
python main.py
```
