# 使用模型解析文本的内容进行输出 -- 本地模型处理
import importlib.util
from pathlib import Path

import torch
from transformers import pipeline


def load_init_model():
    module_path = Path(__file__).with_name("init-models.py")
    spec = importlib.util.spec_from_file_location("init_model", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load model module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


init_model = load_init_model()
model = init_model.model
tokenizer = init_model.tokenizer

# 使用 pipline 调用本地模型 回答问题
text_generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1,  # 使用 GPU（如果可用）
    max_new_tokens=64,  # CPU 测试时先限制输出长度，避免等待过久
    temperature=0.7,  # 控制生成文本的随机性
    top_p=0.9,  # 核采样参数
    repetition_penalty=1.2,  # 防止重复生成
)

# 生成文本示例
prompt = "在很久很久以前，你是一个软件开发的工程师，你的目的是设计一个AI？"
generated_text = text_generator(prompt, num_return_sequences=1)
print(generated_text)
