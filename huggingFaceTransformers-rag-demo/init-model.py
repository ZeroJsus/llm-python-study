# 初始化一个模型 这个初始化的模型 会被下载到本地执行
from transformers import AutoModelForCausalLM, AutoTokenizer

# 本地 CPU 测试先使用小模型，7B 模型对当前机器过重。
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# local_files_only 要求模型只使用本地参数
tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
