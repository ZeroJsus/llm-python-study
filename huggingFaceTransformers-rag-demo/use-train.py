# 使用训练后的数据
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint_path = "../output/checkpoint-5"

model = AutoModelForCausalLM.from_pretrained(checkpoint_path)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)

# 确保 pad_token 设置正确
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 示例 prompt
prompt = "你好?"

# 编码输入
inputs = tokenizer(prompt, return_tensors="pt")

# 生成回复
outputs = model.generate(
    inputs["input_ids"],
    max_new_tokens=50,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    pad_token_id=tokenizer.eos_token_id,
)

# 只取新生成的部分（去除输入的长度）
input_length = inputs["input_ids"].shape[1]
generated_tokens = outputs[0][input_length:]
response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

print(f"Prompt: {prompt}")
print(f"Response: {response}")

# 如果仍然为空，打印原始 token 序列看看
if not response:
    print("Generated token ids:", generated_tokens.tolist())