# 使用模型通过公开的数据集 进行训练
import torch
from transformers import Trainer, TrainingArguments, AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

# 加载数据集。这里数据集中的字段 可以根据 hugging face dataset 页面中的字段确定有哪些字段
dataset = load_dataset("pixelsandpointers/better_daily_dialog")

# 取子集：只使用训练集的前 N 条（例如 10 条）
N = 10
small_train = dataset["train"].select(range(min(N, len(dataset["train"]))))
# 如果有验证集，也可以取前 200 条；如果没有则设为 None
if "validation" in dataset:
    small_eval = dataset["validation"].select(range(min(200, len(dataset["validation"]))))
else:
    small_eval = None

model_id = "Qwen/Qwen2.5-0.5B-Instruct"

# 加载分词器和模型
tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True)

# 数据预处理
def preprocess_function(examples):
    tokenized = tokenizer(
        examples["utterance"],
        truncation=True,
        padding="max_length",
        max_length=128, # 原来 512 现在修改到 128
    )
    # 复制 input_ids 作为 labels
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

# encoded_dataset = dataset.map(preprocess_function, batched=True)

# 只对子集进行计算
encoded_train = small_train.map(preprocess_function, batched=True)
if small_eval is not None:
    encoded_eval = small_eval.map(preprocess_function, batched=True)
else:
    encoded_eval = None

# 设置训练参数
training_args = TrainingArguments(
    use_cpu=True,
    # 训练后的模型 会存储到这个位置
    output_dir="../output",
    # evaluation_strategy="epoch",
    evaluation_strategy="epoch" if encoded_eval else "no",
    num_train_epochs=1, # 训练的轮数
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    logging_dir="./logs",
    save_steps=1, # 进行数据保存的步数
    save_total_limit=1,
)

# 创建微调的Trainer类实例
trainer = Trainer(
    model=model,
    args=training_args,
    # train_dataset=encoded_dataset["train"],
    # eval_dataset=encoded_dataset["validation"],
    train_dataset=encoded_train,
    eval_dataset=encoded_eval,
)

# 开始训练
trainer.train()

# --- 上面是训练 下面是训练之后的文本生成

# 评估训练之后的模型性能
results = trainer.evaluate()
print(results)

# 使用微调的模型进行文本生成
test_prompt = "给我讲一个关于龙和骑士的故事"
inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)

# 生成文本
with torch.no_grad():
    outputs = model.generate(
        inputs.input_ids,
        max_length=128,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.2,
        num_return_sequences=1,
    )

# 解码生成的文本
generated_prompt = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated_prompt)
