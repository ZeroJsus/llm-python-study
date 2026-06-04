import os
from dotenv import load_dotenv

# 将项目根目录中的 .env 中的配置信息加入到 env 中，可以使用 os.getenv(name) 进行对应值的获取
load_dotenv()

# 在使用 load_dotenv 之前获取到的是 None
# 在使用 load_dotenv 之后获取到的是 项目根目录中 .env 文件的里面的配置
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
# 获取当前系统的 Home 目录。这里获取出来是 /Users/rongxin
home_directory = os.getenv("HOME")

print("HOME 目录:", home_directory)
print("OPENAI_MODEL:", OPENAI_MODEL)
