import logging
from logging.handlers import TimedRotatingFileHandler
import sys
import os


# 用于记录 当前模块是由谁执行的，创建一个模块级别的记录器
# logger = logging.getLogger(__name__)
# 不能增加__name__ 不然会设置为模块级别的 logger
logger = logging.getLogger()
logger.propagate = False   # 避免传播到根 logger 造成重复

def get_formatter():
    return logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def init_timed_rotating_file_handler(filename: str):
    handler = TimedRotatingFileHandler(
        filename=filename,
        # 每天的午夜进行更新
        when='midnight',
        interval=1,
        # 保留最近30个文件
        backupCount=30,
        encoding="utf-8"
    )
    handler.setFormatter(get_formatter())
    return handler


def logging_record(filename: str = "mylog.log", level = logging.DEBUG):
    # 避免重复添加 Handler
    if logger.handlers:
        print("日志处理器已存在，跳过重复初始化")
        return

    # 获取当前脚本所在的绝对路径，并构建日志文件的完整路径
    # script_dir = os.path.dirname(os.path.abspath(__file__))
    # 当前项目的main.py启动的目录
    script_dir = os.getcwd()
    log_dir = os.path.join(script_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)   # 确保目录存在
    log_file = os.path.join(log_dir, filename)

    handler = init_timed_rotating_file_handler(log_file)
    # 强制立即轮转 默认生成一条当前时间片的日志 不然目录中 只会有一个 mylog.log 分不清当前的时间
    # handler.doRollover()
    # 设置日志的记录级别 和 存储名称
    logger.setLevel(level)
    logger.addHandler(handler)
    print(f"日志文件将被创建在: {os.getcwd()}")
    logger.info("日志系统已启动，将在每天午夜轮转，保留最近30天日志")

# 可选：添加控制台输出（便于调试）
def add_console_handler():
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(get_formatter())
    logger.addHandler(console)
