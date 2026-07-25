import json
import os

# 获取当前文件所在目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, 'config', 'worldConfig.json')

def load_config():
    """加载世界配置文件"""
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到配置文件 {CONFIG_PATH}")
        return {}
    except json.JSONDecodeError:
        print(f"错误: 配置文件 {CONFIG_PATH} 格式不正确")
        return {}

# 全局配置对象
config = load_config()
