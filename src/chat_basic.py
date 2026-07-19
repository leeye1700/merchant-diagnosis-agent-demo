"""
Demo 1: 最简单的大模型对话
=============================================

这个脚本做一件事：把你说的话发给大模型，把大模型的回复打印出来。

别看它简单，这是所有 Agent 的地基——
你要理解"调用大模型 API"到底发生了什么：
  你输入文字 → 代码把它发给大模型的服务器 → 服务器返回回复 → 代码打印出来

运行方式（在 VS Code 终端里）：
  cd src
  python chat_basic.py
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# ============================================================
# 第 1 步：加载配置
# ============================================================
# load_dotenv() 会读取同目录下的 .env 文件，把里面的配置加载进来
# .env 文件里存着 API Key 这种敏感信息，不放进代码里是行业规范
load_dotenv()

# 从 .env 里读取三个关键配置
api_key = os.getenv("API_KEY")          # 你的 API 密钥
base_url = os.getenv("BASE_URL")        # 大模型服务的网址
model_name = os.getenv("MODEL")         # 用哪个模型（比如 qwen-plus）

# 检查一下密钥填了没
if not api_key or api_key == "sk-your-key-here":
    print("=" * 50)
    print("还没配置 API Key！")
    print("请先复制 .env.example 为 .env，填入真实密钥")
    print("=" * 50)
    exit(1)

# ============================================================
# 第 2 步：创建大模型客户端
# ============================================================
# 这行代码相当于"建立一条到大脑的通道"
# OpenAI 这个类不只连 OpenAI，通义千问、DeepSeek 等国产模型
# 只要兼容 OpenAI 接口，都能用同一个类，只需改 base_url
client = OpenAI(api_key=api_key, base_url=base_url)

# ============================================================
# 第 3 步：发送消息，获取回复
# ============================================================
# messages 是一个列表，里面每条消息有两个属性：
#   role    - 谁说的（"user"是你，"assistant"是大模型，"system"是设定）
#   content - 说了什么
response = client.chat.completions.create(
    model=model_name,
    messages=[
        # system 消息可选，用来给大模型设定一个"人设"
        {"role": "system", "content": "你是一个友好的助手，回答简洁明了。"},
        # user 消息就是你问的问题
        {"role": "user", "content": "你好！请用一句话解释什么是 AI Agent"},
    ],
)

# ============================================================
# 第 4 步：打印回复
# ============================================================
# response 里面包了好几层，真正的回复文字在这里：
reply = response.choices[0].message.content

print("=" * 50)
print("大模型回复：")
print("=" * 50)
print(reply)
print("=" * 50)
