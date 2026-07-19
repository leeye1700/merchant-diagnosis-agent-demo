"""
Demo 2: 一个能使用工具的 Agent
=============================================

这个 demo 展示 Agent 的核心：大模型 + 工具 = Agent

普通对话：你问 → 大模型答（只能靠它自己的知识）
Agent：  你问 → 大模型思考要不要用工具 → 用工具拿到真实数据 → 基于数据回答

关键区别：Agent 能"动手"，不只是"动嘴"。

这里的"工具"就是一段普通 Python 函数——
比如查天气、查路线、算数学题。
大模型自己决定：这个问题需不需要调工具？调哪个工具？参数填什么？

运行方式（在 VS Code 终端里）：
  cd src
  python agent_tool.py
"""

import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# ============================================================
# 准备工作：加载配置 + 创建客户端（和 Demo 1 一样）
# ============================================================
load_dotenv()

api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")
model_name = os.getenv("MODEL")

if not api_key or api_key == "sk-your-key-here":
    print("还没配置 API Key！请先配置 .env 文件")
    exit(1)

client = OpenAI(api_key=api_key, base_url=base_url)


# ============================================================
# 第 1 步：定义工具（就是普通的 Python 函数）
# ============================================================
# 这里定义两个工具函数，大模型会根据问题自己选要用哪个

def get_weather(city: str) -> str:
    """查询城市天气（这里用 mock 数据模拟，真实场景会调天气 API）"""
    weather_db = {
        "北京": "晴天，气温 25°C，微风",
        "上海": "多云，气温 28°C，湿度较大",
        "广州": "阵雨，气温 30°C",
        "杭州": "晴转多云，气温 26°C",
        "深圳": "多云，气温 29°C",
    }
    result = weather_db.get(city, f"暂无 {city} 的天气数据")
    return result


def calculate(expression: str) -> str:
    """安全地计算数学表达式"""
    try:
        # 只允许数字和基本运算符，防止恶意代码
        allowed = "0123456789+-*/.() "
        if all(c in allowed for c in expression):
            result = eval(expression)
            return f"{expression} = {result}"
        return "表达式包含不支持的字符"
    except Exception as e:
        return f"计算失败：{e}"


# ============================================================
# 第 2 步：把工具"描述"给大模型
# ============================================================
# 大模型看不到你的代码，它只看这个 JSON 描述
# 描述越清楚，大模型越知道什么时候该用这个工具

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如北京、上海",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持加减乘除",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 3.14 * 5 * 5 或 100 + 200",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

# 把函数名和实际函数对应起来，方便后面调用
available_functions = {
    "get_weather": get_weather,
    "calculate": calculate,
}


# ============================================================
# 第 3 步：Agent 的核心循环
# ============================================================
# 这就是 Agent 的"大脑循环"：
#   1. 大模型收到问题，决定要不要用工具
#   2. 如果要用工具，执行工具，把结果喂回给大模型
#   3. 大模型基于工具结果，生成最终回答

def run_agent(user_input: str):
    print(f"\n用户提问：{user_input}")
    print("-" * 50)

    # messages 记录整个对话过程，大模型靠它理解上下文
    messages = [
        {"role": "system", "content": "你是一个智能助手，可以查天气和做数学计算。请根据用户问题决定是否使用工具。"},
        {"role": "user", "content": user_input},
    ]

    # 第一次调用大模型：让它思考要不要用工具
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        tools=tools,
    )

    assistant_message = response.choices[0].message

    # 检查大模型是否决定调用工具
    if assistant_message.tool_calls:
        # 把大模型的决策加入对话记录
        messages.append(assistant_message)

        # 遍历大模型要调用的工具（可能一次调多个）
        for tool_call in assistant_message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            print(f"大模型决定调用工具：{func_name}({func_args})")

            # 执行真正的函数
            func = available_functions[func_name]
            result = func(**func_args)

            print(f"工具返回结果：{result}")

            # 把工具结果加入对话记录，大模型需要看到
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

        # 第二次调用大模型：让它基于工具结果生成最终回答
        final_response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=tools,
        )
        final_reply = final_response.choices[0].message.content
    else:
        # 大模型觉得不需要用工具，直接回答
        final_reply = assistant_message.content

    print("-" * 50)
    print(f"Agent 最终回答：{final_reply}")
    print("=" * 50)
    return final_reply


# ============================================================
# 第 4 步：运行几个测试用例
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("Agent Demo - 工具调用演示")
    print("=" * 50)

    # 测试 1：需要查天气的问题（大模型应该调用 get_weather）
    run_agent("北京今天天气怎么样？")

    # 测试 2：需要计算的问题（大模型应该调用 calculate）
    run_agent("帮我算一下 3.14 乘以 5 的平方是多少？")

    # 测试 3：不需要工具的问题（大模型应该直接回答）
    run_agent("什么是人工智能？")
