"""
深入理解：Agent 的 HTTP 请求本质
==================================
展示 Agent 背后真实的 API 调用过程
"""

import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ZHIPU_API_KEY")
BASE_URL = os.getenv("ZHIPU_API_BASE")


def show_raw_request():
    """展示原始 HTTP 请求"""

    print("=" * 60)
    print("第一部分：原始 HTTP 请求")
    print("=" * 60)

    url = f"{BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    data = {
        "model": "glm-4-flash",
        "messages": [{"role": "user", "content": "1+1等于几？"}],
    }

    print("\n【请求 URL】")
    print(f"POST {url}")

    print("\n【请求 Headers】")
    for k, v in headers.items():
        if k == "Authorization":
            print(f"  {k}: Bearer {v[:20]}...")
        else:
            print(f"  {k}: {v}")

    print("\n【请求 Body】")
    print(json.dumps(data, indent=2, ensure_ascii=False))

    response = requests.post(url, headers=headers, json=data)

    print("\n【响应 Status】")
    print(f"  {response.status_code}")

    print("\n【响应 Body】")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))


def show_tool_call_flow():
    """展示 Agent 工具调用的完整流程"""

    print("\n" + "=" * 60)
    print("第二部分：Agent 工具调用流程（核心！）")
    print("=" * 60)

    url = f"{BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    # ========== 第一轮请求 ==========
    print("\n【第一轮请求】用户问：请用工具查询北京天气")
    print("-" * 40)

    messages_1 = [
        {
            "role": "system",
            "content": "你是一个助手。当用户询问天气时，必须使用 get_weather 工具来查询，不要直接回答。",
        },
        {"role": "user", "content": "请用工具查询北京天气"},
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "获取指定城市的实时天气信息",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "城市名称，如：北京、上海",
                        }
                    },
                    "required": ["city"],
                },
            },
        }
    ]

    data_1 = {
        "model": "glm-4-flash",
        "messages": messages_1,
        "tools": tools,
        "tool_choice": "auto",
    }

    print("\n请求 Body:")
    print(json.dumps(data_1, indent=2, ensure_ascii=False))

    response_1 = requests.post(url, headers=headers, json=data_1)
    result_1 = response_1.json()

    print("\n响应 Body:")
    print(json.dumps(result_1, indent=2, ensure_ascii=False))

    # 检查是否有工具调用
    if "choices" not in result_1 or not result_1["choices"]:
        print("\n>>> 错误：API 响应格式异常")
        return

    message = result_1["choices"][0]["message"]

    if "tool_calls" not in message or not message["tool_calls"]:
        print("\n>>> LLM 没有调用工具，直接回答了问题")
        if "content" in message:
            print(f">>> 回答: {message['content']}")
        return

    tool_call = message["tool_calls"][0]
    print(f"\n>>> LLM 决定调用工具: {tool_call['function']['name']}")
    print(f">>> 参数: {tool_call['function']['arguments']}")

    # ========== 第二轮请求 ==========
    print("\n" + "-" * 40)
    print("【第二轮请求】把工具执行结果发给 LLM")
    print("-" * 40)

    # 模拟工具执行结果
    tool_result = "北京今天晴天，温度18°C，空气质量良好"

    messages_2 = messages_1 + [
        message,  # LLM 的第一次回复（包含工具调用）
        {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": tool_result,
        },
    ]

    data_2 = {
        "model": "glm-4-flash",
        "messages": messages_2,
        "tools": tools,
        "tool_choice": "auto",
    }

    print("\n请求 Body:")
    print(json.dumps(data_2, indent=2, ensure_ascii=False))

    response_2 = requests.post(url, headers=headers, json=data_2)
    result_2 = response_2.json()

    print("\n响应 Body:")
    print(json.dumps(result_2, indent=2, ensure_ascii=False))

    if "choices" in result_2 and result_2["choices"]:
        final_message = result_2["choices"][0]["message"]
        if "content" in final_message:
            print(f"\n>>> 最终回答: {final_message['content']}")


def show_flow_diagram():
    """展示 Agent 工作流程图"""

    print("\n" + "=" * 60)
    print("第三部分：Agent 工作流程图")
    print("=" * 60)

    diagram = """
┌─────────────────────────────────────────────────────────────────┐
│                        Agent 工作流程                            │
└─────────────────────────────────────────────────────────────────┘

用户: "北京天气怎么样？"
         │
         ▼
┌─────────────────┐
│  第一轮 API 调用 │
│  发送用户问题    │
│  + 工具定义      │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  LLM 响应: {                        │
│    "tool_calls": [{                 │
│      "name": "get_weather",         │
│      "arguments": {"city": "北京"}  │
│    }]                               │
│  }                                  │
│  注意：此时没有 content！            │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  执行工具        │
│  get_weather    │
│  ("北京")       │
└────────┬────────┘
         │
         ▼ 返回: "北京今天晴天，18°C"
         │
┌─────────────────┐
│  第二轮 API 调用 │
│  messages = [    │
│    用户问题,     │
│    LLM工具调用,  │  ← 重要！要把第一次的响应也发回去
│    工具执行结果  │
│  ]               │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  LLM 响应: {                        │
│    "content": "北京今天晴天..."     │
│  }                                  │
│  有 content 了！这就是最终答案       │
└────────┬────────────────────────────┘
         │
         ▼
    返回给用户

核心要点:
1. Agent 可能需要多次 API 调用
2. 每次都要把完整对话历史发回去
3. LLM 通过 tool_calls 字段告诉你要执行什么工具
4. 工具结果通过 role=tool 的消息发回
"""
    print(diagram)


if __name__ == "__main__":
    # 展示原始请求
    show_raw_request()

    # 展示工具调用流程
    show_tool_call_flow()

    # 展示流程图
    show_flow_diagram()
