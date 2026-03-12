"""
流式调用示例
================
展示如何实现流式输出
"""

import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ZHIPU_API_KEY")
BASE_URL = os.getenv("ZHIPU_API_BASE")


def stream_call():
    """流式调用示例"""

    url = f"{BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    data = {
        "model": "glm-4-flash",
        "messages": [{"role": "user", "content": "讲一个30字以内的程序员笑话"}],
        "stream": True,  # 开启流式输出
    }

    print("【流式输出】")
    print("-" * 40)

    response = requests.post(url, headers=headers, json=data, stream=True)

    last_chunk = None
    for line in response.iter_lines():
        if not line.strip():
            continue

        # 处理 SSE 格式：data: {...}
        line_text = line.decode("utf-8")
        if line_text.startswith("data:"):
            data_str = line_text[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                last_chunk = chunk
                if "choices" in chunk and chunk["choices"]:
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        print(content, end="", flush=True)
            except json.JSONDecodeError:
                pass

    print("\n")

    if last_chunk:
        print("【最后一个数据块】")
        print(json.dumps(last_chunk, indent=2, ensure_ascii=False))

    print("\n" + "=" * 60)


def show_stream_format():
    """展示流式响应的格式"""

    print("\n【流式响应格式说明】")
    print("-" * 40)

    explanation = """
流式输出的原理：

1. 普通请求：客户端发送请求 → 服务器处理完成 → 返回完整响应
   - 等待时间长
   - 一次性返回所有内容

2. 流式请求：客户端发送请求 → 服务器边生成边返回 → 客户端逐块接收
   - 响应快（首字延迟低）
   - 逐字显示效果

HTTP 实现方式：
- 使用 Server-Sent Events (SSE) 协议
- Content-Type: text/event-stream
- 响应体是一系列 "data: {...}\\n\\n" 格式的数据块

每个数据块示例：
data: {"choices":[{"delta":{"content":"你"}}]}
data: {"choices":[{"delta":{"content":"好"}}]}
data: {"choices":[{"delta":{"content":"！"}}]}
data: [DONE]

关键参数：
- stream: True  ← 告诉服务器使用流式响应
- requests.post(..., stream=True)  ← 告诉 requests 逐块读取响应
- response.iter_lines()  ← 逐行迭代响应内容
"""
    print(explanation)


if __name__ == "__main__":
    stream_call()
    show_stream_format()
