"""
第一课：LLM 基础调用
====================
了解如何使用 LangChain 调用 LLM，这是 Agent 的"大脑"
"""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 加载环境变量
load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """
    获取智谱 GLM 模型实例

    Args:
        model: 模型名称，可选：
            - glm-4-flash: 快速版本，便宜高效（推荐学习用）
            - glm-4: 标准版本
            - glm-4-plus: 增强版本
            - glm-4-air: 空闲资源版本，更便宜
        temperature: 温度参数，0 表示更确定性，1 表示更有创意
    """
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


def basic_call():
    """最简单的 LLM 调用"""
    llm = get_llm()

    response = llm.invoke("用一句话解释什么是 AI Agent？")

    print("回答:", response.content)
    print("\n--- 响应对象信息 ---")
    print(f"模型: {response.response_metadata.get('model_name', 'N/A')}")
    if token_usage := response.response_metadata.get("token_usage"):
        print(f"Token 使用: {token_usage}")


def stream_call():
    """流式输出 - 像打字机一样逐字显示"""
    llm = get_llm()

    print("流式输出: ")
    for chunk in llm.stream("讲一个 30 字以内的程序员笑话"):
        print(chunk.content, end="", flush=True)
    print("\n")


def with_system_prompt():
    """使用系统提示词设定角色"""
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm(temperature=0.7)

    messages = [
        SystemMessage(content="你是一个资深 Python 导师，回答简洁专业，不超过50字。"),
        HumanMessage(content="什么是装饰器？"),
    ]

    response = llm.invoke(messages)
    print("导师回答:", response.content)


if __name__ == "__main__":
    print("=" * 50)
    print("1. 基础调用 (智谱 GLM-4-flash)")
    print("=" * 50)
    basic_call()

    print("\n" + "=" * 50)
    print("2. 流式输出")
    print("=" * 50)
    stream_call()

    print("\n" + "=" * 50)
    print("3. 系统提示词")
    print("=" * 50)
    with_system_prompt()
