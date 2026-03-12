"""
第四课：Agent 工具 (Tools)
==========================
工具是 Agent 的"手脚"，让 Agent 能够执行实际操作
"""

import os

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic.types import SecretStr

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    aapi_key = str(os.getenv("ZHIPU_API_KEY"))
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=SecretStr(aapi_key),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ==================== 定义工具 ====================


@tool
def get_weather(city: str) -> str:
    """
    获取指定城市的天气信息

    Args:
        city: 城市名称，如"北京"、"上海"

    Returns:
        城市的天气描述
    """
    # 模拟天气 API（实际项目中会调用真实 API）
    weather_data = {
        "北京": "晴天，温度 18°C，空气质量良好",
        "上海": "多云，温度 22°C，有轻微雾霾",
        "深圳": "小雨，温度 26°C，湿度较高",
    }
    return weather_data.get(city, f"未找到 {city} 的天气信息")


@tool
def calculate(expression: str) -> str:
    """
    计算数学表达式

    Args:
        expression: 数学表达式，如 "2 + 3 * 4"

    Returns:
        计算结果
    """
    try:
        result = eval(expression)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {str(e)}"


@tool
def search_web(query: str) -> str:
    """
    在网络上搜索信息

    Args:
        query: 搜索关键词

    Returns:
        搜索结果摘要
    """
    return f"关于 '{query}' 的搜索结果：这是一个模拟的搜索结果。"


# ==================== 使用工具 ====================


def demo_tools():
    """演示直接调用工具"""
    print("直接调用工具:")
    print(f"  天气: {get_weather.invoke({'city': '北京'})}")
    print(f"  计算: {calculate.invoke({'expression': '123 * 456'})}")


def demo_llm_with_tools():
    """演示 LLM 理解和使用工具"""

    llm = get_llm(model="glm-4-flash")  # GLM-4-flash 支持工具调用
    tools = [get_weather, calculate, search_web]

    llm_with_tools = llm.bind_tools(tools)

    question = "北京今天天气怎么样？顺便帮我算一下 25 * 4"
    print(f"\n问题: {question}")

    response = llm_with_tools.invoke(question)

    print("\nLLM 决定调用的工具:")
    for tool_call in response.tool_calls:
        print(f"  - {tool_call['name']}: {tool_call['args']}")


if __name__ == "__main__":
    print("=" * 50)
    print("工具 (Tools) 示例")
    print("=" * 50)

    demo_tools()

    print("\n" + "=" * 50)
    print("LLM 理解工具")
    print("=" * 50)
    demo_llm_with_tools()
