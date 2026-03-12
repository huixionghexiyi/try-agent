"""
Agent 完整演示
===============
展示 Agent 如何自动选择和执行工具
"""

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ==================== 定义工具 ====================


@tool
def get_weather(city: str) -> str:
    """
    获取指定城市的天气信息

    Args:
        city: 城市名称，如"北京"、"上海"、"深圳"
    """
    weather_data = {
        "北京": "晴天，温度 18°C，空气质量良好",
        "上海": "多云，温度 22°C，有轻微雾霾",
        "深圳": "小雨，温度 26°C，湿度较高",
        "广州": "阴天，温度 24°C",
    }
    return weather_data.get(city, f"未找到 {city} 的天气信息")


@tool
def calculate(expression: str) -> str:
    """
    计算数学表达式

    Args:
        expression: 数学表达式，如 "2 + 3 * 4"
    """
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {str(e)}"


@tool
def get_time() -> str:
    """获取当前时间"""
    from datetime import datetime

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# 退出信号，用于中断会话
EXIT_REQUESTED = False


@tool
def exit_conversation() -> str:
    """
    结束当前对话会话。

    当用户表示要离开、退出、结束对话、再见、拜拜等意图时调用此工具。
    调用后会中断当前会话。
    """
    global EXIT_REQUESTED
    EXIT_REQUESTED = True
    return "会话已结束，再见！"


# ==================== 创建并运行 Agent ====================


def demo_agent():
    """演示 Agent 自动选择工具"""

    print("=" * 60)
    print("Agent 自动选择工具演示")
    print("=" * 60)

    llm = get_llm()
    tools = [get_weather, calculate, get_time]

    # 使用 LangChain 1.2+ 新 API 创建 Agent
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="你是一个智能助手。根据用户的问题选择合适的工具来回答。",
    )

    # 测试问题列表
    questions = [
        "北京今天天气怎么样？",
        "帮我算一下 (100 + 200) * 3",
        "现在几点了？",
    ]

    for q in questions:
        print(f"\n问题: {q}")
        print("-" * 40)

        result = agent.invoke({"messages": [{"role": "user", "content": q}]})

        # 提取最终回答
        if result and "messages" in result:
            last_msg = result["messages"][-1]
            content = (
                last_msg.content if hasattr(last_msg, "content") else str(last_msg)
            )
            print(f"回答: {content}")


def interactive_agent():
    """交互式 Agent"""

    global EXIT_REQUESTED
    EXIT_REQUESTED = False

    print("\n" + "=" * 60)
    print("交互式 Agent")
    print("可以说 '退出'、'再见' 或直接让 Agent 调用退出工具来结束会话")
    print("=" * 60)

    llm = get_llm()
    tools = [get_weather, calculate, get_time, exit_conversation]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "你是一个智能助手。根据用户的问题选择合适的工具来回答。\n"
            "重要规则：\n"
            "- 当用户说 '退出'、'再见'、'拜拜'、'结束'、'不聊了' 等表示离开的意图时，"
            "必须立即调用 exit_conversation 工具，不要直接回复文字。\n"
            "- 不要只是说再见，而是要调用工具。"
        ),
    )

    while not EXIT_REQUESTED:
        user_input = input("\n你: ").strip()
        if not user_input:
            continue

        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": user_input}]}
            )

            if result and "messages" in result:
                last_msg = result["messages"][-1]
                content = (
                    last_msg.content if hasattr(last_msg, "content") else str(last_msg)
                )
                if content:
                    print(f"\nAgent: {content}")

            # 检查是否请求退出
            if EXIT_REQUESTED:
                print("\n>>> 会话已结束 <<<")
                break

        except Exception as e:
            print(f"错误: {e}")


if __name__ == "__main__":
    demo_agent()
    # interactive_agent()  # 取消注释进入交互模式
