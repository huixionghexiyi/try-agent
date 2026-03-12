"""
第五课：创建你的第一个 Agent
=============================
Agent = LLM + Tools + 循环执行

Agent 的核心能力：
1. 理解用户问题
2. 决定使用什么工具
3. 执行工具
4. 根据结果继续思考或给出最终答案
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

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
def get_current_time() -> str:
    """获取当前时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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
        return f"错误: {str(e)}"


@tool
def get_word_length(word: str) -> str:
    """
    获取单词或字符串的长度

    Args:
        word: 要计算长度的字符串
    """
    return f"'{word}' 的长度是 {len(word)} 个字符"


# ==================== 创建 Agent ====================

def create_simple_agent():
    """创建一个简单的 Agent"""

    # 1. 初始化 LLM (GLM-4-flash 支持工具调用)
    llm = get_llm(model="glm-4-flash")

    # 2. 准备工具列表
    tools = [get_current_time, calculate, get_word_length]

    # 3. 创建提示词模板
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个有用的助手。可以使用提供的工具来回答问题。"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    # 4. 创建 Agent
    agent = create_tool_calling_agent(llm, tools, prompt)

    # 5. 创建 Agent 执行器
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    return agent_executor


def run_agent():
    """运行 Agent"""
    agent = create_simple_agent()

    questions = [
        "现在几点了？",
        "帮我算一下 (123 + 456) * 2",
        "hello 这个单词有几个字母？",
    ]

    for q in questions:
        print("\n" + "=" * 60)
        print(f"问题: {q}")
        print("=" * 60)

        result = agent.invoke({"input": q})
        print(f"\n回答: {result['output']}")


def interactive_mode():
    """交互模式 - 和 Agent 对话"""
    agent = create_simple_agent()

    print("\n🤖 Agent 交互模式 (输入 'quit' 退出)")
    print("-" * 40)

    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() == 'quit':
            print("再见！")
            break

        if not user_input:
            continue

        try:
            result = agent.invoke({"input": user_input})
            print(f"\nAgent: {result['output']}")
        except Exception as e:
            print(f"错误: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("Agent 示例 (智谱 GLM-4)")
    print("=" * 60)

    # 运行预设问题
    run_agent()

    # 进入交互模式
    print("\n" + "=" * 60)
    interactive_mode()
