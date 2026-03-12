"""
实战案例：研究助手 Agent
========================
一个能搜索网络、总结信息的实用 Agent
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


# ==================== 工具定义 ====================

@tool
def search_duckduckgo(query: str) -> str:
    """
    使用 DuckDuckGo 搜索信息

    Args:
        query: 搜索关键词
    """
    from duckduckgo_search import DDGS

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))

        if not results:
            return "未找到相关结果"

        output = []
        for r in results:
            output.append(f"- {r['title']}\n  {r['body'][:200]}...")

        return "\n\n".join(output)
    except Exception as e:
        return f"搜索出错: {str(e)}"


@tool
def save_to_file(content: str, filename: str) -> str:
    """
    将内容保存到文件

    Args:
        content: 要保存的内容
        filename: 文件名
    """
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"已保存到 {filename}"
    except Exception as e:
        return f"保存失败: {str(e)}"


# ==================== 创建研究助手 ====================

def create_research_agent():
    """创建研究助手 Agent"""

    llm = get_llm(model="glm-4-flash")
    tools = [search_duckduckgo, save_to_file]

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个专业的研究助手。
你可以搜索网络获取最新信息，并对信息进行分析总结。
回答要结构化，使用 Markdown 格式。"""),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=5)


def research(topic: str):
    """对某个主题进行研究"""
    agent = create_research_agent()

    query = f"请搜索并总结关于 '{topic}' 的最新信息，包括主要观点和发展趋势。"
    result = agent.invoke({"input": query})

    return result['output']


if __name__ == "__main__":
    print("🔍 研究助手 Agent (智谱 GLM-4)")
    print("-" * 40)

    topic = input("请输入你想研究的主题: ").strip()

    if topic:
        print(f"\n正在研究 '{topic}'...\n")
        result = research(topic)
        print("\n" + "=" * 60)
        print("研究结果:")
        print("=" * 60)
        print(result)
