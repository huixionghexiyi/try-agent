"""
Prompt 工程 - 提示词模板
=========================
使用 ChatPromptTemplate 构建可复用的提示词
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


def demo_basic_template():
    """基础模板使用"""

    print("=" * 60)
    print("1. 基础 ChatPromptTemplate")
    print("=" * 60)

    template = ChatPromptTemplate.from_messages([
        ("system", "你是一个{role}，{style}回答。"),
        ("human", "{question}"),
    ])

    prompt = template.format(role="Python专家", style="简洁专业", question="什么是装饰器？")
    print(f"生成的提示词:\n{prompt.to_string()}")


def demo_template_with_placeholder():
    """带占位符的模板"""

    print("\n" + "=" * 60)
    print("2. 带 MessagesPlaceholder 的模板（用于 Agent）")
    print("=" * 60)

    template = ChatPromptTemplate.from_messages([
        ("system", "你是一个智能助手，可以使用提供的工具。"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),  # Agent 思考过程占位符
    ])

    prompt = template.format(input="北京天气怎么样？", agent_scratchpad=[])
    print(f"生成的提示词:\n{prompt.to_string()}")


def demo_template_best_practices():
    """模板最佳实践"""

    print("\n" + "=" * 60)
    print("3. 模板最佳实践")
    print("=" * 60)

    best_practices = """
1. 使用 from_messages() 构建结构化模板
   - 更清晰，易于维护
   - 支持变量替换

2. 常用占位符类型
   - {variable}: 简单变量
   - {agent_scratchpad}: Agent 思考过程
   - {chat_history}: 对话历史

3. 模板复用
   - 将常用模板定义为常量
   - 使用 partial() 方法创建变体

4. 安全提示
   - 使用 {style} 等占位符控制输出风格
   - 将复杂指令放在 system 消息中
"""
    print(best_practices)


if __name__ == "__main__":
    demo_basic_template()
    demo_template_with_placeholder()
    demo_template_best_practices()
