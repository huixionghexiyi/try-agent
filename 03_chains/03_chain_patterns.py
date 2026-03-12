"""
Chain 实战模式
==============
常见的链式调用实战场景
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ==================== 1. Map-Reduce 模式 ====================

def demo_map_reduce():
    """
    Map-Reduce 模式:
    1. Map: 将输入拆分，分别处理
    2. Reduce: 合并所有结果
    """

    print("=" * 60)
    print("1. Map-Reduce 模式")
    print("=" * 60)

    # 模拟：对多个主题生成摘要，然后汇总
    topics = ["人工智能", "机器学习", "深度学习"]

    # Map: 为每个主题生成描述
    map_prompt = ChatPromptTemplate.from_template("用一句话介绍{topic}")
    map_chain = map_prompt | get_llm() | StrOutputParser()

    # 执行 Map
    descriptions = [map_chain.invoke({"topic": t}) for t in topics]
    print("各主题描述:")
    for t, d in zip(topics, descriptions):
        print(f"  {t}: {d}")

    # Reduce: 汇总所有描述
    combined = "\n".join([f"{t}: {d}" for t, d in zip(topics, descriptions)])
    reduce_prompt = ChatPromptTemplate.from_template(
        "将以下内容整合成一段连贯的介绍:\n{content}"
    )
    reduce_chain = reduce_prompt | get_llm() | StrOutputParser()

    final = reduce_chain.invoke({"content": combined})
    print(f"\n汇总结果:\n{final}")


# ==================== 2. 路由模式 ====================

def demo_router():
    """
    路由模式: 根据输入内容路由到不同的处理链
    """

    print("\n" + "=" * 60)
    print("2. 路由模式")
    print("=" * 60)

    # 定义不同领域的专家链
    tech_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是技术专家，用专业术语回答"),
        ("human", "{question}"),
    ])
    tech_chain = tech_prompt | get_llm() | StrOutputParser()

    life_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是生活顾问，用通俗易懂的语言回答"),
        ("human", "{question}"),
    ])
    life_chain = life_prompt | get_llm() | StrOutputParser()

    def route_question(question: str) -> str:
        """路由逻辑"""
        tech_keywords = ["代码", "编程", "算法", "软件", "API", "Python", "函数"]
        if any(kw in question for kw in tech_keywords):
            return "tech"
        return "life"

    # 测试路由
    questions = [
        "Python 如何实现单例模式？",
        "怎么做好吃的红烧肉？",
    ]

    for q in questions:
        route = route_question(q)
        chain = tech_chain if route == "tech" else life_chain
        result = chain.invoke({"question": q})
        print(f"问题: {q}")
        print(f"路由: {route}")
        print(f"回答: {result[:80]}...")
        print()


# ==================== 3. 增强-生成模式 (RAG-like) ====================

def demo_augment_generate():
    """
    增强-生成模式:
    1. 增强上下文
    2. 生成回复
    """

    print("=" * 60)
    print("3. 增强-生成模式 (简化的 RAG)")
    print("=" * 60)

    # 模拟知识库
    knowledge_base = {
        "Python": "Python 是一种高级编程语言，由 Guido van Rossum 创建。",
        "装饰器": "装饰器是 Python 的一种语法糖，用于修改函数行为。",
        "生成器": "生成器使用 yield 关键字，可以惰性生成序列。",
    }

    def retrieve_context(query: str) -> str:
        """检索相关上下文（简化版）"""
        for key, value in knowledge_base.items():
            if key in query:
                return value
        return "未找到相关信息"

    # 构建带上下文的链
    def augment_and_generate(query: str) -> str:
        # 1. 检索上下文
        context = retrieve_context(query)

        # 2. 增强后的 Prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", "基于以下上下文回答问题，如果上下文不相关则根据知识回答"),
            ("system", "上下文: {context}"),
            ("human", "{question}"),
        ])

        chain = prompt | get_llm() | StrOutputParser()
        return chain.invoke({"context": context, "question": query})

    # 测试
    questions = [
        "什么是 Python 装饰器？",
        "怎么用生成器？",
    ]

    for q in questions:
        result = augment_and_generate(q)
        print(f"问题: {q}")
        print(f"回答: {result}")
        print()


# ==================== 4. 验证-重试模式 ====================

def demo_validate_retry():
    """
    验证-重试模式:
    1. 生成结果
    2. 验证结果
    3. 如果不通过则重试
    """

    print("\n" + "=" * 60)
    print("4. 验证-重试模式")
    print("=" * 60)

    def generate_with_retry(topic: str, max_retries: int = 3) -> str:
        """带重试的生成"""
        prompt = ChatPromptTemplate.from_template(
            "生成一个关于{topic}的简短标题（不超过20字）。只输出标题，不要其他内容。"
        )
        chain = prompt | get_llm() | StrOutputParser()

        for attempt in range(max_retries):
            result = chain.invoke({"topic": topic}).strip()

            # 验证：长度不超过20字
            if len(result) <= 20:
                print(f"第 {attempt + 1} 次成功: {result}")
                return result
            else:
                print(f"第 {attempt + 1} 次失败 (长度 {len(result)}): {result[:30]}...")

        return result  # 返回最后一次结果

    # 测试
    result = generate_with_retry("人工智能技术在医疗领域的应用")
    print(f"最终结果: {result}")


# ==================== 5. 总结 ====================

def show_summary():
    """展示链模式总结"""

    print("\n" + "=" * 60)
    print("链模式总结")
    print("=" * 60)

    summary = """
┌────────────────┬────────────────────────────────────────────────┐
│ 模式           │ 适用场景                                       │
├────────────────┼────────────────────────────────────────────────┤
│ Map-Reduce     │ 批量处理多个输入，汇总结果                    │
│                │ 示例：批量翻译、多文档摘要                    │
├────────────────┼────────────────────────────────────────────────┤
│ 路由模式        │ 根据输入类型选择不同处理流程                  │
│                │ 示例：多领域问答、意图分类处理                │
├────────────────┼────────────────────────────────────────────────┤
│ 增强-生成       │ 需要外部知识增强的生成任务                    │
│ (RAG-like)     │ 示例：知识库问答、文档辅助生成                │
├────────────────┼────────────────────────────────────────────────┤
│ 验证-重试       │ 需要确保输出质量的场景                        │
│                │ 示例：格式验证、内容审核                        │
└────────────────┴────────────────────────────────────────────────┘

最佳实践:
1. 链应该是无状态的
2. 使用 RunnableParallel 并行处理提高效率
3. 合理使用 RunnableLambda 添加自定义逻辑
4. 复杂流程拆分成多个小链
"""
    print(summary)


if __name__ == "__main__":
    demo_map_reduce()
    demo_router()
    demo_augment_generate()
    demo_validate_retry()
    show_summary()
