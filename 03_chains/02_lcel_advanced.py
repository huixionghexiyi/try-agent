"""
LCEL 进阶 - Runnable 接口
==========================
深入理解 LangChain Expression Language (LCEL) 和 Runnable 接口
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
    RunnableBranch,
)

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ==================== 1. RunnablePassthrough ====================

def demo_passthrough():
    """RunnablePassthrough: 透传输入"""

    print("=" * 60)
    print("1. RunnablePassthrough - 透传输入")
    print("=" * 60)

    """
    Passthrough 用于：
    - 透传数据
    - 在 Parallel 中获取原始输入
    """

    # 简单透传
    chain = RunnablePassthrough()
    print(f"透传: {chain.invoke({'a': 1, 'b': 2})}")

    # 实际应用：在链中同时保留原始输入和生成结果
    prompt = ChatPromptTemplate.from_template("介绍 {topic}")
    model = get_llm()

    # 同时输出原始 topic 和 LLM 的回复
    chain = RunnableParallel(
        original_topic=RunnablePassthrough(),  # 保留原始输入
        description=prompt | model | StrOutputParser(),  # 生成描述
    )

    result = chain.invoke({"topic": "Python"})
    print(f"原始输入: {result['original_topic']}")
    print(f"生成描述: {result['description'][:50]}...")


# ==================== 2. RunnableParallel ====================

def demo_parallel():
    """RunnableParallel: 并行执行多个链"""

    print("\n" + "=" * 60)
    print("2. RunnableParallel - 并行执行")
    print("=" * 60)

    # 定义多个并行分支
    summary_chain = (
        ChatPromptTemplate.from_template("用一句话总结: {text}")
        | get_llm()
        | StrOutputParser()
    )

    sentiment_chain = (
        ChatPromptTemplate.from_template("分析情感（积极/消极/中性）: {text}")
        | get_llm()
        | StrOutputParser()
    )

    keywords_chain = (
        ChatPromptTemplate.from_template("提取3个关键词: {text}")
        | get_llm()
        | StrOutputParser()
    )

    # 并行执行
    parallel_chain = RunnableParallel(
        summary=summary_chain,
        sentiment=sentiment_chain,
        keywords=keywords_chain,
    )

    text = "这家餐厅的服务太差了，等了一个小时才上菜，食物也一般，不会再来了。"

    result = parallel_chain.invoke({"text": text})

    print(f"原文: {text}")
    print(f"总结: {result['summary']}")
    print(f"情感: {result['sentiment']}")
    print(f"关键词: {result['keywords']}")


# ==================== 3. RunnableLambda ====================

def demo_lambda():
    """RunnableLambda: 自定义处理函数"""

    print("\n" + "=" * 60)
    print("3. RunnableLambda - 自定义处理函数")
    print("=" * 60)

    def parse_length(text: str) -> dict:
        """计算文本长度"""
        return {"text": text, "length": len(text)}

    def format_output(data: dict) -> str:
        """格式化输出"""
        return f"文本 '{data['text'][:20]}...' 共 {data['length']} 个字符"

    # 使用 RunnableLambda 包装自定义函数
    chain = (
        RunnableLambda(parse_length)
        | RunnableLambda(format_output)
    )

    result = chain.invoke("这是一段测试文本，用于演示 RunnableLambda 的使用")
    print(result)

    # 更实际的例子：预处理 -> LLM -> 后处理
    def extract_code(text: str) -> str:
        """从文本中提取代码块"""
        import re
        match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
        return match.group(1) if match else text

    def add_explanation(code: str) -> str:
        """添加解释"""
        return f"# 代码示例\n{code}\n# 以上代码展示了..."

    code_chain = (
        RunnableLambda(extract_code)
        | ChatPromptTemplate.from_template("解释这段代码: {text}")
        | get_llm()
        | StrOutputParser()
    )

    test_input = """
请帮我解释这段代码：
```python
def hello(name):
    return f"Hello, {name}!"
```
"""

    result = code_chain.invoke(test_input)
    print(f"解释: {result[:100]}...")


# ==================== 4. RunnableBranch ====================

def demo_branch():
    """RunnableBranch: 条件分支"""

    print("\n" + "=" * 60)
    print("4. RunnableBranch - 条件分支")
    print("=" * 60)

    # 根据输入类型选择不同的处理链
    text_chain = (
        ChatPromptTemplate.from_template("总结这段文字: {input}")
        | get_llm()
        | StrOutputParser()
    )

    code_chain = (
        ChatPromptTemplate.from_template("解释这段代码: {input}")
        | get_llm()
        | StrOutputParser()
    )

    question_chain = (
        ChatPromptTemplate.from_template("回答这个问题: {input}")
        | get_llm()
        | StrOutputParser()
    )

    def classify_input(data: dict) -> str:
        """分类输入"""
        text = data.get("input", "")
        if "```" in text or "def " in text or "class " in text:
            return "code"
        elif "?" in text:
            return "question"
        else:
            return "text"

    branch = RunnableBranch(
        (lambda x: classify_input(x) == "code", code_chain),
        (lambda x: classify_input(x) == "question", question_chain),
        text_chain,  # 默认分支
    )

    # 测试不同输入
    inputs = [
        {"input": "今天天气很好，阳光明媚"},
        {"input": "什么是 Python 装饰器？"},
        {"input": "def hello():\n    print('world')"},
    ]

    for inp in inputs:
        result = branch.invoke(inp)
        print(f"输入: {inp['input'][:30]}...")
        print(f"结果: {result[:50]}...")
        print()


# ==================== 5. 链的组合模式 ====================

def show_chain_patterns():
    """展示链的组合模式"""

    print("=" * 60)
    print("5. 链的组合模式")
    print("=" * 60)

    patterns = """
┌─────────────────────────────────────────────────────────────────┐
│                    常见的链组合模式                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. 顺序链 (Sequential)                                         │
│     Input -> A -> B -> C -> Output                              │
│     chain = a | b | c                                            │
│                                                                 │
│  2. 并行链 (Parallel)                                            │
│     Input -> [A, B, C] -> Output (dict)                         │
│     chain = RunnableParallel(a=..., b=..., c=...)               │
│                                                                 │
│  3. 分支链 (Branch)                                              │
│     Input -> Condition -> [A | B | C] -> Output                 │
│     chain = RunnableBranch(...)                                  │
│                                                                 │
│  4. 嵌套链 (Nested)                                              │
│     Input -> A -> [B1, B2] -> C -> Output                       │
│     chain = a | RunnableParallel(b1=..., b2=...) | c            │
│                                                                 │
│  5. 循环链 (Loop) - 使用 RunnableLambda 实现                     │
│     while condition: Input -> A -> B                            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

关键 Runnable 类型:
- RunnablePassthrough: 透传数据
- RunnableParallel: 并行执行
- RunnableLambda: 自定义函数
- RunnableBranch: 条件分支
"""
    print(patterns)


if __name__ == "__main__":
    demo_passthrough()
    demo_parallel()
    demo_lambda()
    demo_branch()
    show_chain_patterns()
