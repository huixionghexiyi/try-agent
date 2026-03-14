"""
Chain 基础 - 链式调用
====================
Chain 是 LangChain 的核心概念，将多个组件串联起来形成处理流水线
"""

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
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


# ==================== 1. 最简单的链 ====================


def demo_simple_chain():
    """最简单的链：Prompt | LLM | OutputParser"""

    print("=" * 60)
    print("1. 简单链 (Prompt | LLM | OutputParser)")
    print("=" * 60)

    # 创建组件
    prompt = ChatPromptTemplate.from_template("给我讲一个关于{topic}的笑话")
    model = get_llm()
    output_parser = StrOutputParser()

    # 使用 | 操作符串联
    chain = prompt | model | output_parser

    # 调用链
    result = chain.invoke({"topic": "程序员"})
    print(f"结果: {result}")


# ==================== 2. 理解链的本质 ====================


def demo_chain_essence():
    """理解链的本质：Runnable 序列"""

    print("\n" + "=" * 60)
    print("2. 链的本质：Runnable 序列")
    print("=" * 60)

    """
    chain = prompt | model | output_parser

    等价于：

    RunnableSequence(steps=[prompt, model, output_parser])

    数据流:
    Input(dict) -> Prompt -> str -> LLM -> Message -> Parser -> str
    """

    prompt = ChatPromptTemplate.from_template("翻译成英文: {text}")
    model = get_llm()

    # 分步执行，理解数据流
    print("\n--- 分步执行 ---")

    # 步骤1: Prompt
    prompt_output = prompt.invoke({"text": "你好世界"})
    print(f"1. Prompt 输出: {prompt_output}")

    # 步骤2: LLM
    model_output = model.invoke(prompt_output)
    print(f"2. LLM 输出: {model_output.content}")

    # 步骤3: Parser
    parser = StrOutputParser()
    final_output = parser.invoke(model_output)
    print(f"3. Parser 输出: {final_output}")

    # 对比链式调用
    print("\n--- 链式调用 ---")
    chain = prompt | model | parser
    chain_result = chain.invoke({"text": "你好世界"})
    print(f"结果: {chain_result}")


# ==================== 3. 带 System Prompt 的链 ====================


def demo_chain_with_system():
    """带系统提示词的链"""

    print("\n" + "=" * 60)
    print("3. 带 System Prompt 的链")
    print("=" * 60)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一个专业的翻译官，将用户输入翻译成{target_lang}。只输出翻译结果，不要解释。",
            ),
            ("human", "{text}"),
        ]
    )

    model = get_llm()
    parser = StrOutputParser()

    chain = prompt | model | parser

    # 测试翻译
    texts = ["Hello, World!", "How are you today?", "I love programming"]

    for text in texts:
        result = chain.invoke({"text": text, "target_lang": "中文"})
        print(f"{text} -> {result}")


# ==================== 4. 链的复用 ====================


def demo_chain_reuse():
    """链的复用"""

    print("\n" + "=" * 60)
    print("4. 链的复用")
    print("=" * 60)

    # 定义一个可复用的翻译链
    def create_translation_chain(target_lang: str):
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", f"你是翻译官，将输入翻译成{target_lang}。只输出翻译结果。"),
                ("human", "{text}"),
            ]
        )
        return prompt | get_llm() | StrOutputParser()

    # 创建不同语言的翻译链
    en_to_zh = create_translation_chain("中文")
    zh_to_en = create_translation_chain("英文")
    en_to_ja = create_translation_chain("日语")

    # 使用
    print(en_to_zh.invoke({"text": "Good morning!"}))
    print(zh_to_en.invoke({"text": "早上好！"}))
    print(en_to_ja.invoke({"text": "Good morning!"}))


# ==================== 5. 流式输出 ====================


def demo_stream_chain():
    """链的流式输出"""

    print("\n" + "=" * 60)
    print("5. 链的流式输出")
    print("=" * 60)

    prompt = ChatPromptTemplate.from_template("用一句话介绍{topic}")
    model = get_llm()
    chain = prompt | model | StrOutputParser()

    print("流式输出: ")
    for chunk in chain.stream({"topic": "Python 语言"}):
        print(chunk, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    demo_simple_chain()
    demo_chain_essence()
    demo_chain_with_system()
    demo_chain_reuse()
    demo_stream_chain()
