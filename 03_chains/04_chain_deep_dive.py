"""
Chain 深度解析 - 与 LLM 的交互过程
===================================
通过实际例子展示 Chain 内部结构和 LLM 交互
"""

import os
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


def show_chain_anatomy():
    """展示 Chain 的解剖结构"""

    print("=" * 70)
    print("Chain 解剖：一个简单链的内部结构")
    print("=" * 70)

    diagram = """
                    Chain 内部结构
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │   chain = prompt | llm | parser                                 │
    │                                                                 │
    │   ┌──────────────────────────────────────────────────────────┐ │
    │   │  RunnableSequence                                         │ │
    │   │  ┌─────────┐   ┌─────────┐   ┌─────────┐                 │ │
    │   │  │ Prompt  │ → │   LLM   │ → │ Parser  │                 │ │
    │   │  │ (模板)  │   │ (模型)  │   │(输出解析)│                 │ │
    │   │  └────┬────┘   └────┬────┘   └────┬────┘                 │ │
    │   │       │             │             │                       │ │
    │   │   输入: dict    输入: str    输入: Message                │ │
    │   │   输出: str     输出: Message 输出: str                   │ │
    │   └──────────────────────────────────────────────────────────┘ │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    """
    print(diagram)


def show_llm_interaction():
    """展示与 LLM 的实际 HTTP 交互"""

    print("\n" + "=" * 70)
    print("与 LLM 的 HTTP 交互过程")
    print("=" * 70)

    # 创建链
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是翻译官"),
        ("human", "{text}"),
    ])
    llm = get_llm()
    parser = StrOutputParser()

    # 分步执行，展示每一步
    input_data = {"text": "你好世界"}

    print("\n【第 1 步：Prompt 处理】")
    print("-" * 50)
    prompt_output = prompt.invoke(input_data)
    print(f"输入: {input_data}")
    print(f"输出类型: {type(prompt_output).__name__}")
    print(f"输出内容:\n{prompt_output.to_string()}")

    print("\n【第 2 步：LLM 调用 - HTTP 请求】")
    print("-" * 50)
    print("发送到 API 的请求体:")
    # 模拟 API 请求格式
    api_request = {
        "model": "glm-4-flash",
        "messages": [
            {"role": "system", "content": "你是翻译官"},
            {"role": "user", "content": "你好世界"},
        ],
    }
    print(json.dumps(api_request, indent=2, ensure_ascii=False))

    print("\nLLM 响应:")
    llm_output = llm.invoke(prompt_output)
    print(f"响应类型: {type(llm_output).__name__}")
    print(f"响应内容: {llm_output.content}")

    print("\n【第 3 步：Parser 处理】")
    print("-" * 50)
    parser_output = parser.invoke(llm_output)
    print(f"输入类型: {type(llm_output).__name__}")
    print(f"输出类型: {type(parser_output).__name__}")
    print(f"输出内容: {parser_output}")


def show_complex_chain():
    """展示复杂 Chain 的结构"""

    print("\n" + "=" * 70)
    print("复杂 Chain 示例：多分支并行处理")
    print("=" * 70)

    diagram = """
    ┌─────────────────────────────────────────────────────────────────────┐
    │                    复杂 Agent 处理流程                               │
    │                                                                     │
    │   用户输入: "北京天气怎么样？顺便帮我算一下 25 * 4"                   │
    │                                                                     │
    │   ┌─────────────────────────────────────────────────────────────┐  │
    │   │                     意图识别链                               │  │
    │   │   [Prompt: 识别意图] → [LLM] → [Parser: 提取意图]            │  │
    │   └─────────────────────────────────────────────────────────────┘  │
    │                              │                                      │
    │                              ▼                                      │
    │   ┌─────────────────────────────────────────────────────────────┐  │
    │   │                   RunnableParallel (并行)                    │  │
    │   │  ┌───────────────┐              ┌───────────────┐          │  │
    │   │  │   天气链       │              │   计算链       │          │  │
    │   │  │ [Prompt]      │              │ [Prompt]      │          │  │
    │   │  │    ↓          │              │    ↓          │          │  │
    │   │  │ [LLM]         │              │ [LLM]         │          │  │
    │   │  │    ↓          │              │    ↓          │          │  │
    │   │  │ [get_weather] │              │ [calculator]  │          │  │
    │   │  └───────┬───────┘              └───────┬───────┘          │  │
    │   │          │                              │                   │  │
    │   │          └──────────────┬───────────────┘                   │  │
    │   │                         ▼                                   │  │
    │   │                   [合并结果]                                 │  │
    │   └─────────────────────────────────────────────────────────────┘  │
    │                              │                                      │
    │                              ▼                                      │
    │   ┌─────────────────────────────────────────────────────────────┐  │
    │   │                     整合回复链                               │  │
    │   │   [Prompt: 整合结果] → [LLM] → [Parser]                      │  │
    │   └─────────────────────────────────────────────────────────────┘  │
    │                              │                                      │
    │                              ▼                                      │
    │   输出: "北京今天晴天，18°C。25 * 4 = 100"                          │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘
    """
    print(diagram)


def demo_complex_chain():
    """演示复杂链的实际运行"""

    print("\n" + "=" * 70)
    print("实际运行：并行处理链")
    print("=" * 70)

    # 定义两个并行链
    weather_chain = (
        ChatPromptTemplate.from_template("{city}的天气如何？用一句话回答")
        | get_llm()
        | StrOutputParser()
    )

    calc_chain = (
        ChatPromptTemplate.from_template("计算 {expression}，只输出数字")
        | get_llm()
        | StrOutputParser()
    )

    # 并行执行
    parallel = RunnableParallel(
        weather=weather_chain,
        calculation=calc_chain,
    )

    # 执行
    input_data = {
        "city": "北京",
        "expression": "25 * 4",
    }

    print(f"\n输入: {input_data}")
    print("\n并行执行中...")

    result = parallel.invoke(input_data)

    print(f"\n天气链结果: {result['weather']}")
    print(f"计算链结果: {result['calculation']}")


def show_http_flow():
    """展示完整的 HTTP 交互流程"""

    print("\n" + "=" * 70)
    print("完整 HTTP 交互流程图")
    print("=" * 70)

    diagram = """
    ┌─────────────────────────────────────────────────────────────────────┐
    │                        HTTP 交互时序图                               │
    │                                                                     │
    │   你的代码                 LangChain                  智谱 API       │
    │      │                        │                          │          │
    │      │  chain.invoke({...})   │                          │          │
    │      │ ──────────────────────>│                          │          │
    │      │                        │                          │          │
    │      │                        │  1. Prompt 处理          │          │
    │      │                        │     - 模板渲染           │          │
    │      │                        │     - 生成 messages      │          │
    │      │                        │                          │          │
    │      │                        │  2. HTTP POST            │          │
    │      │                        │ ─────────────────────────>│          │
    │      │                        │                          │          │
    │      │                        │  Request:                │          │
    │      │                        │  {                       │          │
    │      │                        │    "model": "glm-4",     │          │
    │      │                        │    "messages": [...]     │          │
    │      │                        │  }                       │          │
    │      │                        │                          │          │
    │      │                        │                    3. LLM 处理      │
    │      │                        │                       - Tokenize   │
    │      │                        │                       - 推理       │
    │      │                        │                       - 生成       │
    │      │                        │                          │          │
    │      │                        │  4. HTTP Response        │          │
    │      │                        │ <─────────────────────────│          │
    │      │                        │                          │          │
    │      │                        │  Response:               │          │
    │      │                        │  {                       │          │
    │      │                        │    "choices": [{         │          │
    │      │                        │      "message": {...}    │          │
    │      │                        │    }]                    │          │
    │      │                        │  }                       │          │
    │      │                        │                          │          │
    │      │                        │  5. Parser 解析          │          │
    │      │                        │     - 提取 content       │          │
    │      │                        │     - 转换格式           │          │
    │      │                        │                          │          │
    │      │  返回: "结果字符串"     │                          │          │
    │      │ <──────────────────────│                          │          │
    │      │                        │                          │          │
    └─────────────────────────────────────────────────────────────────────┘

    关键点:
    1. Chain 内部自动处理了 Prompt 渲染 → HTTP 请求 → 响应解析
    2. 你只需要调用 invoke()，剩下的都是 Chain 处理
    3. 每个 Runnable 都有 invoke(), stream(), batch() 方法
    """
    print(diagram)


if __name__ == "__main__":
    show_chain_anatomy()
    show_llm_interaction()
    show_complex_chain()
    demo_complex_chain()
    show_http_flow()
