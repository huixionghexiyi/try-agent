"""
Prompt 工程 - 系统提示词
===========================
系统提示词（System Prompt）是设定 AI 角色和行为的关键
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


def demo_basic_system_prompt():
    """基础系统提示词示例"""

    print("=" * 60)
    print("1. 基础系统提示词")
    print("=" * 60)

    llm = get_llm()

    # 不使用系统提示词
    print("\n[无系统提示词]")
    response = llm.invoke("你好，请用一句话介绍自己")
    print(f"回答: {response.content}")

    # 使用系统提示词
    print("\n[有系统提示词: 你是 Python 专家]")
    messages = [
        SystemMessage(content="你是一位 Python 专家，回答简洁专业，不超过30字。"),
        HumanMessage(content="什么是装饰器？"),
    ]
    response = llm.invoke(messages)
    print(f"回答: {response.content}")


def demo_role_prompts():
    """不同角色的系统提示词"""

    print("\n" + "=" * 60)
    print("2. 角色设定")
    print("=" * 60)

    roles = {
        "翻译官": "你是专业翻译官，将用户输入翻译成英文，保持原意和语气。",
        "代码审查员": "你是代码审查专家，指出代码中的问题并给出改进建议，回答简洁。",
        "老师": "你是耐心的编程老师，用简单的语言解释概念，给出代码示例。",
    }

    llm = get_llm(temperature=0.7)

    for role, prompt in roles.items():
        print(f"\n[角色: {role}]")
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content="什么是闭包？"),
        ]
        response = llm.invoke(messages)
        print(f"回答: {response.content}")


def demo_prompt_best_practices():
    """系统提示词最佳实践"""

    print("\n" + "=" * 60)
    print("3. 最佳实践")
    print("=" * 60)

    best_practices = """
系统提示词最佳实践：

1. 明确角色定义
   - 好: "你是 Python 专家"
   - 己: "你是一个助手"

2. 设定输出格式
   - 好: "回答不超过50字，使用代码示例"
   - 己: "详细回答用户问题"

3. 提供约束条件
   - 好: "只回答编程相关问题"
   - 己: "尽力帮助用户"

4. 给出示例（可选）
   - 好: "示例: 用户问'什么是列表'，回答'列表是...'"
   - 己: "根据情况灵活回答"

5. 多步任务说明
   - 好: "第一步分析问题，第二步给出方案，第三步提供代码"
   - 己: "帮助用户解决问题"
"""
    print(best_practices)


if __name__ == "__main__":
    demo_basic_system_prompt()
    demo_role_prompts()
    demo_prompt_best_practices()
