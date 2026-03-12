"""
Prompt 工程 - Few-shot Prompting
=================================
少样本提示：通过少量示例教会 AI 特定行为
"""

import os
from dotenv import load_dotenv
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


# ==================== Few-shot 示例 ====================

# 示例 1：情感分析
EXAMPLES_SENTIMENT = """
输入: 这部电影太棒了！
输出: 积极

输入: 服务态度很差
输出: 消极

输入: 产品一般般没什么特别的
输出: 中性
"""

# 示例 2：文本分类
EXAMPLES_CLASSIFY = """
输入: 请帮我预订一张机票
输出: 意图:订票

输入: 今天的天气怎么样？
输出: 意图:查天气

输入: 给我讲个笑话
输出: 意图:娱乐
"""


def demo_few_shot_sentiment():
    """Few-shot 示例：情感分析"""

    print("=" * 60)
    print("Few-shot 示例：情感分析")
    print("=" * 60)

    llm = get_llm()

    prompt = f"""
分析以下文本的情感倾向（积极/消极/中性）。

{EXAMPLES_SENTIMENT}

输入: {{input}}
输出:
"""

    test_cases = [
        "这个产品非常好用！",
        "太失望了，质量很差",
        "还行吧，一般般",
    ]

    for text in test_cases:
        response = llm.invoke(prompt.format(input=text))
        print(f"\n输入: {text}")
        print(f"输出: {response.content}")


def demo_few_shot_classify():
    """Few-shot 示例：意图分类"""

    print("\n" + "=" * 60)
    print("Few-shot 示例：意图分类")
    print("=" * 60)

    llm = get_llm()

    prompt = f"""
根据用户输入，判断用户的意图（订票/查天气/娱乐）。

{EXAMPLES_CLASSIFY}

输入: {{input}}
输出:
"""

    test_cases = [
        "帮我订一张明天去上海的机票",
        "今天北京天气怎么样",
        "给我讲个冷笑话",
    ]

    for text in test_cases:
        response = llm.invoke(prompt.format(input=text))
        print(f"\n输入: {text}")
        print(f"输出: {response.content}")


def show_few_shot_best_practices():
    """Few-shot 最佳实践"""

    print("\n" + "=" * 60)
    print("Few-shot 最佳实践")
    print("=" * 60)

    best_practices = """
1. 示例选择
   - 选择代表性的示例
   - 覆盖各种边界情况
   - 示例数量：2-5 个通常足够

2. 示例格式
   - 使用 "输入: ... 输出: ..." 格式
   - 保持输入输出的一致性
   - 示例之间用空行分隔

3. 适用场景
   - 输出格式固定
   - 任务分类
   - 风格迁移
   - 数据转换

4. 注意事项
   - 示例质量 > 数量
   - 避免歧义
   - 考虑边界情况

5. 与 System Prompt 配合
   - System Prompt 设定角色
   - Few-shot 提供具体示例
   - 两者结合效果更好
"""
    print(best_practices)


if __name__ == "__main__":
    demo_few_shot_sentiment()
    demo_few_shot_classify()
    show_few_shot_best_practices()
