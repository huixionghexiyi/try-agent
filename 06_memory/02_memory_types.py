"""
Memory 进阶：不同类型的记忆策略

1. ConversationBufferMemory - 完整保留所有对话
2. ConversationBufferWindowMemory - 滑动窗口
3. ConversationTokenBufferMemory - 按 token 限制
4. ConversationSummaryMemory - LLM 自动总结

注意：langchain_classic.memory 包含这些传统实现
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import os
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    return ChatOpenAI(
        model="glm-4-flash",
        temperature=0,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ============================================
# 1. 完整缓冲记忆（无限制）
# ============================================

def demo_full_buffer():
    """
    完整保留所有对话历史
    优点：信息完整
    缺点：长对话会消耗大量 token
    """
    print("=" * 50)
    print("1. 完整缓冲记忆")
    print("=" * 50)

    llm = get_llm()
    history = InMemoryChatMessageHistory()

    # 多轮对话
    inputs = [
        "我的猫叫咪咪",
        "它3岁了",
        "它喜欢吃鱼",
        "它是什么颜色的？",  # AI 无法回答（没说过）
    ]

    for user_input in inputs:
        # 添加用户消息
        history.add_user_message(user_input)

        # 调用 LLM
        messages = list(history.messages)
        response = llm.invoke(messages)

        # 添加 AI 回复
        history.add_ai_message(response.content)

        print(f"用户: {user_input}")
        print(f"AI: {response.content}")
        print(f"  [历史消息数: {len(history.messages)}]")
        print()

    print("⚠️ 完整缓冲在长对话中会消耗大量 token")


# ============================================
# 2. 滑动窗口记忆
# ============================================

class WindowMemory:
    """自定义滑动窗口记忆"""

    def __init__(self, window_size: int = 4):
        self.window_size = window_size
        self.messages = []

    def add_message(self, message):
        self.messages.append(message)
        # 裁剪到窗口大小
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size:]

    def get_messages(self):
        return self.messages.copy()


def demo_window_memory():
    """
    只保留最近 k 轮对话
    优点：控制 token 数量
    缺点：可能丢失重要信息
    """
    print("=" * 50)
    print("2. 滑动窗口记忆 (k=4)")
    print("=" * 50)

    llm = get_llm()
    memory = WindowMemory(window_size=4)

    inputs = [
        "我叫小明",
        "我25岁",
        "我住在北京",
        "我喜欢编程",
        "我是谁？",  # 应该还能记住
        "我住在哪里？",  # 可能忘记了（窗口外）
    ]

    for user_input in inputs:
        memory.add_message(HumanMessage(content=user_input))

        # 获取窗口内的消息
        messages = memory.get_messages()
        response = llm.invoke(messages)

        memory.add_message(AIMessage(content=response.content))

        print(f"用户: {user_input}")
        print(f"AI: {response.content}")
        print(f"  [窗口内消息: {len(memory.get_messages())}]")
        print()


# ============================================
# 3. Token 限制记忆
# ============================================

class TokenBufferMemory:
    """按 token 数量限制记忆"""

    def __init__(self, max_tokens: int = 500):
        self.max_tokens = max_tokens
        self.messages = []

    def count_tokens(self, text: str) -> int:
        # 简单估算：中文约 1.5 字/token，英文约 4 字符/token
        return len(text) // 2

    def add_message(self, message):
        self.messages.append(message)
        self._trim()

    def _trim(self):
        """裁剪到 token 限制内"""
        while self._total_tokens() > self.max_tokens and len(self.messages) > 1:
            self.messages.pop(0)  # 移除最旧的消息

    def _total_tokens(self) -> int:
        return sum(self.count_tokens(msg.content) for msg in self.messages)

    def get_messages(self):
        return self.messages.copy()


def demo_token_memory():
    """
    按 token 数量限制记忆
    优点：精确控制成本
    缺点：需要估算 token
    """
    print("=" * 50)
    print("3. Token 限制记忆 (max=100)")
    print("=" * 50)

    llm = get_llm()
    memory = TokenBufferMemory(max_tokens=100)

    inputs = [
        "你好",
        "请详细介绍一下 Python 编程语言",  # 较长回复
        "它有什么优点？",
        "第一个问题是什么？",
    ]

    for user_input in inputs:
        memory.add_message(HumanMessage(content=user_input))

        messages = memory.get_messages()
        response = llm.invoke(messages)

        memory.add_message(AIMessage(content=response.content))

        print(f"用户: {user_input}")
        print(f"AI: {response.content[:50]}...")
        print(f"  [当前 token 估算: {memory._total_tokens()}]")
        print()


# ============================================
# 4. 总结型记忆
# ============================================

def demo_summary_memory():
    """
    使用 LLM 总结之前的对话
    优点：保留关键信息，节省 token
    缺点：需要额外 LLM 调用
    """
    print("=" * 50)
    print("4. 总结型记忆")
    print("=" * 50)

    llm = get_llm()

    # 对话历史和总结
    full_history = []
    summary = ""

    SUMMARY_PROMPT = """请将以下对话内容总结为简洁的要点，保留关键信息：

对话内容：
{conversation}

总结："""

    inputs = [
        "我叫小明",
        "我今年25岁",
        "我在北京工作",
        "我是一名程序员",
        "总结一下你知道的关于我的信息",
    ]

    for i, user_input in enumerate(inputs):
        full_history.append(HumanMessage(content=user_input))

        # 如果有总结，先发送总结
        if summary:
            context = [SystemMessage(content=f"之前的对话总结: {summary}")]
            messages = context + full_history[-2:]  # 总结 + 最近一轮
        else:
            messages = full_history

        response = llm.invoke(messages)
        full_history.append(AIMessage(content=response.content))

        print(f"用户: {user_input}")
        print(f"AI: {response.content}")
        print()

        # 每 3 轮总结一次
        if (i + 1) % 3 == 0 and i < len(inputs) - 1:
            # 调用 LLM 生成总结
            conv_text = "\n".join([
                f"{'用户' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
                for m in full_history
            ])
            summary_response = llm.invoke(SUMMARY_PROMPT.format(conversation=conv_text))
            summary = summary_response.content
            print(f"  📝 生成总结: {summary[:100]}...")
            print()


# ============================================
# 5. 记忆类型对比
# ============================================

def compare_memory_types():
    """对比不同记忆类型的特点"""
    print("\n" + "=" * 50)
    print("记忆类型对比")
    print("=" * 50)

    comparison = """
| 记忆类型 | 优点 | 缺点 | 适用场景 |
|---------|------|------|---------|
| 完整缓冲 | 信息完整 | token 消耗大 | 短对话 |
| 滑动窗口 | 控制 token | 丢失历史 | 长对话 |
| Token 限制 | 精确控制 | 需要估算 | 成本敏感 |
| 总结型 | 保留关键信息 | 额外调用 | 超长对话 |
"""
    print(comparison)


if __name__ == "__main__":
    demo_full_buffer()
    demo_window_memory()
    demo_token_memory()
    demo_summary_memory()
    compare_memory_types()
