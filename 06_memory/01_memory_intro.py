"""
Memory 模块入门

Memory 的作用：让 Agent "记住" 之前的对话内容
LLM 本身是无状态的，每次调用都需要传入完整的对话历史

LangChain 提供了多种 Memory 实现：
1. ConversationBufferMemory - 保存所有对话
2. ConversationBufferWindowMemory - 只保留最近 k 轮
3. ConversationSummaryMemory - 用 LLM 总结对话
4. ConversationTokenBufferMemory - 按 token 数量限制
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import os
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    """获取 LLM 实例"""
    return ChatOpenAI(
        model="glm-4-flash",
        temperature=0,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ============================================
# 方式一：手动管理对话历史（最基础）
# ============================================

def demo_manual_memory():
    """
    手动管理对话历史
    这是最基础的实现方式，帮助你理解 Memory 的本质
    """
    print("=" * 50)
    print("方式一：手动管理对话历史")
    print("=" * 50)

    llm = get_llm()

    # 手动维护消息列表
    messages = [
        SystemMessage(content="你是一个友好的助手，记住用户告诉你的信息。")
    ]

    # 第一轮对话
    messages.append(HumanMessage(content="我叫小明，今年25岁"))
    response = llm.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print(f"用户: 我叫小明，今年25岁")
    print(f"AI: {response.content}")
    print()

    # 第二轮对话 - 测试记忆
    messages.append(HumanMessage(content="你还记得我叫什么名字吗？"))
    response = llm.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print(f"用户: 你还记得我叫什么名字吗？")
    print(f"AI: {response.content}")
    print()

    print(f"当前对话历史长度: {len(messages)} 条消息")


# ============================================
# 方式二：使用 InMemoryChatMessageHistory
# ============================================

# 存储不同会话的历史
session_stores = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """获取或创建会话历史"""
    if session_id not in session_stores:
        session_stores[session_id] = InMemoryChatMessageHistory()
    return session_stores[session_id]


def demo_runnable_with_history():
    """
    使用 RunnableWithMessageHistory 自动管理历史
    这是 LangChain 推荐的方式
    """
    print("\n" + "=" * 50)
    print("方式二：RunnableWithMessageHistory")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    llm = get_llm()

    # 需要使用带占位符的 prompt 模板
    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    # 构建链
    chain = prompt | llm

    # 包装链，自动处理历史
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    # 配置会话 ID
    config = {"configurable": {"session_id": "user_001"}}

    # 第一轮对话
    print("用户: 我喜欢喝咖啡")
    response = chain_with_history.invoke(
        {"input": "我喜欢喝咖啡"},
        config=config,
    )
    print(f"AI: {response.content}\n")

    # 第二轮对话 - 测试记忆
    print("用户: 我刚才说我喜欢什么？")
    response = chain_with_history.invoke(
        {"input": "我刚才说我喜欢什么？"},
        config=config,
    )
    print(f"AI: {response.content}\n")

    # 查看历史记录
    history = get_session_history("user_001")
    print(f"会话历史记录数: {len(history.messages)}")


# ============================================
# 方式三：带窗口限制的记忆
# ============================================

def demo_window_memory():
    """
    只保留最近 k 轮对话
    适用于长对话场景，避免 token 超限
    """
    print("\n" + "=" * 50)
    print("方式三：窗口限制记忆")
    print("=" * 50)

    llm = get_llm()
    messages = [
        SystemMessage(content="你是一个简洁的助手。")
    ]

    # 模拟多轮对话
    conversations = [
        "1+1等于几？",
        "再加1呢？",
        "再乘2呢？",
        "除以3呢？",
        "减2呢？",
    ]

    WINDOW_SIZE = 4  # 只保留最近 4 条消息（2 轮对话）

    for user_input in conversations:
        messages.append(HumanMessage(content=user_input))
        response = llm.invoke(messages)
        messages.append(AIMessage(content=response.content))

        print(f"用户: {user_input}")
        print(f"AI: {response.content}")

        # 窗口裁剪：保留 system + 最近 k 条消息
        if len(messages) > WINDOW_SIZE + 1:  # +1 是 system message
            messages = [messages[0]] + messages[-(WINDOW_SIZE):]

        print(f"  [当前历史长度: {len(messages)}]")
        print()


# ============================================
# 演示不同会话的隔离
# ============================================

def demo_session_isolation():
    """
    演示不同会话的记忆隔离
    """
    print("\n" + "=" * 50)
    print("会话隔离演示")
    print("=" * 50)

    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    chain = prompt | llm

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    # 用户 A 的会话
    config_a = {"configurable": {"session_id": "user_A"}}
    print("【用户 A 的会话】")
    print("用户: 我叫小红")
    response = chain_with_history.invoke(
        {"input": "我叫小红"},
        config=config_a,
    )
    print(f"AI: {response.content}\n")

    # 用户 B 的会话
    config_b = {"configurable": {"session_id": "user_B"}}
    print("【用户 B 的会话】")
    print("用户: 我叫小蓝")
    response = chain_with_history.invoke(
        {"input": "我叫小蓝"},
        config=config_b,
    )
    print(f"AI: {response.content}\n")

    # 回到用户 A - 测试记忆隔离
    print("【回到用户 A】")
    print("用户: 我叫什么？")
    response = chain_with_history.invoke(
        {"input": "我叫什么？"},
        config=config_a,
    )
    print(f"AI: {response.content}\n")

    print("✅ 不同会话的记忆是隔离的！")


if __name__ == "__main__":
    # 演示各种 Memory 方式
    demo_manual_memory()
    demo_runnable_with_history()
    demo_window_memory()
    demo_session_isolation()

    print("\n" + "=" * 50)
    print("Memory 要点总结")
    print("=" * 50)
    print("""
1. LLM 是无状态的，需要传入完整历史
2. RunnableWithMessageHistory 可以自动管理历史
3. 窗口限制可以避免 token 超限
4. 通过 session_id 实现多用户隔离
5. 生产环境需要持久化存储（数据库、Redis 等）
    """)
