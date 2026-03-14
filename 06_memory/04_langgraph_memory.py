"""
LangGraph 中的 Memory（新架构）

LangGraph 是 LangChain 的新一代 Agent 框架
使用 checkpointer 和 store 实现更灵活的记忆管理

核心概念：
1. checkpointer - 检查点，保存对话状态
2. store - 存储，保存长期记忆
3. thread_id - 线程 ID，区分不同会话
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, RemoveMessage
from typing import Optional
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
# 1. LangGraph 基础 Memory（使用 checkpointer）
# ============================================

def demo_langgraph_basic_memory():
    """
    LangGraph 基础记忆 - 使用 MemorySaver checkpointer
    """
    print("=" * 50)
    print("1. LangGraph 基础 Memory")
    print("=" * 50)

    llm = get_llm()

    # 定义 Agent 节点
    def call_model(state: MessagesState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    # 构建图
    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", call_model)
    workflow.add_edge(START, "agent")

    # 使用 MemorySaver 作为 checkpointer
    checkpointer = MemorySaver()

    # 编译图
    app = workflow.compile(checkpointer=checkpointer)

    # 配置线程 ID
    config = {"configurable": {"thread_id": "demo_thread_1"}}

    # 第一轮对话
    print("【第一轮】")
    print("用户: 我叫小华")
    result = app.invoke(
        {"messages": [HumanMessage(content="我叫小华")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}\n")

    # 第二轮对话 - 自动记住之前的内容
    print("【第二轮】")
    print("用户: 我叫什么？")
    result = app.invoke(
        {"messages": [HumanMessage(content="我叫什么？")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}\n")

    # 查看完整历史
    print(f"当前消息数: {len(result['messages'])}")


# ============================================
# 2. 多线程隔离
# ============================================

def demo_multi_thread():
    """
    多线程隔离演示
    不同 thread_id 的会话互不影响
    """
    print("\n" + "=" * 50)
    print("2. 多线程隔离")
    print("=" * 50)

    llm = get_llm()

    def call_model(state: MessagesState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", call_model)
    workflow.add_edge(START, "agent")

    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)

    # 线程 A
    config_a = {"configurable": {"thread_id": "thread_A"}}
    print("【线程 A】")
    print("用户: 我喜欢红色")
    result = app.invoke(
        {"messages": [HumanMessage(content="我喜欢红色")]},
        config=config_a,
    )
    print(f"AI: {result['messages'][-1].content}\n")

    # 线程 B
    config_b = {"configurable": {"thread_id": "thread_B"}}
    print("【线程 B】")
    print("用户: 我喜欢蓝色")
    result = app.invoke(
        {"messages": [HumanMessage(content="我喜欢蓝色")]},
        config=config_b,
    )
    print(f"AI: {result['messages'][-1].content}\n")

    # 回到线程 A
    print("【回到线程 A】")
    print("用户: 我喜欢什么颜色？")
    result = app.invoke(
        {"messages": [HumanMessage(content="我喜欢什么颜色？")]},
        config=config_a,
    )
    print(f"AI: {result['messages'][-1].content}\n")

    print("✅ 不同线程的记忆是隔离的！")


# ============================================
# 3. 带系统提示的 Agent
# ============================================

def demo_agent_with_system_prompt():
    """
    带系统提示的 Agent
    """
    print("\n" + "=" * 50)
    print("3. 带系统提示的 Agent")
    print("=" * 50)

    llm = get_llm()

    SYSTEM_PROMPT = """你是一个专业的技术顾问。
记住用户提到的所有技术偏好和项目信息。
回答要简洁专业。"""

    def call_model(state: MessagesState):
        # 在消息列表开头插入系统提示
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", call_model)
    workflow.add_edge(START, "agent")

    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "tech_consult"}}

    conversations = [
        "我在做一个 Python 项目",
        "使用 FastAPI 框架",
        "数据库用 PostgreSQL",
        "总结一下我的技术栈",
    ]

    for user_input in conversations:
        print(f"用户: {user_input}")
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        print(f"AI: {result['messages'][-1].content}\n")


# ============================================
# 4. 历史管理：删除旧消息
# ============================================

def demo_message_trimming():
    """
    历史管理：删除旧消息控制 token 数量
    """
    print("\n" + "=" * 50)
    print("4. 历史管理 - 删除旧消息")
    print("=" * 50)

    llm = get_llm()

    MAX_MESSAGES = 6  # 最多保留 6 条消息（3 轮对话）

    def call_model(state: MessagesState):
        messages = state["messages"]

        # 如果消息太多，删除最早的（保留最近的）
        if len(messages) > MAX_MESSAGES:
            # 删除最早的消息
            delete_messages = [RemoveMessage(id=m.id) for m in messages[:-MAX_MESSAGES]]
            return {"messages": delete_messages}

        response = llm.invoke(messages)
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", call_model)
    workflow.add_edge(START, "agent")

    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "trim_demo"}}

    # 多轮对话
    for i in range(1, 6):
        user_input = f"这是第 {i} 条消息"
        print(f"用户: {user_input}")
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        print(f"AI: {result['messages'][-1].content}")
        print(f"  [当前消息数: {len(result['messages'])}]")
        print()


# ============================================
# 5. 获取历史状态
# ============================================

def demo_get_state():
    """
    获取和检查历史状态
    """
    print("\n" + "=" * 50)
    print("5. 获取历史状态")
    print("=" * 50)

    llm = get_llm()

    def call_model(state: MessagesState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", call_model)
    workflow.add_edge(START, "agent")

    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "state_demo"}}

    # 进行几轮对话
    app.invoke(
        {"messages": [HumanMessage(content="我是小明")]},
        config=config,
    )
    app.invoke(
        {"messages": [HumanMessage(content="我25岁")]},
        config=config,
    )

    # 获取当前状态
    state = app.get_state(config)
    print("当前状态中的消息:")
    for i, msg in enumerate(state.values["messages"]):
        msg_type = "用户" if isinstance(msg, HumanMessage) else "AI"
        print(f"  {i+1}. [{msg_type}] {msg.content[:50]}...")

    # 获取状态历史（所有检查点）
    print("\n状态历史:")
    history = list(app.get_state_history(config))
    print(f"  共 {len(history)} 个检查点")


if __name__ == "__main__":
    demo_langgraph_basic_memory()
    demo_multi_thread()
    demo_agent_with_system_prompt()
    demo_message_trimming()
    demo_get_state()

    print("\n" + "=" * 50)
    print("LangGraph Memory 要点")
    print("=" * 50)
    print("""
1. checkpointer 保存对话状态
2. thread_id 区分不同会话
3. MemorySaver 适合开发，生产用 SqliteSaver/PostgresSaver
4. 可以获取和检查历史状态
5. 支持删除旧消息来控制 token
6. 使用 RemoveMessage 删除指定消息
    """)
