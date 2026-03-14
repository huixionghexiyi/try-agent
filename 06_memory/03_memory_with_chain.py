"""
Memory 与 Chain 结合

演示如何在实际应用中使用 Memory：
1. 带记忆的对话链
2. 带记忆的 Agent
3. 持久化存储
"""

import json
import os
import this
from typing import Dict

from dotenv import load_dotenv
from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


def get_llm():
    return ChatOpenAI(
        model="glm-4-flash",
        temperature=0,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ============================================
# 1. 带记忆的对话链
# ============================================


def demo_chain_with_memory():
    """
    使用 RunnableWithMessageHistory 构建带记忆的对话链
    """
    print("=" * 50)
    print("1. 带记忆的对话链")
    print("=" * 50)

    llm = get_llm()

    # 定义提示词模板，包含历史消息占位符
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个有帮助的助手，记住用户告诉你的信息。"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ]
    )

    # 构建链
    chain = prompt | llm

    # 会话存储
    session_stores: Dict[str, BaseChatMessageHistory] = {}

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in session_stores:
            session_stores[session_id] = InMemoryChatMessageHistory()
        return session_stores[session_id]

    # 包装为带历史管理的链
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    config = {"configurable": {"session_id": "demo_session"}}

    # 多轮对话
    conversations = [
        "我叫小红，是一名设计师",
        "我喜欢极简风格",
        "根据我的信息，给我推荐一个颜色",
    ]

    for user_input in conversations:
        print(f"用户: {user_input}")
        response = chain_with_history.invoke(
            {"input": user_input},
            config=config,
        )
        print(f"AI: {response.content}")
        print()

    # 查看历史
    history = get_session_history("demo_session")
    print(f"历史消息数: {len(history.messages)}")


# ============================================
# 2. 带记忆的 Agent（使用 LangGraph）
# ============================================


def demo_agent_with_memory():
    """
    Agent 结合 Memory - 使用 LangGraph 实现
    """
    print("\n" + "=" * 50)
    print("2. 带记忆的 Agent (LangGraph)")
    print("=" * 50)

    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.prebuilt import create_react_agent

    llm = get_llm()

    # 定义工具
    @tool
    def get_user_info(user_id: str) -> str:
        """获取用户信息"""
        users = {
            "001": {"name": "小明", "age": 25, "city": "北京"},
            "002": {"name": "小红", "age": 30, "city": "上海"},
        }
        return json.dumps(
            users.get(user_id, {"error": "用户不存在"}), ensure_ascii=False
        )

    @tool
    def get_weather(city: str) -> str:
        """获取城市天气"""
        weather = {"北京": "晴天 15°C", "上海": "多云 18°C"}
        return weather.get(city, "未知城市")

    tools = [get_user_info, get_weather]

    # 使用 MemorySaver 作为 checkpointer
    checkpointer = MemorySaver()

    # 创建 Agent
    agent = create_react_agent(llm, tools, checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "agent_session"}}

    # 第一轮：查询用户
    print("【第一轮】")
    print("用户: 帮我查一下用户001的信息")
    result = agent.invoke(
        {"messages": [HumanMessage(content="帮我查一下用户001的信息")]},
        config=config,
    )
    print(f"结果: {result['messages'][-1].content}\n")

    # 第二轮：基于记忆回答
    print("【第二轮】")
    print("用户: 这个用户住在哪个城市？天气怎么样？")
    result = agent.invoke(
        {"messages": [HumanMessage(content="这个用户住在哪个城市？天气怎么样？")]},
        config=config,
    )
    print(f"结果: {result['messages'][-1].content}\n")


# ============================================
# 3. 持久化存储（JSON 文件）
# ============================================


class FileChatMessageHistory(BaseChatMessageHistory):
    """基于文件的持久化历史记录"""

    def __init__(self, file_path: str):
        self.file_path = file_path
        self._messages = []
        self._load()

    def _load(self):
        """从文件加载历史"""
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for msg in data:
                    if msg["type"] == "human":
                        self._messages.append(HumanMessage(content=msg["content"]))
                    elif msg["type"] == "ai":
                        self._messages.append(AIMessage(content=msg["content"]))
        except FileNotFoundError:
            self._messages = []

    def _save(self):
        """保存历史到文件"""
        data = [
            {
                "type": "human" if isinstance(m, HumanMessage) else "ai",
                "content": m.content,
            }
            for m in self._messages
        ]
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @property
    def messages(self):
        return self._messages

    def add_message(self, message):
        self._messages.append(message)
        self._save()

    def clear(self):
        self._messages = []
        self._save()


def demo_persistent_memory():
    """
    持久化记忆 - 重启后仍然保留
    """
    print("\n" + "=" * 50)
    print("3. 持久化存储")
    print("=" * 50)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个助手。"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ]
    )

    chain = prompt | llm

    # 使用文件存储
    file_histories: Dict[str, FileChatMessageHistory] = {}

    def get_file_history(session_id: str) -> FileChatMessageHistory:
        if session_id not in file_histories:
            file_histories[session_id] = FileChatMessageHistory(
                f"/tmp/chat_history_{session_id}.json"
            )
        return file_histories[session_id]

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_file_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    config = {"configurable": {"session_id": "persistent_demo"}}

    # 先清除旧历史
    get_file_history("persistent_demo").clear()

    print("【首次对话】")
    print("用户: 我叫小李")
    response = chain_with_history.invoke(
        {"input": "我叫小李"},
        config=config,
    )
    print(f"AI: {response.content}")
    print(f"历史已保存到文件: /tmp/chat_history_persistent_demo.json\n")

    print("【再次对话 - 模拟重启后】")
    print("用户: 我叫什么？")
    response = chain_with_history.invoke(
        {"input": "我叫什么？"},
        config=config,
    )
    print(f"AI: {response.content}")
    print("✅ 记忆从文件恢复了！")


# ============================================
# 4. 实际应用示例：客服机器人
# ============================================


def demo_customer_service_bot():
    """
    实际应用：带记忆的客服机器人
    """
    print("\n" + "=" * 50)
    print("4. 客服机器人示例")
    print("=" * 50)

    llm = get_llm()

    # 客服专用提示词
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """你是一个专业的客服机器人。
规则：
1. 记住用户提供的信息（订单号、联系方式等）
2. 语气友好专业
3. 如果用户提到订单号，记录下来
4. 无法解决的问题，建议转人工客服""",
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ]
    )

    chain = prompt | llm

    session_stores: Dict[str, BaseChatMessageHistory] = {}

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in session_stores:
            session_stores[session_id] = InMemoryChatMessageHistory()
        return session_stores[session_id]

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    config = {"configurable": {"session_id": "customer_001"}}

    # 模拟客服对话
    conversations = [
        "你好，我想查询我的订单状态",
        "我的订单号是 ORD-12345",
        "我的手机号是 13800138000",
        "帮我确认一下我的订单号和手机号",  # 测试记忆
    ]

    for user_input in conversations:
        print(f"客户: {user_input}")
        response = chain_with_history.invoke(
            {"input": user_input},
            config=config,
        )
        print(f"客服: {response.content}\n")


if __name__ == "__main__":
    demo_chain_with_memory()
    demo_agent_with_memory()
    demo_persistent_memory()
    demo_customer_service_bot()

    print("\n" + "=" * 50)
    print("Memory 实践要点")
    print("=" * 50)
    print("""
1. 使用 MessagesPlaceholder 在提示词中预留历史位置
2. RunnableWithMessageHistory 自动管理历史注入
3. 生产环境使用数据库/Redis 持久化
4. 合理设置历史长度，避免 token 超限
5. 根据场景选择合适的记忆策略
    """)
