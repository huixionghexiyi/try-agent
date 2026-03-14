# Agent 开发学习笔记 - Day 2

## 概述

本文档记录了 LangChain Chain 的深入学习，包括：
- Chain 的基础概念和使用
- Chain 的内部结构和 LLM 交互过程
- 复杂链的并行处理
- Memory（记忆）模块的完整学习
- LangGraph 中的记忆管理

---

## 1. Chain 基础

### 1.1 最简单的链

Chain 是 LangChain 的核心概念，将多个组件串联起来形成处理流水线：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# 创建组件
prompt = ChatPromptTemplate.from_template("给我讲一个关于{topic}的笑话")
model = get_llm()
output_parser = StrOutputParser()

# 使用 | 操作符串联
chain = prompt | model | output_parser

# 调用链
result = chain.invoke({"topic": "程序员"})
```

**关键点**：
- `|` 操作符将多个 Runnable 组件串联
- 数据流：Input(dict) → Prompt → str → LLM → Message → Parser → str
- 每个 Runnable 都有 `invoke()`, `stream()`, `batch()` 方法

### 1.2 带 System Prompt 的链

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的翻译官，将用户输入翻译成{target_lang}。只输出翻译结果，不要解释。"),
    ("human", "{text}"),
])

chain = prompt | model | parser
result = chain.invoke({"text": "Hello, World!", "target_lang": "中文"})
```

### 1.3 链的复用

通过工厂函数创建可复用的链：

```python
def create_translation_chain(target_lang: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"你是翻译官，将输入翻译成{target_lang}。只输出翻译结果。"),
        ("human", "{text}"),
    ])
    return prompt | get_llm() | StrOutputParser()

en_to_zh = create_translation_chain("中文")
zh_to_en = create_translation_chain("英文")
```

### 1.4 流式输出

```python
for chunk in chain.stream({"topic": "Python 语言"}):
    print(chunk, end="", flush=True)
```

---

## 2. Chain 的内部结构

### 2.1 Chain 的解剖

```
┌─────────────────────────────────────────────────────────────────┐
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
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 与 LLM 的 HTTP 交互

**分步执行流程**：

1. **Prompt 处理**
   - 输入：`{"text": "你好世界"}`
   - 输出：`ChatPromptValue(messages=[...])`

2. **LLM 调用 - HTTP 请求**
   ```json
   {
     "model": "glm-4-flash",
     "messages": [
       {"role": "system", "content": "你是翻译官"},
       {"role": "user", "content": "你好世界"}
     ]
   }
   ```

3. **LLM 响应**
   - 响应类型：`AIMessage`
   - 响应内容：`"Hello World"`

4. **Parser 处理**
   - 输入类型：`AIMessage`
   - 输出类型：`str`

### 2.3 完整 HTTP 交互时序图

```
你的代码                 LangChain                  智谱 API
   │                        │                          │
   │  chain.invoke({...})   │                          │
   │ ──────────────────────>│                          │
   │                        │                          │
   │                        │  1. Prompt 处理          │
   │                        │  2. HTTP POST            │
   │                        │ ─────────────────────────>│
   │                        │                    3. LLM 处理
   │                        │  4. HTTP Response        │
   │                        │ <─────────────────────────│
   │                        │  5. Parser 解析          │
   │  返回: "结果字符串"     │                          │
   │ <──────────────────────│                          │
```

**关键点**：
- Chain 内部自动处理了 Prompt 渲染 → HTTP 请求 → 响应解析
- 你只需要调用 `invoke()`，剩下的都是 Chain 处理

---

## 3. 复杂 Chain：并行处理

### 3.1 RunnableParallel

使用 `RunnableParallel` 实现多分支并行处理：

```python
from langchain_core.runnables import RunnableParallel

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

result = parallel.invoke({"city": "北京", "expression": "25 * 4"})
# result = {"weather": "...", "calculation": "100"}
```

### 3.2 复杂 Agent 处理流程

```
用户输入: "北京天气怎么样？顺便帮我算一下 25 * 4"
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│                     意图识别链                               │
│   [Prompt: 识别意图] → [LLM] → [Parser: 提取意图]            │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│                   RunnableParallel (并行)                    │
│  ┌───────────────┐              ┌───────────────┐          │
│  │   天气链       │              │   计算链       │          │
│  │ [Prompt]      │              │ [Prompt]      │          │
│  │    ↓          │              │    ↓          │          │
│  │ [LLM]         │              │ [LLM]         │          │
│  │    ↓          │              │    ↓          │          │
│  │ [get_weather] │              │ [calculator]  │          │
│  └───────┬───────┘              └───────┬───────┘          │
│          │                              │                   │
│          └──────────────┬───────────────┘                   │
│                         ▼                                   │
│                   [合并结果]                                 │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│                     整合回复链                               │
│   [Prompt: 整合结果] → [LLM] → [Parser]                      │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
输出: "北京今天晴天，18°C。25 * 4 = 100"
```

---

## 4. Memory（记忆）模块

> **核心概念**：LLM 是无状态的，每次调用都需要传入完整的对话历史。Memory 的作用是自动管理这些历史消息。

### 4.1 Memory 的本质

**手动管理对话历史**（最基础）：

```python
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

messages = [
    SystemMessage(content="你是一个友好的助手，记住用户告诉你的信息。")
]

# 第一轮对话
messages.append(HumanMessage(content="我叫小明，今年25岁"))
response = llm.invoke(messages)
messages.append(AIMessage(content=response.content))

# 第二轮对话 - 测试记忆
messages.append(HumanMessage(content="你还记得我叫什么名字吗？"))
response = llm.invoke(messages)
```

**关键点**：
- LLM 本身不记忆，每次都要发送完整历史
- Memory 组件帮助自动管理这些历史消息

### 4.2 使用 RunnableWithMessageHistory

LangChain 推荐的方式：

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 带历史占位符的提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个有帮助的助手，记住用户告诉你的信息。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

chain = prompt | llm

# 会话存储
session_stores = {}

def get_session_history(session_id: str):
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

# 调用
config = {"configurable": {"session_id": "user_001"}}
response = chain_with_history.invoke({"input": "你好"}, config=config)
```

### 4.3 不同类型的 Memory 策略

| 记忆类型 | 优点 | 缺点 | 适用场景 |
|---------|------|------|---------|
| 完整缓冲 | 信息完整 | token 消耗大 | 短对话 |
| 滑动窗口 | 控制 token | 丢失历史 | 长对话 |
| Token 限制 | 精确控制 | 需要估算 | 成本敏感 |
| 总结型 | 保留关键信息 | 额外调用 | 超长对话 |

**滑动窗口实现**：

```python
class WindowMemory:
    def __init__(self, window_size: int = 4):
        self.window_size = window_size
        self.messages = []

    def add_message(self, message):
        self.messages.append(message)
        # 裁剪到窗口大小
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size:]
```

**总结型 Memory**：

```python
# 每 3 轮总结一次
if (i + 1) % 3 == 0 and i < len(inputs) - 1:
    # 调用 LLM 生成总结
    conv_text = "\n".join([
        f"{'用户' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in full_history
    ])
    summary_response = llm.invoke(SUMMARY_PROMPT.format(conversation=conv_text))
    summary = summary_response.content
```

### 4.4 会话隔离

通过 `session_id` 实现多用户隔离：

```python
# 用户 A 的会话
config_a = {"configurable": {"session_id": "user_A"}}
chain_with_history.invoke({"input": "我叫小红"}, config=config_a)

# 用户 B 的会话
config_b = {"configurable": {"session_id": "user_B"}}
chain_with_history.invoke({"input": "我叫小蓝"}, config=config_b)

# 回到用户 A - 记忆仍然保留
chain_with_history.invoke({"input": "我叫什么？"}, config=config_a)
```

### 4.5 持久化存储

**基于文件的持久化**：

```python
class FileChatMessageHistory(BaseChatMessageHistory):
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

    def add_message(self, message):
        self._messages.append(message)
        self._save()
```

---

## 5. LangGraph 中的 Memory

LangGraph 是 LangChain 的新一代 Agent 框架，使用 `checkpointer` 和 `store` 实现更灵活的记忆管理。

### 5.1 基础 Memory（使用 MemorySaver）

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph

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

# 调用
result = app.invoke(
    {"messages": [HumanMessage(content="我叫小华")]},
    config=config,
)
```

### 5.2 多线程隔离

```python
# 线程 A
config_a = {"configurable": {"thread_id": "thread_A"}}
app.invoke({"messages": [HumanMessage(content="我喜欢红色")]}, config=config_a)

# 线程 B
config_b = {"configurable": {"thread_id": "thread_B"}}
app.invoke({"messages": [HumanMessage(content="我喜欢蓝色")]}, config=config_b)

# 回到线程 A - 记忆仍然保留
app.invoke({"messages": [HumanMessage(content="我喜欢什么颜色？")]}, config=config_a)
```

### 5.3 历史管理：删除旧消息

```python
MAX_MESSAGES = 6  # 最多保留 6 条消息

def call_model(state: MessagesState):
    messages = state["messages"]

    # 如果消息太多，删除最早的
    if len(messages) > MAX_MESSAGES:
        delete_messages = [RemoveMessage(id=m.id) for m in messages[:-MAX_MESSAGES]]
        return {"messages": delete_messages}

    response = llm.invoke(messages)
    return {"messages": [response]}
```

### 5.4 获取历史状态

```python
# 进行几轮对话
app.invoke({"messages": [HumanMessage(content="我是小明")]}, config=config)
app.invoke({"messages": [HumanMessage(content="我25岁")]}, config=config)

# 获取当前状态
state = app.get_state(config)
print("当前状态中的消息:")
for i, msg in enumerate(state.values["messages"]):
    msg_type = "用户" if isinstance(msg, HumanMessage) else "AI"
    print(f"  {i+1}. [{msg_type}] {msg.content[:50]}...")

# 获取状态历史（所有检查点）
history = list(app.get_state_history(config))
print(f"共 {len(history)} 个检查点")
```

### 5.5 带 System Prompt 的 Agent

```python
SYSTEM_PROMPT = """你是一个专业的技术顾问。
记住用户提到的所有技术偏好和项目信息。
回答要简洁专业。"""

def call_model(state: MessagesState):
    # 在消息列表开头插入系统提示
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}
```

---

## 6. 实际应用：客服机器人

```python
# 客服专用提示词
prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的客服机器人。
规则：
1. 记住用户提供的信息（订单号、联系方式等）
2. 语气友好专业
3. 如果用户提到订单号，记录下来
4. 无法解决的问题，建议转人工客服"""),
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

# 模拟客服对话
conversations = [
    "你好，我想查询我的订单状态",
    "我的订单号是 ORD-12345",
    "我的手机号是 13800138000",
    "帮我确认一下我的订单号和手机号",  # 测试记忆
]
```

---

## 7. 关键收获

### Chain 部分
1. **Chain 是 Runnable 序列** - 使用 `|` 操作符串联
2. **数据流清晰** - dict → str → Message → str
3. **支持并行处理** - 使用 RunnableParallel
4. **HTTP 交互自动处理** - Chain 内部管理所有细节

### Memory 部分
1. **LLM 无状态** - 必须手动传入历史或使用 Memory 组件
2. **session_id 隔离** - 不同会话的记忆互不影响
3. **Token 控制** - 长对话需要限制历史长度
4. **持久化** - 生产环境用数据库/Redis
5. **LangGraph checkpointer** - 新架构的推荐方式

### 最佳实践
1. 使用 MessagesPlaceholder 在提示词中预留历史位置
2. RunnableWithMessageHistory 自动管理历史注入
3. 合理设置历史长度，避免 token 超限
4. 根据场景选择合适的记忆策略
5. 使用 checkpointer 保存对话状态

---

## 8. 项目结构更新

```
try-agent/
├── 03_chains/
│   ├── 01_basic_chains.py       # Chain 基础（修改）
│   └── 04_chain_deep_dive.py    # Chain 深度解析（新增）
├── 06_memory/                    # Memory 模块（新增目录）
│   ├── 01_memory_intro.py       # Memory 入门
│   ├── 02_memory_types.py       # 记忆类型对比
│   ├── 03_memory_with_chain.py # 与 Chain/Agent 结合
│   └── 04_langgraph_memory.py # LangGraph 记忆管理
├── learn01.md                    # Day 1 学习笔记
└── learn02.md                    # Day 2 学习笔记（本文档）
```

---

## 9. 下一步学习

- [x] Chain 基础和深度理解
- [x] Memory 模块完整学习
- [x] LangGraph checkpointer
- [ ] LangGraph 高级特性（条件边、循环等）
- [ ] 多 Agent 协作
- [ ] Agent 调试和监控
- [ ] 生产环境部署
