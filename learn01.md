# Agent 开发学习笔记 - Day 1

## 概述

本文档记录了使用 LangChain 框架进行 Agent 开发的基础知识，包括：
- 智谱 GLM API 的调用方式
- Agent 底层 HTTP 请求原理
- 流式输出实现
- MCP 协议理解与实现
- LangChain 工具定义与使用
- Prompt 工程（系统提示词、模板、安全）

---

## 1. 智谱 GLM API 配置

智谱 GLM 提供 OpenAI 兼容的 API 端点：

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="glm-4-flash",  # 可选: glm-4, glm-4-plus, glm-4-air
    temperature=0,
    api_key="your-api-key",
    base_url="https://open.bigmodel.cn/api/paas/v4/",  # OpenAI 兼容端点
)
```

**关键点**：使用 OpenAI 兼容端点 `/api/paas/v4/`，而非 Anthropic 兼容端点。

---

## 2. Agent 底层 HTTP 调用原理

### 2.1 核心：多轮 API 调用

Agent 的工作方式是通过**多轮 HTTP 请求**完成的：

```
第一轮：发送用户问题 + 工具定义
    ↓
LLM 返回 tool_calls（决定调用什么工具）
    ↓
本地执行工具，获取结果
    ↓
第二轮：发送工具执行结果
    ↓
LLM 返回最终答案（content 字段）
```

### 2.2 关键要点

1. **每次请求都要发送完整对话历史** - LLM 是无状态的
2. **tool_calls 和 content 是互斥的** - 有工具调用时没有 content
3. **工具结果通过 `role: "tool"` 消息发回**

---

## 3. 流式输出实现

基于 **Server-Sent Events (SSE)** 协议：

```python
data = {
    "model": "glm-4-flash",
    "messages": [{"role": "user", "content": "讲个笑话"}],
    "stream": True  # 开启流式输出
}

response = requests.post(url, headers=headers, json=data, stream=True)

for line in response.iter_lines():
    if line.startswith("data:"):
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        chunk = json.loads(data_str)
        content = chunk["choices"][0]["delta"].get("content", "")
        print(content, end="", flush=True)
```

---

## 4. MCP (Model Context Protocol)

### 4.1 什么是 MCP

MCP 是一个**协议标准**，用于：
- 定义 LLM 与外部工具/资源的交互方式
- 标准化工具定义、调用、返回格式
- 支持本地 (stdio) 和远程 (SSE) 两种通信方式

### 4.2 MCP 核心方法

| 方法 | 说明 |
|------|------|
| `initialize` | 握手，返回服务器能力 |
| `tools/list` | 返回可用工具列表 |
| `tools/call` | 执行工具调用 |

---

## 5. LangChain 工具 (Tools)

### 5.1 四种工具定义方式

```python
# 方式一：@tool 装饰器（最常用）
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取城市天气信息"""
    return f"{city} 今天晴天"

# 方式二：@tool + Pydantic（推荐）
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="搜索关键词")
    max_results: int = Field(default=10, description="最大返回数量")

@tool("search", args_schema=SearchInput)
def search(query: str, max_results: int = 10) -> str:
    """搜索工具"""
    return f"搜索 '{query}'，返回 {max_results} 条"

# 方式三：StructuredTool（复杂逻辑）
from langchain_core.tools import StructuredTool

tool = StructuredTool(
    name="database",
    description="查询数据库",
    func=query_db,
    args_schema=DatabaseInput,
)

# 方式四：Tool 类（最基础，单字符串参数）
from langchain_core.tools import Tool

tool = Tool(
    name="calculator",
    description="计算数学表达式",
    func=lambda x: str(eval(x)),
)
```

### 5.2 Agent 使用工具（LangChain 1.2+）

```python
from langchain.agents import create_agent

llm = get_llm()
tools = [get_weather, calculate, get_time]

# 创建 Agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="你是智能助手，根据问题选择合适的工具。",
)

# 调用 Agent
result = agent.invoke({
    "messages": [{"role": "user", "content": "北京天气怎么样？"}]
})
```

### 5.3 工具最佳实践

1. **描述要清晰** - LLM 靠描述理解工具用途
2. **使用 Pydantic 验证** - 参数类型和默认值
3. **返回字符串** - 统一返回格式
4. **错误处理** - 捕获异常并返回友好信息

### 5.4 特殊工具：退出会话

通过工具控制 Agent 会话终止：

```python
EXIT_REQUESTED = False

@tool
def exit_conversation() -> str:
    """
    结束当前对话会话。
    当用户表示要离开、退出、再见时调用此工具。
    """
    global EXIT_REQUESTED
    EXIT_REQUESTED = True
    return "会话已结束，再见！"

# Agent 中使用
agent = create_agent(
    model=llm,
    tools=[exit_conversation, ...],
    system_prompt="当用户说再见时必须调用 exit_conversation 工具",
)

# 交互循环中检测
while not EXIT_REQUESTED:
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    if EXIT_REQUESTED:
        print("会话结束")
        break
```

**要点**：
- 使用全局变量作为退出信号
- 系统提示词必须明确要求调用工具
- 循环中检测信号来终止会话

---

## 6. 环境变量配置

### 6.1 统一配置管理

所有 API 配置统一从 `.env` 文件读取：

```env
# .env 文件
ZHIPU_API_KEY=your-api-key
ZHIPU_API_BASE=https://open.bigmodel.cn/api/paas/v4
```

### 6.2 代码中读取

```python
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model="glm-4-flash",
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_API_BASE"),
)
```

**优点**：
- 敏感信息不硬编码
- 便于切换环境
- 配置集中管理

---

## 6. 项目结构

```
try-agent/
├── 01_basics/
│   ├── hello_llm.py        # LLM 基础调用
│   ├── debug_http.py       # HTTP 请求原理演示
│   └── stream_call.py      # 流式输出演示
├── 02_prompt/
│   ├── 01_system_prompt.py    # 系统提示词
│   ├── 02_prompt_template.py # 提示词模板
│   ├── 03_few_shot.py       # 少样本提示
│   └── 04_prompt_security.py # Prompt 安全性
├── 04_tools/
│   ├── custom_tools.py     # 工具基础示例
│   ├── tool_deep_dive.py   # 工具深度解析
│   └── agent_tools_demo.py # Agent 工具演示
├── 05_agents/
│   └── simple_agent.py     # 简单 Agent
├── 06_memory/
│   ├── 01_memory_intro.py       # Memory 入门
│   ├── 02_memory_types.py       # 记忆类型对比
│   ├── 03_memory_with_chain.py # 与 Chain/Agent 结合
│   └── 04_langgraph_memory.py # LangGraph 记忆管理
├── mcp_demo/
│   ├── file_mcp_server.py  # MCP Server 实现
│   └── test_mcp.py         # MCP 交互测试
├── requirements.txt
├── .env
└── learn01.md              # 本文档
```

---

## 7. 关键收获

1. **Agent 本质是多轮 HTTP 调用** - 理解这个就能理解 Agent 的工作原理
2. **流式输出基于 SSE** - 逐块返回，降低首字延迟
3. **MCP 是协议标准** - 统一了 LLM 与工具的交互方式
4. **智谱 GLM 兼容 OpenAI API** - 使用 OpenAI 兼容端点即可
5. **工具描述至关重要** - LLM 完全依赖描述来理解和使用工具
6. **环境变量统一管理** - 使用 `.env` 文件，敏感信息不硬编码
7. **工具可控制会话** - 通过全局变量实现会话中断

---

## 8. Prompt 工程

### 8.1 系统提示词 (System Prompt)

设定 AI 角色和行为边界：

```python
SystemMessage(content="你是 Python 专家，回答简洁专业")
```

### 8.2 提示词模板 (ChatPromptTemplate)

构建可复用的提示词结构：

```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "你是助手"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])
```

### 8.3 Few-shot Prompting

通过少量示例教会 AI 特定行为：

```python
prompt = """
示例1:
输入: 这部电影太棒了！
输出: 积极

输入: {用户输入}
输出:
"""
```

### 8.4 Prompt 安全性

**重要发现**：System Prompt 不是绝对的安全边界！

| 攻击类型 | 结果 |
|---------|------|
| 直接要求忽略规则 | LLM 拒绝 |
| 伪装成调试需要 | LLM 被欺骗 |

**安全原则**：敏感信息不要放在 System Prompt，应在代码层面控制！

---

## 9. 下一步学习

- [x] 使用 LangChain 的 Agent 抽象
- [x] 实现自定义工具
- [x] 实现会话控制工具（退出工具）
- [x] 学习 ReAct 模式
- [ ] 了解 Function Calling 最佳实践
- [x] 实现 RAG（检索增强生成）
- [ ] 多工具协作场景
- [x] **学习 Memory 模块**
- [ ] 学习多 Agent 协作

---

## 10. Memory（记忆）模块

> LLM 是无状态的，每次调用都需要传入完整的对话历史。Memory 的作用是自动管理这些历史消息。

### 10.1 核心实现方式

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 带历史占位符的提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是助手"),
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

### 10.2 记忆类型对比

| 类型 | 特点 | 适用场景 |
|------|------|---------|
| 完整缓冲 | 保留所有历史 | 短对话 |
| 滑动窗口 | 只保留最近 k 轮 | 长对话 |
| Token 限制 | 按 token 数量控制 | 成本敏感 |
| 总结型 | LLM 总结历史 | 超长对话 |

### 10.3 LangGraph 中的 Memory

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph

# 使用 checkpointer 保存状态
checkpointer = MemorySaver()

# 编译时传入 checkpointer
app = workflow.compile(checkpointer=checkpointer)

# 通过 thread_id 区分会话
config = {"configurable": {"thread_id": "session_001"}}
result = app.invoke({"messages": [...]}, config=config)
```

### 10.4 Memory 要点

1. **LLM 无状态** - 必须手动传入历史或使用 Memory 组件
2. **session_id 隔离** - 不同会话的记忆互不影响
3. **Token 控制** - 长对话需要限制历史长度
4. **持久化** - 生产环境用数据库/Redis
5. **LangGraph checkpointer** - 新架构的推荐方式
