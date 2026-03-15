# Multi-Agent 学习指南

本目录包含 LangChain/LangGraph Multi-Agent 系统的完整学习内容。

## 📚 学习内容

### 1. [Multi-Agent 入门](./01_multi_agent_intro.py)
**文件**: `01_multi_agent_intro.py`

**内容**:
- 什么是 Multi-Agent
- 为什么需要 Multi-Agent
- Multi-Agent 的常见模式
- 单 Agent vs Multi-Agent 对比
- LangGraph 实现 Multi-Agent 的优势

**适合**: 刚接触 Multi-Agent 的开发者

---

### 2. [顺序模式 (Sequential)](./02_sequential_agents.py)
**文件**: `02_sequential_agents.py`

**内容**:
- 顺序执行的概念
- 研究 → 写作 → 编辑 流水线
- 使用 LangGraph 实现顺序 Multi-Agent
- 顺序模式的优缺点
- 带条件分支的顺序执行

**适合**: 需要理解基础 Multi-Agent 流程

**关键点**:
```python
# 顺序执行流程
Researcher → Writer → Editor → END
```

---

### 3. [并行模式 (Parallel)](./03_parallel_agents.py)
**文件**: `03_parallel_agents.py`

**内容**:
- 并行执行的概念
- 多角度市场分析示例
- 手动并行执行 vs LangGraph 并行
- 性能对比（顺序 vs 并行）
- Map-Reduce 模式

**适合**: 需要提高处理速度和效率

**关键点**:
```python
# 并行执行流程
┌──────┐
│Agent1│ ──┐
├──────┤  ├──→ 同时进行 ──→ 汇总结果
│Agent2│ ──┤
├──────┤  │
│Agent3│ ──┘
└──────┘
```

**性能提升**:
- 4 个 Agent，每个 3 秒
- 顺序: 12 秒
- 并行: 5 秒
- 加速比: 2.4x

---

### 4. [监督者模式 (Supervisor)](./04_supervisor_agent.py)
**文件**: `04_supervisor_agent.py`

**内容**:
- 监督者模式的概念
- 智能客服系统示例
- 路由决策机制
- 监督者模式的变体
- 实现技巧和最佳实践

**适合**: 需要灵活流程控制的场景

**关键点**:
```python
# 监督者模式流程
用户问题 → Supervisor → Agent A/B/C → Supervisor → 回复
```

**应用场景**:
- 客服系统
- 项目管理
- 任务分配
- 流程控制

---

### 5. [Agent 切换 (Agent Handoff)](./05_agent_handoff.py)
**文件**: `05_agent_handoff.py`

**内容**:
- Agent 切换的概念
- 智能学习助手示例
- 与监督者模式的对比
- 实现技巧
- 高级：双向切换和协商

**适合**: 需要自然对话流的应用

**关键点**:
```python
# Agent 切换流程
General Agent → Learning Agent → Coding Agent → Project Agent
```

**优势**:
- 去中心化
- 响应快速
- 自然对话流
- 易于扩展

---

## 🚀 快速开始

### 运行示例

```bash
# 1. Multi-Agent 入门
python 07_multi_agent/01_multi_agent_intro.py

# 2. 顺序模式
python 07_multi_agent/02_sequential_agents.py

# 3. 并行模式
python 07_multi_agent/03_parallel_agents.py

# 4. 监督者模式
python 07_multi_agent/04_supervisor_agent.py

# 5. Agent 切换
python 07_multi_agent/05_agent_handoff.py
```

### 环境要求

```bash
pip install langchain langgraph langchain-openai python-dotenv
```

### 配置

创建 `.env` 文件：

```env
ZHIPU_API_KEY=your-api-key
ZHIPU_API_BASE=https://open.bigmodel.cn/api/paas/v4
```

---

## 📖 学习路径

### 初级（刚接触 Multi-Agent）
1. ✅ `01_multi_agent_intro.py` - 理解基本概念
2. ✅ `02_sequential_agents.py` - 学习最简单的模式

### 中级（有 Multi-Agent 基础）
3. ✅ `03_parallel_agents.py` - 提高效率
4. ✅ `04_supervisor_agent.py` - 学习灵活控制

### 高级（深入 Multi-Agent）
5. ✅ `05_agent_handoff.py` - 掌握高级模式
6. 🔄 实战项目（待开发）

---

## 🎯 模式选择指南

| 场景 | 推荐模式 | 理由 |
|------|---------|------|
| 简单流水线 | 顺序模式 | 实现简单，逻辑清晰 |
| 独立任务 | 并行模式 | 提高速度，充分利用资源 |
| 需要流程控制 | 监督者模式 | 集中决策，易于管理 |
| 对话式应用 | Agent 切换 | 自然对话流，用户体验好 |

---

## 💡 关键概念

### State（状态）
Multi-Agent 中的共享状态，所有 Agent 通过状态传递信息：

```python
class MultiAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add]
    current_agent: str
    task_result: str
```

### Node（节点）
每个 Agent 是图中的一个节点：

```python
def agent_node(state: MultiAgentState) -> MultiAgentState:
    # Agent 的逻辑
    return {"task_result": "..."}
```

### Edge（边）
定义 Agent 之间的连接：

```python
# 普通边
workflow.add_edge("agent_a", "agent_b")

# 条件边
workflow.add_conditional_edges(
    "supervisor",
    route_function,
    {"a": "agent_a", "b": "agent_b", "end": END}
)
```

---

## 🔧 实现技巧

### 1. 避免无限循环
```python
# 设置最大迭代次数
for step in range(10):
    result = app.invoke(state)
    if should_end(result):
        break
```

### 2. 状态管理
```python
# 使用 Annotated 自动合并状态
messages: Annotated[Sequence[BaseMessage], add]
```

### 3. 调试技巧
```python
# 记录 Agent 切换
print(f"Current: {state['current_agent']}, Next: {state['next_agent']}")
```

---

## 📊 性能对比

### 顺序 vs 并行

假设 4 个 Agent，每个耗时 3 秒：

| 模式 | 耗时 | 加速比 |
|------|------|--------|
| 顺序 | 12 秒 | 1x |
| 并行 | 5 秒 | 2.4x |

### 模式复杂度

| 模式 | 实现难度 | 维护难度 | 灵活性 |
|------|---------|---------|--------|
| 顺序 | ⭐ | ⭐ | ⭐⭐ |
| 并行 | ⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| 监督者 | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| Agent 切换 | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

---

## 🛠️ 故障排除

### 问题 1: Agent 无限循环
**解决**:
- 设置最大迭代次数
- 添加强制退出条件
- 检查条件边逻辑

### 问题 2: 状态丢失
**解决**:
- 使用 `Annotated[Sequence, add]`
- 检查状态返回值
- 确保状态正确传递

### 问题 3: 性能慢
**解决**:
- 使用并行模式
- 减少 LLM 调用次数
- 缓存重复查询

---

## 📚 进阶学习

### 推荐资源
- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [Multi-Agent 论文](https://arxiv.org/abs/2308.08155)
- [Agent 设计模式](https://lilianweng.github.io/posts/2023-06-23-agent/)

### 下一步学习
- [ ] 完整的 Multi-Agent 项目
- [ ] 性能优化技巧
- [ ] 部署和监控
- [ ] Multi-Agent 安全性

---

## 🤝 贡献

欢迎提交问题和改进建议！

---

## 📄 许可

MIT License
