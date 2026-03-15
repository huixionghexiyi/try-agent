"""
Multi-Agent 模式 4：Agent 切换（Agent Handoff）
===============================================

Agent 切换模式是监督者模式的简化版本：
- Agent 之间可以直接切换，无需中央监督者
- 每个 Agent 可以决定将控制权交给另一个 Agent
- 更轻量级、更灵活

典型场景：
1. 协作式问题解决 - Agent 相互协作
2. 递进式服务 - 从简单到复杂的层层递进
3. 动态专家调用 - 根据需要调用专家
4. 对话流控制 - 自然地引导对话流程
"""

import os
from typing import TypedDict, Annotated, Sequence, Literal
from operator import add
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ==================== 定义状态 ====================


class HandoffState(TypedDict):
    """Agent 切换模式的状态"""
    messages: Annotated[Sequence[BaseMessage], add]
    current_agent: str  # 当前 Agent
    next_agent: str  # 下一个 Agent


# ==================== 场景示例：智能学习助手 ====================


def demo_learning_assistant():
    """
    演示：智能学习助手的 Agent 切换
    """

    print("=" * 70)
    print("Agent 切换模式示例：智能学习助手")
    print("=" * 70)

    diagram = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                   Agent 切换 Multi-Agent                        │
    │                                                                 │
    │   用户: "我想学习Python，然后做个项目"                         │
    │                                                                 │
    │  ┌──────────┐                                                 │
    │  │  通用助手 │ ◄─── 入口                                       │
    │  │ General  │                                                │
    │  └────┬─────┘                                                │
    │       │ 检测到学习需求                                         │
    │       ▼                                                       │
    │  ┌──────────┐                                                 │
    │  │ 学习顾问  │ ──→ 提供学习路径                               │
    │  │ Learning │                                                │
    │  └────┬─────┘                                                │
    │       │ 检测到编程问题                                        │
    │       ▼                                                       │
    │  ┌──────────┐                                                 │
    │  │ 编程导师  │ ──→ 讲解代码                                   │
    │  │ Coding   │                                                │
    │  └────┬─────┘                                                │
    │       │ 检测到项目需求                                        │
    │       ▼                                                       │
    │  ┌──────────┐                                                 │
    │  │ 项目顾问  │ ──→ 指导项目开发                               │
    │  │ Project  │                                                │
    │  └────┬─────┘                                                │
    │       │                                                       │
    │       ▼                                                       │
    │  ┌──────────┐                                                 │
    │  │    END   │                                                 │
    │  └──────────┘                                                 │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

    关键特点：
    - Agent 直接切换，无需中央协调者
    - 每个 Agent 可以决定下一步
    - 更自然、更灵活的对话流
    """
    print(diagram)


# ==================== 创建可切换的 Agent ====================


def create_general_assistant():
    """通用助手 - 入口 Agent"""

    llm = get_llm(temperature=0.7)

    def general_node(state: HandoffState) -> HandoffState:
        """通用助手节点"""
        messages = state["messages"]
        user_input = messages[-1].content if messages else ""

        prompt = f"""你是一个友好的通用助手。用户说：{user_input}

请分析用户需求：
1. 如果用户想学习编程或学习新知识，建议转到 learning_agent
2. 如果用户有具体的编程问题，转到 coding_agent
3. 如果用户想做项目或需要项目指导，转到 project_agent
4. 如果是一般性问题，直接回答，然后转到 end

在回复末尾，用 [NEXT: agent_name] 或 [NEXT: end] 指示下一步。

例如：
"学习Python是个好主意！我会帮你制定学习计划。[NEXT: learning_agent]"
"""

        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content

        # 解析下一个 Agent
        next_agent = "end"
        if "[NEXT:" in content:
            import re
            match = re.search(r'\[NEXT:\s*(\w+)\]', content)
            if match:
                next_agent = match.group(1).lower()

        # 清理输出
        clean_content = re.sub(r'\[NEXT:\s*\w+\]', '', content).strip()

        return {
            "messages": [AIMessage(content=clean_content)],
            "current_agent": "general",
            "next_agent": next_agent
        }

    return general_node


def create_learning_agent():
    """学习顾问 Agent"""

    llm = get_llm(temperature=0.8)

    @tool
    def create_learning_plan(topic: str, duration: str) -> str:
        """创建学习计划"""
        return f"""
【{topic} 学习计划】

时间跨度：{duration}

第1阶段（第1-2周）：
- 基础概念和环境搭建
- 核心语法和基本操作

第2阶段（第3-4周）：
- 进阶概念和最佳实践
- 小项目实践

第3阶段（第5-6周）：
- 实战项目开发
- 深入特定领域

第4阶段（第7-8周）：
- 综合项目
- 总结和提升

每周投入时间：10-15小时
"""

    tools = [create_learning_plan]
    llm_with_tools = llm.bind_tools(tools)

    def learning_node(state: HandoffState) -> HandoffState:
        """学习顾问节点"""
        messages = state["messages"]
        context = "\n".join([msg.content for msg in messages[-3:]])

        prompt = f"""你是一个学习顾问。对话历史：\n{context}

请提供学习建议和计划。如果涉及编程，可以建议转到 coding_agent。
如果要开始实际项目，建议转到 project_agent。

在回复末尾用 [NEXT: agent_name] 或 [NEXT: end] 指示下一步。"""

        response = llm_with_tools.invoke([HumanMessage(content=prompt)])
        content = response.content

        # 解析下一个 Agent
        next_agent = "end"
        if "[NEXT:" in content:
            import re
            match = re.search(r'\[NEXT:\s*(\w+)\]', content)
            if match:
                next_agent = match.group(1).lower()

        clean_content = re.sub(r'\[NEXT:\s*\w+\]', '', content).strip()

        return {
            "messages": [AIMessage(content=clean_content)],
            "current_agent": "learning",
            "next_agent": next_agent
        }

    return learning_node


def create_coding_agent():
    """编程导师 Agent"""

    llm = get_llm(temperature=0.3)

    @tool
    def explain_code(code: str) -> str:
        """解释代码"""
        return f"""
代码解释：
{code}

这段代码的功能是...
主要使用了...概念
建议改进...
"""

    @tool
    def debug_code(code: str, error: str) -> str:
        """调试代码"""
        return f"""
调试分析：
错误：{error}
可能原因：...
解决方案：...
"""

    tools = [explain_code, debug_code]
    llm_with_tools = llm.bind_tools(tools)

    def coding_node(state: HandoffState) -> HandoffState:
        """编程导师节点"""
        messages = state["messages"]
        context = "\n".join([msg.content for msg in messages[-3:]])

        prompt = f"""你是一个编程导师。对话历史：\n{context}

请帮助用户解决编程问题、解释代码或提供编程建议。
如果用户想做完整项目，建议转到 project_agent。

在回复末尾用 [NEXT: agent_name] 或 [NEXT: end] 指示下一步。"""

        response = llm_with_tools.invoke([HumanMessage(content=prompt)])
        content = response.content

        # 解析下一个 Agent
        next_agent = "end"
        if "[NEXT:" in content:
            import re
            match = re.search(r'\[NEXT:\s*(\w+)\]', content)
            if match:
                next_agent = match.group(1).lower()

        clean_content = re.sub(r'\[NEXT:\s*\w+\]', '', content).strip()

        return {
            "messages": [AIMessage(content=clean_content)],
            "current_agent": "coding",
            "next_agent": next_agent
        }

    return coding_node


def create_project_agent():
    """项目顾问 Agent"""

    llm = get_llm(temperature=0.6)

    @tool
    def suggest_project(topic: str, level: str) -> str:
        """建议项目"""
        projects = {
            "beginner": "待办事项应用、个人博客、简单计算器",
            "intermediate": "天气应用、笔记应用、API 客户端",
            "advanced": "电商网站、社交应用、数据分析工具",
        }
        return f"""
【项目建议】

主题：{topic}
级别：{level}

推荐项目：
{projects.get(level, "个性化项目")}

项目包含：
1. 用户界面
2. 数据存储
3. 核心功能
4. 测试和部署
"""

    tools = [suggest_project]
    llm_with_tools = llm.bind_tools(tools)

    def project_node(state: HandoffState) -> HandoffState:
        """项目顾问节点"""
        messages = state["messages"]
        context = "\n".join([msg.content for msg in messages[-3:]])

        prompt = f"""你是一个项目顾问。对话历史：\n{context}

请帮助用户规划项目、提供项目建议或指导开发。
如果用户遇到具体的编程问题，可以建议转到 coding_agent。

在回复末尾用 [NEXT: agent_name] 或 [NEXT: end] 指示下一步。"""

        response = llm_with_tools.invoke([HumanMessage(content=prompt)])
        content = response.content

        # 解析下一个 Agent
        next_agent = "end"
        if "[NEXT:" in content:
            import re
            match = re.search(r'\[NEXT:\s*(\w+)\]', content)
            if match:
                next_agent = match.group(1).lower()

        clean_content = re.sub(r'\[NEXT:\s*\w+\]', '', content).strip()

        return {
            "messages": [AIMessage(content=clean_content)],
            "current_agent": "project",
            "next_agent": next_agent
        }

    return project_node


# ==================== 构建 Agent 切换图 ====================


def create_handoff_multi_agent():
    """创建 Agent 切换 Multi-Agent 系统"""

    # 创建所有 Agent
    general_agent = create_general_assistant()
    learning_agent = create_learning_agent()
    coding_agent = create_coding_agent()
    project_agent = create_project_agent()

    # 构建图
    workflow = StateGraph(HandoffState)

    # 添加节点
    workflow.add_node("general", general_agent)
    workflow.add_node("learning", learning_agent)
    workflow.add_node("coding", coding_agent)
    workflow.add_node("project", project_agent)

    # 设置入口
    workflow.add_edge(START, "general")

    # 添加条件边：每个 Agent 可以切换到任何 Agent
    def route_next(state: HandoffState) -> str:
        """路由函数"""
        next_agent = state["next_agent"]
        if next_agent == "end":
            return "end"
        # 映射 agent 名称到节点
        agent_map = {
            "general": "general",
            "learning": "learning",
            "learning_agent": "learning",
            "coding": "coding",
            "coding_agent": "coding",
            "project": "project",
            "project_agent": "project",
        }
        return agent_map.get(next_agent, "end")

    # 每个 Agent 都可以切换
    for agent_name in ["general", "learning", "coding", "project"]:
        workflow.add_conditional_edges(
            agent_name,
            route_next,
            {
                "general": "general",
                "learning": "learning",
                "coding": "coding",
                "project": "project",
                "end": END,
            }
        )

    # 编译图
    app = workflow.compile()

    return app


# ==================== 运行示例 ====================


def demo_agent_handoff():
    """演示 Agent 切换"""

    print("\n" + "=" * 70)
    print("运行 Agent 切换示例")
    print("=" * 70)

    # 创建系统
    app = create_handoff_multi_agent()

    # 测试对话
    test_conversations = [
        "我想学习Python编程",
        "帮我解释一下Python的列表推导式",
        "我想做一个待办事项应用",
    ]

    for user_input in test_conversations:
        print("\n" + "=" * 70)
        print(f"用户: {user_input}")
        print("=" * 70)

        # 初始状态
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "current_agent": "",
            "next_agent": "",
        }

        # 执行对话
        for step in range(10):  # 最多10步
            result = app.invoke(initial_state)

            # 显示当前 Agent 的回复
            if result["messages"]:
                last_msg = result["messages"][-1]
                if isinstance(last_msg, AIMessage):
                    agent_name = result["current_agent"].upper()
                    print(f"\n[{agent_name} 助手]")
                    print(last_msg.content)

            # 检查是否结束
            if result["next_agent"] == "end":
                print("\n✅ 对话结束")
                break

            # 更新状态继续
            initial_state = result

            # 简单的用户回复模拟
            print("\n[模拟用户: 继续下一步]")
            initial_state["messages"].append(HumanMessage(content="继续"))


# ==================== Agent 切换 vs 监督者模式 ====================


def compare_handoff_vs_supervisor():
    """对比 Agent 切换和监督者模式"""

    print("\n" + "=" * 70)
    print("Agent 切换 vs 监督者模式")
    print("=" * 70)

    comparison = """
┌─────────────────────────────────────────────────────────────────────┐
│                      两种模式对比                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Agent 切换模式                    监督者模式                        │
│  ┌────────────────────┐             ┌────────────────────┐         │
│  │                    │             │       ┌────────┐   │         │
│  │  Agent A ⇄ Agent B │             │       │Supervisor│  │         │
│  │       ↕    ↕       │             │       └────┬───┘   │         │
│  │    Agent C         │             │         │        │         │
│  │                    │             │    ┌─────┴─────┐  │         │
│  └────────────────────┘             │    │           │  │         │
│                                     │  Agent A  Agent B│         │
│  特点：                             │    │           │  │         │
│  - 去中心化                         │  Agent C       │  │         │
│  - Agent 自主决策                   │                │  │         │
│  - 直接切换                         └────────────────────┘         │
│  - 轻量级                           特点：                           │
│                                     - 中心化                        │
│  优点：                             - 监督者统一决策                │
│  ✅ 灵活性高                        - 间接切换                      │
│  ✅ 响应快速                        - 重量级                        │
│  ✅ 自然对话流                      优点：                           │
│  ✅ 易于扩展                        ✅ 集中控制                      │
│                                     ✅ 决策一致                      │
│  缺点：                             ✅ 易于监控                      │
│  ❌ 决策可能不一致                                                  │
│  ❌ 难以预测行为                    缺点：                           │
│  ❌ 可能出现循环                    ❌ 监督者成为瓶颈                │
│  ❌ 协调困难                        ❌ 响应较慢                      │
│                                     ❌ 扩展受限                      │
│  适用场景：                         适用场景：                         │
│  - 对话式应用                       - 需要严格流程控制               │
│  - 协作式问题解决                   - 企业级应用                     │
│  - 快速原型                         - 需要审计和监控                 │
│  - 自然语言交互                     - 决策需要可追溯                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""
    print(comparison)


# ==================== 实现技巧 ====================


def implementation_tips():
    """实现技巧和最佳实践"""

    print("\n" + "=" * 70)
    print("Agent 切换实现技巧")
    print("=" * 70)

    tips = """
1. 切换信号设计
   ─────────────────────────────────────────────────
   方式一：特殊标记
   "回答内容 [NEXT: agent_name]"

   方式二：结构化输出
   class HandoffResponse(BaseModel):
       content: str
       next_agent: Literal["a", "b", "c"]

   方式三：工具调用
   @tool
   def handoff_to_agent(agent_name: str):
       \"\"\"切换到另一个 Agent\"\"\"


2. 避免无限循环
   ─────────────────────────────────────────────────
   - 设置最大迭代次数
   - 检测重复的 Agent 切换
   - 添加强制退出条件
   - 记录切换历史


3. 状态管理
   ─────────────────────────────────────────────────
   - 传递完整的对话历史
   - 标注当前 Agent
   - 保留上下文信息
   - 避免状态丢失


4. 调试技巧
   ─────────────────────────────────────────────────
   - 记录每次切换的原因
   - 可视化 Agent 切换路径
   - 添加详细的日志
   - 监控切换频率


5. 性能优化
   ─────────────────────────────────────────────────
   - 缓存 Agent 的决策结果
   - 批量处理消息
   - 减少不必要的 LLM 调用
   - 使用更快的模型做路由决策


6. 用户体验
   ─────────────────────────────────────────────────
   - 告知用户当前由哪个 Agent 服务
   - 平滑的切换过渡
   - 保持对话上下文
   - 允许用户干预切换
"""
    print(tips)


# ==================== 高级：双向切换 ====================


def advanced_bidirectional_handoff():
    """高级：双向切换和协商"""

    print("\n" + "=" * 70)
    print("高级：双向切换和协商")
    print("=" * 70)

    advanced = """
在某些场景下，Agent 之间需要双向切换和协商：

示例：医疗诊断系统

┌─────────────────────────────────────────────────────────────────┐
│                     双向 Agent 切换                              │
│                                                                 │
│  患者: "我头痛和发热"                                            │
│                                                                 │
│  ┌──────────────┐                                              │
│  │  分诊护士    │ ──→ 初步评估，症状较重                        │
│  │  Triage      │                                              │
│  └──────┬───────┘                                              │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────┐                                              │
│  │  全科医生    │ ──→ 需要专科意见                             │
│  │  General     │                                              │
│  └──────┬───────┘                                              │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────┐           ┌──────────────┐                   │
│  │  神经内科    │ ←────────→ │  感染科      │                   │
│  │  Neurology   │   协商讨论  │  Infectious  │                   │
│  └──────┬───────┘           └──────┬───────┘                   │
│         │                           │                           │
│         └──────────┬────────────────┘                           │
│                    │                                            │
│                    ▼                                            │
│  ┌────────────────────────────────────┐                         │
│  │           联合诊断                  │                         │
│  │    (综合两科意见)                  │                         │
│  └────────────────────────────────────┘                         │
│                                                                 │
│  实现：                                                          │
│  1. Agent 可以请求其他 Agent 的意见                              │
│  2. 使用共享状态存储协商结果                                     │
│  3. 最终由发起 Agent 综合结果                                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
"""
    print(advanced)


if __name__ == "__main__":
    print("=" * 70)
    print("Multi-Agent 模式 4：Agent 切换")
    print("=" * 70)

    # 概念演示
    demo_learning_assistant()

    # 运行示例
    demo_agent_handoff()

    # 模式对比
    compare_handoff_vs_supervisor()

    # 实现技巧
    implementation_tips()

    # 高级内容
    advanced_bidirectional_handoff()

    print("\n" + "=" * 70)
    print("Multi-Agent 学习总结")
    print("=" * 70)
    print("""
我们已经学习了 4 种 Multi-Agent 模式：

1. ✅ 顺序模式 - Agent 按顺序执行
2. ✅ 并行模式 - Agent 同时执行
3. ✅ 监督者模式 - 中央协调者
4. ✅ Agent 切换 - 去中心化切换

选择指南：
- 简单流水线 → 顺序模式
- 独立任务 → 并行模式
- 需要控制 → 监督者模式
- 自然对话 → Agent 切换

下一步：
- 实战项目
- 性能优化
- 部署和监控
    """)
