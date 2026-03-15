"""
Multi-Agent 模式 1：顺序执行（Sequential）
==========================================

顺序模式是最简单的 Multi-Agent 模式：
- Agent 按顺序执行
- 每个 Agent 的输出作为下一个 Agent 的输入
- 适合：流水线式的工作流程

典型场景：
1. 研究 → 写作 → 编辑 → 发布
2. 数据收集 → 分析 → 报告
3. 需求分析 → 设计 → 开发 → 测试
"""

import os
from typing import TypedDict, Annotated, Sequence
from operator import add
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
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


class SequentialState(TypedDict):
    """顺序 Agent 的共享状态"""
    messages: Annotated[Sequence[BaseMessage], add]  # 消息历史
    topic: str  # 当前主题
    research_data: str  # 研究数据
    draft_content: str  # 草稿内容
    final_content: str  # 最终内容


# ==================== Agent 1：研究员 ====================


def create_research_agent():
    """创建研究 Agent"""

    @tool
    def search_web(query: str) -> str:
        """搜索网络信息"""
        # 模拟搜索结果
        mock_data = {
            "人工智能": "人工智能是计算机科学的一个分支，专注于创建智能机器。",
            "机器学习": "机器学习是 AI 的子集，让计算机从数据中学习。",
            "深度学习": "深度学习使用多层神经网络处理复杂问题。",
        }
        return mock_data.get(query, f"关于 '{query}' 的搜索结果...")

    @tool
    def get_academic_papers(topic: str) -> str:
        """获取学术论文"""
        return f"关于 '{topic}' 的最新学术论文摘要和引用..."

    llm = get_llm(temperature=0)
    tools = [search_web, get_academic_papers]

    # 绑定工具到 LLM
    llm_with_tools = llm.bind_tools(tools)

    def research_node(state: SequentialState) -> SequentialState:
        """研究节点"""
        topic = state["topic"]

        # 构建研究提示
        prompt = f"""你是一个专业的研究员。请研究主题：{topic}

你需要：
1. 搜索相关信息
2. 获取学术资料
3. 整理成结构化的研究资料

请提供详实的研究资料。"""

        messages = [HumanMessage(content=prompt)]
        response = llm_with_tools.invoke(messages)

        # 提取工具调用结果
        research_data = response.content

        return {
            "research_data": research_data,
            "messages": [AIMessage(content=f"✅ 研究完成：{research_data[:100]}...")]
        }

    return research_node


# ==================== Agent 2：写作员 ====================


def create_writer_agent():
    """创建写作 Agent"""

    llm = get_llm(temperature=0.7)  # 更高的创造性

    def writer_node(state: SequentialState) -> SequentialState:
        """写作节点"""
        research_data = state["research_data"]
        topic = state["topic"]

        prompt = f"""你是一个专业的作家。请根据以下研究资料撰写文章：

主题：{topic}

研究资料：
{research_data}

要求：
1. 写一篇引人入胜的文章
2. 包含引言、正文、结论
3. 通俗易懂，适合大众阅读
4. 约 500 字

请直接输出文章内容，不要解释。"""

        messages = [HumanMessage(content=prompt)]
        response = llm.invoke(messages)

        return {
            "draft_content": response.content,
            "messages": [AIMessage(content=f"✅ 写作完成：已创建草稿")]
        }

    return writer_node


# ==================== Agent 3：编辑员 ====================


def create_editor_agent():
    """创建编辑 Agent"""

    llm = get_llm(temperature=0.3)  # 平衡创造性和准确性

    def editor_node(state: SequentialState) -> SequentialState:
        """编辑节点"""
        draft = state["draft_content"]

        prompt = f"""你是一个专业的编辑。请审核并改进以下文章：

原文：
{draft}

改进要点：
1. 修正语法和拼写错误
2. 改善句子流畅度
3. 确保逻辑清晰
4. 优化表达方式
5. 保持原文风格

请直接输出改进后的文章，不要解释。"""

        messages = [HumanMessage(content=prompt)]
        response = llm.invoke(messages)

        return {
            "final_content": response.content,
            "messages": [AIMessage(content=f"✅ 编辑完成：文章已优化")]
        }

    return editor_node


# ==================== 构建顺序 Multi-Agent 图 ====================


def create_sequential_multi_agent():
    """创建顺序执行的 Multi-Agent 系统"""

    # 创建各个 Agent
    research_node = create_research_agent()
    writer_node = create_writer_agent()
    editor_node = create_editor_agent()

    # 构建图
    workflow = StateGraph(SequentialState)

    # 添加节点
    workflow.add_node("researcher", research_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("editor", editor_node)

    # 添加边（定义执行顺序）
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "writer")
    workflow.add_edge("writer", "editor")
    workflow.add_edge("editor", END)

    # 编译图
    app = workflow.compile()

    return app


# ==================== 运行示例 ====================


def demo_sequential_agent():
    """演示顺序 Multi-Agent"""

    print("=" * 70)
    print("顺序 Multi-Agent 示例：内容创作流水线")
    print("=" * 70)

    diagram = """
    ┌───────────────────────────────────────────────────────────────────┐
    │                     顺序执行 Multi-Agent                          │
    │                                                                   │
    │   输入: "写一篇关于人工智能的文章"                                │
    │                                                                   │
    │       ┌──────────┐                                               │
    │       │Researcher│ ──→ research_data                             │
    │       └──────────┘                                               │
    │            │                                                     │
    │            ▼                                                     │
    │       ┌──────────┐                                               │
    │       │ Writer   │ ──→ draft_content                             │
    │       └──────────┘                                               │
    │            │                                                     │
    │            ▼                                                     │
    │       ┌──────────┐                                               │
    │       │ Editor   │ ──→ final_content                             │
    │       └──────────┘                                               │
    │            │                                                     │
    │            ▼                                                     │
    │       输出: 最终文章                                              │
    │                                                                   │
    └───────────────────────────────────────────────────────────────────┘
    """
    print(diagram)

    # 创建 Multi-Agent 系统
    app = create_sequential_multi_agent()

    # 初始状态
    initial_state = {
        "messages": [],
        "topic": "人工智能",
        "research_data": "",
        "draft_content": "",
        "final_content": "",
    }

    print("\n【开始处理】")
    print(f"主题: {initial_state['topic']}\n")

    # 执行
    result = app.invoke(initial_state)

    # 显示结果
    print("=" * 70)
    print("执行过程:")
    print("=" * 70)

    for i, msg in enumerate(result["messages"]):
        print(f"{i+1}. {msg.content}\n")

    print("=" * 70)
    print("最终结果:")
    print("=" * 70)
    print(result["final_content"])


# ==================== 更复杂的例子：软件开发流水线 ====================


def demo_software_development_pipeline():
    """
    更复杂的例子：软件开发流水线
    需求分析 → 设计 → 开发 → 测试 → 部署
    """

    print("\n" + "=" * 70)
    print("顺序 Multi-Agent 示例：软件开发流水线")
    print("=" * 70)

    diagram = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                  软件开发 Multi-Agent 流水线                    │
    │                                                                 │
    │  用户需求: "开发一个待办事项应用"                               │
    │                                                                 │
    │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐      │
    │  │ 需求分析 │→ │  系统设计 │→ │  代码开发 │→ │  测试验证 │      │
    │  │ Analyst  │  │ Designer │  │Developer │  │  Tester  │      │
    │  └──────────┘  └──────────┘  └──────────┘  └──────────┘      │
    │                                                     │          │
    │                                                     ▼          │
    │                                              ┌──────────┐      │
    │                                              │  部署上线 │      │
    │                                              │ Deployer │      │
    │                                              └──────────┘      │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    """
    print(diagram)

    # 这个例子展示概念，实际实现会更复杂
    print("\n这个流程可以包含：")
    print("1. 需求分析 Agent - 分析用户需求，生成功能列表")
    print("2. 设计 Agent - 设计系统架构和 UI/UX")
    print("3. 开发 Agent - 编写代码实现功能")
    print("4. 测试 Agent - 编写测试用例，验证功能")
    print("5. 部署 Agent - 部署到生产环境")


# ==================== 顺序模式的优缺点 ====================


def analyze_sequential_pattern():
    """分析顺序模式的优缺点"""

    print("\n" + "=" * 70)
    print("顺序模式分析")
    print("=" * 70)

    analysis = """
✅ 优点：
1. 简单直观 - 容易理解和实现
2. 明确的依赖关系 - 每个 Agent 的输出是下一个的输入
3. 易于调试 - 可以逐步检查每个 Agent 的输出
4. 资源效率 - 一次只运行一个 Agent，资源占用少
5. 状态管理简单 - 线性状态变化

❌ 缺点：
1. 无法并行 - 必须等待前一个 Agent 完成
2. 瓶颈问题 - 一个 Agent 慢，整体都慢
3. 灵活性差 - 无法根据中间结果动态调整
4. 单点故障 - 一个 Agent 失败，整个流程中断
5. 不适合探索性任务 - 无法同时尝试多个方向

🎯 适用场景：
- 明确的流水线工作流程
- 每个阶段依赖前一阶段的结果
- 需要质量控制的场景（如内容创作）
- 资源受限的环境

🚫 不适用场景：
- 需要并行处理的任务
- 需要探索多个可能性的场景
- 对时间敏感的实时应用
- Agent 之间需要频繁交互的场景

📊 性能考虑：
总耗时 ≈ Σ(每个 Agent 的耗时)

例如：
Researcher: 5s
Writer: 8s
Editor: 4s
─────────────────
Total: 17s
"""
    print(analysis)


# ==================== 进阶：带条件分支的顺序执行 ====================


def introduce_conditional_sequential():
    """
    介绍带条件分支的顺序执行
    """

    print("\n" + "=" * 70)
    print("进阶：带条件分支的顺序执行")
    print("=" * 70)

    explanation = """
顺序执行不一定是线性的，可以包含条件分支：

示例：内容审核流程

┌──────────┐
│ Research │
└─────┬────┘
      │
      ▼
┌──────────┐
│  Writer  │
└─────┬────┘
      │
      ▼
┌──────────┐     检查内容质量
│  Editor  │ ────────────────┐
└─────┬────┘                 │
      │                      │
      │               ┌──────┴──────┐
      │               │             │
      │           质量好        质量差
      │               │             │
      │               ▼             ▼
      │          ┌──────────┐ ┌──────────┐
      │          │ Publish │ │  Rewrite │
      │          └──────────┘ └─────┬────┘
      │                             │
      └─────────────────────────────┘
                    │
                    ▼
               ┌──────────┐
               │ Publish  │
               └──────────┘

在 LangGraph 中实现：
1. 使用条件边（conditional_edge）
2. 根据状态决定下一个节点
3. 可以实现复杂的业务逻辑
"""
    print(explanation)


if __name__ == "__main__":
    print("=" * 70)
    print("Multi-Agent 模式 1：顺序执行")
    print("=" * 70)

    # 基础示例
    demo_sequential_agent()

    # 更复杂的例子
    demo_software_development_pipeline()

    # 分析优缺点
    analyze_sequential_pattern()

    # 进阶内容
    introduce_conditional_sequential()

    print("\n" + "=" * 70)
    print("下一步学习")
    print("=" * 70)
    print("""
1. 并行 Multi-Agent - 多个 Agent 同时工作
2. 监督者模式 - 主 Agent 协调其他 Agent
3. Agent 切换 - 根据需要动态选择 Agent
4. 层级模式 - Agent 的分层管理
    """)
