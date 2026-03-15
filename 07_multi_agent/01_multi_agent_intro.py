"""
Multi-Agent 入门 - 多智能体系统概述
===================================

什么是 Multi-Agent？
- 多个专门的 Agent 协作完成复杂任务
- 每个 Agent 有自己的专长、工具和职责
- Agent 之间可以通信、协作、竞争

为什么要 Multi-Agent？
1. **专长分离** - 每个 Agent 专注于特定领域
2. **并行处理** - 多个 Agent 同时工作，提高效率
3. **复杂问题分解** - 大问题拆分为小问题，分别处理
4. **容错性** - 一个 Agent 失败不影响其他 Agent
5. **可扩展性** - 容易添加新的专业能力

Multi-Agent 的常见模式：
1. **顺序模式** - Agent 按顺序处理任务
2. **并行模式** - Agent 同时处理任务，最后合并结果
3. **监督者模式** - 一个主 Agent 分配任务给其他 Agent
4. **层级模式** - Agent 分层管理，上下级关系
5. **对等模式** - Agent 平等协作，共同决策
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ==================== 场景示例：内容创作团队 ====================


def demo_content_creation_team():
    """
    演示：内容创作团队的 Multi-Agent 系统

    团队成员：
    1. 研究员 - 收集信息
    2. 写作员 - 撰写内容
    3. 编辑员 - 审核修改
    4. 发布员 - 格式化输出
    """

    print("=" * 70)
    print("Multi-Agent 示例：内容创作团队")
    print("=" * 70)

    diagram = """
    ┌─────────────────────────────────────────────────────────────────────┐
    │                      内容创作 Multi-Agent 系统                       │
    │                                                                     │
    │   用户需求: "写一篇关于人工智能的博客"                               │
    │                                                                     │
    │   ┌──────────────┐      ┌──────────────┐      ┌──────────────┐    │
    │   │   研究员     │  →   │   写作员     │  →   │   编辑员     │    │
    │   │ Researcher  │      │   Writer     │      │   Editor     │    │
    │   │              │      │              │      │              │    │
    │   │ 收集 AI 相关  │      │ 根据资料     │      │ 审核文章     │    │
    │   │ 的信息和资料  │      │ 撰写博客     │      │ 修改完善     │    │
    │   └──────────────┘      └──────────────┘      └──────────────┘    │
    │                                                                     │
    │                                           ↓                         │
    │                                    ┌──────────────┐                │
    │                                    │   发布员     │                │
    │                                    │   Publisher  │                │
    │                                    │              │                │
    │                                    │ 格式化输出   │                │
    │                                    └──────────────┘                │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘
    """
    print(diagram)


# ==================== 简单的 Multi-Agent 示例 ====================


def demo_simple_multi_agent():
    """
    简单的 Multi-Agent 实现：研究 Agent + 写作 Agent
    """

    print("\n" + "=" * 70)
    print("简单的 Multi-Agent：研究 + 写作")
    print("=" * 70)

    # 创建研究 Agent
    research_llm = get_llm(temperature=0)

    research_prompt =
    """你是一个专业的研究员。你的任务是收集和分析信息，提供详实的研究资料。

    请研究主题：人工智能

    你需要：
    1. 提供人工智能的基本定义
    2. 列出主要的应用领域
    3. 提供市场规模的统计数据

    请提供详实的研究资料。"""

    print("\n【步骤 1：研究 Agent 收集信息】")
    research_response = research_llm.invoke([HumanMessage(content=research_prompt)])
    research_result = research_response.content
    print(f"研究结果: {research_result[:300]}...")

    # 创建写作 Agent
    writing_llm = get_llm(temperature=0.7)  # 更高的创造性

    writing_prompt = f"""你是一个专业的作家。你擅长根据资料创作引人入胜的内容。

请根据以下研究资料撰写一篇关于人工智能的博客文章：

研究资料：
{research_result}

要求：
1. 写一篇引人入胜的文章
2. 包含引言、正文、结论
3. 通俗易懂，适合大众阅读
4. 约 500 字

请直接输出文章内容，不要解释。"""

    print("\n【步骤 2：写作 Agent 创作内容】")
    writing_response = writing_llm.invoke([HumanMessage(content=writing_prompt)])
    writing_result = writing_response.content
    print(f"写作结果: {writing_result[:300]}...")


# ==================== Multi-Agent 核心概念 ====================


def explain_key_concepts():
    """
    解释 Multi-Agent 的核心概念
    """

    print("\n" + "=" * 70)
    print("Multi-Agent 核心概念")
    print("=" * 70)

    concepts = """
1. Agent 专业化
   - 每个 Agent 专注于特定领域
   - 拥有专门的工具和知识
   - 例如：数学专家、写作专家、代码专家

2. Agent 通信
   - Agent 之间需要交换信息
   - 可以传递消息、中间结果
   - LangGraph 通过状态管理实现通信

3. 协调与调度
   - 谁来决定下一个执行的 Agent？
   - 顺序执行？并行执行？条件分支？
   - 需要一个协调者或预设规则

4. 状态共享
   - Agent 之间如何共享上下文？
   - 如何避免信息丢失？
   - 使用全局状态或消息传递

5. 冲突解决
   - 多个 Agent 意见不一致怎么办？
   - 如何合并或选择结果？
   - 可能需要投票或仲裁机制
"""

    print(concepts)


# ==================== 对比：单 Agent vs Multi-Agent ====================


def compare_single_vs_multi():
    """
    对比单 Agent 和 Multi-Agent 的区别
    """

    print("\n" + "=" * 70)
    print("对比：单 Agent vs Multi-Agent")
    print("=" * 70)

    comparison = """
┌───────────────────────────────────────────────────────────────────────┐
│                        单 Agent vs Multi-Agent                        │
├───────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  单 Agent (Single Agent)            Multi-Agent (多智能体)            │
│  ┌──────────────┐                   ┌──────────────────────────────┐ │
│  │              │                   │ ┌──────┐  ┌──────┐  ┌──────┐│ │
│  │   Agent      │                   │ │Agent1│→ │Agent2│→ │Agent3││ │
│  │              │                   │ └──────┘  └──────┘  └──────┘│ │
│  │  - 所有工具   │                   │                              │ │
│  │  - 所有知识   │                   │ 每个 Agent 专注：            │ │
│  │  - 独立工作   │                   │ - Agent1: 研究              │ │
│  │              │                   │ - Agent2: 写作              │ │
│  └──────────────┘                   │ - Agent3: 编辑              │ │
│                                     └──────────────────────────────┘ │
│                                                                       │
│  优点：                              优点：                            │
│  ✅ 简单直接                         ✅ 专业化，质量更高              │
│  ✅ 容易实现                         ✅ 可并行处理                    │
│  ✅ 调试方便                         ✅ 可扩展性强                    │
│                                     ✅ 更符合真实工作流程            │
│                                                                       │
│  缺点：                              缺点：                            │
│  ❌ 复杂任务效果差                   ❌ 实现复杂                      │
│  ❌ 难以扩展                         ❌ 调试困难                      │
│  ❌ 无法并行                         ❌ Agent 协调开销                │
│                                                                       │
│  适用场景：                          适用场景：                         │
│  - 简单任务                          - 复杂任务                      │
│  - 快速原型                          - 需要多领域专业知识            │
│  - 工具较少                          - 需要多步骤流程                │
│                                     - 需要并行处理                  │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘
"""
    print(comparison)


# ==================== LangGraph 中的 Multi-Agent ====================


def introduce_langgraph_multi_agent():
    """
    介绍如何在 LangGraph 中实现 Multi-Agent
    """

    print("\n" + "=" * 70)
    print("LangGraph 实现 Multi-Agent")
    print("=" * 70)

    explanation = """
LangGraph 是实现 Multi-Agent 的理想框架：

核心机制：
1. State（状态）
   - 所有 Agent 共享的状态
   - 存储中间结果和上下文

2. Nodes（节点）
   - 每个 Agent 是一个节点
   - 定义节点的输入输出

3. Edges（边）
   - 定义 Agent 之间的连接
   - 条件边、普通边

4. Graph（图）
   - 将多个 Agent 组合成工作流
   - 支持循环、分支、并行

示例架构：

    State (messages, research_data, article_draft, final_article)
         │
         ▼
    ┌─────────┐
    │ Research│ ──→ 更新 State
    │ Agent   │
    └─────────┘
         │
         ▼
    ┌─────────┐
    │ Writing │ ──→ 更新 State
    │ Agent   │
    └─────────┘
         │
         ▼
    ┌─────────┐
    │ Editing │ ──→ 更新 State
    │ Agent   │
    └─────────┘
         │
         ▼
    ┌─────────┐
    │Publishing│ ──→ 最终输出
    │ Agent   │
    └─────────┘

优势：
✅ 清晰的状态管理
✅ 灵活的工作流控制
✅ 内置的记忆支持
✅ 易于调试和可视化
"""
    print(explanation)


if __name__ == "__main__":
    print("=" * 70)
    print("Multi-Agent 入门")
    print("=" * 70)

    # 演示各种概念
    demo_content_creation_team()
    explain_key_concepts()
    compare_single_vs_multi()
    introduce_langgraph_multi_agent()

    # 运行简单的 Multi-Agent 示例
    print("\n" + "=" * 70)
    print("运行实际的 Multi-Agent 示例")
    print("=" * 70)
    demo_simple_multi_agent()

    print("\n" + "=" * 70)
    print("下一步学习")
    print("=" * 70)
    print("""
1. 顺序 Multi-Agent - Agent 按顺序处理任务
2. 并行 Multi-Agent - Agent 同时处理任务
3. 监督者模式 - 主 Agent 分配任务
4. Agent 切换 - 动态选择合适的 Agent
    """)
