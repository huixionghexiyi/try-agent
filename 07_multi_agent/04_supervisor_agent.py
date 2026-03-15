"""
Multi-Agent 模式 3：监督者模式（Supervisor）
=============================================

监督者模式是最常用的 Multi-Agent 模式：
- 一个主 Agent（监督者）协调多个工作 Agent
- 监督者负责任务分配、结果汇总、流程控制
- 工作 Agent 专注执行特定任务

典型场景：
1. 客服系统 - 监督者路由用户问题到专门客服
2. 项目管理 - 监督者分配任务给团队成员
3. 研究项目 - 主研究员协调多个子研究
4. 软件开发 - Tech Lead 协调开发者
"""

import os
from typing import TypedDict, Annotated, Sequence, Literal
from operator import add
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel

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


class SupervisorState(TypedDict):
    """监督者模式的状态"""
    messages: Annotated[Sequence[BaseMessage], add]
    next_agent: str  # 下一个要调用的 Agent
    task_result: str  # 当前任务的结果
    final_answer: str  # 最终答案


# ==================== 场景示例：客服系统 ====================


def demo_customer_service_supervisor():
    """
    演示：客服系统的监督者模式
    监督者根据用户问题路由到专门的客服
    """

    print("=" * 70)
    print("监督者模式示例：智能客服系统")
    print("=" * 70)

    diagram = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                    监督者 Multi-Agent 系统                      │
    │                                                                 │
    │   用户问题: "我的订单有问题，产品也有质量问题"                  │
    │                                                                 │
    │              ┌──────────────────┐                              │
    │              │   Supervisor     │ ◄─── 决定下一步              │
    │              │   (监督者)        │                              │
    │              └────────┬─────────┘                              │
    │                       │                                       │
    │       ┌───────────────┼───────────────┐                       │
    │       │               │               │                       │
    │       ▼               ▼               ▼                       │
    │  ┌─────────┐     ┌─────────┐     ┌─────────┐                 │
    │  │ 订单客服 │     │ 产品客服 │     │ 技术客服 │                 │
    │  │ Orders  │     │ Product │     │  Tech   │                 │
    │  └────┬────┘     └────┬────┘     └────┬────┘                 │
    │       │               │               │                       │
    │       └───────────────┼───────────────┘                       │
    │                       │                                       │
    │                       ▼                                       │
    │              ┌──────────────────┐                             │
    │              │   Supervisor     │ ──→ 综合回复                │
    │              │   (汇总结果)      │                             │
    │              └──────────────────┘                             │
    │                       │                                       │
    │                       ▼                                       │
    │              用户收到完整的回复                                │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    """
    print(diagram)


# ==================== 路由决策模型 ====================


class RouteResponse(BaseModel):
    """路由响应模型"""
    reasoning: str  # 决策理由
    next_agent: Literal["order_agent", "product_agent", "tech_agent", "end"]  # 下一个 Agent


# ==================== 创建专门的客服 Agent ====================


def create_order_agent():
    """订单客服 Agent"""

    @tool
    def query_order_status(order_id: str) -> str:
        """查询订单状态"""
        # 模拟订单查询
        orders = {
            "ORD123": "订单已发货，预计3天到达",
            "ORD456": "订单处理中，24小时内发货",
            "ORD789": "订单已完成，已签收",
        }
        return orders.get(order_id, "未找到该订单")

    @tool
    def cancel_order(order_id: str) -> str:
        """取消订单"""
        return f"订单 {order_id} 已取消"

    llm = get_llm(temperature=0.7)
    tools = [query_order_status, cancel_order]
    llm_with_tools = llm.bind_tools(tools)

    def order_node(state: SupervisorState) -> SupervisorState:
        """订单客服节点"""
        # 获取用户问题
        user_message = state["messages"][-1].content

        prompt = f"""你是订单客服专员。用户的问题是：{user_message}

请使用提供的工具帮助用户解决订单问题。
如果需要更多信息，礼貌地向用户询问。"""

        messages = [HumanMessage(content=prompt)]
        response = llm_with_tools.invoke(messages)

        return {
            "messages": [AIMessage(content=f"【订单客服】{response.content}")],
            "task_result": response.content
        }

    return order_node


def create_product_agent():
    """产品客服 Agent"""

    @tool
    def get_product_info(product_name: str) -> str:
        """获取产品信息"""
        products = {
            "智能手表": "产品：智能手表 Pro\n价格：1999元\n保修：1年\n特点：健康监测、GPS定位、防水",
            "耳机": "产品：无线耳机\n价格：599元\n保修：6个月\n特点：降噪、长续航、舒适佩戴",
            "充电器": "产品：快充充电器\n价格：129元\n保修：1年\n特点：65W快充、多设备兼容",
        }
        return products.get(product_name, "未找到该产品信息")

    @tool
    def check_warranty(product_name: str) -> str:
        """检查保修状态"""
        return f"{product_name} 的保修期还有 6 个月"

    llm = get_llm(temperature=0.7)
    tools = [get_product_info, check_warranty]
    llm_with_tools = llm.bind_tools(tools)

    def product_node(state: SupervisorState) -> SupervisorState:
        """产品客服节点"""
        user_message = state["messages"][-1].content

        prompt = f"""你是产品客服专员。用户的问题是：{user_message}

请使用提供的工具帮助用户解决产品问题。
提供专业、友好的产品建议。"""

        messages = [HumanMessage(content=prompt)]
        response = llm_with_tools.invoke(messages)

        return {
            "messages": [AIMessage(content=f"【产品客服】{response.content}")],
            "task_result": response.content
        }

    return product_node


def create_tech_agent():
    """技术客服 Agent"""

    @tool
    def troubleshoot(issue: str) -> str:
        """故障排查"""
        solutions = {
            "无法开机": "请尝试：1. 长按电源键10秒强制重启 2. 充电30分钟后尝试 3. 联系售后",
            "连接蓝牙": "请尝试：1. 确保设备蓝牙已开启 2. 重启设备蓝牙 3. 删除配对后重新配对",
            "充电慢": "请尝试：1. 更换充电器和数据线 2. 清理充电口 3. 检查电源插座",
        }
        return solutions.get(issue, "请提供更多故障细节，或联系技术支持")

    @tool
    def reset_device() -> str:
        """恢复出厂设置"""
        return "已发送恢复出厂设置的指南到您的邮箱，操作前请备份数据"

    llm = get_llm(temperature=0.7)
    tools = [troubleshoot, reset_device]
    llm_with_tools = llm.bind_tools(tools)

    def tech_node(state: SupervisorState) -> SupervisorState:
        """技术客服节点"""
        user_message = state["messages"][-1].content

        prompt = f"""你是技术客服专员。用户的问题是：{user_message}

请使用提供的工具帮助用户解决技术问题。
提供清晰的步骤说明。"""

        messages = [HumanMessage(content=prompt)]
        response = llm_with_tools.invoke(messages)

        return {
            "messages": [AIMessage(content=f"【技术客服】{response.content}")],
            "task_result": response.content
        }

    return tech_node


# ==================== 创建监督者 Agent ====================


def create_supervisor_agent():
    """创建监督者 Agent"""

    llm = get_llm(temperature=0)

    def supervisor_node(state: SupervisorState) -> SupervisorState:
        """监督者节点 - 决定下一步"""
        messages = state["messages"]

        # 获取对话历史
        conversation = "\n".join([
            f"{msg.type}: {msg.content}"
            for msg in messages[-5:]  # 只看最近5条消息
        ])

        prompt = f"""你是客服团队的监督者。你需要分析用户问题，决定由哪个专门的客服来处理。

对话历史：
{conversation}

可选的客服：
1. order_agent - 订单客服：处理订单查询、取消、修改等问题
2. product_agent - 产品客服：处理产品咨询、保修、退换货等问题
3. tech_agent - 技术客服：处理技术问题、故障排查、使用指导等问题
4. end - 结束：如果问题已解决，选择 end

请分析用户问题，决定下一步：
- 如果需要更多信息，选择合适的客服
- 如果问题已解决，选择 end

只返回客服名称或 end，不要解释。"""

        response = llm.invoke([HumanMessage(content=prompt)])
        next_agent = response.content.strip().lower()

        # 清理响应
        if "end" in next_agent or "结束" in next_agent or "完成" in next_agent:
            next_agent = "end"
        elif "order" in next_agent or "订单" in next_agent:
            next_agent = "order_agent"
        elif "product" in next_agent or "产品" in next_agent:
            next_agent = "product_agent"
        elif "tech" in next_agent or "技术" in next_agent:
            next_agent = "tech_agent"
        else:
            # 默认选择产品客服
            next_agent = "product_agent"

        print(f"🎯 监督者决策: {next_agent}")

        return {"next_agent": next_agent}

    return supervisor_node


# ==================== 构建监督者 Multi-Agent 图 ====================


def create_supervisor_multi_agent():
    """创建监督者模式的 Multi-Agent 系统"""

    # 创建所有 Agent
    supervisor = create_supervisor_agent()
    order_agent = create_order_agent()
    product_agent = create_product_agent()
    tech_agent = create_tech_agent()

    # 构建图
    workflow = StateGraph(SupervisorState)

    # 添加节点
    workflow.add_node("supervisor", supervisor)
    workflow.add_node("order_agent", order_agent)
    workflow.add_node("product_agent", product_agent)
    workflow.add_node("tech_agent", tech_agent)

    # 设置入口点
    workflow.add_edge(START, "supervisor")

    # 添加条件边：从监督者到各个 Agent
    def route_to_agent(state: SupervisorState) -> str:
        """路由函数"""
        return state["next_agent"]

    workflow.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "order_agent": "order_agent",
            "product_agent": "product_agent",
            "tech_agent": "tech_agent",
            "end": END,
        }
    )

    # 每个 Agent 完成后回到监督者
    workflow.add_edge("order_agent", "supervisor")
    workflow.add_edge("product_agent", "supervisor")
    workflow.add_edge("tech_agent", "supervisor")

    # 编译图
    app = workflow.compile()

    return app


# ==================== 运行示例 ====================


def demo_supervisor_agent():
    """演示监督者模式"""

    print("\n" + "=" * 70)
    print("运行监督者 Multi-Agent 示例")
    print("=" * 70)

    # 创建系统
    app = create_supervisor_multi_agent()

    # 测试对话
    test_conversations = [
        "你好，我想查询一下订单 ORD123 的状态",
        "我的智能手表有问题，无法开机",
        "这款智能手表的保修期还有多久？",
    ]

    for user_input in test_conversations:
        print("\n" + "=" * 70)
        print(f"用户: {user_input}")
        print("=" * 70)

        # 初始状态
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "next_agent": "",
            "task_result": "",
            "final_answer": "",
        }

        # 执行对话（限制步数避免无限循环）
        for step in range(10):  # 最多10步
            result = app.invoke(initial_state)

            # 显示当前步骤
            if result["messages"]:
                last_msg = result["messages"][-1]
                if isinstance(last_msg, AIMessage):
                    print(f"\n{last_msg.content}")

            # 检查是否结束
            if result["next_agent"] == "end":
                print("\n✅ 问题已解决")
                break

            # 更新状态继续
            initial_state = result

        print()


# ==================== 监督者模式的变体 ====================


def supervisor_variations():
    """介绍监督者模式的不同变体"""

    print("\n" + "=" * 70)
    print("监督者模式的变体")
    print("=" * 70)

    variations = """
1. 路由型监督者
   ┌─────────────┐
   │ Supervisor │──┬─→ Agent A
   └─────────────┘  ├─→ Agent B
                    └─→ Agent C

   根据问题类型路由到对应 Agent
   适合：问题分类明确、各Agent职责清晰

2. 汇总型监督者
   ┌─────────────┐
   │ Supervisor │←──┬─ Agent A
   └─────────────┘   ├─ Agent B
                     └─ Agent C

   各 Agent 工作后，监督者汇总结果
   适合：需要综合多个 Agent 的结果

3. 迭代型监督者
   ┌─────────────┐
   │ Supervisor │ ⇄ Agent A ⇄ Agent B
   └─────────────┘

   监督者协调 Agent 之间的交互
   适合：Agent 之间需要协作

4. 层级型监督者
      ┌──────────┐
      │Supervisor│
      └────┬─────┘
           │
      ┌────┴────┐
      │         │
   ┌──▼──┐   ┌─▼────┐
   │Sub-A│   │Sub-B │
   └─────┘   └──────┘

   多层监督者，每个管理一组 Agent
   适合：大型复杂系统
"""
    print(variations)


# ==================== 监督者模式的优缺点 ====================


def analyze_supervisor_pattern():
    """分析监督者模式"""

    print("\n" + "=" * 70)
    print("监督者模式分析")
    print("=" * 70)

    analysis = """
✅ 优点：
1. 灵活性强 - 监督者可以动态决策
2. 易于扩展 - 添加新 Agent 不影响现有逻辑
3. 流程控制 - 监督者控制整个流程
4. 结果质量 - 监督者可以综合和优化结果
5. 容错性 - 一个 Agent 失败可以切换到另一个

❌ 缺点：
1. 监督者成为瓶颈 - 所有决策都经过监督者
2. 复杂度高 - 需要设计好的路由逻辑
3. 监督者压力大 - 需要理解所有 Agent 的能力
4. 调试困难 - 路由决策难以预测
5. 成本高 - 每次都要调用监督者

🎯 适用场景：
- 问题类型多样，需要不同专家
- 需要灵活的流程控制
- Agent 之间有协作需求
- 需要综合多个结果

🚫 不适用场景：
- 简单的线性流程
- Agent 之间完全独立
- 对实时性要求极高
- 资源受限

💡 设计要点：
1. 监督者的决策逻辑要清晰
2. 各 Agent 的职责要明确
3. 设计好状态传递机制
4. 考虑循环和终止条件
5. 记录决策过程便于调试

🔧 实现技巧：
1. 使用结构化输出（如 RouteResponse）
2. 为监督者提供充分的上下文
3. 限制最大迭代次数
4. 添加 fallback 机制
5. 监控和日志记录
"""
    print(analysis)


if __name__ == "__main__":
    print("=" * 70)
    print("Multi-Agent 模式 3：监督者模式")
    print("=" * 70)

    # 概念演示
    demo_customer_service_supervisor()

    # 运行示例
    demo_supervisor_agent()

    # 模式变体
    supervisor_variations()

    # 优缺点分析
    analyze_supervisor_pattern()

    print("\n" + "=" * 70)
    print("下一步学习")
    print("=" * 70)
    print("""
1. Agent 切换模式 - 动态选择最合适的 Agent
2. 层级模式 - 多层监督者管理
3. 对等模式 - Agent 平等协作
4. 实战项目 - 完整的 Multi-Agent 系统
    """)
