"""
Multi-Agent 模式 2：并行执行（Parallel）
=========================================

并行模式让多个 Agent 同时工作：
- 多个 Agent 并行执行
- 最后合并结果
- 适合：独立任务、需要速度的场景

典型场景：
1. 多角度分析 - 从不同角度同时分析问题
2. 多源数据收集 - 同时从多个数据源收集信息
3. 多专家评审 - 多个专家同时评审同一内容
4. 多方案生成 - 同时生成多个解决方案
"""

import os
from typing import TypedDict, Annotated, Sequence, List
from operator import add
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send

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


class ParallelState(TypedDict):
    """并行 Agent 的共享状态"""
    messages: Annotated[Sequence[BaseMessage], add]
    topic: str
    analyst_results: List[str]  # 各分析师的结果
    final_summary: str  # 最终总结


# ==================== 场景示例：多角度市场分析 ====================


def demo_market_analysis():
    """
    演示：多角度市场分析
    多个分析师从不同角度同时分析同一市场
    """

    print("=" * 70)
    print("并行 Multi-Agent 示例：多角度市场分析")
    print("=" * 70)

    diagram = """
    ┌─────────────────────────────────────────────────────────────────┐
    │                   并行 Multi-Agent 系统                         │
    │                                                                 │
    │   任务: "分析电动车市场前景"                                   │
    │                                                                 │
    │                    ┌──────────────┐                            │
    │                    │   输入主题    │                            │
    │                    └──────┬───────┘                            │
    │                           │                                    │
    │           ┌───────────────┼───────────────┐                   │
    │           │               │               │                   │
    │           ▼               ▼               ▼                   │
    │    ┌──────────┐    ┌──────────┐    ┌──────────┐              │
    │    │技术分析师 │    │市场分析师 │    │政策分析师 │              │
    │    │ Technical│    │  Market  │    │  Policy  │              │
    │    │Analyst   │    │ Analyst  │    │ Analyst  │              │
    │    └─────┬────┘    └─────┬────┘    └─────┬────┘              │
    │          │               │               │                   │
    │          └───────────────┼───────────────┘                   │
    │                          │                                   │
    │                          ▼                                   │
    │                   ┌──────────────┐                            │
    │                   │  综合分析员  │                            │
    │                   │  Synthesizer │                            │
    │                   └──────┬───────┘                            │
    │                          │                                    │
    │                          ▼                                    │
    │                   ┌──────────────┐                            │
    │                   │  最终报告    │                            │
    │                   └──────────────┘                            │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    """
    print(diagram)


# ==================== 创建并行的分析师 Agent ====================


class AnalystAgent:
    """分析师 Agent 基类"""

    def __init__(self, name: str, role: str, focus: str):
        self.name = name
        self.role = role
        self.focus = focus
        self.llm = get_llm(temperature=0.6)

    def analyze(self, topic: str) -> str:
        """执行分析"""
        prompt = f"""你是一个{self.role}。请从{self.focus}的角度分析以下主题：

主题：{topic}

请提供：
1. 你的专业观点
2. 关键数据和证据
3. 结论和建议

请以简洁的段落形式呈现。"""

        messages = [HumanMessage(content=prompt)]
        response = self.llm.invoke(messages)

        return f"""
【{self.name}的分析】

{response.content}
"""


def create_analysts():
    """创建多个分析师"""
    return [
        AnalystAgent("技术分析师", "技术专家", "技术发展、创新趋势、技术挑战"),
        AnalystAgent("市场分析师", "市场专家", "市场规模、竞争格局、增长趋势"),
        AnalystAgent("政策分析师", "政策专家", "政策法规、政府支持、合规要求"),
        AnalystAgent("财务分析师", "财务专家", "投资回报、成本结构、盈利模式"),
    ]


# ==================== 创建综合 Agent ====================


def create_synthesizer_agent():
    """创建综合分析 Agent"""

    llm = get_llm(temperature=0.3)

    def synthesize(topic: str, analyses: List[str]) -> str:
        """综合多个分析结果"""
        prompt = f"""你是一个高级分析师。请综合以下各位专家的分析，形成一个完整的报告。

主题：{topic}

专家分析：
{chr(10).join(analyses)}

请提供：
1. 综合结论
2. 关键发现
3. 综合建议

请以结构化的报告形式呈现。"""

        messages = [HumanMessage(content=prompt)]
        response = llm.invoke(messages)

        return response.content

    return synthesize


# ==================== 手动并行执行示例 ====================


def demo_manual_parallel_execution():
    """手动实现并行执行"""

    print("\n【开始并行分析】\n")

    import time
    import concurrent.futures

    # 创建分析师
    analysts = create_analysts()
    topic = "电动汽车市场前景"

    # 记录开始时间
    start_time = time.time()

    # 使用线程池并行执行
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(analysts)) as executor:
        # 提交所有任务
        future_to_analyst = {
            executor.submit(analyst.analyze, topic): analyst
            for analyst in analysts
        }

        results = []
        for future in concurrent.futures.as_completed(future_to_analyst):
            analyst = future_to_analyst[future]
            try:
                result = future.result()
                results.append(result)
                print(f"✅ {analyst.name} 完成")
            except Exception as e:
                print(f"❌ {analyst.name} 失败: {e}")

    # 记录并行执行时间
    parallel_time = time.time() - start_time

    print(f"\n⏱️  并行执行耗时: {parallel_time:.2f} 秒")

    # 综合分析
    print("\n【综合分析】")
    synthesizer = create_synthesizer_agent()
    final_report = synthesizer(topic, results)

    print("\n" + "=" * 70)
    print("最终综合报告")
    print("=" * 70)
    print(final_report)

    return parallel_time


# ==================== 对比：顺序 vs 并行 ====================


def compare_sequential_vs_parallel():
    """对比顺序执行和并行执行"""

    print("\n" + "=" * 70)
    print("性能对比：顺序 vs 并行")
    print("=" * 70)

    comparison = """
假设每个分析师耗时 3 秒：

顺序执行：
─────────────────────────────────────────
技术分析师 [3s] → 市场分析师 [3s] → 政策分析师 [3s] → 财务分析师 [3s]

总耗时 = 3 + 3 + 3 + 3 = 12 秒


并行执行：
─────────────────────────────────────────
技术分析师 [3s] ──┐
市场分析师 [3s] ──┼──→ 同时进行 ──→ 综合分析 [2s]
政策分析师 [3s] ──┤
财务分析师 [3s] ──┘

总耗时 = max(3, 3, 3, 3) + 2 = 5 秒

加速比 = 12 / 5 = 2.4x
效率提升 = 140%

实际情况：
- Agent 越多，并行优势越明显
- 每个 Agent 耗时越长，并行收益越大
- 但需要考虑资源限制（API 调用限制、内存等）
"""
    print(comparison)


# ==================== 使用 LangGraph 实现并行 ====================


def create_langgraph_parallel_agents():
    """使用 LangGraph 实现并行 Multi-Agent"""

    print("\n" + "=" * 70)
    print("LangGraph 并行实现")
    print("=" * 70)

    code_example = """
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send

# 定义状态
class ParallelState(TypedDict):
    topic: str
    analyst_results: List[str]
    final_summary: str

# 定义分析师节点
def analyst_node(state: ParallelState) -> ParallelState:
    analyst = get_analyst(state["analyst_type"])
    result = analyst.analyze(state["topic"])
    return {"analyst_results": result}

# 定义综合节点
def synthesizer_node(state: ParallelState) -> ParallelState:
    synthesizer = create_synthesizer()
    summary = synthesizer(state["topic"], state["analyst_results"])
    return {"final_summary": summary}

# 构建图
workflow = StateGraph(ParallelState)

# 添加节点
workflow.add_node("analyst", analyst_node)
workflow.add_node("synthesizer", synthesizer_node)

# 添加边
workflow.add_edge(START, "analyst")
workflow.add_edge("analyst", "synthesizer")
workflow.add_edge("synthesizer", END)

# 编译
app = workflow.compile()
"""
    print(code_example)


# ==================== 并行模式的应用场景 ====================


def parallel_use_cases():
    """并行模式的应用场景"""

    print("\n" + "=" * 70)
    print("并行模式的应用场景")
    print("=" * 70)

    use_cases = """
1. 多角度分析
   - 从技术、市场、政策等多角度分析
   - 每个角度独立进行，最后综合
   - 示例：投资分析、产品评估

2. 多源数据收集
   - 同时从多个数据源收集信息
   - 数据源之间互不依赖
   - 示例：网络爬虫、API 聚合

3. 多方案生成
   - 同时生成多个解决方案
   - 评估后选择最优方案
   - 示例：算法设计、创意生成

4. 多专家评审
   - 多个专家同时评审同一内容
   - 收集反馈后综合改进
   - 示例：代码审查、论文评审

5. 并行测试
   - 同时运行多个测试用例
   - 收集所有测试结果
   - 示例：软件测试、质量保证

6. 多语言处理
   - 同时处理多种语言
   - 最后合并结果
   - 示例：翻译、本地化
"""
    print(use_cases)


# ==================== 并行模式的优缺点 ====================


def analyze_parallel_pattern():
    """分析并行模式的优缺点"""

    print("\n" + "=" * 70)
    print("并行模式分析")
    print("=" * 70)

    analysis = """
✅ 优点：
1. 速度快 - 多个任务同时进行
2. 效率高 - 充分利用资源
3. 可扩展 - 容易添加新的并行任务
4. 容错性强 - 一个失败不影响其他
5. 适合大规模任务 - 任务越多优势越明显

❌ 缺点：
1. 资源消耗大 - 同时运行多个 Agent
2. 复杂度高 - 需要处理并发和同步
3. 结果合并复杂 - 需要设计好的合并策略
4. 调试困难 - 并发问题难以重现
5. 成本高 - API 调用次数多

🎯 适用场景：
- 任务之间相互独立
- 对速度要求高
- 有充足的计算资源
- 需要多角度分析

🚫 不适用场景：
- 任务之间有强依赖关系
- 资源受限
- 需要严格的顺序控制
- 结果合并非常复杂

📊 性能考虑：
总耗时 ≈ max(所有 Agent 的耗时) + 合并耗时

加速比 = 顺序总耗时 / 并行总耗时

理想情况下：
- n 个 Agent，加速比接近 n
- 实际加速比受资源限制影响

注意事项：
1. API 速率限制
2. 内存和 CPU 使用
3. 网络带宽
4. 成本控制
"""
    print(analysis)


# ==================== 高级：Map-Reduce 模式 ====================


def introduce_map_reduce():
    """介绍 Map-Reduce 模式"""

    print("\n" + "=" * 70)
    print("高级模式：Map-Reduce")
    print("=" * 70)

    explanation = """
Map-Reduce 是并行模式的经典应用：

示例：批量文档处理

┌─────────────────────────────────────────────────────────────┐
│                     Map-Reduce 流程                         │
│                                                             │
│  输入: [doc1, doc2, doc3, doc4, doc5]                       │
│                                                             │
│  ┌──────────────────────────────────────────────┐          │
│  │              Map 阶段（并行）                  │          │
│  │  ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐        │          │
│  │  │Agent1│ │Agent2│ │Agent3│ │Agent4│  ...   │          │
│  │  │doc1  │ │doc2  │ │doc3  │ │doc4  │        │          │
│  │  └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘        │          │
│  └─────┼────────┼────────┼────────┼────────────┘          │
│        │        │        │        │                         │
│        └────────┴────────┴────────┘                         │
│                    │                                         │
│                    ▼                                         │
│  ┌──────────────────────────────────────────────┐          │
│  │           Reduce 阶段（合并）                  │          │
│  │                   ┌──────┐                   │          │
│  │                   │Aggregator              │          │
│  │                   └───┬────┘                 │          │
│  └───────────────────────┼───────────────────────┘          │
│                          │                                   │
│                          ▼                                   │
│  输出: 汇总结果                                           │
│                                                             │
└─────────────────────────────────────────────────────────────┘

应用场景：
- 批量数据处理
- 分布式爬虫
- 文档分类
- 情感分析
- 内容审核
"""
    print(explanation)


if __name__ == "__main__":
    print("=" * 70)
    print("Multi-Agent 模式 2：并行执行")
    print("=" * 70)

    # 基础概念
    demo_market_analysis()

    # 实际演示
    parallel_time = demo_manual_parallel_execution()

    # 性能对比
    compare_sequential_vs_parallel()

    # 应用场景
    parallel_use_cases()

    # 优缺点分析
    analyze_parallel_pattern()

    # LangGraph 实现
    create_langgraph_parallel_agents()

    # 高级模式
    introduce_map_reduce()

    print("\n" + "=" * 70)
    print("下一步学习")
    print("=" * 70)
    print("""
1. 监督者模式 - 主 Agent 协调其他 Agent
2. Agent 切换 - 根据需要动态选择 Agent
3. 层级模式 - Agent 的分层管理
4. 对等模式 - Agent 平等协作
    """)
