"""
LangChain 工具深度解析
=======================
深入理解工具的定义方式、参数验证、错误处理
"""

import os
import json
from typing import Optional, Literal
from datetime import datetime
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool, Tool, StructuredTool

load_dotenv()


def get_llm(model: str = "glm-4-flash", temperature: float = 0):
    """获取智谱 GLM 模型"""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_API_BASE"),
    )


# ============================================================
# 方式一：@tool 装饰器（最常用、最简洁）
# ============================================================

@tool
def simple_tool(query: str) -> str:
    """一个简单的工具示例"""
    return f"处理结果: {query}"


@tool
def tool_with_optional_params(query: str, count: int = 5) -> str:
    """
    带可选参数的工具

    Args:
        query: 查询内容
        count: 返回数量，默认5
    """
    return f"查询 '{query}'，返回 {count} 条结果"


# ============================================================
# 方式二：使用 Pydantic 定义复杂参数（推荐！）
# ============================================================

class SearchInput(BaseModel):
    """搜索工具的输入参数定义"""
    query: str = Field(description="搜索关键词")
    max_results: int = Field(default=10, ge=1, le=100, description="最大返回数量，默认10")


@tool("search_advanced", args_schema=SearchInput)
def search_advanced(query: str, max_results: int = 10) -> str:
    """
    高级搜索工具

    Args:
        query: 搜索关键词
        max_results: 最大返回数量
    """
    results = [f"结果{i+1}: 关于 '{query}' 的内容" for i in range(min(max_results, 5))]
    return "\n".join(results)


# ============================================================
# 方式三：StructuredTool 类（适合复杂逻辑）
# ============================================================

class DatabaseQueryInput(BaseModel):
    """数据库查询输入"""
    table: str = Field(description="表名，可选: users, orders")
    limit: int = Field(default=10, ge=1, le=100, description="返回条数限制")


def query_database(table: str, limit: int = 10) -> str:
    """实际的数据库查询逻辑"""
    mock_data = {
        "users": [
            {"id": 1, "name": "张三", "age": 25},
            {"id": 2, "name": "李四", "age": 30},
        ],
        "orders": [
            {"id": 101, "user_id": 1, "amount": 99.9},
            {"id": 102, "user_id": 2, "amount": 199.9},
        ],
    }

    if table not in mock_data:
        return f"错误: 表 '{table}' 不存在，可选表: users, orders"

    data = mock_data[table][:limit]
    return json.dumps(data, ensure_ascii=False, indent=2)


database_tool = StructuredTool(
    name="query_database",
    description="查询数据库表。可选表: users（用户表）, orders（订单表）",
    func=query_database,
    args_schema=DatabaseQueryInput,
)


# ============================================================
# 方式四：Tool 类（最基础的方式，适合简单字符串工具）
# ============================================================

def simple_calculator(expression: str) -> str:
    """简单的计算器"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"


calculator_tool = Tool(
    name="calculator",
    description="计算数学表达式，如 '2 + 3 * 4'",
    func=simple_calculator,
)


# ============================================================
# 工具最佳实践：错误处理和返回格式
# ============================================================

@tool
def robust_tool(data: str) -> str:
    """
    演示错误处理的最佳实践

    Args:
        data: 输入数据
    """
    try:
        if not data:
            return "错误: 输入不能为空"

        result = f"处理成功: {data}"

        return json.dumps({
            "success": True,
            "data": result,
            "timestamp": datetime.now().isoformat()
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }, ensure_ascii=False)


# ============================================================
# 演示：工具的元信息
# ============================================================

def show_tool_info():
    """展示工具的元信息"""
    print("=" * 60)
    print("工具元信息")
    print("=" * 60)

    tools = [simple_tool, search_advanced, database_tool, calculator_tool]

    for t in tools:
        print(f"\n工具名: {t.name}")
        print(f"描述: {t.description}")
        if hasattr(t, 'args_schema') and t.args_schema:
            print(f"参数 Schema:")
            schema = t.args_schema.model_json_schema()
            for prop, details in schema.get('properties', {}).items():
                required = prop in schema.get('required', [])
                req_mark = " (必填)" if required else " (可选)"
                print(f"  - {prop}{req_mark}: {details.get('description', 'N/A')}")


# ============================================================
# 演示：直接调用工具
# ============================================================

def demo_direct_call():
    """演示直接调用工具"""
    print("\n" + "=" * 60)
    print("直接调用工具")
    print("=" * 60)

    print(f"\n1. simple_tool.invoke({{'query': 'test'}})")
    print(f"   结果: {simple_tool.invoke({'query': 'test'})}")

    print(f"\n2. search_advanced.invoke({{'query': 'Python', 'max_results': 3}})")
    print(f"   结果: {search_advanced.invoke({'query': 'Python', 'max_results': 3})}")

    print(f"\n3. database_tool.invoke({{'table': 'users', 'limit': 2}})")
    print(f"   结果: {database_tool.invoke({'table': 'users', 'limit': 2})}")

    print(f"\n4. calculator_tool.invoke('123 * 456')")
    print(f"   结果: {calculator_tool.invoke('123 * 456')}")


# ============================================================
# 演示：LLM 如何理解工具
# ============================================================

def demo_llm_understand_tools():
    """演示 LLM 如何理解和选择工具"""

    print("\n" + "=" * 60)
    print("LLM 如何理解和选择工具")
    print("=" * 60)

    llm = get_llm()

    # 绑定多个工具（使用简单工具）
    tools = [simple_tool, database_tool, calculator_tool]
    llm_with_tools = llm.bind_tools(tools)

    # 测试不同的问题
    questions = [
        "帮我处理一下 'hello world' 这个数据",
        "查询 users 表的数据",
        "计算 100 + 200",
    ]

    for q in questions:
        print(f"\n问题: {q}")
        print("-" * 40)

        try:
            response = llm_with_tools.invoke(q)

            if response.tool_calls:
                for tc in response.tool_calls:
                    print(f"调用工具: {tc['name']}")
                    print(f"参数: {json.dumps(tc['args'], ensure_ascii=False)}")
            else:
                print(f"直接回答: {response.content}")
        except Exception as e:
            print(f"API 调用出错: {e}")


# ============================================================
# 演示：完整的 Agent 使用工具（LangChain 1.2+ 新 API）
# ============================================================

def demo_agent_with_tools():
    """演示 Agent 如何使用工具"""

    print("\n" + "=" * 60)
    print("Agent 完整演示（LangChain 1.2+ API）")
    print("=" * 60)

    from langchain.agents import create_agent

    llm = get_llm()
    tools = [simple_tool, database_tool, calculator_tool]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="你是一个智能助手。使用提供的工具来帮助用户解决问题。",
    )

    result = agent.invoke({
        "messages": [{"role": "user", "content": "计算 123 * 456"}]
    })

    if result and "messages" in result:
        last_message = result["messages"][-1]
        print(f"\n最终结果: {last_message.content if hasattr(last_message, 'content') else last_message}")


# ============================================================
# 总结：四种工具定义方式对比
# ============================================================

def show_comparison():
    """展示四种工具定义方式的对比"""

    print("\n" + "=" * 60)
    print("四种工具定义方式对比")
    print("=" * 60)

    comparison = """
┌─────────────────┬────────────────────────────────────────────────────┐
│ 方式            │ 适用场景                                           │
├─────────────────┼────────────────────────────────────────────────────┤
│ @tool           │ 简单工具，自动从函数签名推断参数                    │
│ 装饰器          │ 最常用，代码最简洁                                  │
├─────────────────┼────────────────────────────────────────────────────┤
│ @tool +         │ 需要参数验证、默认值、复杂类型                      │
│ Pydantic        │ 推荐用于生产环境                                    │
├─────────────────┼────────────────────────────────────────────────────┤
│ StructuredTool  │ 复杂逻辑，需要分离定义和实现                        │
│ 类              │ 适合从现有函数包装成工具                            │
├─────────────────┼────────────────────────────────────────────────────┤
│ Tool 类         │ 最基础，只支持单字符串参数                          │
│                 │ 适合最简单的工具                                    │
└─────────────────┴────────────────────────────────────────────────────┘

最佳实践：
1. 优先使用 @tool + Pydantic
2. 工具返回字符串（JSON 格式）
3. 统一错误处理
4. 提供清晰的描述（LLM 靠这个理解工具）
5. 工具描述是 LLM 理解工具的唯一途径，务必写清楚
"""
    print(comparison)


if __name__ == "__main__":
    # 1. 展示工具元信息
    show_tool_info()

    # 2. 演示直接调用
    demo_direct_call()

    # 3. 演示 LLM 理解工具
    demo_llm_understand_tools()

    # 4. 展示对比
    show_comparison()

    # 5. 演示 Agent（可选，取消注释运行）
    # demo_agent_with_tools()
