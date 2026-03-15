#!/usr/bin/env python3
"""
Claude Code IM 代理服务器
通过 IM 对接 Claude Code CLI
"""

import subprocess
import json
import os
from typing import Optional, Dict, Any
from dataclasses import dataclass
import tempfile
import shutil

@dataclass
class ClaudeResponse:
    """Claude Code 响应封装"""
    result: str
    is_error: bool
    cost_usd: float
    duration_ms: int
    session_id: str
    permission_denials: list

    def to_dict(self) -> dict:
        return {
            "success": not self.is_error,
            "result": self.result,
            "cost_usd": self.cost_usd,
            "duration_ms": self.duration_ms,
            "session_id": self.session_id,
            "warnings": self.permission_denials
        }


class ClaudeCodeProxy:
    """Claude Code CLI 代理"""

    # 默认工具白名单（移除危险的 git push 等）
    DEFAULT_ALLOWED_TOOLS = [
        "Read",
        "Glob",
        "Grep",
        "Edit",
        "Write",
        "Bash(git:status,git:diff,git:log,git:show)",  # 允许只读 git
        "Bash(npm:test,npm:lint,python:-m:pytest)",     # 允许测试
        "Bash(ls,cat,head,tail)"                        # 允许基本命令
    ]

    def __init__(
        self,
        workspace: str = None,
        max_budget_usd: float = 1.0,
        allowed_tools: list = None
    ):
        """
        初始化代理

        Args:
            workspace: 工作目录，None 则使用临时目录
            max_budget_usd: 单次调用最大预算（美元）
            allowed_tools: 允许的工具列表
        """
        self.workspace = workspace or self._create_temp_workspace()
        self.max_budget_usd = max_budget_usd
        self.allowed_tools = allowed_tools or self.DEFAULT_ALLOWED_TOOLS

        # 确保工作目录存在
        os.makedirs(self.workspace, exist_ok=True)

    def _create_temp_workspace(self) -> str:
        """创建临时工作目录"""
        temp_dir = tempfile.mkdtemp(prefix="claude_proxy_")
        print(f"⚠️  使用临时工作目录: {temp_dir}")
        return temp_dir

    def __del__(self):
        """清理临时目录"""
        if hasattr(self, 'workspace') and self.workspace.startswith('/tmp/'):
            try:
                shutil.rmtree(self.workspace)
            except:
                pass

    def ask(self, prompt: str, session_id: Optional[str] = None) -> ClaudeResponse:
        """
        向 Claude Code 提问

        Args:
            prompt: 用户输入
            session_id: 会话 ID（用于多轮对话）

        Returns:
            ClaudeResponse: 结构化响应
        """
        # 构建命令
        cmd = [
            "claude",
            "-p",                         # 非交互模式
            "--output-format", "json",    # JSON 输出
            "--permission-mode", "default",  # 需要权限确认
            "--max-budget-usd", str(self.max_budget_usd),
            "--allowed-tools", ",".join(self.allowed_tools)
        ]

        # 如果有 session_id，恢复会话
        if session_id:
            cmd.extend(["--resume", session_id])

        # 执行命令（通过 stdin 传递输入）
        try:
            result = subprocess.run(
                cmd,
                input=prompt,  # 通过 stdin 传递
                capture_output=True,
                text=True,
                cwd=self.workspace,
                timeout=300  # 5 分钟超时
            )

            # 解析 JSON 输出
            if result.stdout:
                response_data = json.loads(result.stdout)
                return ClaudeResponse(
                    result=response_data.get("result", ""),
                    is_error=response_data.get("is_error", False),
                    cost_usd=response_data.get("total_cost_usd", 0),
                    duration_ms=response_data.get("duration_ms", 0),
                    session_id=response_data.get("session_id", ""),
                    permission_denials=response_data.get("permission_denials", [])
                )
            else:
                return ClaudeResponse(
                    result=f"错误: {result.stderr}",
                    is_error=True,
                    cost_usd=0,
                    duration_ms=0,
                    session_id="",
                    permission_denials=[]
                )

        except subprocess.TimeoutExpired:
            return ClaudeResponse(
                result="❌ 执行超时（5分钟）",
                is_error=True,
                cost_usd=0,
                duration_ms=0,
                session_id="",
                permission_denials=[]
            )
        except json.JSONDecodeError as e:
            return ClaudeResponse(
                result=f"❌ JSON 解析失败: {e}",
                is_error=True,
                cost_usd=0,
                duration_ms=0,
                session_id="",
                permission_denials=[]
            )
        except Exception as e:
            return ClaudeResponse(
                result=f"❌ 未知错误: {e}",
                is_error=True,
                cost_usd=0,
                duration_ms=0,
                session_id="",
                permission_denials=[]
            )


# ============ 使用示例 ============

def main():
    """测试代理"""
    print("🤖 Claude Code 代理测试\n")

    # 创建代理实例
    proxy = ClaudeCodeProxy(
        workspace="/Users/timothy/Workspace/try-agent",  # 使用实际项目目录
        max_budget_usd=0.5,  # 限制 50 美分
    )

    # 测试 1: 简单对话
    print("📝 测试 1: 简单对话")
    response = proxy.ask("用一句话介绍 Python")
    print(f"回复: {response.result}")
    print(f"成本: ${response.cost_usd:.4f}\n")

    # 测试 2: 文件操作（需要实际文件）
    print("📝 测试 2: 列出当前目录的 Python 文件")
    response = proxy.ask("列出当前目录的 .py 文件")
    print(f"回复: {response.result}")
    print(f"会话 ID: {response.session_id}\n")

    # 测试 3: 多轮对话
    print("📝 测试 3: 多轮对话（继续刚才的会话）")
    response = proxy.ask("其中哪个文件最大？", session_id=response.session_id)
    print(f"回复: {response.result}")
    print(f"总成本: ${response.cost_usd:.4f}\n")


if __name__ == "__main__":
    main()
