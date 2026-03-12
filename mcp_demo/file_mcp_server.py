"""
MCP Server 实现示例：文件操作
================================
从零实现一个 MCP Server，理解其工作原理

运行方式：
  python file_mcp_server.py

然后在 Claude Code 中配置使用这个 MCP server
"""

import json
import sys
import os
from pathlib import Path


class FileMCPServer:
    """简单的文件操作 MCP Server"""

    def __init__(self, allowed_dir: str = "."):
        self.allowed_dir = Path(allowed_dir).resolve()
        self.tools = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "list_files": self.list_files,
        }

    # ==================== 工具实现 ====================

    def read_file(self, path: str) -> str:
        """读取文件内容"""
        file_path = self._resolve_path(path)
        if not file_path.exists():
            return f"错误：文件不存在 {path}"
        return file_path.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> str:
        """写入文件"""
        file_path = self._resolve_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"已写入 {path}"

    def list_files(self, directory: str = ".") -> str:
        """列出目录下的文件"""
        dir_path = self._resolve_path(directory)
        if not dir_path.exists():
            return f"错误：目录不存在 {directory}"

        files = []
        for item in dir_path.iterdir():
            file_type = "目录" if item.is_dir() else "文件"
            files.append(f"[{file_type}] {item.name}")

        return "\n".join(files) if files else "目录为空"

    def _resolve_path(self, path: str) -> Path:
        """解析路径，确保在允许的目录内"""
        return (self.allowed_dir / path).resolve()

    # ==================== MCP 协议实现 ====================

    def handle_request(self, request: dict) -> dict:
        """处理 MCP 请求（JSON-RPC 2.0 格式）"""

        method = request.get("method")
        params = request.get("params", {})
        request_id = request.get("id")

        # 路由到对应的处理方法
        handlers = {
            "initialize": self.handle_initialize,
            "tools/list": self.handle_tools_list,
            "tools/call": self.handle_tools_call,
            "resources/list": self.handle_resources_list,
        }

        handler = handlers.get(method)
        if not handler:
            return self._error_response(request_id, -32601, f"未知方法: {method}")

        try:
            result = handler(params)
            return self._success_response(request_id, result)
        except Exception as e:
            return self._error_response(request_id, -32603, str(e))

    def handle_initialize(self, params: dict) -> dict:
        """初始化握手，返回服务器能力"""
        return {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},  # 支持工具
                "resources": {},  # 支持资源
            },
            "serverInfo": {
                "name": "file-mcp-server",
                "version": "1.0.0",
            },
        }

    def handle_tools_list(self, params: dict) -> dict:
        """返回可用工具列表"""
        return {
            "tools": [
                {
                    "name": "read_file",
                    "description": "读取文件内容",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "文件路径",
                            }
                        },
                        "required": ["path"],
                    },
                },
                {
                    "name": "write_file",
                    "description": "写入文件",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "文件路径"},
                            "content": {"type": "string", "description": "文件内容"},
                        },
                        "required": ["path", "content"],
                    },
                },
                {
                    "name": "list_files",
                    "description": "列出目录下的文件",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "directory": {
                                "type": "string",
                                "description": "目录路径，默认为当前目录",
                            }
                        },
                    },
                },
            ]
        }

    def handle_tools_call(self, params: dict) -> dict:
        """执行工具调用"""
        tool_name = params.get("name")
        arguments = params.get("arguments", {})

        if tool_name not in self.tools:
            raise ValueError(f"未知工具: {tool_name}")

        result = self.tools[tool_name](**arguments)

        return {"content": [{"type": "text", "text": result}]}

    def handle_resources_list(self, params: dict) -> dict:
        """返回可用资源列表"""
        return {"resources": []}

    # ==================== JSON-RPC 响应构建 ====================

    def _success_response(self, request_id, result) -> dict:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _error_response(self, request_id, code, message) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    # ==================== 主循环 ====================

    def run(self):
        """运行 MCP Server（通过 stdio 通信）"""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            try:
                request = json.loads(line)
                response = self.handle_request(request)
                print(json.dumps(response), flush=True)
            except json.JSONDecodeError:
                error = self._error_response(None, -32700, "无效的 JSON")
                print(json.dumps(error), flush=True)


def show_protocol_explanation():
    """展示 MCP 协议说明"""
    explanation = """
╔══════════════════════════════════════════════════════════════╗
║                     MCP 协议工作原理                          ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Claude Code                    MCP Server                   ║
║       │                              │                       ║
║       │  1. initialize               │                       ║
║       │ ────────────────────────────>│                       ║
║       │  {"method": "initialize"}    │                       ║
║       │                              │                       ║
║       │  2. 返回能力                 │                       ║
║       │ <────────────────────────────│                       ║
║       │  {"capabilities": {...}}     │                       ║
║       │                              │                       ║
║       │  3. tools/list               │                       ║
║       │ ────────────────────────────>│                       ║
║       │                              │                       ║
║       │  4. 返回工具列表             │                       ║
║       │ <────────────────────────────│                       ║
║       │  {"tools": [...]}            │                       ║
║       │                              │                       ║
║       │  5. tools/call               │                       ║
║       │ ────────────────────────────>│                       ║
║       │  {"name": "read_file",       │                       ║
║       │   "arguments": {...}}        │                       ║
║       │                              │                       ║
║       │  6. 返回执行结果             │                       ║
║       │ <────────────────────────────│                       ║
║       │  {"content": [...]}          │                       ║
║       │                              │                       ║
╚══════════════════════════════════════════════════════════════╝

通信方式：
- stdio: 通过标准输入/输出通信（本地 MCP）
- SSE: 通过 HTTP 长连接通信（远程 MCP）

协议格式：
- JSON-RPC 2.0
- 每行一个 JSON 请求/响应

关键概念：
1. capabilities: 服务器声明自己支持什么能力
2. tools: 可调用的函数，带 JSON Schema 描述参数
3. resources: 可访问的资源（文件、数据等）
4. prompts: 预定义的提示词模板
"""
    print(explanation)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--explain":
        show_protocol_explanation()
    else:
        # 获取允许的目录
        allowed_dir = sys.argv[1] if len(sys.argv) > 1 else "."
        print(f"启动 MCP Server，允许目录: {allowed_dir}", file=sys.stderr)
        server = FileMCPServer(allowed_dir)
        server.run()
