"""
MCP 交互测试
================
模拟 Claude Code 如何与 MCP Server 交互
"""

import json
import subprocess
import sys

def test_mcp_interaction():
    """模拟完整的 MCP 交互流程"""

    print("=" * 60)
    print("模拟 MCP 交互流程")
    print("=" * 60)

    # 准备测试文件
    test_dir = "/tmp/mcp_test"
    import os
    os.makedirs(test_dir, exist_ok=True)

    # 测试用的 MCP 服务器
    server_path = os.path.join(os.path.dirname(__file__), "file_mcp_server.py")

    # 启动 MCP 服务器
    proc = subprocess.Popen(
        ["python", server_path, test_dir],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    def send_request(request):
        """发送请求并获取响应"""
        request_str = json.dumps(request) + "\n"
        print(f"\n>>> 发送请求:\n{json.dumps(request, indent=2, ensure_ascii=False)}")

        proc.stdin.write(request_str)
        proc.stdin.flush()

        # 读取响应
        response_line = proc.stdout.readline()
        if response_line:
            response = json.loads(response_line)
            print(f"\n<<< 收到响应:\n{json.dumps(response, indent=2, ensure_ascii=False)}")
            return response
        return None

    try:
        # 1. 初始化
        print("\n" + "-" * 60)
        print("步骤 1: 初始化连接")
        print("-" * 60)

        init_response = send_request({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "clientInfo": {"name": "test-client", "version": "1.0.0"}
            }
        })

        # 2. 获取工具列表
        print("\n" + "-" * 60)
        print("步骤 2: 获取可用工具")
        print("-" * 60)

        tools_response = send_request({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        })

        # 3. 写入文件
        print("\n" + "-" * 60)
        print("步骤 3: 调用 write_file 工具")
        print("-" * 60)

        write_response = send_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "write_file",
                "arguments": {
                    "path": "hello.txt",
                    "content": "你好，MCP！\n这是测试文件。"
                }
            }
        })

        # 4. 读取文件
        print("\n" + "-" * 60)
        print("步骤 4: 调用 read_file 工具")
        print("-" * 60)

        read_response = send_request({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "read_file",
                "arguments": {
                    "path": "hello.txt"
                }
            }
        })

        # 5. 列出文件
        print("\n" + "-" * 60)
        print("步骤 5: 调用 list_files 工具")
        print("-" * 60)

        list_response = send_request({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "list_files",
                "arguments": {
                    "directory": "."
                }
            }
        })

        print("\n" + "=" * 60)
        print("交互完成！")
        print("=" * 60)

    finally:
        proc.terminate()


if __name__ == "__main__":
    test_mcp_interaction()
