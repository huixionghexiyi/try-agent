#!/usr/bin/env python3
"""
IM + Claude Code 完整集成示例
支持企业微信/钉钉/Slack 等平台
"""

from flask import Flask, request, jsonify
from claude_code_proxy import ClaudeCodeProxy
import threading
import uuid
from typing import Dict
from datetime import datetime, timedelta

app = Flask(__name__)

# ============ 用户会话管理 ============

class UserSessionManager:
    """用户会话管理器"""

    def __init__(self):
        self.sessions: Dict[str, dict] = {}
        self.proxies: Dict[str, ClaudeCodeProxy] = {}
        self.lock = threading.Lock()

    def get_or_create_proxy(self, user_id: str, workspace: str = None) -> ClaudeCodeProxy:
        """获取或创建用户的 Claude Code 代理"""
        with self.lock:
            if user_id not in self.proxies:
                print(f"📦 为用户 {user_id} 创建新代理")
                self.proxies[user_id] = ClaudeCodeProxy(
                    workspace=workspace or f"/tmp/claude_users/{user_id}",
                    max_budget_usd=1.0  # 每用户预算限制
                )

                # 初始化会话记录
                self.sessions[user_id] = {
                    "created_at": datetime.now(),
                    "last_active": datetime.now(),
                    "total_cost": 0.0,
                    "message_count": 0
                }

            return self.proxies[user_id]

    def get_session_info(self, user_id: str) -> dict:
        """获取用户会话信息"""
        return self.sessions.get(user_id, {})

    def update_session(self, user_id: str, cost_usd: float):
        """更新会话信息"""
        if user_id in self.sessions:
            self.sessions[user_id]["last_active"] = datetime.now()
            self.sessions[user_id]["total_cost"] += cost_usd
            self.sessions[user_id]["message_count"] += 1

    def cleanup_inactive_sessions(self, max_idle_hours: int = 24):
        """清理不活跃会话"""
        with self.lock:
            now = datetime.now()
            to_remove = []

            for user_id, session in self.sessions.items():
                idle_time = now - session["last_active"]
                if idle_time > timedelta(hours=max_idle_hours):
                    to_remove.append(user_id)

            for user_id in to_remove:
                print(f"🧹 清理不活跃用户: {user_id}")
                del self.proxies[user_id]
                del self.sessions[user_id]


# 全局会话管理器
session_manager = UserSessionManager()


# ============ 权限配置 ============

USER_PERMISSIONS = {
    # 默认权限
    "default": {
        "allowed_tools": [
            "Read", "Glob", "Grep",  # 只读操作
            "Bash(ls,cat,head,tail)"  # 安全命令
        ],
        "max_budget_usd": 0.5,
        "description": "只读权限"
    },

    # 开发者权限
    "developer": {
        "allowed_tools": [
            "Read", "Glob", "Grep",
            "Edit", "Write",
            "Bash(npm:test,npm:lint,python:-m:pytest)",
            "Bash(git:status,git:diff,git:log)"
        ],
        "max_budget_usd": 2.0,
        "description": "开发权限"
    },

    # 管理员权限
    "admin": {
        "allowed_tools": ["default"],  # 所有工具
        "max_budget_usd": 10.0,
        "description": "管理员权限"
    }
}


def get_user_role(user_id: str) -> str:
    """获取用户角色（可从数据库/配置文件读取）"""
    # 这里简化处理，实际应该从数据库查询
    admin_users = ["admin", "timothy"]
    if user_id in admin_users:
        return "admin"

    # 可以根据企业组织架构获取角色
    # 例如：从 HR 系统同步
    return "developer"


# ============ IM 平台适配 ============

def format_response_for_im(result: str, platform: str) -> dict:
    """根据不同 IM 平台格式化响应"""

    # 企业微信格式
    if platform == "wechat":
        return {
            "msgtype": "text",
            "text": {
                "content": result
            }
        }

    # 钉钉格式
    elif platform == "dingtalk":
        return {
            "msgtype": "text",
            "text": {
                "content": result
            }
        }

    # Slack 格式
    elif platform == "slack":
        return {
            "response_type": "in_channel",
            "text": result
        }

    # 通用格式
    else:
        return {"message": result}


# ============ API 端点 ============

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    active_users = len(session_manager.proxies)
    return jsonify({
        "status": "ok",
        "active_users": active_users,
        "timestamp": datetime.now().isoformat()
    })


@app.route('/webhook/<platform>', methods=['POST'])
def handle_im_message(platform: str):
    """
    处理 IM 消息 Webhook

    支持的平台：
    - wechat: 企业微信
    - dingtalk: 钉钉
    - slack: Slack
    """

    # 解析不同平台的消息格式
    if platform == "wechat":
        # 企业微信格式
        data = request.json
        user_id = data.get('FromUserName', {})
        message = data.get('Content', '')

    elif platform == "dingtalk":
        # 钉钉格式
        data = request.json
        user_id = data.get('sender', {}).get('staffId', 'unknown')
        message = data.get('text', {}).get('content', '')

    elif platform == "slack":
        # Slack 格式
        data = request.form
        user_id = data.get('user_id', 'unknown')
        message = data.get('text', '')

    else:
        return jsonify({"error": "不支持的平台"}), 400

    # 空消息检查
    if not message or not message.strip():
        return jsonify({"error": "空消息"}), 400

    try:
        # 获取用户角色和权限
        role = get_user_role(user_id)
        permissions = USER_PERMISSIONS[role]

        # 获取用户代理
        proxy = session_manager.get_or_create_proxy(user_id)

        # 更新权限
        proxy.allowed_tools = permissions["allowed_tools"]
        proxy.max_budget_usd = permissions["max_budget_usd"]

        # 调用 Claude Code
        response = proxy.ask(message)

        # 更新会话统计
        session_manager.update_session(user_id, response.cost_usd)

        # 格式化 IM 响应
        im_response = format_response_for_im(response.result, platform)

        # 添加调试信息（可选）
        if role == "admin":
            im_response["text"]["content"] += f"\n\n---\n💰 成本: ${response.cost_usd:.4f} | ⏱️ {response.duration_ms}ms"

        return jsonify(im_response)

    except Exception as e:
        # 错误处理
        error_response = format_response_for_im(f"❌ 处理失败: {str(e)}", platform)
        return jsonify(error_response), 500


@app.route('/user/<user_id>/stats', methods=['GET'])
def get_user_stats(user_id: str):
    """获取用户统计信息"""
    session_info = session_manager.get_session_info(user_id)

    if not session_info:
        return jsonify({"error": "用户不存在"}), 404

    return jsonify({
        "user_id": user_id,
        "created_at": session_info["created_at"].isoformat(),
        "last_active": session_info["last_active"].isoformat(),
        "total_cost": session_info["total_cost"],
        "message_count": session_info["message_count"]
    })


@app.route('/admin/cleanup', methods=['POST'])
def cleanup_sessions():
    """清理不活跃会话（管理员接口）"""
    session_manager.cleanup_inactive_sessions(max_idle_hours=24)
    return jsonify({"status": "ok"})


# ============ 启动服务器 ============

if __name__ == '__main__':
    print("🚀 IM + Claude Code 代理服务启动")
    print("📡 支持的平台: 企业微信、钉钉、Slack")
    print("🔗 Webhook 端点:")
    print("   - 企业微信: /webhook/wechat")
    print("   - 钉钉:     /webhook/dingtalk")
    print("   - Slack:    /webhook/slack")
    print("   - 健康:     /health")
    print()

    app.run(host='0.0.0.0', port=5000, debug=True)
