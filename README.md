# LangChain Agent 学习项目

## 环境设置

```bash
# 激活虚拟环境
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 文件，填入你的 OPENAI_API_KEY
```

## 学习路径

### 第一阶段：理解基础
1. `01_basics/` - LLM 基础调用
2. `02_prompts/` - Prompt 模板
3. `03_chains/` - 简单链式调用

### 第二阶段：Agent 核心
4. `04_tools/` - 定义和使用工具
5. `05_agents/` - 创建你的第一个 Agent
6. `06_memory/` - 给 Agent 添加记忆

### 第三阶段：进阶
7. `07_multi_agent/` - 多 Agent 协作
8. `08_examples/` - 实战案例

## 运行示例

```bash
python 01_basics/hello_llm.py
```
