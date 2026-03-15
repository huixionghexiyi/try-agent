import os
from tempfile import tempdir

from dotenv.main import load_dotenv
from langchain_core.tools.convert import tool
from langchain_openai.chat_models.base import ChatOpenAI
from pydantic import SecretStr
from pydantic.types import SecretType

load_dotenv()

"""
1. 创建llm连接
2. 创建 agent
3. 创建 prompt
4. 获取响应
"""


def get_llm(model: str, temperature: float = 0):
    api_key = SecretStr(os.getenv("ZHIPU_API_KEY") or "")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=os.getenv("ZHIPU_API_BASE"),
    )
