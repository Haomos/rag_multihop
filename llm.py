"""
LLM 调用模块 - 支持多种 LLM 提供商动态切换
"""

import requests
import json
import urllib3
import logging
import sys
from typing import Optional, List, Dict, Any
from config import *

# 配置日志 (不使用 basicConfig，避免冲突)
llm_logger = logging.getLogger(__name__)
llm_logger.setLevel(logging.DEBUG)
if not llm_logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('[%(name)s] %(levelname)s - %(message)s'))
    llm_logger.addHandler(handler)

# 禁用 SSL 警告 (仅用于测试)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 全局 LLM 实例缓存
_llm_instances: Dict[str, Any] = {}
_current_provider: str = CURRENT_LLM_PROVIDER


class MiniMaxLLM:
    def __init__(self):
        """初始化 MiniMax LLM (Anthropic 兼容)"""
        self.api_key = MINIMAX_API_KEY
        self.base_url = MINIMAX_BASE_URL
        self.model = MINIMAX_MODEL

    def generate(self, prompt: str, max_tokens: int = 2048, system: str = "You are a helpful assistant.") -> str:
        """生成回复"""
        url = f"{self.base_url}/v1/messages"

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }

        try:
            llm_logger.info(f"[LLM] Request URL: {url}")
            response = requests.post(url, headers=headers, json=payload, timeout=120, verify=False)
            llm_logger.info(f"[LLM] Status Code: {response.status_code}")
            llm_logger.info(f"[LLM] Response headers: {dict(response.headers)}")

            response.raise_for_status()
            result = response.json()

            llm_logger.info(f"[LLM] Response JSON keys: {list(result.keys())}")

            # 检查 API 是否返回了错误信息
            if "error" in result:
                llm_logger.error(f"[LLM] API Error in response: {result['error']}")
                return f"API 错误: {result['error']}"

            # 检查 base_resp 中的错误
            if "base_resp" in result:
                llm_logger.info(f"[LLM] base_resp: {result['base_resp']}")
                if result["base_resp"].get("status_code") != 0:
                    return f"API 错误: {result['base_resp'].get('status_msg', '未知错误')}"

            # Anthropic API 格式返回
            if "content" in result and len(result["content"]) > 0:
                # 提取文本内容
                for block in result["content"]:
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        llm_logger.info(f"[LLM] Extracted text (length: {len(text)})")
                        return text
                llm_logger.warning(f"[LLM] No text block found, returning content: {result['content']}")
                return str(result["content"])
            else:
                llm_logger.error(f"[LLM] Unexpected response format: {result}")
                return f"API 返回格式错误: {result}"

        except requests.exceptions.HTTPError as e:
            # 捕获 HTTP 错误并返回详细信息
            llm_logger.error(f"[LLM] HTTP Error: {e}")
            try:
                error_detail = e.response.json()
                llm_logger.error(f"[LLM] HTTP Error Detail: {error_detail}")
                return f"API HTTP 错误 ({e.response.status_code}): {json.dumps(error_detail, ensure_ascii=False)}"
            except Exception as ex:
                llm_logger.error(f"[LLM] Could not parse error response: {ex}")
                return f"API HTTP 错误: {str(e)}"
        except requests.exceptions.RequestException as e:
            llm_logger.error(f"[LLM] Request Exception: {e}")
            return f"API 调用失败: {str(e)}"
        except json.JSONDecodeError as e:
            llm_logger.error(f"[LLM] JSON Decode Error: {e}")
            return f"JSON 解析失败: {str(e)}"


class OllamaLLM:
    """Ollama 本地 LLM 客户端"""
    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = base_url or OLLAMA_BASE_URL
        self.model = model or OLLAMA_CHAT_MODEL

    def generate(self, prompt: str, max_tokens: int = 2048, system: str = "You are a helpful assistant.") -> str:
        """使用 Ollama 生成回复"""
        url = f"{self.base_url}/api/generate"

        # 检测是否需要禁用思考模式（qwen3.x 系列模型）
        disable_thinking = "qwen3" in self.model.lower() or "qwen3.5" in self.model.lower()

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": 4096,  # 增加上下文窗口
                "temperature": 0.7,
            }
        }

        # 对 qwen3.x 模型，在 system prompt 中禁用思考模式
        if disable_thinking:
            system = system + "\n\n/no_think"

        if system:
            payload["system"] = system

        try:
            llm_logger.info(f"[OLLAMA] Request URL: {url}")
            llm_logger.info(f"[OLLAMA] Model: {self.model}")
            response = requests.post(url, json=payload, timeout=120)
            llm_logger.info(f"[OLLAMA] Status Code: {response.status_code}")

            response.raise_for_status()
            result = response.json()

            llm_logger.info(f"[OLLAMA] Response keys: {list(result.keys())}")

            # 检查错误
            if "error" in result:
                llm_logger.error(f"[OLLAMA] Error: {result['error']}")
                return f"Ollama 错误: {result['error']}"

            # 提取回复
            if "response" in result:
                text = result["response"]
                llm_logger.info(f"[OLLAMA] Generated text (length: {len(text)})")
                return text
            else:
                llm_logger.error(f"[OLLAMA] Unexpected format: {result}")
                return f"Ollama 返回格式错误: {result}"

        except Exception as e:
            llm_logger.error(f"[OLLAMA] Error: {e}")
            return f"Ollama 调用失败: {str(e)}"

    def stream_generate(self, prompt: str, max_tokens: int = 2048, system: str = "You are a helpful assistant."):
        """流式生成回复 (生成器)"""
        url = f"{self.base_url}/api/generate"

        # 检测是否需要禁用思考模式（qwen3.x 系列模型）
        disable_thinking = "qwen3" in self.model.lower() or "qwen3.5" in self.model.lower()

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,  # 启用流式
            "options": {
                "num_ctx": 4096,
                "temperature": 0.7,
            }
        }

        # 对 qwen3.x 模型，在 system prompt 中禁用思考模式
        if disable_thinking:
            system = system + "\n\n/no_think"

        if system:
            payload["system"] = system

        try:
            llm_logger.info(f"[OLLAMA-STREAM] Request URL: {url}")
            llm_logger.info(f"[OLLAMA-STREAM] Model: {self.model}")

            response = requests.post(url, json=payload, timeout=120, stream=True)
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line.decode('utf-8'))
                        if "response" in chunk:
                            yield chunk["response"]
                        if chunk.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue

        except Exception as e:
            llm_logger.error(f"[OLLAMA-STREAM] Error: {e}")
            yield f"[错误: {str(e)}]"


# 当前使用的 LLM 类型 (向后兼容)
LLM_TYPE = "ollama"  # 可选: "minimax" 或 "ollama"

# 全局 LLM 实例缓存
_llm_instances: Dict[str, Any] = {}
_current_provider: str = None


class OpenAICompatibleLLM:
    """OpenAI 兼容 API 的 LLM (支持 DeepSeek、智谱等)"""
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model

    def generate(self, prompt: str, max_tokens: int = 2048, system: str = "You are a helpful assistant.") -> str:
        """生成回复"""
        url = f"{self.base_url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": 0.7
        }

        try:
            llm_logger.info(f"[OpenAI] Request URL: {url}")
            llm_logger.info(f"[OpenAI] Model: {self.model}")
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            llm_logger.info(f"[OpenAI] Status Code: {response.status_code}")

            response.raise_for_status()
            result = response.json()

            if "error" in result:
                llm_logger.error(f"[OpenAI] Error: {result['error']}")
                return f"API 错误: {result['error'].get('message', result['error'])}"

            if "choices" in result:
                text = result["choices"][0]["message"]["content"]
                llm_logger.info(f"[OpenAI] Generated text (length: {len(text)})")
                return text
            else:
                llm_logger.error(f"[OpenAI] Unexpected format: {result}")
                return f"API 返回格式错误: {result}"

        except Exception as e:
            llm_logger.error(f"[OpenAI] Error: {e}")
            return f"API 调用失败: {str(e)}"


def get_llm(provider_id: str = None):
    """获取指定提供商的 LLM 实例（支持动态切换）"""
    global _llm_instances, _current_provider

    # 如果没有指定 provider_id， 使用当前提供商
    if provider_id is None:
        provider_id = CURRENT_LLM_PROVIDER

    # 检查缓存
    if provider_id in _llm_instances:
        return _llm_instances[provider_id]

    # 获取提供商配置
    if provider_id not in LLM_PROVIDERS:
        llm_logger.warning(f"未知的 LLM 提供商: {provider_id}，使用默认")
        provider_id = "ollama-qwen:8b"

    config = LLM_PROVIDERS[provider_id]
    provider_type = config.get("type", "ollama")

    llm_logger.info(f"Creating LLM instance: {provider_id} ({config.get('name')})")

    # 根据类型创建实例
    if provider_type == "ollama":
        instance = OllamaLLM(
            base_url=config.get("base_url", OLLAMA_BASE_URL),
            model=config.get("model", OLLAMA_CHAT_MODEL)
        )
    elif provider_type == "minimax":
        instance = MiniMaxLLM()
    elif provider_type == "openai_compatible":
        api_key = config.get("api_key", "")
        if not api_key:
            llm_logger.warning(f"提供商 {provider_id} 未配置 API Key")
            # 回退到 Ollama
            instance = OllamaLLM()
        else:
            instance = OpenAICompatibleLLM(
                base_url=config["base_url"],
                api_key=api_key,
                model=config["model"]
            )
    else:
        llm_logger.warning(f"未知的提供商类型: {provider_type}")
        instance = OllamaLLM()

    # 缓存实例
    _llm_instances[provider_id] = instance
    _current_provider = provider_id

    return instance


def set_llm_provider(provider_id: str) -> bool:
    """切换 LLM 提供商"""
    global CURRENT_LLM_PROVIDER

    if provider_id not in LLM_PROVIDERS:
        llm_logger.warning(f"未知的 LLM 提供商: {provider_id}")
        return False

    CURRENT_LLM_PROVIDER = provider_id
    llm_logger.info(f"LLM 提供商已切换为: {provider_id}")
    return True


def get_available_providers() -> List[Dict]:
    """获取所有可用的 LLM 提供商"""
    providers = []
    for provider_id, config in LLM_PROVIDERS.items():
        providers.append({
            "id": provider_id,
            "name": config.get("name", provider_id),
            "type": config.get("type", "unknown"),
            "has_api_key": bool(config.get("api_key"))
        })
    return providers


def get_current_provider() -> str:
    """获取当前 LLM 提供商 ID"""
    return CURRENT_LLM_PROVIDER


# 向后兼容: 保留原来的 MiniMaxLLM 类名
_LLM = MiniMaxLLM
