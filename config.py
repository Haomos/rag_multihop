# 配置文件 - 多跳推理 RAG 系统

# MiniMax Coding Plan API 配置
MINIMAX_API_KEY = "YOUR_MINIMAX_API_KEY_HERE"
MINIMAX_BASE_URL = "https://api.minimaxi.com/anthropic"  # Anthropic 兼容 API
MINIMAX_MODEL = "MiniMax-M2.5"  # 或 "MiniMax-M2.5-highspeed"

# Ollama 配置 (用于 LLM 文本生成)
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_MODEL = "qwen3:4b"  # 用于文本生成的模型

# HuggingFace Embedding 配置 (替代 Ollama Embedding)
EMBEDDING_MODEL = "BAAI/bge-m3"  # 多语言模型，效果好；备选: BAAI/bge-small-zh-v1.5
EMBEDDING_DEVICE = "cuda"  # 使用 GPU；如果显存不够改为 "cpu"

# Rerank 配置
ENABLE_RERANK = True  # 是否启用 Rerank
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # Rerank 模型
RERANK_TOP_K = 5  # Rerank 后保留的文档数

# ===========================================
# LLM 提供商配置 - 支持动态切换
# ===========================================
LLM_PROVIDERS = {
    "ollama-qwen:4b": {
        "name": "Ollama - qwen3:4b",
        "type": "ollama",
        "model": "qwen3:4b",
        "base_url": "http://localhost:11434"
    },
    "ollama-qwen:8b": {
        "name": "Ollama - qwen3:8b",
        "type": "ollama",
        "model": "qwen3:8b",
        "base_url": "http://localhost:11434"
    },
    "minimax": {
        "name": "MiniMax - M2.5",
        "type": "minimax",
        "model": "MiniMax-M2.5",
        "base_url": "https://api.minimaxi.com/anthropic",
        "api_key": MINIMAX_API_KEY
    },
    "deepseek": {
        "name": "DeepSeek - V3",
        "type": "openai_compatible",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key": ""  # 填入你的 DeepSeek API Key
    },
    "zhipu": {
        "name": "智谱 - GLM-4",
        "type": "openai_compatible",
        "model": "glm-4",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key": ""  # 填入你的智谱 API Key
    }
}

# 当前使用的 LLM 提供商 ID
CURRENT_LLM_PROVIDER = "ollama-qwen:8b"

# 向量数据库配置
FAISS_INDEX_PATH = "./faiss_index"
FAISS_INDEX_NAME = "demo_index"

# 文档配置
DOCS_PATH = "./data"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200  # 增加 overlap，减少语义被切断的情况

# RAG 配置
TOP_K = 5
MAX_ITERATIONS = 5

# Neo4j 配置
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "your_password"

# 知识图谱配置
ENABLE_KNOWLEDGE_GRAPH = True  # 默认启用知识图谱
KG_CACHE_PATH = "./kg_cache"  # 知识图谱缓存路径
KG_LLM_PROVIDER = "ollama-qwen:4b"  # 知识图谱构建专用模型
# 可选: "ollama-qwen:4b"（快速但可能不稳定）, "ollama-qwen:8b"（推荐，稳定）

# RAG 评估配置
EVALUATION_REPORT_PATH = "./evaluation_reports"  # 评估报告保存路径
