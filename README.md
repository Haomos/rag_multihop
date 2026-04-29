# 多跳推理 RAG 知识图谱系统

一个支持**多跳推理**、**知识图谱增强**、**多知识库管理**的 RAG (Retrieval-Augmented Generation) 系统。

基于 LangChain + FAISS + Neo4j 构建，提供 Gradio Web 界面，支持多种 LLM Provider（Ollama / MiniMax / DeepSeek / 智谱）动态切换。

---

## ✨ 核心特性

- **🔍 多跳推理 (Multi-Hop)**：LLM 自动判断信息是否充足，迭代检索缺失信息，回答复杂问题
- **🕸️ 知识图谱增强**：基于 Neo4j 构建文档知识图谱，实现向量检索 + 图谱混合检索
- **📚 多知识库管理**：支持创建、切换、删除多个独立知识库，数据隔离
- **🤖 多模型动态切换**：支持 Ollama（本地）、MiniMax、DeepSeek、智谱 GLM-4 等 Provider
- **📊 Rerank 精排**：使用 CrossEncoder 对向量检索结果二次排序，提升精度
- **💬 会话持久化**：基于 SQLite 的多会话管理，支持历史记录、重命名、导出
- **📈 RAG 评估**：内置评估框架，支持 Faithfulness / Relevance / Precision / Recall 指标
- **⚡ 流式输出**：答案实时打字机效果输出，提升交互体验
- **📄 多格式文档支持**：PDF（含 OCR）、TXT、Markdown、Word、Excel

---

## 🏗️ 技术栈

| 模块 | 技术 |
|------|------|
| LLM 推理 | Ollama / MiniMax / DeepSeek / 智谱 GLM-4 |
| Embedding | HuggingFace (BAAI/bge-m3) |
| Rerank | BAAI/bge-reranker-v2-m3 |
| 向量数据库 | FAISS |
| 知识图谱 | Neo4j |
| 文本分割 | RecursiveCharacterTextSplitter |
| OCR | PaddleOCR（中文，可选 GPU 加速）|
| 前端 | Gradio |
| 会话存储 | SQLite |

---

## 📐 架构概览

```
用户提问 → main.py (Gradio UI)
              ↓
         rag.py (RAG 核心)
              ↓
    ┌─────────┴─────────┐
    ↓                   ↓
 向量检索(FAISS)    图检索(Neo4j)
    ↓                   ↓
 Rerank精排        实体关系子图
    └─────────┬─────────┘
              ↓
         LLM 融合生成
              ↓
         流式返回答案
```

**文档入库流程：**
```
PDF/Word/Excel/TXT → 文本提取 → 分块 → Embedding → FAISS 向量库
                                               ↓
                                          知识图谱构建(Neo4j)
```

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建并激活 conda 环境（推荐）
conda create -n rag-kg python=3.10
conda activate rag-kg
```

### 2. 安装系统依赖

**PDF 转图片（OCR 需要）：**

```bash
# Ubuntu / Debian
sudo apt-get install poppler-utils

# macOS
brew install poppler

# Windows (conda)
conda install -c conda-forge poppler
```

**Neo4j（知识图谱）：**

```bash
# Docker 方式（推荐）
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:latest

# 或使用 Neo4j Desktop / 本地安装
```

### 3. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

> **注意**：如果需要 GPU 加速 OCR，请先安装 `paddlepaddle-gpu`，再安装 `paddleocr`。

### 4. 配置 API Key（可选）

如果你需要使用在线 LLM（MiniMax / DeepSeek / 智谱）：

```python
# 编辑 config.py
MINIMAX_API_KEY = "your-minimax-api-key"
# 或配置 DeepSeek / 智谱的 api_key
```

默认使用 Ollama 本地模型，无需配置 API Key。

### 5. 启动 Ollama（如使用本地模型）

```bash
ollama serve
ollama pull qwen3:8b
ollama pull qwen3:4b   # 知识图谱构建用（轻量快速）
```

### 6. 启动系统

```bash
python main.py
```

访问 http://localhost:7860

---

## 📁 文件结构

```
├── main.py                 # Gradio Web UI 入口、会话管理、路由分发
├── rag.py                  # RAG 核心：文档加载、向量检索、多跳推理、混合检索
├── llm.py                  # LLM 统一封装，支持多 Provider 动态切换
├── config.py               # 全局配置（模型、路径、阈值、API Key）
├── knowledge_graph.py      # 知识图谱构建：LLM 提取实体关系 → Neo4j
├── neo4j_client.py         # Neo4j 数据库客户端封装
├── conversation_db.py      # SQLite 会话持久化（多会话、消息记录）
├── evaluation.py           # RAG 评估模块（RAGAS + 简化评估）
├── requirements.txt        # Python 依赖
├── test_data_example.json  # 评估测试数据示例
└── test_data/              # 示例数据
```

---

## ⚙️ 关键配置说明

编辑 `config.py`：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `EMBEDDING_MODEL` | Embedding 模型 | BAAI/bge-m3 |
| `RERANK_MODEL` | Rerank 模型 | BAAI/bge-reranker-v2-m3 |
| `OLLAMA_BASE_URL` | Ollama 服务地址 | http://localhost:11434 |
| `NEO4J_URI` / `NEO4J_PASSWORD` | Neo4j 连接信息 | bolt://localhost:7687 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 文本分块大小和重叠 | 800 / 200 |
| `TOP_K` | 向量检索返回文档数 | 5 |
| `ENABLE_KNOWLEDGE_GRAPH` | 默认启用知识图谱 | True |

---

## 🖥️ 使用指南

### 界面标签页

| 标签页 | 功能 |
|--------|------|
| **💬 会话** | 查看历史会话、新建/删除/重命名/导出对话 |
| **📚 知识库** | 创建/切换/删除知识库，上传多格式文档 |
| **⚙️ 设置** | 切换 LLM 模型、启用/关闭知识图谱和多跳推理、调整相关性阈值 |
| **🕸️ 图谱** | 查看知识图谱统计、重建/清空图谱 |
| **📊 评估** | 运行 RAG 效果评估，生成量化报告 |

### 文档上传

- 支持格式：PDF、TXT、MD、DOCX、XLSX/XLS
- **PDF OCR**：扫描版 PDF 需勾选"启用 PDF OCR"（处理较慢但必需）
- 每个知识库的文档和图谱互相隔离

---

## 📊 RAG 评估

系统内置两种评估方式：

1. **RAGAS 框架评估**（精确，需安装 `ragas`）
2. **简化评估**（基于 LLM 打分，无需额外依赖）

评估指标：
- **Faithfulness**（忠实度）：答案是否基于检索文档，无幻觉
- **Answer Relevance**（答案相关性）：答案是否回答了问题
- **Context Precision**（上下文精度）：检索的文档是否都相关
- **Context Recall**（上下文召回）：相关文档是否都被检索到

---

## ⚠️ 注意事项

1. **首次启动**会自动下载 HuggingFace Embedding 和 Rerank 模型（约 2~3GB），请确保网络畅通
2. **Neo4j 未连接**时，系统会自动回退到纯向量检索模式，不影响基础问答功能
3. **知识图谱构建**默认使用轻量模型（qwen3:4b），可在 `config.py` 中修改 `KG_LLM_PROVIDER`
4. **多跳推理**在流式输出模式下默认关闭（避免多轮阻塞），可在设置中开启，非流式模式下生效

---

## 📄 License

MIT License
