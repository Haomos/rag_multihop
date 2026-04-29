"""
多跳推理 RAG 核心模块 (Multi-Hop Retrieval-Augmented Generation)

本模块实现了一个支持多知识库、多跳推理、知识图谱增强的 RAG 系统。
主要特性：
    - 向量检索：基于 FAISS + HuggingFace Embedding 的语义检索
    - 重排序 (Rerank)：使用 CrossEncoder 对检索结果精排
    - 多跳推理：通过 LLM 判断信息是否充足，自动迭代检索缺失信息
    - 知识图谱：集成 Neo4j 图谱，实现混合检索（向量 + 图谱）
    - 多格式支持：PDF(含 OCR)、TXT、MD、DOCX、XLSX/XLS
    - 多知识库：支持创建、切换、删除多个独立知识库

依赖：
    - langchain 系列库（文本分割、向量存储、文档加载）
    - sentence_transformers（Rerank 模型）
    - paddleocr + pdf2image（PDF OCR 图片文字提取）
    - neo4j（知识图谱存储）
"""

import os
import sys
import logging
from typing import List, Dict, Any, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
import json

# 导入项目配置和辅助模块
from config import *
from llm import get_llm
from knowledge_graph import KnowledgeGraphBuilder, extract_keywords_for_graph
from neo4j_client import get_neo4j_client

# ==================== 日志配置 ====================
# 使用 getLogger 而非 basicConfig，避免与 gradio 等其他库的日志配置冲突
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('[%(name)s] %(levelname)s - %(message)s'))
    logger.addHandler(handler)

# ==================== 全局单例 ====================
# Reranker 模型采用懒加载（Lazy Loading）策略，首次调用时初始化，避免程序启动时耗时过长
_reranker = None


def get_reranker():
    """
    获取 CrossEncoder Reranker 实例（懒加载 / Singleton 模式）

    首次调用时会从 HuggingFace 加载配置中指定的 RERANK_MODEL。
    如果加载失败（如模型不存在、显存不足、依赖缺失），则返回 None，
    后续检索将跳过 Rerank 阶段。

    Returns:
        CrossEncoder | None: 加载成功的 CrossEncoder 实例，或 None
    """
    global _reranker
    if _reranker is None and ENABLE_RERANK:
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading Rerank model: {RERANK_MODEL}")
            # trust_remote_code=True 允许加载社区自定义模型架构
            _reranker = CrossEncoder(
                RERANK_MODEL,
                max_length=512,           # 模型最大输入长度
                trust_remote_code=True
            )
            logger.info("Rerank model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load Rerank model: {e}")
            return None
    return _reranker


def rerank_documents(query: str, docs: List[Document], top_k: int = None) -> List[Document]:
    """
    使用 CrossEncoder 对候选文档进行精排序（Rerank）

    原理：Embedding 检索（如 FAISS）是双塔模型，只计算查询与文档向量的相似度，
    而 CrossEncoder 将查询和文档拼接后输入 Transformer，交互更充分，排序精度更高。

    Args:
        query (str): 用户查询文本
        docs (List[Document]): 向量检索返回的候选文档列表
        top_k (int, optional): 最终保留的文档数量。默认使用配置 RERANK_TOP_K。

    Returns:
        List[Document]: 按 Rerank 分数降序排列后的前 top_k 个文档
    """
    reranker = get_reranker()
    if reranker is None or not docs:
        # Reranker 不可用或文档为空时，直接截断返回
        return docs[:top_k] if top_k else docs

    top_k = top_k or RERANK_TOP_K

    try:
        # 构建 (query, document) 对，CrossEncoder 需要成对输入
        pairs = [(query, doc.page_content) for doc in docs]

        # 预测相关性分数，返回的是一维浮点数组，值越大越相关
        scores = reranker.predict(pairs)

        # 将文档与分数绑定，并按分数降序排序
        scored_docs = list(zip(docs, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        logger.info(f"Reranked {len(docs)} docs, top score: {scored_docs[0][1]:.4f}")

        return [doc for doc, score in scored_docs[:top_k]]
    except Exception as e:
        logger.warning(f"Rerank failed: {e}")
        return docs[:top_k]  # 出错时回退到原始顺序截断

class MultiHopRAG:
    """
    多跳推理 RAG 系统主类

    该类封装了完整的 RAG 流程：文档加载 -> 文本分割 -> 向量存储 -> 多跳检索 -> 答案生成。
    同时支持知识图谱的构建与混合检索。

    Attributes:
        kb_name (str): 当前知识库名称，每个知识库拥有独立的 FAISS 索引和配置
        enable_graph (bool): 是否启用知识图谱增强检索
        embeddings (HuggingFaceEmbeddings): 文本嵌入模型实例
        llm: 大语言模型接口，由 llm.py 统一管理
        vectorstore (FAISS | None): FAISS 向量数据库实例，懒加载/初始化
        text_splitter (RecursiveCharacterTextSplitter): 文档分块器
        kb_info_path (str): 知识库元信息文件路径（JSON 格式）
        kg_builder (KnowledgeGraphBuilder | None): 知识图谱构建器，图谱关闭时为 None
    """

    def __init__(self, kb_name: str = "default", enable_graph: bool = ENABLE_KNOWLEDGE_GRAPH):
        """
        初始化多跳推理 RAG 系统

        Args:
            kb_name (str): 知识库名称，默认为 "default"
            enable_graph (bool): 是否启用知识图谱功能，默认读取全局配置
        """
        self.kb_name = kb_name
        self.enable_graph = enable_graph
        self.embeddings = self._init_embeddings()
        self.llm = get_llm()
        self.vectorstore = None  # 将在 _load_or_create_vectorstore 中赋值

        # 配置递归字符文本分割器：按字符递归分割，保持段落/句子边界
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,      # 每个文本块的最大字符数
            chunk_overlap=CHUNK_OVERLAP # 相邻块之间的重叠字符数，保证上下文连贯
        )

        # 知识库元信息文件，用于记录各知识库包含的文档及创建时间
        self.kb_info_path = os.path.join(FAISS_INDEX_PATH, "kb_info.json")
        self._ensure_kb_dir()
        self._load_or_create_vectorstore()

        # ==================== 知识图谱初始化 ====================
        self.kg_builder = None
        if self.enable_graph:
            try:
                self.kg_builder = KnowledgeGraphBuilder(kb_name=self.kb_name)
                # 双重检查 Neo4j 连接状态，若未连接则回退到纯向量检索
                neo4j = get_neo4j_client()
                if not neo4j.is_connected():
                    logger.warning("Neo4j 未连接，知识图谱功能已禁用")
                    self.enable_graph = False
            except Exception as e:
                logger.warning(f"知识图谱初始化失败: {e}")
                self.enable_graph = False
    
    # ==================== 知识库元信息管理 ====================

    def _ensure_kb_dir(self):
        """
        确保 FAISS 索引目录和知识库元信息文件存在

        若 kb_info.json 不存在，则创建一个空的 JSON 对象，
        用于后续记录各知识库包含的文档列表和创建时间。
        """
        os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
        if not os.path.exists(self.kb_info_path):
            with open(self.kb_info_path, 'w', encoding='utf-8') as f:
                json.dump({}, f, ensure_ascii=False, indent=2)

    def _load_kb_info(self) -> Dict:
        """
        加载知识库元信息（JSON 文件）

        Returns:
            Dict: 知识库信息字典，结构示例：
                {
                    "default": {
                        "documents": ["doc1.pdf", "doc2.txt"],
                        "created_at": 1715000000.0
                    }
                }
        """
        with open(self.kb_info_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _save_kb_info(self, kb_info: Dict):
        """
        持久化知识库元信息到 JSON 文件

        Args:
            kb_info (Dict): 知识库信息字典
        """
        with open(self.kb_info_path, 'w', encoding='utf-8') as f:
            json.dump(kb_info, f, ensure_ascii=False, indent=2)

    @staticmethod
    def list_knowledge_bases() -> List[str]:
        """
        静态方法：列出所有已注册的知识库名称

        Returns:
            List[str]: 知识库名称列表。若元信息文件不存在，默认返回 ["default"]
        """
        kb_info_path = os.path.join(FAISS_INDEX_PATH, "kb_info.json")
        if not os.path.exists(kb_info_path):
            return ["default"]
        with open(kb_info_path, 'r', encoding='utf-8') as f:
            kb_info = json.load(f)
        return list(kb_info.keys())

    # ==================== 嵌入模型与索引路径 ====================

    def _init_embeddings(self):
        """
        初始化 HuggingFace 句子嵌入模型

        配置说明：
            - device: 指定运行设备（cpu / cuda / mps）
            - trust_remote_code: 允许加载自定义模型架构
            - normalize_embeddings: 对输出向量做 L2 归一化，确保余弦相似度与内积等价

        Returns:
            HuggingFaceEmbeddings: 配置好的嵌入模型实例
        """
        logger.info(f"Loading HuggingFace embedding model: {EMBEDDING_MODEL}")
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={
                'device': EMBEDDING_DEVICE,
                'trust_remote_code': True,
            },
            encode_kwargs={'normalize_embeddings': True}
        )

    def _get_kb_index_path(self) -> str:
        """
        获取当前知识库在 FAISS_INDEX_PATH 下的文件前缀路径

        FAISS 实际会生成两个文件：
            - {kb_name}.faiss  : 向量索引
            - {kb_name}.pkl    : 文档元数据

        Returns:
            str: 不含后缀的索引路径前缀
        """
        return os.path.join(FAISS_INDEX_PATH, self.kb_name)
    
    def _get_kb_index_path(self) -> str:
        """获取当前知识库的索引路径"""
        return os.path.join(FAISS_INDEX_PATH, self.kb_name)

    # ==================== 文档加载器（私有方法）====================

    def _load_docx(self, file_path: str) -> List[Document]:
        """
        加载 Microsoft Word 文档 (.docx)

        提取逻辑：
            1. 遍历所有段落，收集非空段落文本
            2. 遍历所有表格，将每行单元格内容用 " | " 连接，模拟结构化数据
            3. 将段落和表格内容合并为一个 Document，保留原始文件路径和类型元数据

        Args:
            file_path (str): .docx 文件的绝对路径

        Returns:
            List[Document]: 包含提取内容的 Document 列表（通常只有 1 个元素）
        """
        from docx import Document as DocxDocument

        doc = DocxDocument(file_path)
        documents = []
        full_text = []

        # --- 提取普通段落 ---
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                full_text.append(text)

        # --- 提取表格内容 ---
        # 表格按行处理，每行内各单元格用 " | " 分隔，便于 LLM 理解结构化信息
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        row_text.append(cell_text)
                if row_text:
                    full_text.append(" | ".join(row_text))

        # 合并为单个 Document（docx 通常作为整篇文档处理，内部不再细拆，交给 text_splitter）
        content = "\n\n".join(full_text)
        if content.strip():
            documents.append(Document(
                page_content=content,
                metadata={"source": file_path, "type": "docx"}
            ))

        logger.info(f"从 Word 文档提取了 {len(documents)} 个文档片段")
        return documents

    def _load_excel(self, file_path: str) -> List[Document]:
        """
        加载 Excel 文档 (.xlsx, .xls)

        提取逻辑：
            1. 使用 pandas.ExcelFile 读取所有工作表（sheet）
            2. 对每个 sheet，将每行数据转换为 "列名: 值 | 列名: 值" 的文本形式
            3. 每个 sheet 生成一个独立的 Document，便于按 sheet 检索

        Args:
            file_path (str): Excel 文件路径

        Returns:
            List[Document]: 每个工作表对应一个 Document
        """
        import pandas as pd

        documents = []
        xl_file = pd.ExcelFile(file_path)

        for sheet_name in xl_file.sheet_names:
            df = pd.read_excel(xl_file, sheet_name=sheet_name)

            # 逐行转换：将非空字段拼接为 "列: 值" 的文本
            rows_text = []
            for idx, row in df.iterrows():
                row_items = []
                for col in df.columns:
                    value = row[col]
                    if pd.notna(value):  # 跳过 NaN 单元格
                        row_items.append(f"{col}: {value}")
                if row_items:
                    rows_text.append(" | ".join(row_items))

            # 每个 sheet 作为一个 Document，顶部标注工作表名称
            if rows_text:
                content = f"【工作表: {sheet_name}】\n\n" + "\n".join(rows_text)
                documents.append(Document(
                    page_content=content,
                    metadata={"source": file_path, "type": "excel", "sheet": sheet_name}
                ))

        logger.info(f"从 Excel 文档提取了 {len(documents)} 个工作表")
        return documents

    def _load_or_create_vectorstore(self):
        """
        加载已有 FAISS 向量数据库，或标记为需要新建

        FAISS 索引文件组成：
            - {kb_name}.faiss : 二进制索引文件（向量 + 倒排表）
            - {kb_name}.pkl   : Python pickle，存储 Document 对象和 ID 映射

        安全提示：
            allow_dangerous_deserialization=True 是因为 FAISS 使用 pickle 反序列化，
            在可信本地环境下使用；若索引来自不可信来源，需谨慎。
        """
        index_path = self._get_kb_index_path()
        if os.path.exists(index_path + ".faiss"):
            try:
                # FAISS.load_local 需要传入目录路径、嵌入模型实例、索引名称
                self.vectorstore = FAISS.load_local(
                    os.path.dirname(index_path),
                    self.embeddings,
                    self.kb_name,
                    allow_dangerous_deserialization=True
                )
                print(f"已加载知识库: {self.kb_name}")
            except Exception as e:
                print(f"加载向量数据库失败: {e}")
                self.vectorstore = None
        else:
            print(f"创建新的知识库: {self.kb_name}")
            self.vectorstore = None
    
    def _load_pdf_with_ocr(self, file_path: str, use_ocr: bool = True) -> List[Document]:
        """
        加载 PDF 文档，支持可选的 OCR 图片文字提取

        处理流程：
            1. 常规提取：使用 PyPDFLoader 提取 PDF 中的文本层内容
            2. OCR 提取（可选）：将 PDF 每页转为图片，使用 PaddleOCR 识别图片中的文字
            3. 合并：将 OCR 结果和常规提取结果合并返回

        适用场景：
            - 扫描版 PDF（纯图片，无文本层）必须开启 OCR 才能提取内容
            - 混合 PDF（既有文本层又有图片）可同时获取两种来源的内容，互补遗漏

        Args:
            file_path (str): PDF 文件路径
            use_ocr (bool): 是否启用 OCR。关闭可大幅提升速度，适用于纯电子文档

        Returns:
            List[Document]: 包含文本层和/或 OCR 结果的 Document 列表
        """
        documents = []

        # --- 步骤 1：常规文本提取 ---
        # PyPDFLoader 基于 pdfminer，可提取 PDF 中的嵌入文本层
        loader = PyPDFLoader(file_path)
        text_documents = loader.load()

        if not use_ocr:
            # 若关闭 OCR，直接返回常规提取结果（速度快）
            return text_documents

        # --- 步骤 2：OCR 图片文字提取 ---
        try:
            from pdf2image import convert_from_path  # PDF 转图片
            from paddleocr import PaddleOCR         # 中文 OCR 引擎

            logger.info(f"[OCR] 正在初始化 PaddleOCR...")
            # use_angle_cls=True 启用方向分类器，处理旋转文字
            # lang='ch' 使用中文模型，支持中英混合
            # use_gpu=True 使用 GPU 加速，若显存不足可改为 False
            # show_log=False 减少控制台冗余输出
            ocr = PaddleOCR(use_angle_cls=True, lang='ch', use_gpu=True, show_log=False)

            logger.info(f"[OCR] 正在将 PDF 转换为图片...")
            # Windows 环境下若报 poppler 缺失错误，可通过 conda 安装 poppler 或指定 POPPLER_PATH 环境变量
            poppler_path = os.environ.get('POPPLER_PATH', None)
            if poppler_path:
                images = convert_from_path(file_path, dpi=200, poppler_path=poppler_path)
            else:
                images = convert_from_path(file_path, dpi=200)

            import numpy as np
            ocr_page_count = 0
            for i, img in enumerate(images):
                logger.info(f"[OCR] 正在识别第 {i+1}/{len(images)} 页...")
                try:
                    # PaddleOCR 需要 numpy 数组作为输入（RGB 格式）
                    img_array = np.array(img)
                    result = ocr.ocr(img_array, cls=True)

                    # result[0] 包含该页所有检测到的文本行，每行格式：
                    # [[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], (text, confidence)]
                    if result and result[0]:
                        page_text = "\n".join([line[1][0] for line in result[0] if line[1][0].strip()])
                        if page_text:
                            # 每页 OCR 内容作为独立 Document，保留页码元数据，便于溯源
                            documents.append(Document(
                                page_content=page_text,
                                metadata={
                                    "source": file_path,
                                    "type": "pdf_ocr",
                                    "page": i + 1,
                                    "total_pages": len(images)
                                }
                            ))
                            ocr_page_count += 1
                except Exception as page_error:
                    # 单页失败不影响其他页，记录警告后继续
                    logger.warning(f"[OCR] 第 {i+1} 页识别失败: {type(page_error).__name__}: {page_error}")
                    continue

            if ocr_page_count > 0:
                logger.info(f"[OCR] 从图片中提取了 {ocr_page_count} 页文字内容")

        except ImportError as e:
            # 依赖未安装（如 paddlepaddle、pdf2image、poppler 等）
            logger.warning(f"[OCR] 未安装 OCR 依赖: {e}，跳过图片文字提取")
        except Exception as e:
            import traceback
            logger.warning(f"[OCR] 图片文字提取失败: {type(e).__name__}: {e}")
            logger.warning(f"[OCR] 详细错误:\n{traceback.format_exc()}")

        # --- 步骤 3：合并结果 ---
        # OCR 结果排在前面，常规文本在后，保证扫描版内容优先被检索
        documents.extend(text_documents)
        return documents

    # ==================== 核心：文档入库 ====================

    def add_document(self, file_path: str, use_ocr: bool = True):
        """
        将本地文件添加到当前知识库，支持自动类型识别和向量化

        处理流程：
            1. 根据扩展名分发给对应的加载器，提取原始文本
            2. 使用 RecursiveCharacterTextSplitter 将文档切分为 chunk
            3. 调用 Embedding 模型将 chunk 编码为向量，存入 FAISS
            4. 持久化 FAISS 索引和知识库元信息
            5. （可选）若知识图谱启用，将整篇文档文本送入图谱构建器

        支持的文件类型：
            - .pdf  : 支持文本层提取 + OCR 图片文字提取
            - .txt  : 纯文本文件
            - .md   : Markdown 文件
            - .docx : Microsoft Word 文档（含表格）
            - .xlsx / .xls : Excel 表格（每个 sheet 一个文档）

        Args:
            file_path (str): 待添加文件的绝对路径
            use_ocr (bool): 对 PDF 是否启用 OCR。扫描版 PDF 建议开启，电子文档可关闭以加速

        Raises:
            ValueError: 文件类型不支持或内容提取为空
        """
        documents = []
        file_lower = file_path.lower()

        # --- 步骤 1：按扩展名选择文档加载策略 ---
        if file_lower.endswith('.pdf'):
            documents = self._load_pdf_with_ocr(file_path, use_ocr=use_ocr)

        elif file_lower.endswith('.txt'):
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()

        elif file_lower.endswith('.md'):
            # Markdown 与纯文本使用相同的加载器，不进行 HTML 渲染
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()

        elif file_lower.endswith('.docx'):
            documents = self._load_docx(file_path)

        elif file_lower.endswith('.doc'):
            # .doc 是二进制 OLE 格式，python-docx 不支持，需用户自行转换
            raise ValueError("暂不支持 .doc 格式，请转换为 .docx 格式")

        elif file_lower.endswith(('.xlsx', '.xls')):
            documents = self._load_excel(file_path)

        else:
            raise ValueError(f"不支持的文件类型: {file_path}\n支持的类型: PDF, TXT, MD, DOCX, XLSX, XLS")

        if not documents:
            raise ValueError(f"未能从文件中提取内容: {file_path}")

        # --- 步骤 2：文本分块 ---
        # split_documents 会保留每个 chunk 的 metadata（如 source、page、type）
        splits = self.text_splitter.split_documents(documents)

        # --- 步骤 3：嵌入并更新向量库 ---
        if self.vectorstore is None:
            # 首个文档：基于所有 chunk 创建新的 FAISS 索引
            self.vectorstore = FAISS.from_documents(splits, self.embeddings)
        else:
            # 追加模式：对新 chunk 编码并合并到已有索引
            self.vectorstore.add_documents(splits)

        # --- 步骤 4：持久化索引和元信息 ---
        self.vectorstore.save_local(FAISS_INDEX_PATH, self.kb_name)

        kb_info = self._load_kb_info()
        if self.kb_name not in kb_info:
            kb_info[self.kb_name] = {"documents": [], "created_at": None}
        kb_info[self.kb_name]["documents"].append(os.path.basename(file_path))
        kb_info[self.kb_name]["created_at"] = os.path.getmtime(file_path)
        self._save_kb_info(kb_info)

        print(f"已添加 {len(splits)} 个文本块到知识库: {self.kb_name}")

        # --- 步骤 5：知识图谱构建（异步增强）---
        if self.enable_graph and self.kg_builder:
            try:
                # 图谱构建使用完整文本（不分 chunk），以保留实体间长距离关系
                full_text = "\n".join([doc.page_content for doc in documents])
                document_id = f"{self.kb_name}_{os.path.basename(file_path)}"

                kg_result = self.kg_builder.process_document(full_text, document_id)
                print(f"知识图谱构建完成: {kg_result.get('nodes', 0)} 节点, {kg_result.get('edges', 0)} 边")
            except Exception as e:
                # 图谱构建失败不应阻塞向量入库，仅记录警告
                logger.warning(f"知识图谱构建失败: {e}")

    # ==================== 知识图谱操作接口 ====================

    def add_graph_document(self, text: str, document_id: str = None) -> Dict[str, int]:
        """
        手动将文本添加到知识图谱（不经过向量库）

        适用于：
            - 动态注入短文本、实体关系数据
            - 不希望通过文本分块破坏语义完整性的场景

        Args:
            text (str): 待处理的原始文本
            document_id (str, optional): 文档唯一标识。默认生成 {kb_name}_manual

        Returns:
            Dict[str, int]: 图谱构建结果，包含 nodes、edges 数量及可能的 error 字段
        """
        if not self.enable_graph or not self.kg_builder:
            return {"nodes": 0, "edges": 0, "error": "知识图谱未启用"}

        if document_id is None:
            document_id = f"{self.kb_name}_manual"

        return self.kg_builder.process_document(text, document_id)

    def graph_retrieve(self, question: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """
        执行基于知识图谱的检索（Graph Retrieval）

        流程：
            1. 从用户问题中提取关键词（命名实体、名词短语）
            2. 对每个关键词在 Neo4j 中查询相关节点及其指定深度内的邻居
            3. 合并所有关键词的查询结果，去重后返回

        Args:
            question (str): 用户自然语言问题
            max_depth (int): 图遍历深度，默认 2（节点 -> 邻居 -> 邻居的邻居）

        Returns:
            List[Dict[str, Any]]: 检索到的子图结果，每个元素包含 entity（中心节点）
                                  和 related（关联节点及关系列表）
        """
        if not self.enable_graph or not self.kg_builder:
            return []

        # 从问题中提取图谱检索关键词（如实体名、核心概念）
        keywords = extract_keywords_for_graph(question)
        if not keywords:
            return []

        logger.info(f"提取到图检索关键词: {keywords}")

        # 对每个关键词执行 Neo4j 子图查询，合并结果
        all_results = []
        for keyword in keywords:
            related = self.kg_builder.query_related_nodes(keyword, max_depth)
            all_results.extend(related)

        return all_results

    def hybrid_query(self, question: str, relevance_threshold: float = 0.5, multi_hop: bool = True) -> Dict[str, Any]:
        """
        混合检索：向量检索 + 知识图谱增强

        核心思想：
            - 向量检索擅长语义匹配和召回大量相关段落
            - 知识图谱擅长精确实体关系、结构化常识、长距离逻辑连接
            - 二者结合，用 LLM 融合两类信息生成更完整、准确的答案

        执行步骤：
            1. 向量检索：获取与问题相关的文本片段及初步答案
            2. 图检索：获取问题中涉及实体及其关系网络
            3. 融合生成：将图谱摘要注入 prompt，指导 LLM 优先基于文档、辅以图谱信息作答

        Args:
            question (str): 用户问题
            relevance_threshold (float): 向量检索相关性阈值（0-1，越高越严格）
            multi_hop (bool): 是否启用多跳推理。本模式下先由向量侧执行多跳或单跳

        Returns:
            Dict[str, Any]: 包含 answer、reasoning_steps、graph_results、graph_summary 的结果字典
        """
        if not self.enable_graph:
            # 图谱未启用时，退化为纯向量检索
            return self.query(question, relevance_threshold, multi_hop=multi_hop)

        # --- 步骤 1：向量检索 ---
        # use_hybrid=False 防止在 query() 内部再次递归调用 hybrid_query
        vector_result = self.query(question, relevance_threshold, use_hybrid=False, multi_hop=multi_hop)
        reasoning_steps = vector_result.get("reasoning_steps", [])
        reasoning_steps.append("--- 图检索 ---")

        # --- 步骤 2：图检索 ---
        graph_results = self.graph_retrieve(question)

        if graph_results:
            # 将图谱子图转换为自然语言摘要，便于 LLM 理解
            graph_context = []
            for result in graph_results:
                entity = result.get("entity", {})
                related = result.get("related", [])
                entity_name = entity.get("name", "未知")
                entity_type = entity.get("entity_type", "实体")
                entity_desc = entity.get("description", "")

                # 构建实体描述行
                entity_info = f"【{entity_name}】({entity_type})"
                if entity_desc:
                    entity_info += f": {entity_desc}"
                context_parts = [entity_info]

                # 遍历关联节点，构建关系链文本
                for rel in related:
                    related_node = rel.get("related", {})
                    rels = rel.get("rels", [])
                    if rels and len(rels) > 0:
                        rel_info = rels[0]
                        rel_type = rel_info.get("type", "相关")
                        rel_desc = rel_info.get("description", "")
                        related_name = related_node.get("name", "未知")
                        related_type = related_node.get("entity_type", "实体")

                        relation_text = f"  → {rel_type} → 【{related_name}】({related_type})"
                        if rel_desc:
                            relation_text += f" ({rel_desc})"
                        context_parts.append(relation_text)

                graph_context.append("\n".join(context_parts))

            graph_summary = "\n\n".join(graph_context)
            reasoning_steps.append(f"图谱检索: 找到 {len(graph_results)} 个相关实体")

            # --- 步骤 3：LLM 融合生成（仅在向量侧已召回有效内容时触发）---
            original_answer = vector_result.get("answer", "")
            if "知识库为空" not in original_answer:
                # 明确指导 LLM 的使用策略，避免简单罗列实体或过度依赖图谱幻觉
                combined_prompt = f"""你是一个知识问答助手。请基于以下两部分信息回答用户问题。

## 第一部分：文档检索结果
{original_answer}

## 第二部分：知识图谱信息
以下是知识图谱中与问题相关的实体及其关系：

{graph_summary}

## 用户问题
{question}

## 回答要求
1. 优先使用文档检索结果回答问题
2. 如果知识图谱中有补充信息（如实体的具体描述、实体间的关系），可以用来丰富答案
3. 不要简单罗列图谱中的实体，而是将其自然地融入回答中
4. 如果图谱信息与问题无关，可以忽略它

请给出准确、有帮助的回答："""

                try:
                    enhanced_answer = self.llm.generate(combined_prompt)
                    vector_result["answer"] = enhanced_answer
                    vector_result["graph_info"] = graph_summary
                except Exception as e:
                    logger.warning(f"增强答案生成失败: {e}")
                    # 即使增强失败，仍保留图谱摘要供前端展示
                    vector_result["graph_info"] = graph_summary

            return {
                "answer": vector_result.get("answer"),
                "reasoning_steps": reasoning_steps,
                "graph_results": graph_results,
                "graph_summary": graph_summary if graph_results else None
            }
        else:
            reasoning_steps.append("图谱检索: 未找到相关实体")

        return {
            "answer": vector_result.get("answer"),
            "reasoning_steps": reasoning_steps,
            "graph_results": [],
            "graph_summary": None
        }

    def get_graph_stats(self) -> Dict[str, Any]:
        """
        获取当前知识库的图谱统计信息

        Returns:
            Dict[str, Any]: 包含节点数、边数、关系类型分布等统计信息，
                            若未启用图谱则返回 {"error": ...}
        """
        if not self.enable_graph or not self.kg_builder:
            return {"error": "知识图谱未启用"}

        return self.kg_builder.get_graph_summary()

    def rebuild_knowledge_graph(self, documents: List[str] = None) -> Dict[str, Any]:
        """
        重建当前知识库的知识图谱

        注意：
            - 重建会清空该知识库在 Neo4j 中的旧图谱数据
            - 需要传入原始文档列表（文本内容），由外部调用者提供

        Args:
            documents (List[str], optional): 原始文档文本内容列表。若为 None，返回错误提示。

        Returns:
            Dict[str, Any]: 重建结果，包含 total_nodes、total_edges 等
        """
        if not self.enable_graph or not self.kg_builder:
            return {"error": "知识图谱未启用"}

        # 从元信息中获取当前知识库已记录的文档名称（仅用于生成 document_id）
        kb_info = self._load_kb_info()
        doc_names = kb_info.get(self.kb_name, {}).get("documents", [])

        if documents is None:
            return {"error": "需要提供文档列表来重建知识图谱"}

        document_ids = [f"{self.kb_name}_{name}" for name in doc_names]

        return self.kg_builder.rebuild_graph(document_ids, documents)

    def set_graph_enabled(self, enabled: bool):
        """
        动态启用或禁用知识图谱功能

        常用于：
            - 用户在前端勾选/取消"启用知识图谱"时，实时切换检索模式
            - 初始化时检测 Neo4j 连接失败，自动回退禁用

        Args:
            enabled (bool): True 为启用，False 为禁用
        """
        self.enable_graph = enabled
        if enabled and self.kg_builder is None:
            try:
                self.kg_builder = KnowledgeGraphBuilder(kb_name=self.kb_name)
                neo4j = get_neo4j_client()
                if not neo4j.is_connected():
                    logger.warning("Neo4j 未连接，无法启用知识图谱")
                    self.enable_graph = False
            except Exception as e:
                logger.warning(f"知识图谱初始化失败: {e}")
                self.enable_graph = False

    # ==================== 核心：查询接口 ====================

    def query(self, question: str, relevance_threshold: float = 0.5, use_hybrid: bool = True, multi_hop: bool = True) -> Dict[str, Any]:
        """
        执行查询（支持多跳推理、混合检索、简单模式三种分支）

        路由逻辑：
            1. 若启用图谱且 use_hybrid=True，进入 hybrid_query（向量 + 图谱融合）
            2. 若向量库为空，返回提示信息
            3. 若 multi_hop=False，进入 _simple_query（单次检索，响应快）
            4. 否则进入多跳推理模式：迭代检索 -> 判断充足性 -> 生成答案

        Args:
            question (str): 用户自然语言问题
            relevance_threshold (float): 最小可接受相似度（0.0-1.0），低于此值认为知识库中无相关内容
            use_hybrid (bool): 是否允许调用知识图谱混合检索
            multi_hop (bool): 是否启用多跳推理。False 时退化为单次检索，适合简单问答和快速响应

        Returns:
            Dict[str, Any]: 结果字典，统一包含以下键：
                - answer (str): 生成的答案文本
                - reasoning_steps (List[str]): 推理/检索过程日志，便于可解释性展示
                - graph_results (None | List): 图谱原始结果（混合检索时）
                - graph_summary (None | str): 图谱摘要文本（混合检索时）
        """
        # --- 分支 1：混合检索 ---
        if self.enable_graph and use_hybrid:
            return self.hybrid_query(question, relevance_threshold, multi_hop=multi_hop)

        # --- 分支 2：空库检查 ---
        if self.vectorstore is None:
            return {
                "answer": "知识库为空，请先上传文档",
                "reasoning_steps": [],
                "graph_results": None,
                "graph_summary": None
            }

        # --- 分支 3：简单单次检索 ---
        if not multi_hop:
            return self._simple_query(question, relevance_threshold)

        # --- 分支 4：多跳推理（Multi-Hop Reasoning）---
        reasoning_steps = []
        all_contexts = []          # 累计各轮检索到的上下文
        current_question = question # 当前轮次的检索 query（可能被改写）
        iteration = 0

        while iteration < MAX_ITERATIONS:
            iteration += 1

            # 向量相似性检索，返回 (Document, distance) 列表
            # FAISS 使用余弦距离时，距离范围 [0, 2]，0 表示完全相同
            docs_with_scores = self.vectorstore.similarity_search_with_score(current_question, k=TOP_K)

            # 计算最高相似度（取最近邻的距离转换为相似度）
            max_score = max([score for doc, score in docs_with_scores])
            similarity_score = 1 - (max_score / 2)  # 距离 0 -> 相似度 1，距离 2 -> 相似度 0

            reasoning_steps.append(f"第{iteration}轮检索 - 最高相似度: {similarity_score:.3f}")

            # 若相似度低于阈值，提前终止并提示用户
            if similarity_score < relevance_threshold:
                return {
                    "answer": f"抱歉，我在知识库【{self.kb_name}】中未能找到与您问题高度相关的信息。\n\n建议：\n1. 尝试重新表述问题\n2. 上传相关文档到当前知识库\n3. 切换到其他知识库尝试",
                    "reasoning_steps": reasoning_steps,
                    "graph_results": None,
                    "graph_summary": None
                }

            # 提取本轮文档内容，追加到全局上下文池
            docs = [doc for doc, score in docs_with_scores]
            contexts = [doc.page_content for doc in docs]
            all_contexts.extend(contexts)

            # --- LLM 判断信息充足性 ---
            # 将当前检索到的前 3 个上下文片段拼合，询问 LLM 是否足以回答问题
            judge_prompt = f"""当前问题: {question}
当前检索到的信息: {' '.join(contexts[:3])}

请判断:
1. 当前信息是否足以回答原问题?
2. 如果不足,还需要什么额外信息?

只回答 "足够" 或 "不足: 需要XXX信息"
"""
            judge_result = self.llm.generate(judge_prompt)
            reasoning_steps.append(f"判断结果: {judge_result.strip()}")

            if "足够" in judge_result:
                # LLM 认为信息已充足，退出循环进入答案生成
                break
            else:
                # 信息不足：根据 LLM 的判断结果，生成一个新的搜索查询用于下一轮检索
                extract_prompt = f"""根据判断结果 "{judge_result}",生成一个新的搜索查询来获取缺失的信息。
只输出查询语句,不要其他内容。
"""
                current_question = self.llm.generate(extract_prompt).strip()

        # --- 生成最终答案 ---
        # 使用所有累计上下文作为 evidence，构建生成 prompt
        context_str = "\n".join(all_contexts)
        final_prompt = f"""基于以下信息回答问题:

信息: {context_str}

问题: {question}

请给出详细、准确的回答:
"""
        answer = self.llm.generate(final_prompt)

        return {
            "answer": answer,
            "reasoning_steps": reasoning_steps,
            "graph_results": None,
            "graph_summary": None
        }

    def _simple_query(self, question: str, relevance_threshold: float = 0.5) -> Dict[str, Any]:
        """
        简单单次检索模式（快速响应，无多跳迭代）

        流程：
            1. 从 FAISS 检索 TOP_K * 3（若启用 Rerank）或 TOP_K 个文档
            2. 计算相似度，低于阈值则直接返回
            3. （可选）使用 CrossEncoder Rerank 精排，截取前 TOP_K
            4. 将最终文档上下文输入 LLM，直接生成答案

        Args:
            question (str): 用户问题
            relevance_threshold (float): 相关性阈值

        Returns:
            Dict[str, Any]: 包含 answer、reasoning_steps 的结果字典
        """
        reasoning_steps = []

        # 若启用 Rerank，多召回一些候选文档（3 倍），为精排提供候选池
        retrieve_k = TOP_K * 3 if ENABLE_RERANK else TOP_K
        docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=retrieve_k)

        # 计算相似度并记录
        max_score = max([score for doc, score in docs_with_scores])
        similarity_score = 1 - (max_score / 2)
        reasoning_steps.append(f"向量检索 - 相似度: {similarity_score:.3f}")

        if similarity_score < relevance_threshold:
            return {
                "answer": f"抱歉，我在知识库【{self.kb_name}】中未能找到与您问题高度相关的信息。",
                "reasoning_steps": reasoning_steps,
                "graph_results": None,
                "graph_summary": None
            }

        docs = [doc for doc, score in docs_with_scores]

        # Rerank 精排阶段
        if ENABLE_RERANK and len(docs) > TOP_K:
            docs = rerank_documents(question, docs, top_k=TOP_K)
            reasoning_steps.append(f"Rerank - 保留 {len(docs)} 个文档")

        # 构建上下文字符串，文档间用分隔线区分，防止内容粘连
        contexts = [doc.page_content for doc in docs]
        context_str = "\n\n---\n\n".join(contexts)

        final_prompt = f"""基于以下信息回答问题:

信息: {context_str}

问题: {question}

请给出详细、准确的回答:
"""
        answer = self.llm.generate(final_prompt)

        return {
            "answer": answer,
            "reasoning_steps": reasoning_steps,
            "graph_results": None,
            "graph_summary": None
        }
    # ==================== 流式查询接口（Generator）====================

    def stream_query(self, question: str, relevance_threshold: float = 0.5, use_hybrid: bool = True, multi_hop: bool = False):
        """
        流式查询入口（支持打字机效果输出）

        前端通过 for chunk in stream_query() 逐块接收数据，实现实时渲染答案。
        由于多跳推理涉及多轮 LLM 调用（判断 -> 改写查询），流式模式默认关闭多跳，
        仅支持单次检索 + 可选混合图谱增强。

        Args:
            question (str): 用户问题
            relevance_threshold (float): 相关性阈值
            use_hybrid (bool): 是否使用图谱混合检索
            multi_hop (bool): 流式模式暂不支持 true，传 true 会被忽略

        Yields:
            Dict: 包含 type 字段的数据包：
                - type="reasoning" : 检索阶段完成，携带推理步骤 steps
                - type="token"     : LLM 生成的一个文本片段（逐字/逐句）
                - type="done"      : 最终完成信号，携带完整 answer 和元数据
        """
        # 流式模式下默认走混合或简单单次检索，不开启多跳（避免多轮阻塞）
        if self.enable_graph and use_hybrid:
            yield from self._stream_hybrid_query(question, relevance_threshold)
            return

        yield from self._stream_simple_query(question, relevance_threshold)

    def _stream_simple_query(self, question: str, relevance_threshold: float = 0.5):
        """
        简单流式查询（纯向量检索 + 流式生成）

        Yields:
            Dict: 数据包，类型包括 reasoning / token / done
        """
        reasoning_steps = []

        # --- 空库检查 ---
        if self.vectorstore is None:
            yield {
                "type": "done",
                "answer": "知识库为空，请先上传文档。",
                "reasoning_steps": ["向量库未初始化"]
            }
            return

        # --- 向量检索 ---
        retrieve_k = TOP_K * 3 if ENABLE_RERANK else TOP_K
        docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=retrieve_k)

        max_score = max([score for doc, score in docs_with_scores])
        similarity_score = 1 - (max_score / 2)
        reasoning_steps.append(f"向量检索 - 相似度: {similarity_score:.3f}")

        if similarity_score < relevance_threshold:
            yield {
                "type": "done",
                "answer": f"抱歉，我在知识库【{self.kb_name}】中未能找到与您问题高度相关的信息。",
                "reasoning_steps": reasoning_steps
            }
            return

        docs = [doc for doc, score in docs_with_scores]

        # --- Rerank 精排 ---
        if ENABLE_RERANK and len(docs) > TOP_K:
            docs = rerank_documents(question, docs, top_k=TOP_K)
            reasoning_steps.append(f"Rerank - 保留 {len(docs)} 个文档")

        contexts = [doc.page_content for doc in docs]
        context_str = "\n\n---\n\n".join(contexts)

        # --- 发送推理步骤（前端可切换显示为 "正在生成回答..."）---
        yield {
            "type": "reasoning",
            "steps": reasoning_steps
        }

        # --- 流式生成答案 ---
        final_prompt = f"""基于以下信息回答问题:

信息: {context_str}

问题: {question}

请给出详细、准确的回答:
"""
        full_answer = ""
        for chunk in self.llm.stream_generate(final_prompt):
            full_answer += chunk
            yield {
                "type": "token",
                "content": chunk
            }

        # --- 完成信号 ---
        yield {
            "type": "done",
            "answer": full_answer,
            "reasoning_steps": reasoning_steps
        }

    def _stream_hybrid_query(self, question: str, relevance_threshold: float = 0.5):
        """
        混合流式查询（向量 + 知识图谱 + 流式生成）

        与 _stream_simple_query 的区别：
            - 额外执行 graph_retrieve() 获取实体关系信息
            - 将图谱摘要注入 prompt，指导 LLM 融合两类信息
            - 推理步骤中追加图谱检索日志

        Yields:
            Dict: 数据包，包含 reasoning / token / done 三种类型
        """
        reasoning_steps = []

        # --- 空库检查 ---
        if self.vectorstore is None:
            yield {
                "type": "done",
                "answer": "知识库为空，请先上传文档。",
                "reasoning_steps": ["向量库未初始化"]
            }
            return

        # --- 1. 向量检索 ---
        retrieve_k = TOP_K * 3 if ENABLE_RERANK else TOP_K
        docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=retrieve_k)

        max_score = max([score for doc, score in docs_with_scores])
        similarity_score = 1 - (max_score / 2)
        reasoning_steps.append(f"向量检索 - 相似度: {similarity_score:.3f}")

        if similarity_score < relevance_threshold:
            yield {
                "type": "done",
                "answer": f"抱歉，我在知识库【{self.kb_name}】中未能找到与您问题高度相关的信息。",
                "reasoning_steps": reasoning_steps
            }
            return

        docs = [doc for doc, score in docs_with_scores]

        # Rerank
        if ENABLE_RERANK and len(docs) > TOP_K:
            docs = rerank_documents(question, docs, top_k=TOP_K)
            reasoning_steps.append(f"Rerank - 保留 {len(docs)} 个文档")

        # --- 2. 图检索 ---
        reasoning_steps.append("--- 图检索 ---")
        graph_results = self.graph_retrieve(question)

        # 构建向量上下文
        contexts = [doc.page_content for doc in docs]
        context_str = "\n\n---\n\n".join(contexts)

        # --- 3. 构建图谱摘要 ---
        graph_summary = ""
        if graph_results:
            graph_context = []
            for result in graph_results:
                entity = result.get("entity", {})
                related = result.get("related", [])
                entity_name = entity.get("name", "未知")
                entity_desc = entity.get("description", "")

                entity_info = f"【{entity_name}】"
                if entity_desc:
                    entity_info += f": {entity_desc}"
                context_parts = [entity_info]

                for rel in related:
                    related_node = rel.get("related", {})
                    rels = rel.get("rels", [])
                    if rels and len(rels) > 0:
                        rel_info = rels[0]
                        rel_type = rel_info.get("type", "相关")
                        rel_desc = rel_info.get("description", "")
                        related_name = related_node.get("name", "未知")

                        relation_text = f"  → {rel_type} → 【{related_name}】"
                        if rel_desc:
                            relation_text += f" ({rel_desc})"
                        context_parts.append(relation_text)

                graph_context.append("\n".join(context_parts))

            graph_summary = "\n\n".join(graph_context)
            reasoning_steps.append(f"图谱检索: 找到 {len(graph_results)} 个相关实体")

        # 发送推理步骤（前端可据此展示 "正在检索图谱..." 等状态）
        yield {
            "type": "reasoning",
            "steps": reasoning_steps,
            "graph_summary": graph_summary
        }

        # --- 4. 构建融合 Prompt ---
        if graph_summary:
            final_prompt = f"""你是一个知识问答助手。请基于以下两部分信息回答用户问题。

## 第一部分：文档检索结果
{context_str}

## 第二部分：知识图谱信息
{graph_summary}

## 用户问题
{question}

## 回答要求
1. 优先使用文档检索结果回答问题
2. 如果知识图谱中有补充信息，可以用来丰富答案
3. 不要简单罗列图谱中的实体，而是将其自然地融入回答中
4. 如果图谱信息与问题无关，可以忽略它

请给出准确、有帮助的回答："""
        else:
            # 无图谱结果时退化为普通向量检索 prompt
            final_prompt = f"""基于以下信息回答问题:

信息: {context_str}

问题: {question}

请给出详细、准确的回答:
"""

        # --- 5. 流式生成答案 ---
        full_answer = ""
        for chunk in self.llm.stream_generate(final_prompt):
            full_answer += chunk
            yield {
                "type": "token",
                "content": chunk
            }

        # --- 6. 完成信号 ---
        yield {
            "type": "done",
            "answer": full_answer,
            "reasoning_steps": reasoning_steps,
            "graph_summary": graph_summary
        }
