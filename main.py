"""
多跳推理 RAG 系统 - Gradio Web UI 主程序

本模块基于 Gradio 构建交互式 Web 界面，提供以下功能：
    - 多轮对话：支持流式响应、会话持久化（SQLite）
    - 知识库管理：创建、切换、删除知识库，上传多格式文档
    - 知识图谱可视化：查看统计、重建、清空图谱（Neo4j）
    - 模型切换：支持 Ollama / OpenAI 等 LLM Provider 动态切换
    - RAG 评估：内置评估框架，计算忠实度、相关性、精度、召回等指标

架构说明：
    - 前端：Gradio Blocks 组件（聊天框、侧边栏设置、文件上传）
    - 后端：MultiHopRAG 类负责检索与生成，conversation_db 负责会话持久化
    - 状态管理：全局变量 rag_instances 缓存各知识库的 RAG 实例，避免重复加载模型
"""

import os
import sys
import gradio as gr
import logging
from datetime import datetime

# ==================== 日志配置 ====================
# 使用 getLogger 而非 basicConfig，避免与 gradio、uvicorn 等框架的日志系统冲突
main_logger = logging.getLogger(__name__)
main_logger.setLevel(logging.DEBUG)
if not main_logger.handlers:
    # 文件处理器：持久化 DEBUG 级别日志到 debug.log，便于排查线上问题
    file_handler = logging.FileHandler('debug.log', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    main_logger.addHandler(file_handler)

    # 控制台处理器：输出 INFO 及以上级别日志到 stdout
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter('[%(name)s] %(levelname)s - %(message)s'))
    main_logger.addHandler(console_handler)

logger = main_logger

print(f"[MAIN] Application started at {datetime.now()}")

# 确保当前项目根目录在 sys.path 首位，解决模块导入问题
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入项目核心模块
from rag import MultiHopRAG
from config import *
from neo4j_client import get_neo4j_client
from llm import get_llm, set_llm_provider, get_available_providers, get_current_provider
from conversation_db import get_conversation_db
from evaluation import RAGEvaluator, EvaluationSample, TestDataLoader

# ==================== 全局状态 ====================
# rag_instances: 知识库名称 -> MultiHopRAG 实例的缓存字典
# 目的：避免每次请求都重新加载 Embedding 模型和 FAISS 索引，降低延迟和显存波动
rag_instances = {}
current_kb = "default"

# current_conversation_id: 当前激活的会话 UUID，用于关联 SQLite 中的消息记录
current_conversation_id = None

def get_rag(kb_name_input, enable_graph=None):
    """
    获取或创建指定知识库的 MultiHopRAG 实例（带缓存机制）

    兼容 Gradio Dropdown 的返回值（可能为字符串或字符串列表），
    并支持根据前端开关动态启用/禁用知识图谱。

    Args:
        kb_name_input: 知识库名称（str 或 list[str]）
        enable_graph (bool, optional): 是否强制启用/禁用图谱。None 时保持实例原状

    Returns:
        MultiHopRAG: 对应知识库的 RAG 实例
    """
    global rag_instances

    # Gradio Dropdown 在特定事件下可能返回列表，统一提取首个有效值
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"

    # 若缓存中无此知识库实例，则新建（首次加载会初始化 Embedding 和向量库）
    if kb_name not in rag_instances:
        from config import ENABLE_KNOWLEDGE_GRAPH
        default_enable = enable_graph if enable_graph is not None else ENABLE_KNOWLEDGE_GRAPH
        rag_instances[kb_name] = MultiHopRAG(kb_name=kb_name, enable_graph=default_enable)

    # 动态更新图谱开关状态（用户可能在同一会话中切换设置）
    if enable_graph is not None:
        rag_instances[kb_name].set_graph_enabled(enable_graph)

    return rag_instances[kb_name]


def switch_llm_model(model_name: str):
    """
    切换底层 LLM Provider（模型后端）

    遍历 config.py 中注册的 providers 列表，根据显示名称匹配 provider_id，
    调用 llm.py 中的 set_llm_provider 完成热切换。

    Args:
        model_name (str): 前端下拉框中选中的模型显示名称，如 "Ollama - qwen3:8b"

    Returns:
        str: 切换结果提示文本（带 emoji 状态标识）
    """
    providers = get_available_providers()
    for p in providers:
        if p["name"] == model_name:
            success = set_llm_provider(p["id"])
            if success:
                return f"✅ 已切换到: {model_name}"
            else:
                return f"❌ 切换失败"

    return f"❌ 未找到模型: {model_name}"


def get_kb_list():
    """
    获取所有已创建的知识库名称列表

    Returns:
        List[str]: 知识库名称列表，至少包含 "default"
    """
    return MultiHopRAG.list_knowledge_bases()


# ============ 会话管理函数（封装 conversation_db）============

def get_conv_list():
    """
    获取会话列表，用于 Gradio Dropdown 渲染

    从 SQLite 数据库查询最近 30 条会话，格式化为 "id | 标题" 字符串列表。
    Gradio Dropdown 的 choices 需要一维字符串列表，因此将 ID 和标题拼接。

    Returns:
        List[str]: 如 ["uuid-xxxx | 新对话", "uuid-yyyy | Python简介"]
    """
    conv_db = get_conversation_db()
    conversations = conv_db.list_conversations(limit=30)

    choices = []
    for conv in conversations:
        choices.append(f"{conv['id']} | {conv['title']}")

    return choices


def create_new_conversation(kb_name_input):
    """
    创建新会话并激活

    在 SQLite 中插入新会话记录，绑定当前知识库名称，
    并返回更新后的 Dropdown 组件和清空的聊天历史。

    Args:
        kb_name_input: 当前选中的知识库名称（str 或 list）

    Returns:
        Tuple[gr.Dropdown, List]: 更新后的会话下拉框和空的聊天历史
    """
    global current_conversation_id

    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"

    conv_db = get_conversation_db()
    current_conversation_id = conv_db.create_conversation(kb_name=kb_name)

    logger.info(f"Created new conversation: {current_conversation_id}")
    # 新会话标题默认为 "新对话"
    return gr.Dropdown(choices=get_conv_list(), value=f"{current_conversation_id} | 新对话"), []


def switch_conversation(conv_selection):
    """
    切换到选中的历史会话，加载聊天记录

    Args:
        conv_selection (str): Dropdown 中选中的值，格式 "uuid | 标题"

    Returns:
        List[Dict]: Gradio Chatbot 支持的 history 格式（List of {role, content}）
    """
    global current_conversation_id

    if not conv_selection:
        return []

    # 解析会话 ID（取 " | " 前的 UUID 部分）
    conv_id = conv_selection.split(" | ")[0]
    current_conversation_id = conv_id

    conv_db = get_conversation_db()
    messages = conv_db.get_messages_as_gradio_history(conv_id)

    logger.info(f"Switched to conversation: {conv_id}, {len(messages)} messages")
    return messages


def delete_current_conversation(conv_selection):
    """
    删除选中的会话（数据库级联删除该会话下的所有消息）

    若删除的是当前激活会话，清空 current_conversation_id，
    使下次提问时自动创建新会话。

    Args:
        conv_selection (str): 格式 "uuid | 标题"

    Returns:
        Tuple[gr.Dropdown, List, str]: 更新后的下拉框、空历史、状态提示
    """
    global current_conversation_id

    if not conv_selection:
        return gr.Dropdown(choices=get_conv_list()), [], "请先选择一个会话"

    conv_id = conv_selection.split(" | ")[0]
    conv_db = get_conversation_db()

    if conv_id == current_conversation_id:
        current_conversation_id = None

    conv_db.delete_conversation(conv_id)

    logger.info(f"Deleted conversation: {conv_id}")
    return gr.Dropdown(choices=get_conv_list()), [], f"已删除会话: {conv_id}"


def rename_conversation(conv_selection, new_title):
    """
    重命名会话标题

    Args:
        conv_selection (str): 当前选中的会话标识
        new_title (str): 用户输入的新标题

    Returns:
        Tuple[gr.Dropdown, str]: 更新后的下拉框（value 指向新标题）和状态提示
    """
    if not conv_selection:
        return gr.Dropdown(choices=get_conv_list()), "请先选择一个会话"

    if not new_title.strip():
        return gr.Dropdown(choices=get_conv_list()), "请输入新标题"

    conv_id = conv_selection.split(" | ")[0]
    conv_db = get_conversation_db()

    success = conv_db.update_conversation_title(conv_id, new_title.strip())

    if success:
        return gr.Dropdown(choices=get_conv_list(), value=f"{conv_id} | {new_title.strip()}"), f"已重命名为: {new_title.strip()}"
    else:
        return gr.Dropdown(choices=get_conv_list()), "重命名失败"


def export_current_conversation(conv_selection, format_type):
    """
    导出当前会话为指定格式文本

    Args:
        conv_selection (str): 选中的会话标识
        format_type (str): 导出格式，支持 "markdown" 或 "json"

    Returns:
        str: 导出的文本内容，可直接展示或复制
    """
    if not conv_selection:
        return "请先选择一个会话"

    conv_id = conv_selection.split(" | ")[0]
    conv_db = get_conversation_db()

    export_content = conv_db.export_conversation(conv_id, format=format_type)
    return export_content

def query_rag(question: str, history, kb_name_input, relevance_threshold: float, enable_graph: bool, multi_hop: bool, conv_selection=None):
    """
    处理用户查询的核心函数（Generator，支持 Gradio 流式输出）

    交互流程：
        1. 检查并确保存在活跃会话（无则自动创建）
        2. 将用户问题追加到聊天历史和数据库
        3. 调用 RAG 实例的 stream_query() 获取流式数据包
        4. 根据数据包类型实时更新前端状态（检索中 / 生成中 / 完成）
        5. 组装最终答案（含推理步骤、图谱信息、知识库标识），持久化到数据库
        6. 若该会话仅有两条消息（用户首问 + 助手首答），自动根据内容生成标题

    Args:
        question (str): 用户输入的提问文本
        history (List[Dict]): Gradio Chatbot 的当前对话历史
        kb_name_input: 当前选中的知识库名称（str 或 list）
        relevance_threshold (float): 相关性阈值滑块值
        enable_graph (bool): 是否启用知识图谱复选框状态
        multi_hop (bool): 是否启用多跳推理复选框状态（流式模式下实际被忽略）
        conv_selection: 当前选中的会话（用于保持 Dropdown 状态，暂未直接参与逻辑）

    Yields:
        Tuple[str, List[Dict], gr.Dropdown]: 依次为：
            - 清空的输入框值
            - 更新后的聊天历史
            - 更新后的会话下拉框（完成后刷新列表以显示可能生成的新标题）
    """
    global current_kb, rag_instances, current_conversation_id

    # 统一解析知识库名称
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"
    current_kb = kb_name

    if not question.strip():
        yield "", history, gr.Dropdown(choices=get_conv_list())
        return

    # --- 会话初始化 ---
    conv_db = get_conversation_db()
    if current_conversation_id is None:
        current_conversation_id = conv_db.create_conversation(kb_name=kb_name)
        logger.info(f"Auto-created conversation: {current_conversation_id}")

    # 将用户问题追加到 UI 历史和数据库
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": "⏳ **已收到消息，正在处理中...**"})
    conv_db.add_message(current_conversation_id, "user", question)

    # 第一次 yield：更新 UI 显示用户消息和"处理中"状态
    yield "", history, gr.Dropdown(choices=get_conv_list())

    try:
        logger.info(f"Query: {question}, KB: {kb_name}, Graph: {enable_graph}")

        # 更新状态为"检索中"，给用户即时反馈
        history[-1]["content"] = "🔍 **正在检索知识库...**"
        yield "", history, gr.Dropdown()

        # 获取 RAG 实例并同步前端图谱开关状态
        rag = get_rag(kb_name)
        rag.set_graph_enabled(enable_graph)

        # 流式接收检索结果和生成内容
        full_answer = ""
        reasoning_steps = []
        graph_summary_text = ""

        for chunk in rag.stream_query(question, relevance_threshold=relevance_threshold, use_hybrid=enable_graph, multi_hop=multi_hop):
            chunk_type = chunk.get("type")

            if chunk_type == "reasoning":
                # 检索阶段完成，收到推理步骤和图谱摘要
                reasoning_steps = chunk.get("steps", [])
                graph_summary_text = chunk.get("graph_summary", "")

                steps_str = " | ".join(reasoning_steps)
                history[-1]["content"] = f"🔍 {steps_str}\n\n🤖 **正在生成回答...**"
                yield "", history, gr.Dropdown()

            elif chunk_type == "token":
                # LLM 正在逐 token 生成答案
                full_answer += chunk.get("content", "")
                # 添加光标效果（▌）提升流式感知，若已以标点结尾则省略
                display_answer = full_answer
                if not display_answer.endswith(("", "。", "！", "？", ".", "!", "?", "\n")):
                    display_answer += "▌"
                history[-1]["content"] = display_answer
                yield "", history, gr.Dropdown()

            elif chunk_type == "done":
                # 流式结束信号，获取最终完整内容
                full_answer = chunk.get("answer", full_answer)
                reasoning_steps = chunk.get("reasoning_steps", reasoning_steps)
                graph_summary_text = chunk.get("graph_summary", graph_summary_text)
                break

        # --- 组装最终答案 ---
        # 头部元信息：标识知识库和图谱状态，便于用户追溯
        final_answer = f"**知识库：** {kb_name} | **图谱：** {'已启用' if enable_graph else '已禁用'}\n\n{full_answer}"

        # 追加推理步骤（可解释性展示）
        if reasoning_steps:
            steps_text = "\n\n---\n\n**推理步骤：**\n"
            for i, step in enumerate(reasoning_steps, 1):
                steps_text += f"\n{i}. {step}"
            final_answer += steps_text

        # 追加图谱原始摘要（调试用，也帮助高级用户理解答案来源）
        if enable_graph and graph_summary_text:
            final_answer += f"\n\n---\n\n**知识图谱信息：**\n{graph_summary_text}"

        history[-1]["content"] = final_answer

        # 持久化助手回复
        conv_db.add_message(current_conversation_id, "assistant", final_answer)

        # 自动标题生成：当会话中恰好有 2 条消息（1问1答）时，基于内容提取标题
        messages = conv_db.get_messages(current_conversation_id)
        if len(messages) == 2:
            conv_db.auto_title_from_first_message(current_conversation_id)

        yield "", history, gr.Dropdown(choices=get_conv_list())

    except Exception as e:
        import traceback
        logger.error(f"Query error: {e}")
        error_msg = f"**错误：** {str(e)}\n\n```\n{traceback.format_exc()}\n```"
        history[-1]["content"] = error_msg

        # 即使出错，也将错误信息持久化，避免用户丢失上下文
        conv_db.add_message(current_conversation_id, "assistant", error_msg)

        yield "", history, gr.Dropdown(choices=get_conv_list())

def upload_file(file_obj, kb_name_input, enable_graph: bool, use_ocr: bool = False):
    """
    上传文件并添加到指定知识库

    支持 Gradio File 组件返回的临时文件对象（TemporaryFile / list）。
    处理完成后返回状态文本，包含耗时统计。

    Args:
        file_obj: Gradio File 组件返回值（FileData、list 或 None）
        kb_name_input: 目标知识库名称
        enable_graph (bool): 上传时是否同步构建知识图谱
        use_ocr (bool): 对 PDF 是否启用 OCR（扫描版 PDF 必需）

    Returns:
        str: Markdown 格式的状态提示文本
    """
    import time
    start_time = time.time()
    logger.info(f"[UPLOAD] ========== START ==========")
    logger.info(f"[UPLOAD] kb_name_input: {repr(kb_name_input)}, type: {type(kb_name_input)}")
    logger.info(f"[UPLOAD] enable_graph: {repr(enable_graph)}, use_ocr: {repr(use_ocr)}")
    print(f"[UPLOAD] kb_name_input: {repr(kb_name_input)}, type: {type(kb_name_input)}")
    print(f"[UPLOAD] enable_graph: {repr(enable_graph)}, use_ocr: {repr(use_ocr)}")

    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"

    logger.info(f"[UPLOAD] resolved kb_name: {kb_name}")

    if file_obj is None:
        return "请选择文件"

    try:
        # Gradio File 组件可能返回单个对象或列表，兼容处理
        if isinstance(file_obj, list):
            if len(file_obj) == 0:
                return "文件列表为空"
            file_path = file_obj[0].name if hasattr(file_obj[0], 'name') else str(file_obj[0])
        elif hasattr(file_obj, 'name'):
            file_path = file_obj.name
        else:
            file_path = str(file_obj)

        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        logger.info(f"[UPLOAD] File: {file_path}, Size: {file_size_mb:.2f} MB")

        # 根据文件特征给出用户预估提示（OCR 耗时与页数/图片量成正比）
        if file_path.lower().endswith('.pdf'):
            if use_ocr:
                print(f"[UPLOAD] 处理中... (PDF OCR 模式，预计需要 {file_size_mb * 0.5:.1f} 分钟)")
            else:
                print(f"[UPLOAD] 处理中... (PDF 快速模式)")

        logger.info(f"[UPLOAD] Calling get_rag with kb_name={kb_name}, enable_graph={enable_graph}")
        rag = get_rag(kb_name, enable_graph=enable_graph)
        logger.info(f"[UPLOAD] RAG instance kb_name={rag.kb_name}, enable_graph={rag.enable_graph}")
        rag.set_graph_enabled(enable_graph)
        logger.info(f"[UPLOAD] After set_graph_enabled: enable_graph={rag.enable_graph}")

        # 调用核心入库逻辑（向量化 + 可选图谱构建）
        rag.add_document(file_path, use_ocr=use_ocr)

        elapsed_time = time.time() - start_time
        elapsed_str = f"{elapsed_time:.1f}秒" if elapsed_time < 60 else f"{elapsed_time/60:.1f}分钟"

        return f"✅ 文件 **{os.path.basename(file_path)}** 已添加到知识库 **{kb_name}**\n处理时间: {elapsed_str}"
    except Exception as e:
        import traceback
        return f"上传失败：{str(e)}\n\n```\n{traceback.format_exc()}\n```"


def create_new_kb(kb_name_input):
    """
    创建新的空知识库

    仅在 kb_info.json 中注册条目，不生成 FAISS 索引文件（首次添加文档时自动创建）。

    Args:
        kb_name_input: 用户输入的知识库名称（str 或 list）

    Returns:
        str: 创建结果提示
    """
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else ""
    else:
        kb_name = kb_name_input if kb_name_input else ""

    if not kb_name.strip():
        return "请输入知识库名称"

    try:
        import json
        kb_info_path = os.path.join(FAISS_INDEX_PATH, "kb_info.json")
        if not os.path.exists(kb_info_path):
            os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
            kb_info = {}
        else:
            with open(kb_info_path, 'r', encoding='utf-8') as f:
                kb_info = json.load(f)

        if kb_name in kb_info:
            return f"知识库 **{kb_name}** 已存在"

        kb_info[kb_name] = {"documents": [], "created_at": None}
        with open(kb_info_path, 'w', encoding='utf-8') as f:
            json.dump(kb_info, f, ensure_ascii=False, indent=2)

        # 若缓存中存在旧实例（理论上不应存在），清理避免状态混乱
        if kb_name in rag_instances:
            del rag_instances[kb_name]

        return f"知识库 **{kb_name}** 创建成功！"
    except Exception as e:
        import traceback
        return f"创建失败：{str(e)}\n\n```\n{traceback.format_exc()}\n```"


def delete_kb(kb_name_input):
    """
    删除指定知识库（级联清理向量索引、元信息、图谱、缓存）

    安全限制：默认禁止删除 "default" 知识库，防止误操作导致系统异常。

    Args:
        kb_name_input: 要删除的知识库名称

    Returns:
        str: 删除结果提示
    """
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else ""
    else:
        kb_name = kb_name_input if kb_name_input else ""

    if not kb_name.strip():
        return "请选择要删除的知识库"

    if kb_name == "default":
        return "不能删除默认知识库 (default)"

    try:
        import json
        # --- 1. 删除 FAISS 索引文件 ---
        index_path = os.path.join(FAISS_INDEX_PATH, f"{kb_name}.faiss")
        pkl_path = os.path.join(FAISS_INDEX_PATH, f"{kb_name}.pkl")

        if os.path.exists(index_path):
            os.remove(index_path)
        if os.path.exists(pkl_path):
            os.remove(pkl_path)

        # --- 2. 从 kb_info.json 注销 ---
        kb_info_path = os.path.join(FAISS_INDEX_PATH, "kb_info.json")
        if os.path.exists(kb_info_path):
            with open(kb_info_path, 'r', encoding='utf-8') as f:
                kb_info = json.load(f)
            if kb_name in kb_info:
                del kb_info[kb_name]
            with open(kb_info_path, 'w', encoding='utf-8') as f:
                json.dump(kb_info, f, ensure_ascii=False, indent=2)

        # --- 3. 清理 Neo4j 中该知识库的图谱数据 ---
        try:
            from neo4j_client import get_neo4j_client
            neo4j = get_neo4j_client()
            if neo4j.is_connected():
                neo4j.clear_kb_graph(kb_name)
        except Exception as e:
            logger.warning(f"删除知识图谱失败: {e}")

        # --- 4. 清理 kg_cache 目录下的缓存文件 ---
        try:
            from config import KG_CACHE_PATH
            if os.path.exists(KG_CACHE_PATH):
                # 缓存文件命名格式：{kb_name}_{filename}.json
                cache_files = [f for f in os.listdir(KG_CACHE_PATH) if f.startswith(f"{kb_name}_")]
                for cache_file in cache_files:
                    cache_path = os.path.join(KG_CACHE_PATH, cache_file)
                    os.remove(cache_path)
                if cache_files:
                    logger.info(f"已清理 {len(cache_files)} 个缓存文件")
        except Exception as e:
            logger.warning(f"清理缓存文件失败: {e}")

        # --- 5. 清理内存中的 RAG 实例 ---
        if kb_name in rag_instances:
            del rag_instances[kb_name]

        return f"知识库 **{kb_name}** 已删除！（向量库 + 知识图谱）"
    except Exception as e:
        import traceback
        return f"删除失败：{str(e)}\n\n```\n{traceback.format_exc()}\n```"


def get_graph_stats(kb_name_input):
    """
    获取指定知识库的知识图谱统计信息（节点、关系、类型分布）

    直接查询 Neo4j，不依赖 RAG 实例，因此即使 RAG 未初始化也能使用。

    Args:
        kb_name_input: 知识库名称

    Returns:
        str: Markdown 格式的统计报告文本
    """
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"

    try:
        from neo4j_client import get_neo4j_client
        neo4j = get_neo4j_client()

        if not neo4j.is_connected():
            return f"**错误：** Neo4j 未连接\n\n**提示：** 确保 Neo4j 正在运行"

        # 限制返回 30 个节点和 30 条关系，避免前端渲染过载
        details = neo4j.get_graph_details(node_limit=30, rel_limit=30, kb_name=kb_name)

        output = f"""**知识图谱统计信息【{kb_name}】：**

- **节点数：** {details['node_count']}
- **关系数：** {details['relationship_count']}

---

### 节点列表（前30个）
"""
        if details['nodes']:
            for i, node in enumerate(details['nodes'], 1):
                name = node.get('name', '未知')
                node_type = node.get('type', node.get('labels', ['未知'])[0] if node.get('labels') else '未知')
                desc = node.get('description', '')
                desc_short = desc[:50] + '...' if desc and len(desc) > 50 else desc
                output += f"\n{i}. **{name}** ({node_type})"
                if desc_short:
                    output += f"\n   - {desc_short}"
        else:
            output += "\n*暂无节点*"

        output += "\n\n---\n\n### 关系列表（前30个）\n"
        if details['relationships']:
            for i, rel in enumerate(details['relationships'], 1):
                from_node = rel.get('from_node', '未知')
                relation = rel.get('relation', '相关')
                to_node = rel.get('to_node', '未知')
                output += f"\n{i}. **{from_node}** → *{relation}* → **{to_node}**"
        else:
            output += "\n*暂无关系*"

        # 关系类型统计聚合
        if details['relationship_types']:
            output += "\n\n---\n\n### 关系类型统计\n"
            for rt in details['relationship_types']:
                output += f"\n- **{rt['type']}**: {rt['count']} 个"

        return output
    except Exception as e:
        import traceback
        return f"错误：{str(e)}\n\n```\n{traceback.format_exc()}\n```"


def rebuild_graph(kb_name_input):
    """
    重建指定知识库的知识图谱

    注意：当前实现需要外部提供原始文档列表，若未提供会返回错误提示。
    可通过先读取知识库关联文件再调用的方式扩展为全自动重建。

    Args:
        kb_name_input: 知识库名称

    Returns:
        str: 重建结果报告
    """
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"

    try:
        rag = get_rag(kb_name)
        result = rag.rebuild_knowledge_graph()

        if "error" in result:
            return f"**错误：** {result['error']}\n\n**提示：** 重建图谱需要提供文档列表。"

        return f"""**图谱重建完成：**

- **总节点数：** {result.get('total_nodes', 0)}
- **总边数：** {result.get('total_edges', 0)}"""
    except Exception as e:
        import traceback
        return f"错误：{str(e)}\n\n```\n{traceback.format_exc()}\n```"


def clear_current_graph(kb_name_input):
    """
    清空指定知识库在 Neo4j 中的图谱数据（保留向量库）

    Args:
        kb_name_input: 知识库名称

    Returns:
        str: 操作结果提示
    """
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"

    try:
        from neo4j_client import get_neo4j_client
        neo4j = get_neo4j_client()

        if not neo4j.is_connected():
            return "**错误：** Neo4j 未连接"

        neo4j.clear_kb_graph(kb_name)
        return f"**已清空知识库【{kb_name}】的图谱数据**"
    except Exception as e:
        import traceback
        return f"错误：{str(e)}\n\n```\n{traceback.format_exc()}\n```"


def clear_all_graphs():
    """
    清空 Neo4j 中所有知识图谱数据（跨知识库全清，危险操作）

    匹配条件：
        - labels 以 "Entity" 开头的节点（按知识库隔离的实体）
        - 旧版 label 为 "Entity" 的节点（兼容历史数据）

    Returns:
        str: 操作结果提示
    """
    try:
        from neo4j_client import get_neo4j_client
        neo4j = get_neo4j_client()

        if not neo4j.is_connected():
            return "**错误：** Neo4j 未连接"

        # 删除新架构下按知识库隔离的实体（label 如 Entity_default_Person）
        query = """
        MATCH (n)
        WHERE any(label IN labels(n) WHERE label STARTS WITH 'Entity')
        DETACH DELETE n
        """
        neo4j.execute_query(query)

        # 兼容清理旧版统一 Entity label 的数据
        query2 = "MATCH (n:Entity) DETACH DELETE n"
        neo4j.execute_query(query2)

        return "**已清空所有知识图谱数据！**"
    except Exception as e:
        import traceback
        return f"错误：{str(e)}\n\n```\n{traceback.format_exc()}\n```"


# ============ 评估功能函数 ============

def run_rag_evaluation(kb_name_input, use_ragas: bool, sample_count: int):
    """
    对指定知识库运行 RAG 效果评估

    评估指标说明：
        - Faithfulness（忠实度）：答案是否忠实于检索文档，无幻觉内容
        - Answer Relevance（答案相关性）：答案是否直接回应了问题
        - Context Precision（上下文精度）：检索到的文档是否都相关（少噪声）
        - Context Recall（上下文召回）：相关文档是否被成功检索（少遗漏）

    Args:
        kb_name_input: 待评估的知识库名称
        use_ragas (bool): 是否使用 RAGAS 框架（需安装 ragas，结果更精确）
        sample_count (int): 评估使用的测试样本数量（从内置样本中截取）

    Returns:
        str: Markdown 格式的评估报告
    """
    if isinstance(kb_name_input, list):
        kb_name = kb_name_input[0] if kb_name_input else "default"
    else:
        kb_name = kb_name_input if kb_name_input else "default"

    try:
        from rag import MultiHopRAG

        output = f"**正在评估知识库: {kb_name}**\n\n"

        # 初始化 RAG 并检查向量库状态
        rag = MultiHopRAG(kb_name=kb_name)

        if rag.vectorstore is None:
            output += "⚠️ **知识库为空！**\n\n"
            output += "评估需要知识库中有文档。请先：\n"
            output += "1. 上传文档到知识库\n"
            output += "2. 根据文档内容设计测试问题\n"
            output += "3. 再次运行评估\n\n"
            output += "---\n\n"
            output += "**提示：** 你可以创建自定义测试数据文件 `test_data_custom.json`，\n"
            output += "根据你的知识库内容设计问题和标准答案。"
            return output

        output += "📋 加载测试数据...\n"

        # 使用内置示例问题（用户可替换为 test_data_custom.json）
        samples = TestDataLoader.get_sample_questions()

        if sample_count > 0 and sample_count < len(samples):
            samples = samples[:sample_count]

        output += f"✅ 加载了 {len(samples)} 个测试样本\n\n"
        output += "🔍 执行 RAG 查询...\n\n"

        # 逐条执行 RAG 查询，收集答案和上下文
        for i, sample in enumerate(samples):
            result = rag.query(sample.question, multi_hop=False)
            sample.answer = result.get("answer", "")

            if rag.vectorstore:
                docs = rag.vectorstore.similarity_search(sample.question, k=3)
                sample.contexts = [doc.page_content for doc in docs]

            output += f"**Q{i+1}:** {sample.question[:50]}{'...' if len(sample.question) > 50 else ''}\n"
            output += f"   状态: ✅ 已获取答案\n"

        output += "\n📊 正在计算评估指标...\n\n"

        # 批量评估并生成报告
        evaluator = RAGEvaluator(use_ragas=use_ragas)
        results = evaluator.evaluate_batch(samples)

        report = evaluator.generate_report(results)
        summary = report.get("summary", {})

        output += "="*50 + "\n"
        output += "           📈 评估报告\n"
        output += "="*50 + "\n\n"

        output += f"**综合评分:** {summary.get('overall_score', 0):.1%}\n\n"

        output += "**各项指标:**\n"
        output += f"- 忠实度 (Faithfulness): {summary.get('avg_faithfulness', 0):.1%}\n"
        output += f"  答案是否基于检索文档，无幻觉\n"
        output += f"- 答案相关性 (Relevance): {summary.get('avg_answer_relevance', 0):.1%}\n"
        output += f"  答案是否回答了用户问题\n"
        output += f"- 上下文精度 (Precision): {summary.get('avg_context_precision', 0):.1%}\n"
        output += f"  检索的文档是否都相关\n"
        output += f"- 上下文召回 (Recall): {summary.get('avg_context_recall', 0):.1%}\n"
        output += f"  相关文档是否都被检索到\n\n"

        # 根据阈值给出可操作的改进建议
        output += "**💡 改进建议:**\n"
        if summary.get('avg_faithfulness', 0) < 0.7:
            output += "- ⚠️ 忠实度较低，答案可能存在幻觉\n"
        if summary.get('avg_answer_relevance', 0) < 0.7:
            output += "- ⚠️ 答案相关性较低，建议优化检索\n"
        if summary.get('avg_context_precision', 0) < 0.7:
            output += "- ⚠️ 检索精度较低，建议启用 Rerank\n"
        if summary.get('avg_context_recall', 0) < 0.7:
            output += "- ⚠️ 召回较低，建议增加 TOP_K\n"
        if summary.get('overall_score', 0) >= 0.7:
            output += "- ✅ 整体效果良好！\n"

        return output

    except Exception as e:
        import traceback
        return f"**评估失败:** {str(e)}\n\n```\n{traceback.format_exc()}\n```"


def create_test_template():
    """
    在当前目录生成测试数据模板文件 test_data_custom.json

    用户可基于此模板自定义问题和标准答案，用于针对性的知识库评估。

    Returns:
        str: 操作结果提示
    """
    try:
        template_path = "test_data_custom.json"
        TestDataLoader.save_to_json(
            TestDataLoader.get_sample_questions(),
            template_path
        )
        return f"✅ 测试数据模板已创建: {template_path}\n\n请编辑该文件，添加你的自定义测试问题。"
    except Exception as e:
        return f"创建失败: {str(e)}"


# ==================== Gradio UI 构建 ====================

def create_ui():
    kb_list = get_kb_list()

    # Gradio Blocks 为整个应用的最外层容器
    with gr.Blocks(title="多跳推理 RAG 知识图谱系统") as demo:

        # ==================== 顶部标题栏 ====================
        gr.HTML("""
        <div style="text-align: center; padding: 12px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 12px;">
            <h1 style="color: white; margin: 0; font-size: 22px;">多跳推理 RAG 知识图谱系统</h1>
            <p style="color: rgba(255,255,255,0.9); margin: 6px 0 0 0; font-size: 13px;">向量检索 + 知识图谱 · 多知识库管理 · 深度推理</p>
        </div>
        """)

        # ==================== 主布局：左侧对话 + 右侧设置 ====================
        with gr.Row():
            # ---------- 左侧：对话区域（scale=5，占据约 62.5% 宽度）----------
            with gr.Column(scale=5):
                chatbot = gr.Chatbot(label="", height=500, show_label=False)

                # 输入行：文本框 + 发送按钮
                with gr.Row():
                    msg = gr.Textbox(label="", placeholder="请输入您的问题...", show_label=False, scale=4)
                    submit_btn = gr.Button("发送", variant="primary", scale=1)

                # 快捷操作行
                with gr.Row():
                    clear = gr.Button("清空对话", size="sm")
                    refresh_btn = gr.Button("刷新知识库", size="sm")

            # ---------- 右侧：配置区域（scale=3，占据约 37.5% 宽度）----------
            with gr.Column(scale=3):
                with gr.Tabs():

                    # ===== Tab 0: 会话管理 =====
                    with gr.TabItem("会话"):
                        conv_dropdown = gr.Dropdown(
                            choices=get_conv_list(),
                            label="历史会话",
                            interactive=True,
                            allow_custom_value=False,
                            info="选择历史对话继续"
                        )
                        with gr.Row():
                            new_conv_btn = gr.Button("📝 新对话", variant="primary", size="sm")
                            delete_conv_btn = gr.Button("🗑️ 删除", variant="stop", size="sm")
                        conv_status = gr.Textbox(label="", interactive=False, lines=1, show_label=False)

                        gr.Markdown("---")
                        gr.Markdown("**重命名会话**")
                        with gr.Row():
                            rename_input = gr.Textbox(label="", placeholder="输入新标题...", scale=2, show_label=False)
                            rename_btn = gr.Button("确定", scale=1, size="sm")
                        rename_status = gr.Textbox(label="", interactive=False, lines=1, show_label=False)

                        gr.Markdown("---")
                        gr.Markdown("**导出会话**")
                        with gr.Row():
                            export_format = gr.Radio(
                                choices=["markdown", "json"],
                                value="markdown",
                                label="格式",
                                interactive=True
                            )
                            export_btn = gr.Button("📥 导出", size="sm")
                        export_output = gr.Textbox(label="", interactive=False, lines=5, show_label=False, max_lines=10)

                    # ===== Tab 1: 知识库管理 =====
                    with gr.TabItem("知识库"):
                        kb_dropdown = gr.Dropdown(
                            choices=kb_list,
                            value="default" if "default" in kb_list else (kb_list[0] if kb_list else ""),
                            label="当前知识库",
                            interactive=True,
                            allow_custom_value=True  # 允许用户直接输入未列出的知识库名
                        )
                        with gr.Row():
                            new_kb_name = gr.Textbox(label="新库名称", placeholder="输入名称...", scale=2)
                            create_kb_btn = gr.Button("创建", scale=1, variant="primary", size="sm")
                            delete_kb_btn = gr.Button("删除", scale=1, variant="stop", size="sm")
                        create_kb_status = gr.Textbox(label="", interactive=False, lines=1, show_label=False)

                        gr.Markdown("---")
                        file_upload = gr.File(
                            label="上传文档",
                            file_types=[".pdf", ".txt", ".md", ".docx", ".xlsx", ".xls"]
                        )
                        use_ocr_checkbox = gr.Checkbox(
                            label="启用 PDF OCR",
                            value=False,
                            info="扫描版 PDF 请勾选（会增加处理时间）"
                        )
                        upload_btn = gr.Button("添加到知识库", variant="primary", size="sm")
                        upload_status = gr.Textbox(label="", interactive=False, lines=2, show_label=False)

                    # ===== Tab 2: 系统设置 =====
                    with gr.TabItem("设置"):
                        gr.Markdown("**LLM 模型**")
                        provider_choices = [(p["name"], p["id"]) for p in get_available_providers()]
                        default_provider_name = "Ollama - qwen3:8b"
                        provider_dropdown = gr.Dropdown(
                            choices=[p[0] for p in provider_choices],
                            value=default_provider_name if default_provider_name in [p[0] for p in provider_choices] else (provider_choices[0][0] if provider_choices else ""),
                            label="当前模型",
                            interactive=True,
                            info="选择对话使用的模型"
                        )
                        model_status = gr.Textbox(label="", interactive=False, lines=1, show_label=False)

                        gr.Markdown("---")
                        enable_graph = gr.Checkbox(
                            label="启用知识图谱",
                            value=ENABLE_KNOWLEDGE_GRAPH,
                            info="混合检索模式"
                        )
                        multi_hop = gr.Checkbox(
                            label="启用多跳推理",
                            value=False,
                            info="多轮检索（会增加响应时间）"
                        )
                        relevance_threshold = gr.Slider(
                            minimum=0.1,
                            maximum=0.9,
                            value=0.4,
                            step=0.05,
                            label="相关性阈值",
                            info="越高越严格，建议 0.3-0.5"
                        )

                    # ===== Tab 3: 知识图谱运维 =====
                    with gr.TabItem("图谱"):
                        # 提供快捷链接跳转 Neo4j Browser（需本地 7474 端口可访问）
                        gr.HTML("""
                        <div style="margin-bottom: 10px;">
                            <a href="http://localhost:7474" target="_blank"
                               style="display: inline-block; padding: 8px 16px; background: #018bff; color: white;
                                      text-decoration: none; border-radius: 5px; font-size: 13px;">
                                🔗 打开 Neo4j Browser
                            </a>
                        </div>
                        """)
                        with gr.Row():
                            stats_btn = gr.Button("📊 获取统计", size="sm")
                            rebuild_btn = gr.Button("🔄 重建图谱", size="sm")
                        with gr.Row():
                            clear_kb_graph_btn = gr.Button("🗑️ 清空当前图谱", size="sm")
                            clear_all_graph_btn = gr.Button("⚠️ 清空所有图谱", size="sm", variant="stop")
                        graph_stats = gr.Textbox(label="", interactive=False, lines=8, show_label=False, max_lines=15)

                    # ===== Tab 4: RAG 评估 =====
                    with gr.TabItem("评估"):
                        gr.Markdown("**RAG 系统效果评估**")
                        gr.Markdown("评估知识库的检索和回答质量，生成量化报告。")

                        with gr.Row():
                            eval_use_ragas = gr.Checkbox(
                                label="使用 RAGAS 框架",
                                value=False,
                                info="更精确（需安装 ragas）"
                            )
                            eval_sample_count = gr.Slider(
                                minimum=1,
                                maximum=10,
                                value=5,
                                step=1,
                                label="测试样本数",
                                info="评估的问题数量"
                            )

                        with gr.Row():
                            run_eval_btn = gr.Button("📊 开始评估", variant="primary", size="sm")
                            create_template_btn = gr.Button("📝 创建测试模板", size="sm")

                        eval_output = gr.Textbox(
                            label="",
                            interactive=False,
                            lines=12,
                            show_label=False,
                            max_lines=20
                        )

        # ==================== 事件绑定 ====================

        # --- 对话核心事件 ---
        # 回车提交与按钮点击共享同一处理器
        msg.submit(query_rag, [msg, chatbot, kb_dropdown, relevance_threshold, enable_graph, multi_hop, conv_dropdown], [msg, chatbot, conv_dropdown])
        submit_btn.click(query_rag, [msg, chatbot, kb_dropdown, relevance_threshold, enable_graph, multi_hop, conv_dropdown], [msg, chatbot, conv_dropdown])

        # --- 文件上传事件 ---
        upload_btn.click(upload_file, [file_upload, kb_dropdown, enable_graph, use_ocr_checkbox], [upload_status])

        # --- 知识库 CRUD 事件 ---
        create_kb_btn.click(
            create_new_kb,
            [new_kb_name],
            [create_kb_status]
        ).then(
            # 创建成功后，自动将新库设为当前选中项，并刷新下拉框列表
            lambda kb_name: gr.Dropdown(choices=get_kb_list(), value=kb_name),
            inputs=[new_kb_name],
            outputs=[kb_dropdown]
        )

        delete_kb_btn.click(
            delete_kb,
            [kb_dropdown],
            [create_kb_status]
        ).success(
            # 删除成功后，重置下拉框为列表首个知识库
            lambda: gr.Dropdown(choices=get_kb_list(), value=get_kb_list()[0] if get_kb_list() else ""),
            outputs=[kb_dropdown]
        )

        refresh_btn.click(
            # 手动刷新知识库列表（适用于多用户/多进程场景下元信息已变更）
            lambda: gr.Dropdown(choices=get_kb_list(), value=get_kb_list()[0] if get_kb_list() else ""),
            outputs=[kb_dropdown]
        )

        # --- 知识图谱运维事件 ---
        stats_btn.click(get_graph_stats, [kb_dropdown], [graph_stats])
        rebuild_btn.click(rebuild_graph, [kb_dropdown], [graph_stats])
        clear_kb_graph_btn.click(clear_current_graph, [kb_dropdown], [graph_stats])
        clear_all_graph_btn.click(clear_all_graphs, [], [graph_stats])

        # --- 评估功能事件 ---
        run_eval_btn.click(
            run_rag_evaluation,
            [kb_dropdown, eval_use_ragas, eval_sample_count],
            [eval_output]
        )
        create_template_btn.click(
            create_test_template,
            [],
            [eval_output]
        )

        # --- LLM 模型切换事件 ---
        provider_dropdown.change(switch_llm_model, [provider_dropdown], [model_status])

        # --- 会话管理事件 ---
        conv_dropdown.change(switch_conversation, [conv_dropdown], [chatbot])

        new_conv_btn.click(
            create_new_conversation,
            [kb_dropdown],
            [conv_dropdown, chatbot]
        )

        delete_conv_btn.click(
            delete_current_conversation,
            [conv_dropdown],
            [conv_dropdown, chatbot, conv_status]
        )

        rename_btn.click(
            rename_conversation,
            [conv_dropdown, rename_input],
            [conv_dropdown, rename_status]
        )

        export_btn.click(
            export_current_conversation,
            [conv_dropdown, export_format],
            [export_output]
        )

        # 清空对话按钮：仅清空前端 Chatbot 和输入框，不影响数据库中的会话记录
        clear.click(lambda: ([], ""), None, [chatbot, msg])

        # --- 页面加载初始化事件 ---
        # 首次加载时，刷新知识库下拉框（确保显示最新列表）
        demo.load(
            lambda: gr.Dropdown(choices=get_kb_list(), value=get_kb_list()[0] if get_kb_list() else ""),
            outputs=[kb_dropdown]
        )

        # 首次加载时，初始化会话下拉框
        demo.load(
            lambda: gr.Dropdown(choices=get_conv_list()),
            outputs=[conv_dropdown]
        )

    return demo


# ==================== 程序入口 ====================

if __name__ == "__main__":
    demo = create_ui()
    # 监听所有网络接口，端口 7860（Gradio 默认端口）
    # share=False 表示不生成公网临时链接，适用于本地/内网部署
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
