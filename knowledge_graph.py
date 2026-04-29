"""
知识图谱构建模块 - 使用 LLM 从文档中提取实体和关系
支持长文档分块处理
"""

import os
import sys
import json
from typing import List, Dict, Any, Optional, Set
from llm import get_llm
from neo4j_client import get_neo4j_client
from config import KG_CACHE_PATH, KG_LLM_PROVIDER
import logging

# 配置日志 (不使用 basicConfig，避免冲突)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('[%(name)s] %(levelname)s - %(message)s'))
    logger.addHandler(handler)


class KnowledgeGraphBuilder:
    # 分块配置
    CHUNK_SIZE = 2000  # 每块字符数
    CHUNK_OVERLAP = 200  # 块之间重叠字符数

    def __init__(self, kb_name: str = "default"):
        """初始化知识图谱构建器"""
        self.kb_name = kb_name
        # 使用知识图谱专用模型（与问答模型分离）
        self.llm = get_llm(KG_LLM_PROVIDER)
        self.neo4j = get_neo4j_client()
        self.cache_dir = KG_CACHE_PATH
        os.makedirs(self.cache_dir, exist_ok=True)

    def _split_text_into_chunks(self, text: str) -> List[str]:
        """将长文本分割成多个重叠的块"""
        if len(text) <= self.CHUNK_SIZE:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.CHUNK_SIZE

            # 如果不是最后一块，尝试在句子边界处分割
            if end < len(text):
                # 向后找句子结束符
                for i in range(end, min(end + 100, len(text))):
                    if text[i] in '。！？.!?':
                        end = i + 1
                        break
                else:
                    # 向前找句子结束符
                    for i in range(end, max(start + self.CHUNK_SIZE // 2, start), -1):
                        if text[i] in '。！？.!?':
                            end = i + 1
                            break

            chunks.append(text[start:end])
            start = end - self.CHUNK_OVERLAP  # 重叠部分

        return chunks

    def extract_entities_relations(self, text: str, retry_count: int = 0) -> Dict[str, Any]:
        """使用 LLM 从单块文本中提取实体和关系（支持重试）"""
        MAX_RETRIES = 3  # 最大重试次数

        prompt = f"""你是一个专业的知识图谱构建专家。请从以下文本中精确提取实体和关系。

## 文本内容
{text}

## 提取要求
1. **实体类型**：人物、地点、组织、概念、事件、产品、时间等
2. **关系类型**：要具体明确，如：
   - 人物关系：父亲、母亲、兄弟、姐妹、配偶、子女、朋友、同事、上下级
   - 位置关系：位于、属于、毗邻、包含
   - 组织关系：隶属、创建、管理、投资
   - 事件关系：发生时间、参与人员、导致结果
3. **描述**：简短但有意义的描述

## 输出格式（严格 JSON）
{{"entities":[{{"name":"实体名","type":"类型","description":"描述"}}],"relations":[{{"from":"实体1","to":"实体2","type":"关系类型","description":"关系描述"}}]}}

## 注意事项
- 同一实体只提取一次
- 关系必须在文中明确提及，不要推测
- 只返回 JSON，无其他内容

现在开始提取："""

        # 重试时使用更严格的提示
        if retry_count > 0:
            prompt = f"""【重要】上次解析失败，请严格按JSON格式输出，不要有任何其他文字！

{text}

只返回这个JSON格式：
{{"entities":[{{"name":"名称","type":"类型","description":"描述"}}],"relations":[{{"from":"A","to":"B","type":"关系","description":"描述"}}]}}"""

        try:
            import time
            start_time = time.time()

            response = self.llm.generate(
                prompt,
                max_tokens=1024,
                system="你是知识图谱专家。只返回有效JSON，禁止输出思考过程或解释。"
            )

            elapsed = time.time() - start_time
            logger.info(f"[KG] LLM调用耗时 {elapsed:.1f}秒, 响应长度 {len(response)} 字符")

            # 清理响应，移除可能的 markdown 代码块标记
            response = response.strip()
            if response.startswith("```"):
                lines = response.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                response = "\n".join(lines).strip()

            # 尝试多种方式提取 JSON
            import re

            # 方法1: 查找包含 entities 的完整 JSON 对象
            pattern = r'\{[^{}]*"entities"[^{}]*\[[^\]]*\][^{}]*"relations"[^{}]*\[[^\]]*\][^{}]*\}'
            json_match = re.search(pattern, response, re.DOTALL)

            if not json_match:
                # 方法2: 手动构建 JSON（从响应中提取关键信息）
                start_idx = response.find('{')
                if start_idx != -1:
                    brace_count = 0
                    end_idx = start_idx
                    for i, char in enumerate(response[start_idx:], start_idx):
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                end_idx = i
                                break
                    if end_idx > start_idx:
                        json_str = response[start_idx:end_idx+1]
                        result = json.loads(json_str)
                        if "entities" in result and "relations" in result:
                            return result

            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                return result

            # 解析失败，尝试重试
            if retry_count < MAX_RETRIES:
                logger.warning(f"[KG] JSON解析失败，第 {retry_count + 1} 次重试...")
                import time
                time.sleep(1)  # 等待1秒后重试
                return self.extract_entities_relations(text, retry_count + 1)

            logger.warning(f"[KG] 重试 {MAX_RETRIES} 次后仍失败，返回空结果")
            return {"entities": [], "relations": []}

        except json.JSONDecodeError as e:
            # JSON解析异常，尝试重试
            if retry_count < MAX_RETRIES:
                logger.warning(f"[KG] JSON解码错误: {e}，第 {retry_count + 1} 次重试...")
                import time
                time.sleep(1)
                return self.extract_entities_relations(text, retry_count + 1)

            logger.error(f"[KG] JSON解析失败（已重试{MAX_RETRIES}次）: {e}")
            return {"entities": [], "relations": []}
        except Exception as e:
            logger.error(f"[KG] 提取实体关系失败: {e}")
            return {"entities": [], "relations": []}

    def extract_from_long_text(self, text: str) -> Dict[str, Any]:
        """从长文本中提取实体和关系（分块处理）"""
        import time

        chunks = self._split_text_into_chunks(text)
        total_chunks = len(chunks)

        logger.info(f"[KG] 文本分为 {total_chunks} 个块进行处理")

        all_entities = []
        all_relations = []
        total_start_time = time.time()

        for i, chunk in enumerate(chunks):
            chunk_start_time = time.time()
            logger.info(f"[KG] 处理第 {i+1}/{total_chunks} 块 ({len(chunk)} 字符)...")

            result = self.extract_entities_relations(chunk)
            entities = result.get("entities", [])
            relations = result.get("relations", [])

            all_entities.extend(entities)
            all_relations.extend(relations)

            chunk_elapsed = time.time() - chunk_start_time
            logger.info(f"[KG] 第 {i+1} 块完成: {len(entities)} 个实体, {len(relations)} 个关系, 耗时 {chunk_elapsed:.1f}秒")

        # 去重：同名实体只保留一个
        seen_entity_names = set()
        unique_entities = []
        for entity in all_entities:
            name = entity.get("name", "").strip()
            if name and name not in seen_entity_names:
                seen_entity_names.add(name)
                unique_entities.append(entity)

        # 去重：相同的关系只保留一个
        seen_relations = set()
        unique_relations = []
        for relation in all_relations:
            from_name = relation.get("from", "").strip()
            to_name = relation.get("to", "").strip()
            rel_type = relation.get("type", "").strip()
            key = (from_name, to_name, rel_type)
            if key not in seen_relations and from_name and to_name:
                seen_relations.add(key)
                unique_relations.append(relation)

        total_elapsed = time.time() - total_start_time
        logger.info(f"[KG] 总计提取 {len(unique_entities)} 个唯一实体, {len(unique_relations)} 个唯一关系, 总耗时 {total_elapsed:.1f}秒")

        return {
            "entities": unique_entities,
            "relations": unique_relations
        }

    def build_knowledge_graph(self, text: str, document_id: str = None) -> Dict[str, int]:
        """将提取的实体关系存入 Neo4j（按知识库隔离，支持长文本分块）"""
        if not self.neo4j.is_connected():
            logger.error("Neo4j 未连接，无法构建知识图谱")
            return {"nodes": 0, "edges": 0}

        # 使用分块处理提取实体和关系
        extracted = self.extract_from_long_text(text)
        entities = extracted.get("entities", [])
        relations = extracted.get("relations", [])

        logger.info(f"提取到 {len(entities)} 个实体，{len(relations)} 个关系")

        # 创建节点（按知识库隔离）
        node_count = 0
        node_set: Set[str] = set()

        for entity in entities:
            name = entity.get("name", "").strip()
            entity_type = entity.get("type", "Entity").strip()
            description = entity.get("description", "")

            if not name or name in node_set:
                continue

            properties = {
                "name": name,
                "entity_type": entity_type,
                "description": description
            }

            if document_id:
                properties["source_document"] = document_id

            # 使用知识库特定标签，如 Entity_medical
            if self.neo4j.create_node("Entity", properties, kb_name=self.kb_name):
                node_set.add(name)
                node_count += 1

        # 创建关系（按知识库隔离）
        edge_count = 0
        for relation in relations:
            from_name = relation.get("from", "").strip()
            to_name = relation.get("to", "").strip()
            rel_type = relation.get("type", "RELATED_TO").strip()
            description = relation.get("description", "")

            if not from_name or not to_name:
                continue

            # 使用知识库特定标签
            if self.neo4j.create_relationship("Entity", from_name, "Entity", to_name, rel_type, {"description": description}, kb_name=self.kb_name):
                edge_count += 1

        logger.info(f"知识图谱构建完成 [{self.kb_name}]: {node_count} 个节点, {edge_count} 条边")
        return {"nodes": node_count, "edges": edge_count}

    def query_related_nodes(self, entity_name: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """查询相关节点和关系路径（按知识库隔离）"""
        if not self.neo4j.is_connected():
            return []

        # 先在当前知识库中搜索节点
        search_results = self.neo4j.search_nodes_by_text(entity_name, kb_name=self.kb_name)

        if not search_results:
            return []

        # 获取相关路径
        all_results = []
        seen_nodes = set()

        for result in search_results:
            node_data = result.get("n", {})
            node_name = node_data.get("name", "")
            labels = result.get("labels", ["Entity"])

            if node_name in seen_nodes:
                continue
            seen_nodes.add(node_name)

            # 获取相关路径（在当前知识库中）
            related_paths = self.neo4j.get_related_nodes(labels[0], node_name, max_depth, kb_name=self.kb_name)

            all_results.append({
                "entity": {
                    "name": node_name,
                    "type": labels[0],
                    **node_data
                },
                "related": related_paths,
                "path_count": len(related_paths)
            })

        return all_results

    def get_graph_summary(self) -> Dict[str, Any]:
        """获取图谱摘要信息（按知识库隔离）"""
        if not self.neo4j.is_connected():
            return {"error": "Neo4j 未连接"}

        # 获取当前知识库的图谱统计
        stats = self.neo4j.get_graph_details(node_limit=1, rel_limit=1, kb_name=self.kb_name)
        labels = self.neo4j.get_all_labels(kb_name=self.kb_name)

        return {
            "stats": {
                "nodes": stats.get("node_count", 0),
                "relationships": stats.get("relationship_count", 0),
                "labels": len(labels)
            },
            "labels": labels
        }

    def get_cache_path(self, document_id: str) -> str:
        """获取缓存文件路径"""
        return os.path.join(self.cache_dir, f"{document_id}.json")

    def is_document_processed(self, document_id: str) -> bool:
        """检查文档是否已处理"""
        cache_path = self.get_cache_path(document_id)
        return os.path.exists(cache_path)

    def save_cache(self, document_id: str, data: Dict[str, Any]):
        """保存提取结果到缓存"""
        cache_path = self.get_cache_path(document_id)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_cache(self, document_id: str) -> Optional[Dict[str, Any]]:
        """从缓存加载提取结果"""
        cache_path = self.get_cache_path(document_id)
        if not os.path.exists(cache_path):
            return None

        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"加载缓存失败: {e}")
            return None

    def process_document(self, text: str, document_id: str, use_cache: bool = True) -> Dict[str, Any]:
        """处理文档并构建知识图谱（支持缓存）"""
        # 检查缓存
        if use_cache and self.is_document_processed(document_id):
            logger.info(f"文档 {document_id} 已处理，使用缓存")
            cached_data = self.load_cache(document_id)

            # 验证 Neo4j 中是否真的有数据（防止缓存与数据库不同步）
            if cached_data and self.neo4j.is_connected():
                # 检查是否有该文档对应的节点
                check_query = f"""
                MATCH (n:Entity_{self.kb_name})
                WHERE n.source_document = $doc_id
                RETURN count(n) as count
                """
                result = self.neo4j.execute_query(check_query, {"doc_id": document_id})
                actual_count = result[0]["count"] if result else 0

                if actual_count > 0:
                    return cached_data
                else:
                    logger.warning(f"缓存存在但 Neo4j 中无数据，重新构建图谱")
                    # 继续执行下面的构建逻辑

        # 提取和构建
        result = self.build_knowledge_graph(text, document_id)

        # 保存缓存
        if use_cache:
            self.save_cache(document_id, result)

        return result

    def rebuild_graph(self, document_ids: List[str], documents: List[str]) -> Dict[str, Any]:
        """重建知识图谱（清空后重新构建）"""
        if not self.neo4j.is_connected():
            return {"error": "Neo4j 未连接"}

        # 清空图谱
        self.neo4j.clear_graph()

        # 清除缓存
        for doc_id in document_ids:
            cache_path = self.get_cache_path(doc_id)
            if os.path.exists(cache_path):
                os.remove(cache_path)

        # 重新构建
        total_nodes = 0
        total_edges = 0

        for doc_id, doc_text in zip(document_ids, documents):
            result = self.process_document(doc_text, doc_id, use_cache=False)
            total_nodes += result.get("nodes", 0)
            total_edges += result.get("edges", 0)

        return {
            "message": "知识图谱重建完成",
            "total_nodes": total_nodes,
            "total_edges": total_edges
        }


def extract_keywords_for_graph(question: str) -> List[str]:
    """从问题中提取关键词用于图检索"""
    llm = get_llm()

    prompt = f"""请从以下问题中提取关键实体名词，用于在知识图谱中搜索。

问题：{question}

请以 JSON 数组格式返回关键词列表，例如：
["关键词1", "关键词2", "关键词3"]

只返回 JSON 数组，不要其他内容。禁止输出思考过程。
"""

    try:
        response = llm.generate(prompt, max_tokens=512, system="你是关键词提取器。只返回JSON数组，禁止输出思考过程。")
        import re
        json_match = re.search(r'\[[\s\S]*\]', response)
        if json_match:
            keywords = json.loads(json_match.group())
            return [k.strip() for k in keywords if k.strip()]
        return []
    except Exception as e:
        logger.error(f"提取关键词失败: {e}")
        return []
