"""
Neo4j 客户端模块 - 封装 Neo4j 连接和基本操作
"""

from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Neo4jClient:
    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER, password: str = NEO4J_PASSWORD):
        """初始化 Neo4j 客户端"""
        self.driver = None
        self.uri = uri
        self.user = user
        self.password = password
        self.connect()

    def connect(self):
        """建立 Neo4j 连接"""
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            logger.info(f"成功连接到 Neo4j: {self.uri}")
        except Exception as e:
            logger.error(f"连接 Neo4j 失败: {e}")
            self.driver = None

    def close(self):
        """关闭连接"""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j 连接已关闭")

    def is_connected(self) -> bool:
        """检查连接状态"""
        if self.driver is None:
            return False
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False

    def execute_query(self, query: str, parameters: Optional[Dict] = None) -> List[Dict]:
        """执行 Cypher 查询"""
        if not self.is_connected():
            logger.error("Neo4j 未连接，无法执行查询")
            return []

        try:
            with self.driver.session() as session:
                result = session.run(query, parameters or {})
                return [record.data() for record in result]
        except Exception as e:
            logger.error(f"执行查询失败: {e}")
            return []

    def create_node(self, label: str, properties: Dict[str, Any], kb_name: str = None) -> bool:
        """创建节点（支持按知识库隔离）"""
        # 如果指定了知识库名，使用知识库特定的标签，如 Entity_medical
        actual_label = f"{label}_{kb_name}" if kb_name else label
        query = f"""
        MERGE (n:{actual_label} {{name: $name}})
        SET n += $props
        RETURN n
        """
        result = self.execute_query(query, {"name": properties.get("name", ""), "props": properties})
        return len(result) > 0

    def create_relationship(self, from_label: str, from_name: str, to_label: str, to_name: str,
                           rel_type: str, properties: Optional[Dict] = None, kb_name: str = None) -> bool:
        """创建关系（支持按知识库隔离）"""
        # 如果指定了知识库名，使用知识库特定的标签
        actual_from_label = f"{from_label}_{kb_name}" if kb_name else from_label
        actual_to_label = f"{to_label}_{kb_name}" if kb_name else to_label

        query = f"""
        MATCH (a:{actual_from_label} {{name: $from_name}})
        MATCH (b:{actual_to_label} {{name: $to_name}})
        MERGE (a)-[r:{rel_type}]->(b)
        RETURN a, b, r
        """
        params = {"from_name": from_name, "to_name": to_name}
        if properties:
            query = query.replace("RETURN a, b, r", "SET r += $props RETURN a, b, r")
            params["props"] = properties

        result = self.execute_query(query, params)
        return len(result) > 0

    def get_node(self, label: str, name: str, kb_name: str = None) -> Optional[Dict]:
        """获取节点（支持按知识库隔离）"""
        actual_label = f"{label}_{kb_name}" if kb_name else label
        query = f"MATCH (n:{actual_label} {{name: $name}}) RETURN n"
        result = self.execute_query(query, {"name": name})
        if result and "n" in result[0]:
            return dict(result[0]["n"])
        return None

    def get_related_nodes(self, label: str, name: str, max_depth: int = 2, kb_name: str = None) -> List[Dict]:
        """获取相关节点和关系路径（支持按知识库隔离）"""
        actual_label = f"{label}_{kb_name}" if kb_name else label
        query = f"""
        MATCH path = (n:{actual_label} {{name: $name}})-[*1..{max_depth}]-(related)
        RETURN n, related, relationships(path) as rels, length(path) as depth
        LIMIT 50
        """
        return self.execute_query(query, {"name": name})

    def search_nodes(self, label: str, search_term: str, kb_name: str = None) -> List[Dict]:
        """搜索节点（模糊匹配，支持按知识库隔离）"""
        actual_label = f"{label}_{kb_name}" if kb_name else label
        query = f"""
        MATCH (n:{actual_label})
        WHERE toLower(n.name) CONTAINS toLower($search_term)
        RETURN n
        LIMIT 20
        """
        return self.execute_query(query, {"search_term": search_term})

    def search_nodes_by_text(self, search_term: str, kb_name: str = None) -> List[Dict]:
        """在节点中搜索文本（支持按知识库隔离）"""
        if kb_name:
            # 在特定知识库中搜索
            actual_label = f"Entity_{kb_name}"
            query = f"""
            MATCH (n:{actual_label})
            WHERE any(key IN keys(n) WHERE toLower(toString(n[key])) CONTAINS toLower($search_term))
            RETURN n, labels(n) as labels
            LIMIT 20
            """
        else:
            # 在所有节点中搜索（旧行为，保持兼容）
            query = """
            MATCH (n)
            WHERE any(key IN keys(n) WHERE toLower(toString(n[key])) CONTAINS toLower($search_term))
            RETURN n, labels(n) as labels
            LIMIT 20
            """
        return self.execute_query(query, {"search_term": search_term})

    def delete_node(self, label: str, name: str, kb_name: str = None) -> bool:
        """删除节点及其关系（支持按知识库隔离）"""
        actual_label = f"{label}_{kb_name}" if kb_name else label
        query = f"""
        MATCH (n:{actual_label} {{name: $name}})
        DETACH DELETE n
        """
        result = self.execute_query(query, {"name": name})
        return True

    def clear_graph(self) -> bool:
        """清空整个图数据库"""
        query = "MATCH (n) DETACH DELETE n"
        self.execute_query(query)
        logger.info("图数据库已清空")
        return True

    def get_graph_stats(self) -> Dict[str, int]:
        """获取图谱统计信息"""
        node_count = self.execute_query("MATCH (n) RETURN count(n) as count")
        rel_count = self.execute_query("MATCH ()-[r]->() RETURN count(r) as count")
        label_count = self.execute_query("MATCH (n) RETURN count(DISTINCT labels(n)) as count")

        return {
            "nodes": node_count[0]["count"] if node_count else 0,
            "relationships": rel_count[0]["count"] if rel_count else 0,
            "labels": label_count[0]["count"] if label_count else 0
        }

    def get_all_labels(self, kb_name: str = None) -> List[str]:
        """获取所有标签（支持按知识库过滤）"""
        if kb_name:
            actual_label = f"Entity_{kb_name}"
            query = f"""
            MATCH (n:{actual_label})
            RETURN DISTINCT labels(n)[0] as label
            """
            result = self.execute_query(query)
            return [r["label"] for r in result if r.get("label")]
        else:
            query = "CALL db.labels() YIELD label RETURN label"
            result = self.execute_query(query)
            return [r["label"] for r in result]

    def get_all_nodes(self, limit: int = 50, kb_name: str = None) -> List[Dict]:
        """获取所有节点（带属性，支持按知识库隔离）"""
        if kb_name:
            actual_label = f"Entity_{kb_name}"
            query = f"""
            MATCH (n:{actual_label})
            RETURN n.name as name, n.entity_type as type, n.description as description, labels(n) as labels
            LIMIT {limit}
            """
        else:
            query = f"""
            MATCH (n)
            RETURN n.name as name, n.entity_type as type, n.description as description, labels(n) as labels
            LIMIT {limit}
            """
        return self.execute_query(query)

    def get_all_relationships(self, limit: int = 50, kb_name: str = None) -> List[Dict]:
        """获取所有关系（支持按知识库隔离）"""
        if kb_name:
            actual_label = f"Entity_{kb_name}"
            query = f"""
            MATCH (a:{actual_label})-[r]->(b:{actual_label})
            RETURN a.name as from_node, type(r) as relation, b.name as to_node, r.description as description
            LIMIT {limit}
            """
        else:
            query = f"""
            MATCH (a)-[r]->(b)
            RETURN a.name as from_node, type(r) as relation, b.name as to_node, r.description as description
            LIMIT {limit}
            """
        return self.execute_query(query)

    def get_graph_details(self, node_limit: int = 30, rel_limit: int = 50, kb_name: str = None) -> Dict[str, Any]:
        """获取图谱详细信息（节点和关系，支持按知识库隔离）"""
        nodes = self.get_all_nodes(node_limit, kb_name)
        relationships = self.get_all_relationships(rel_limit, kb_name)

        # 统计关系类型
        if kb_name:
            actual_label = f"Entity_{kb_name}"
            rel_types_query = f"""
            MATCH (:Entity_{kb_name})-[r]->(:Entity_{kb_name})
            RETURN type(r) as type, count(r) as count
            ORDER BY count DESC
            """
        else:
            rel_types_query = """
            MATCH ()-[r]->()
            RETURN type(r) as type, count(r) as count
            ORDER BY count DESC
            """
        rel_types = self.execute_query(rel_types_query)

        return {
            "nodes": nodes,
            "relationships": relationships,
            "relationship_types": rel_types,
            "node_count": len(nodes),
            "relationship_count": len(relationships)
        }

    def clear_kb_graph(self, kb_name: str) -> bool:
        """清空指定知识库的图谱数据"""
        actual_label = f"Entity_{kb_name}"
        query = f"""
        MATCH (n:{actual_label})
        DETACH DELETE n
        """
        self.execute_query(query)
        logger.info(f"知识库 {kb_name} 的图谱数据已清空")
        return True

    def kb_graph_exists(self, kb_name: str) -> bool:
        """检查知识库图谱是否存在"""
        actual_label = f"Entity_{kb_name}"
        query = f"""
        MATCH (n:{actual_label})
        RETURN count(n) as count
        LIMIT 1
        """
        result = self.execute_query(query)
        return result and result[0].get("count", 0) > 0


# 全局 Neo4j 客户端实例
_neo4j_client: Optional[Neo4jClient] = None


def get_neo4j_client() -> Neo4jClient:
    """获取全局 Neo4j 客户端实例"""
    global _neo4j_client
    if _neo4j_client is None:
        _neo4j_client = Neo4jClient()
    return _neo4j_client


def reset_neo4j_client():
    """重置全局 Neo4j 客户端"""
    global _neo4j_client
    if _neo4j_client:
        _neo4j_client.close()
        _neo4j_client = None
