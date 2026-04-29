"""
检查 Neo4j 中的实际标签和节点
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neo4j_client import get_neo4j_client

neo4j = get_neo4j_client()

if not neo4j.is_connected():
    print("❌ Neo4j 未连接")
    exit(1)

print("=" * 60)
print("Neo4j 数据检查")
print("=" * 60)

# 1. 查看所有标签
print("\n[1] 所有标签（知识库隔离标签）：")
query = "CALL db.labels() YIELD label RETURN label ORDER BY label"
labels = neo4j.execute_query(query)
for l in labels:
    print(f"   - {l['label']}")

# 2. 查看每个标签下的节点数量
print("\n[2] 每个标签的节点数量：")
for l in labels:
    label = l['label']
    count_query = f"MATCH (n:{label}) RETURN count(n) as count"
    result = neo4j.execute_query(count_query)
    count = result[0]['count'] if result else 0
    print(f"   - {label}: {count} 个节点")

# 3. 查看所有节点（带标签）
print("\n[3] 所有节点详情：")
query = """
MATCH (n)
WHERE any(label IN labels(n) WHERE label STARTS WITH 'Entity')
RETURN n.name as name, labels(n) as labels, n.entity_type as type
LIMIT 20
"""
nodes = neo4j.execute_query(query)
for node in nodes:
    print(f"   - {node['name']} | 标签: {node['labels']} | 类型: {node['type']}")

# 4. 查看所有关系
print("\n[4] 所有关系：")
query = """
MATCH (a)-[r]->(b)
RETURN a.name as from_node, type(r) as relation, b.name as to_node, labels(a) as from_labels
LIMIT 20
"""
rels = neo4j.execute_query(query)
for rel in rels:
    print(f"   - {rel['from_node']} --[{rel['relation']}]--> {rel['to_node']} (标签: {rel['from_labels']})")

print("\n" + "=" * 60)
print("提示：前端查询时，确保选择的知识库名与节点标签中的知识库名一致")
print("=" * 60)
