"""
调试脚本 - 检查知识图谱构建问题
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("知识图谱调试脚本")
print("=" * 60)

# 1. 检查 Neo4j 连接
print("\n[1] 检查 Neo4j 连接...")
try:
    from neo4j_client import get_neo4j_client
    neo4j = get_neo4j_client()
    if neo4j.is_connected():
        print("✅ Neo4j 已连接")
        stats = neo4j.get_graph_stats()
        print(f"   当前图谱: {stats['nodes']} 节点, {stats['relationships']} 关系")
    else:
        print("❌ Neo4j 未连接！请确保 Docker 中的 Neo4j 正在运行")
        print("   启动命令: docker start <neo4j容器名>")
except Exception as e:
    print(f"❌ Neo4j 连接错误: {e}")

# 2. 检查 LLM 是否正常
print("\n[2] 检查 LLM...")
try:
    from llm import get_llm
    llm = get_llm()
    test_response = llm.generate("你好", max_tokens=50)
    print(f"✅ LLM 正常，响应: {test_response[:50]}...")
except Exception as e:
    print(f"❌ LLM 错误: {e}")

# 3. 测试实体提取
print("\n[3] 测试实体关系提取...")
test_text = "小米是小美的爷爷，小明是小美的爸爸，小号是小美的哥哥，小丽是小美的妈妈。"

try:
    from knowledge_graph import KnowledgeGraphBuilder
    kg = KnowledgeGraphBuilder(kb_name="test")

    print(f"   输入文本: {test_text}")
    result = kg.extract_entities_relations(test_text)

    entities = result.get("entities", [])
    relations = result.get("relations", [])

    print(f"   提取到 {len(entities)} 个实体:")
    for e in entities:
        print(f"      - {e.get('name')} ({e.get('type')})")

    print(f"   提取到 {len(relations)} 个关系:")
    for r in relations:
        print(f"      - {r.get('from')} --[{r.get('type')}]--> {r.get('to')}")

    if not entities and not relations:
        print("   ⚠️  未提取到任何实体和关系！LLM 可能返回了无效 JSON")
except Exception as e:
    print(f"❌ 实体提取错误: {e}")
    import traceback
    traceback.print_exc()

# 4. 测试完整图谱构建
print("\n[4] 测试完整图谱构建...")
try:
    from knowledge_graph import KnowledgeGraphBuilder
    kg = KnowledgeGraphBuilder(kb_name="debug_test")

    result = kg.build_knowledge_graph(test_text, "debug_test_doc")
    print(f"   结果: {result.get('nodes', 0)} 节点, {result.get('edges', 0)} 边")

    if result.get('nodes', 0) > 0:
        print("✅ 图谱构建成功！")
    else:
        print("❌ 图谱构建失败，节点数为 0")
except Exception as e:
    print(f"❌ 图谱构建错误: {e}")
    import traceback
    traceback.print_exc()

# 5. 检查配置
print("\n[5] 检查配置...")
try:
    from config import ENABLE_KNOWLEDGE_GRAPH, NEO4J_URI, NEO4J_USER
    print(f"   ENABLE_KNOWLEDGE_GRAPH: {ENABLE_KNOWLEDGE_GRAPH}")
    print(f"   NEO4J_URI: {NEO4J_URI}")
    print(f"   NEO4J_USER: {NEO4J_USER}")
except Exception as e:
    print(f"❌ 配置读取错误: {e}")

print("\n" + "=" * 60)
print("调试完成")
print("=" * 60)
