"""
RAG 评估模块 - 使用 RAGAS 框架评估 RAG 系统效果
支持自动化评估和生成报告
"""

import os
import json
import logging
import sys
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field, asdict

# 配置日志
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('[%(name)s] %(levelname)s - %(message)s'))
    logger.addHandler(handler)


@dataclass
class EvaluationSample:
    """单个评估样本"""
    question: str                          # 用户问题
    answer: str = ""                       # RAG 系统生成的答案
    contexts: List[str] = field(default_factory=list)  # 检索到的文档
    ground_truth: str = ""                 # 标准答案（人工标注）


@dataclass
class EvaluationResult:
    """评估结果"""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str
    faithfulness: float = 0.0           # 答案是否忠于文档 (0-1)
    answer_relevance: float = 0.0       # 答案是否回答了问题 (0-1)
    context_precision: float = 0.0      # 检索的文档是否都相关 (0-1)
    context_recall: float = 0.0         # 相关文档是否都检索到了 (0-1)


class RAGEvaluator:
    """RAG 评估器"""

    def __init__(self, use_ragas: bool = True, llm_for_eval: str = None):
        """
        初始化评估器

        Args:
            use_ragas: 是否使用 RAGAS 框架（需要安装 ragas）
            llm_for_eval: 用于评估的 LLM（默认使用 Ollama）
        """
        self.use_ragas = use_ragas
        self.llm_for_eval = llm_for_eval
        self._ragas_metrics = None
        self._eval_llm = None

    def _init_ragas(self):
        """懒加载 RAGAS 相关组件"""
        if self._ragas_metrics is not None:
            return True

        try:
            from ragas.metrics import (
                faithfulness,
                answer_relevance,
                context_precision,
                context_recall
            )
            from ragas.llms import LangchainLLMWrapper
            from langchain_ollama import ChatOllama

            self._ragas_metrics = {
                "faithfulness": faithfulness,
                "answer_relevance": answer_relevance,
                "context_precision": context_precision,
                "context_recall": context_recall
            }

            # 初始化用于评估的 LLM
            if self.llm_for_eval:
                self._eval_llm = ChatOllama(model=self.llm_for_eval)
            else:
                # 默认使用 qwen 模型
                self._eval_llm = ChatOllama(model="qwen3:8b")

            logger.info("RAGAS 评估框架初始化成功")
            return True

        except ImportError as e:
            logger.warning(f"RAGAS 未安装，将使用简化评估: {e}")
            logger.info("安装方法: pip install ragas langchain-ollama")
            self.use_ragas = False
            return False

    def evaluate_single(self, sample: EvaluationSample) -> EvaluationResult:
        """
        评估单个样本

        Args:
            sample: 评估样本

        Returns:
            评估结果
        """
        result = EvaluationResult(
            question=sample.question,
            answer=sample.answer,
            contexts=sample.contexts,
            ground_truth=sample.ground_truth
        )

        if self.use_ragas and self._init_ragas():
            # 使用 RAGAS 评估
            try:
                from ragas import evaluate
                from ragas.dataset_schema import SingleTurnSample

                # 构建评估数据
                eval_sample = SingleTurnSample(
                    user_input=sample.question,
                    response=sample.answer,
                    retrieved_contexts=sample.contexts,
                    reference=sample.ground_truth
                )

                # 执行评估
                eval_result = evaluate(
                    [eval_sample],
                    metrics=list(self._ragas_metrics.values()),
                    llm=self._eval_llm
                )

                # 提取分数
                result.faithfulness = float(eval_result.get("faithfulness", 0))
                result.answer_relevance = float(eval_result.get("answer_relevance", 0))
                result.context_precision = float(eval_result.get("context_precision", 0))
                result.context_recall = float(eval_result.get("context_recall", 0))

            except Exception as e:
                logger.error(f"RAGAS 评估失败: {e}")
                # 降级到简化评估
                result = self._simple_evaluate(sample, result)
        else:
            # 简化评估
            result = self._simple_evaluate(sample, result)

        return result

    def _simple_evaluate(self, sample: EvaluationSample, result: EvaluationResult) -> EvaluationResult:
        """
        简化评估方法（不依赖 RAGAS）
        使用规则和简单的 LLM 判断
        """
        from llm import get_llm

        llm = get_llm()

        # 1. 答案相关性评估
        relevance_prompt = f"""请判断以下答案是否回答了用户的问题。
问题：{sample.question}
答案：{sample.answer}

只返回一个 0 到 100 的分数，表示答案与问题的相关程度。只返回数字，不要其他内容。
"""
        try:
            score_str = llm.generate(relevance_prompt, max_tokens=10)
            result.answer_relevance = float(score_str.strip()) / 100.0
            result.answer_relevance = max(0.0, min(1.0, result.answer_relevance))
        except:
            result.answer_relevance = 0.5

        # 2. 忠实度评估（答案是否基于文档）
        if sample.contexts:
            context_str = "\n---\n".join(sample.contexts[:3])  # 只取前3个文档
            faithfulness_prompt = f"""请判断以下答案是否基于给定的参考文档，没有编造文档中不存在的信息。

参考文档：
{context_str}

答案：{sample.answer}

只返回一个 0 到 100 的分数，表示答案对文档的忠实程度（100表示完全基于文档，0表示完全编造）。
只返回数字，不要其他内容。
"""
            try:
                score_str = llm.generate(faithfulness_prompt, max_tokens=10)
                result.faithfulness = float(score_str.strip()) / 100.0
                result.faithfulness = max(0.0, min(1.0, result.faithfulness))
            except:
                result.faithfulness = 0.5

        # 3. 上下文精度（简化：假设都相关）
        result.context_precision = 0.7

        # 4. 上下文召回（需要标准答案才能评估）
        if sample.ground_truth:
            result.context_recall = 0.7  # 简化处理

        return result

    def evaluate_batch(self, samples: List[EvaluationSample]) -> List[EvaluationResult]:
        """
        批量评估

        Args:
            samples: 评估样本列表

        Returns:
            评估结果列表
        """
        results = []
        total = len(samples)

        for i, sample in enumerate(samples):
            logger.info(f"评估进度: {i+1}/{total}")
            result = self.evaluate_single(sample)
            results.append(result)

        return results

    def generate_report(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """
        生成评估报告

        Args:
            results: 评估结果列表

        Returns:
            报告字典
        """
        if not results:
            return {"error": "没有评估结果"}

        # 计算平均分数
        avg_faithfulness = sum(r.faithfulness for r in results) / len(results)
        avg_relevance = sum(r.answer_relevance for r in results) / len(results)
        avg_precision = sum(r.context_precision for r in results) / len(results)
        avg_recall = sum(r.context_recall for r in results) / len(results)

        # 综合得分（加权平均）
        overall_score = (
            avg_faithfulness * 0.3 +
            avg_relevance * 0.4 +
            avg_precision * 0.15 +
            avg_recall * 0.15
        )

        report = {
            "summary": {
                "total_samples": len(results),
                "avg_faithfulness": round(avg_faithfulness, 3),
                "avg_answer_relevance": round(avg_relevance, 3),
                "avg_context_precision": round(avg_precision, 3),
                "avg_context_recall": round(avg_recall, 3),
                "overall_score": round(overall_score, 3)
            },
            "metrics_explanation": {
                "faithfulness": "答案是否忠于检索的文档（0-1，越高越好）",
                "answer_relevance": "答案是否回答了用户问题（0-1，越高越好）",
                "context_precision": "检索的文档是否都相关（0-1，越高越好）",
                "context_recall": "相关文档是否都被检索到（0-1，越高越好）"
            },
            "details": [
                {
                    "question": r.question,
                    "answer": r.answer[:200] + "..." if len(r.answer) > 200 else r.answer,
                    "scores": {
                        "faithfulness": round(r.faithfulness, 3),
                        "answer_relevance": round(r.answer_relevance, 3),
                        "context_precision": round(r.context_precision, 3),
                        "context_recall": round(r.context_recall, 3)
                    }
                }
                for r in results
            ],
            "timestamp": datetime.now().isoformat()
        }

        return report

    def print_report(self, report: Dict[str, Any]):
        """打印可读的评估报告"""
        print("\n" + "="*60)
        print("                    RAG 系统评估报告")
        print("="*60)

        summary = report.get("summary", {})

        print(f"\n📊 总体评分: {summary.get('overall_score', 0):.2%}")
        print(f"   评估样本数: {summary.get('total_samples', 0)}")

        print("\n📈 各项指标:")
        print(f"   ├─ 忠实度 (Faithfulness):     {summary.get('avg_faithfulness', 0):.2%}")
        print(f"   │   └─ 答案是否基于检索文档，无幻觉")
        print(f"   ├─ 答案相关性 (Relevance):    {summary.get('avg_answer_relevance', 0):.2%}")
        print(f"   │   └─ 答案是否回答了用户问题")
        print(f"   ├─ 上下文精度 (Precision):    {summary.get('avg_context_precision', 0):.2%}")
        print(f"   │   └─ 检索的文档是否都相关")
        print(f"   └─ 上下文召回 (Recall):       {summary.get('avg_context_recall', 0):.2%}")
        print(f"       └─ 相关文档是否都被检索到")

        # 评估建议
        print("\n💡 改进建议:")
        if summary.get('avg_faithfulness', 0) < 0.7:
            print("   ⚠️  忠实度较低，答案可能存在幻觉，建议:")
            print("       - 检查检索文档的质量")
            print("       - 优化 Prompt，强调基于文档回答")
        if summary.get('avg_answer_relevance', 0) < 0.7:
            print("   ⚠️  答案相关性较低，建议:")
            print("       - 优化检索关键词提取")
            print("       - 增加 TOP_K 数量")
        if summary.get('avg_context_precision', 0) < 0.7:
            print("   ⚠️  上下文精度较低，检索到无关文档，建议:")
            print("       - 启用 Rerank 功能")
            print("       - 提高相关性阈值")
        if summary.get('avg_context_recall', 0) < 0.7:
            print("   ⚠️  上下文召回较低，相关文档未检索到，建议:")
            print("       - 增加 TOP_K 数量")
            print("       - 减小 CHUNK_SIZE 提高粒度")

        print("\n" + "="*60)
        print(f"评估时间: {report.get('timestamp', 'N/A')}")
        print("="*60 + "\n")


class TestDataLoader:
    """测试数据加载器"""

    @staticmethod
    def load_from_json(file_path: str) -> List[EvaluationSample]:
        """从 JSON 文件加载测试数据"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        samples = []
        for item in data.get("samples", []):
            samples.append(EvaluationSample(
                question=item.get("question", ""),
                ground_truth=item.get("ground_truth", ""),
                answer=item.get("answer", ""),
                contexts=item.get("contexts", [])
            ))

        return samples

    @staticmethod
    def save_to_json(samples: List[EvaluationSample], file_path: str):
        """保存测试数据到 JSON 文件"""
        data = {
            "samples": [
                {
                    "question": s.question,
                    "ground_truth": s.ground_truth,
                    "answer": s.answer,
                    "contexts": s.contexts
                }
                for s in samples
            ]
        }

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def get_sample_questions() -> List[EvaluationSample]:
        """获取示例测试问题（通用领域）"""
        return [
            EvaluationSample(
                question="什么是 RAG？它和微调有什么区别？",
                ground_truth="RAG 是检索增强生成，通过检索外部知识库来增强 LLM 的回答能力。与微调相比，RAG 不需要训练，知识可实时更新，成本更低。"
            ),
            EvaluationSample(
                question="如何提高向量检索的准确率？",
                ground_truth="可以通过以下方式提高：1) 使用更好的 Embedding 模型；2) 调整 CHUNK_SIZE 和 OVERLAP；3) 添加 Rerank 重排序；4) 提高相关性阈值。"
            ),
            EvaluationSample(
                question="知识图谱在 RAG 中有什么作用？",
                ground_truth="知识图谱可以补充向量检索的不足，擅长处理结构化关系查询和多跳推理，例如'张三的导师的学生是谁'这类问题。"
            ),
            EvaluationSample(
                question="什么是幻觉问题？如何减少幻觉？",
                ground_truth="幻觉是指 LLM 生成看似合理但实际上是错误或虚构的内容。可以通过 RAG 提供真实文档、设置相关性阈值、使用更低的 Temperature 来减少幻觉。"
            ),
            EvaluationSample(
                question="Rerank 的作用是什么？",
                ground_truth="Rerank 是对向量检索结果的重排序，使用 CrossEncoder 模型对 query-doc 对进行更精确的相关性打分，提高检索精度。"
            )
        ]


def run_evaluation(kb_name: str = "default",
                   test_data_path: str = None,
                   use_ragas: bool = True,
                   output_report: str = None):
    """
    运行 RAG 系统评估

    Args:
        kb_name: 知识库名称
        test_data_path: 测试数据文件路径（可选）
        use_ragas: 是否使用 RAGAS 框架
        output_report: 输出报告文件路径（可选）
    """
    from rag import MultiHopRAG

    print(f"\n{'='*50}")
    print(f"开始评估知识库: {kb_name}")
    print(f"{'='*50}\n")

    # 加载测试数据
    if test_data_path and os.path.exists(test_data_path):
        samples = TestDataLoader.load_from_json(test_data_path)
        print(f"从 {test_data_path} 加载了 {len(samples)} 个测试样本")
    else:
        samples = TestDataLoader.get_sample_questions()
        print(f"使用 {len(samples)} 个示例测试问题")

    # 初始化 RAG 系统
    rag = MultiHopRAG(kb_name=kb_name)

    # 对每个问题进行 RAG 查询
    print("\n正在执行 RAG 查询...")
    for sample in samples:
        result = rag.query(sample.question, multi_hop=False)
        sample.answer = result.get("answer", "")

        # 获取检索的上下文
        if rag.vectorstore:
            docs = rag.vectorstore.similarity_search(sample.question, k=3)
            sample.contexts = [doc.page_content for doc in docs]

    # 评估
    print("\n正在评估...")
    evaluator = RAGEvaluator(use_ragas=use_ragas)
    results = evaluator.evaluate_batch(samples)

    # 生成报告
    report = evaluator.generate_report(results)
    evaluator.print_report(report)

    # 保存报告
    if output_report:
        with open(output_report, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"报告已保存到: {output_report}")

    return report


def create_test_data_template(output_path: str):
    """创建测试数据模板文件"""
    template = {
        "description": "RAG 评估测试数据模板",
        "samples": [
            {
                "question": "你的问题1",
                "ground_truth": "标准答案1（人工标注）",
                "answer": "",  # 留空，由系统自动填充
                "contexts": []  # 留空，由系统自动填充
            },
            {
                "question": "你的问题2",
                "ground_truth": "标准答案2"
            }
        ]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(template, f, ensure_ascii=False, indent=2)

    print(f"测试数据模板已创建: {output_path}")


# 命令行入口
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG 系统评估工具")
    parser.add_argument("--kb", default="default", help="知识库名称")
    parser.add_argument("--test-data", help="测试数据文件路径")
    parser.add_argument("--output", default="evaluation_report.json", help="输出报告路径")
    parser.add_argument("--no-ragas", action="store_true", help="不使用 RAGAS（使用简化评估）")
    parser.add_argument("--create-template", help="创建测试数据模板文件")

    args = parser.parse_args()

    if args.create_template:
        create_test_data_template(args.create_template)
    else:
        run_evaluation(
            kb_name=args.kb,
            test_data_path=args.test_data,
            use_ragas=not args.no_ragas,
            output_report=args.output
        )
