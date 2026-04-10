from llm import llm
from config import settings
from models import SubTask, SearchResult
from dataclasses import dataclass
from typing import Optional


@dataclass
class ReflectionResult:
    passed: bool
    assessment: str
    missing_aspects: list[str]
    suggested_search_focus: Optional[str]
    sufficiency: float = 0.0
    consistency: float = 0.0
    relevance: float = 0.0
    failure_type: str = "unknown"
    recommended_source_types: list[str] = None
    next_actions: list[str] = None


REFLECTOR_SYSTEM_PROMPT = """你是一个严谨的研究质量评估专家。你需要从三个维度评估搜索结果的质量：

## 评估维度

### 1. 充分性 (Sufficiency) - 0.0~1.0
- 信息量是否足够支撑这个子任务？
- 是否存在关键信息缺失？
- 搜索结果的内容深度如何？

### 2. 一致性 (Consistency) - 0.0~1.0
- 不同来源的信息是否相互印证？
- 是否存在明显矛盾或冲突的信息？
- 来源的权威性和可信度如何？

### 3. 相关性 (Relevance) - 0.0~1.0
- 搜索结果是否与子任务目标高度相关？
- 是否存在离题或无关信息？
- 内容与原始需求的匹配度如何？

## 输出要求
请严格按以下JSON格式输出，不要包含任何其他内容：
{
    "sufficiency": 0.0-1.0的分数,
    "consistency": 0.0-1.0的分数,
    "relevance": 0.0-1.0的分数,
    "overall_pass": true或false,
    "assessment": "简要评估说明（100字内）",
    "missing_aspects": ["缺失的方面1", "缺失的方面2"],
    "suggested_search_focus": "建议的下一个搜索重点（如果需要补搜）"
}
"""


class ReflectionEngine:
    """反思与修正引擎 - 评估搜索结果，决定是否需要继续搜索或调整方向"""

    def __init__(self):
        self.llm = llm
        self.sufficiency_threshold = settings.REFLECTION_SUFFICIENCY_THRESHOLD
        self.consistency_threshold = settings.REFLECTION_CONSISTENCY_THRESHOLD
        self.relevance_threshold = settings.REFLECTION_RELEVANCE_THRESHOLD

    async def reflect(
        self,
        subtask: SubTask,
        original_query: str,
    ) -> ReflectionResult:
        """
        对子任务的搜索结果进行反思评估

        Returns:
            ReflectionResult 结构化诊断结果
        """
        if not subtask.search_results:
            return ReflectionResult(
                passed=False,
                assessment="无搜索结果，需要重新搜索",
                missing_aspects=["无有效搜索结果"],
                suggested_search_focus="更换搜索词和来源",
                failure_type="no_results",
                recommended_source_types=["official_pages", "profile_pages", "news", "pdf"],
                next_actions=["切换搜索词", "扩大来源范围"],
            )

        # 准备评估内容
        content_for_eval = self._prepare_evaluation_content(subtask)

        prompt = f"""## 原始任务
{original_query}

## 子任务
{subtask.description}

## 搜索结果（{len(subtask.search_results)}个来源）
{content_for_eval}

请从充分性、一致性、相关性三个维度评估这些搜索结果是否能支撑完成这个子任务。
评估时考虑：
1. 信息量是否足够详细
2. 多来源信息是否相互印证
3. 内容是否与子任务目标高度相关

请以JSON格式输出评估结果。"""

        try:
            response = await self.llm.generate_with_retry(
                prompt=prompt,
                system_prompt=REFLECTOR_SYSTEM_PROMPT,
                temperature=0.3,
                max_tokens=2048,
            )

            import json

            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            if json_start != -1 and json_end > json_start:
                eval_data = json.loads(response[json_start:json_end])
            else:
                raise ValueError("No JSON found")

            sufficiency = float(eval_data.get("sufficiency", 0.0))
            consistency = float(eval_data.get("consistency", 0.0))
            relevance = float(eval_data.get("relevance", 0.0))
            assessment = eval_data.get("assessment", "")
            missing_aspects = eval_data.get("missing_aspects", [])
            suggested_focus = eval_data.get("suggested_search_focus", None)

            # 更新子任务分数和诊断字段
            subtask.score_sufficiency = sufficiency
            subtask.score_consistency = consistency
            subtask.score_relevance = relevance
            subtask.reflection_notes = assessment
            subtask.missing_aspects = missing_aspects
            subtask.suggested_search_focus = suggested_focus

            # 综合判断
            overall_pass = eval_data.get("overall_pass", False)
            if not overall_pass:
                if sufficiency < self.sufficiency_threshold or relevance < self.relevance_threshold:
                    overall_pass = False
                else:
                    overall_pass = True

            return ReflectionResult(
                passed=overall_pass,
                assessment=assessment,
                missing_aspects=missing_aspects,
                suggested_search_focus=suggested_focus,
                sufficiency=sufficiency,
                consistency=consistency,
                relevance=relevance,
                failure_type=self._infer_failure_type(subtask, assessment, missing_aspects),
                recommended_source_types=self._recommend_source_types(subtask, assessment, missing_aspects),
                next_actions=self._recommend_next_actions(subtask, assessment, missing_aspects),
            )

        except Exception as e:
            # 解析失败时，基于基本信息判断
            return self._fallback_assessment(subtask)

    def _prepare_evaluation_content(self, subtask: SubTask) -> str:
        """
        准备评估用的内容摘要。
        每个来源取前 5000 字（确保包含足够的段落细节），
        最多处理 3 个来源（避免 prompt 过长）。
        """
        content_parts = []
        # 取最多 3 个来源，每个 5000 字（给 LLM 足够内容做判断）
        for i, result in enumerate(subtask.search_results[:3], 1):
            title = result.source_title or "无标题"
            snippet = result.content_snippet or ""
            # 增加到 5000 字，覆盖文章前 2/3 的内容（包含大多数子主题）
            content = result.content_full[:5000] if result.content_full else ""

            content_parts.append(
                f"--- 来源{i} ---\n标题: {title}\n摘要: {snippet}\n正文（前5000字）: {content}"
            )

        return "\n\n".join(content_parts)

    def _fallback_assessment(self, subtask: SubTask) -> ReflectionResult:
        """当LLM解析失败时的默认评估"""
        # 不再默认通过：数量多不代表质量够，必须继续搜索获取更相关内容
        if len(subtask.search_results) >= 3:
            subtask.score_sufficiency = 0.4
            subtask.score_consistency = 0.5
            subtask.score_relevance = 0.5
            subtask.reflection_notes = "LLM解析失败，搜索结果数量>=3但质量未知，继续搜索"
            return ReflectionResult(
                passed=False,
                assessment="搜索结果数量>=3，但LLM评估失败，需继续搜索获取更相关内容",
                missing_aspects=["有效内容质量未知"],
                suggested_search_focus="更换搜索词或扩大来源范围",
                sufficiency=0.4,
                consistency=0.5,
                relevance=0.5,
            )

        subtask.score_sufficiency = 0.3
        subtask.score_consistency = 0.4
        subtask.score_relevance = 0.4
        subtask.reflection_notes = "搜索结果不足且LLM评估失败"
        return ReflectionResult(
            passed=False,
            assessment="搜索结果不足且LLM评估失败，需继续搜索",
            missing_aspects=["有效搜索结果数量不足", "LLM评估失败"],
            suggested_search_focus="更换搜索词或扩大来源范围",
            sufficiency=0.3,
            consistency=0.4,
            relevance=0.4,
            failure_type="insufficient_fields",
            recommended_source_types=["official_pages", "profile_pages", "news"],
            next_actions=["扩大来源范围", "补充更具体搜索词"],
        )

    def _infer_failure_type(
        self, subtask: SubTask, assessment: str, missing_aspects: list[str]
    ) -> str:
        text = f"{assessment} {' '.join(missing_aspects)}"
        if not subtask.search_results:
            return "no_results"
        if any(term in text for term in ["错误人物", "无关", "而非目标人物", "错人"]):
            return "wrong_person"
        domains = {r.source_url for r in subtask.search_results if r.word_count > 100}
        if len(domains) <= 1:
            return "single_source_only"
        return "insufficient_fields"

    def _recommend_source_types(
        self, subtask: SubTask, assessment: str, missing_aspects: list[str]
    ) -> list[str]:
        failure_type = self._infer_failure_type(subtask, assessment, missing_aspects)
        text = f"{assessment} {' '.join(missing_aspects)}"
        mapping = {
            "no_results": ["official_pages", "profile_pages", "news", "pdf"],
            "wrong_person": ["official_pages", "directory_pages"],
            "single_source_only": ["official_pages", "directory_pages", "internal_news", "reports", "minutes", "research_pages", "pdf"],
            "insufficient_fields": ["profile_pages", "official_pages", "pdf"],
        }
        sources = mapping.get(failure_type, ["official_pages", "profile_pages"])
        if any(term in text for term in ["分管", "职责", "领导分工", "工作报告"]):
            sources = ["official_pages", "reports", "minutes", "internal_news"] + sources
        if any(term in text for term in ["讲话", "发言", "致辞", "会议纪要"]):
            sources = ["minutes", "internal_news", "official_pages"] + sources
        if any(term in text for term in ["论文", "课题", "项目", "成果", "教材", "著作"]):
            sources = ["research_pages", "pdf", "official_pages"] + sources
        merged = []
        for source in sources:
            if source not in merged:
                merged.append(source)
        return merged[:6]

    def _recommend_next_actions(
        self, subtask: SubTask, assessment: str, missing_aspects: list[str]
    ) -> list[str]:
        failure_type = self._infer_failure_type(subtask, assessment, missing_aspects)
        text = f"{assessment} {' '.join(missing_aspects)}"
        mapping = {
            "no_results": ["切换搜索策略", "加入站点定向词", "缩短并聚焦搜索词"],
            "wrong_person": ["启用强约束检索", "要求姓名与上下文共现"],
            "single_source_only": ["优先补充独立来源", "避免重复抓取同一页面"],
            "insufficient_fields": ["围绕缺失字段补搜", "优先补充权威来源"],
        }
        actions = mapping.get(failure_type, ["补充更多来源"])
        if any(term in text for term in ["分管", "职责", "领导分工"]):
            actions = ["切换到领导分工/工作报告/校内新闻渠道"] + actions
        if any(term in text for term in ["讲话", "发言", "致辞", "会议纪要"]):
            actions = ["切换到讲话稿/会议纪要/活动新闻渠道"] + actions
        if any(term in text for term in ["论文", "课题", "项目", "著作", "教材"]):
            actions = ["切换到科研成果页/PDF/课题渠道"] + actions
        merged = []
        for action in actions:
            if action not in merged:
                merged.append(action)
        return merged[:5]

    def should_continue_search(
        self,
        subtask: SubTask,
        total_searches: int,
        budget_remaining: int,
    ) -> tuple[bool, str]:
        """
        决定是否应该继续搜索（预算锚定）
        """
        # 预算耗尽，强制推进
        if budget_remaining <= 0:
            return False, "预算锚定：搜索次数已达上限"

        # 深度下钻超过限制
        if subtask.depth_level >= 2:
            return False, f"深度下钻已达上限(level={subtask.depth_level})"

        # 分数已足够高
        if (
            subtask.score_sufficiency >= 0.8
            and subtask.score_consistency >= 0.7
            and subtask.score_relevance >= 0.8
        ):
            return False, "分数已足够高"

        return True, "可以继续搜索"
