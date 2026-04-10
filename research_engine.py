import asyncio
import re
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse, urlunparse
from collections import defaultdict
from config import settings
from models import ResearchReport, SubTask, TaskStatus
from planner import AutonomousPlanner
from retriever import RetrievalEngine
from reflector import ReflectionEngine, ReflectionResult
from synthesizer import LongContextSynthesizer


class DeepResearchEngine:
    """
    Deep Research 主引擎
    协调四大组件：规划器 → 检索器 → 反思器 → 整合器
    """

    def __init__(self, enable_debate: bool = True, depth_mode: str = "standard"):
        self.planner = AutonomousPlanner()
        self.retriever = RetrievalEngine()
        self.reflector = ReflectionEngine()
        self.synthesizer = LongContextSynthesizer()
        self.enable_debate = enable_debate
        self.depth_mode = depth_mode
        self.total_budget = settings.BUDGET_MAX_TOTAL_SEARCHES
        # 跨子任务共享：成功的搜索词（优质结果 >= 2 的）
        self.successful_queries: list[str] = []

    async def research(self, query: str) -> ResearchReport:
        """执行完整的 Deep Research 流水线"""
        target_name, context_terms = self._split_query_target(query)
        report = ResearchReport(
            topic=f"{query}人物画像",
            query=query,
            target_name=target_name,
            context_terms=context_terms,
            sub_tasks=[],
            status=TaskStatus.IN_PROGRESS,
            total_searches=0,
        )

        print(f"[Deep Research] 启动研究: {query}")

        try:
            # Phase 1: 规划
            print("[Phase 1] 任务规划中...")
            sub_tasks = await self.planner.plan(
                query,
                target_name=target_name,
                context_terms=context_terms,
            )
            report.sub_tasks = sub_tasks
            print(f"[Phase 1] 生成 {len(sub_tasks)} 个子任务")

            # Phase 2: 搜索-反思闭环
            print("[Phase 2] 执行搜索-反思闭环...")
            await self._execute_research_loop(report)

            # Phase 3: 整合生成
            print("[Phase 3] 整合生成报告...")

            unique_results = self._report_effective_results(report)
            total_words = sum(r.word_count for r in unique_results)
            total_results = len(unique_results)
            verified_results = len(unique_results)

            print(f"[素材质量] 总结果: {total_results}, 有效抓取: {verified_results}, 总字数: {total_words}")

            if total_words < 500:
                print("[警告] 素材严重不足，报告可能基于模型内部知识生成！")

            final_report = await self.synthesizer.synthesize(
                report, enable_debate=self.enable_debate
            )

            report.final_report = final_report
            report.status = TaskStatus.COMPLETED

            unique_results = self._report_effective_results(report)
            total_words = sum(r.word_count for r in unique_results)
            total_results = len(unique_results)
            verified_results = len(unique_results)
            sources = []
            for r in unique_results:
                if r.source_url and r.source_url not in sources:
                    sources.append(r.source_url)
            report.sources = sources

            print(
                f"[Complete] 报告生成完成，搜索 {report.total_searches} 次，"
                f"有效抓取 {verified_results}/{total_results}，引用 {len(sources)} 个来源"
            )

        except Exception as e:
            report.status = TaskStatus.FAILED
            report.error_message = str(e)
            import traceback
            traceback.print_exc()
            print(f"[Error] 研究失败: {e}")

        finally:
            await self.retriever.close()

        return report

    def _report_effective_results(self, report: ResearchReport) -> list:
        seen = set()
        unique_results = []
        for task in report.sub_tasks:
            for result in self._task_effective_results(task):
                sig = self._result_signature(result)
                if sig in seen:
                    continue
                seen.add(sig)
                unique_results.append(result)
        return unique_results

    async def _execute_research_loop(self, report: ResearchReport):
        """
        搜索-反思闭环执行

        核心原则：
        1. 每次搜索消耗 1 点预算
        2. 反思只看有效结果（域名分高 + 字数 > 100）
        3. 成功的搜索词跨子任务共享
        4. 完成条件：分数达标 OR 来源多样性够 OR 尝试上限到
        """
        budget_remaining = self.total_budget

        for task in report.sub_tasks:
            if task.status == TaskStatus.COMPLETED:
                continue

            if self._task_covered_by_existing_facts(report, task):
                task.status = TaskStatus.SKIPPED
                print(f"\n[子任务 {task.id}] 已有事实覆盖，跳过重复检索")
                continue

            print(f"\n{'='*50}")
            print(f"[子任务 {task.id}] {task.description}")
            print(f"{'='*50}")
            task.status = TaskStatus.IN_PROGRESS

            # 初始队列：子任务感知的短query
            task_focus = self._task_focus_for_missing_fields(report, task)
            search_queue = self._build_initial_queries(
                report.target_name or report.query,
                report.context_terms,
                task_focus,
            )
            used_queries = set()
            queued_queries = set(search_queue)
            attempt_count = 0
            max_attempts = 6
            # 连续失败计数（用于触发 query 改写）
            consecutive_failures = 0

            while budget_remaining > 0 and attempt_count < max_attempts:
                # 队列为空则生成备用词（每次都重新查，以获取新query）
                if not search_queue:
                    fallback = self._generate_fallback_queries(
                        report.target_name or report.query,
                        report.context_terms,
                        task_focus,
                        attempt_count
                    )
                    print(f"  [队列为空] 生成备用搜索词: {fallback}")
                    for q in fallback:
                        if q not in used_queries and q not in queued_queries:
                            search_queue.append(q)
                            queued_queries.add(q)
                    if not search_queue:
                        print(f"  [警告] 所有备用词已用完，退出循环")
                        break
                    continue  # 回到开头取队首

                query = search_queue.pop(0)
                queued_queries.discard(query)
                print(f"  [队列] 取出: '{query}', 剩余: {len(search_queue)}")
                if query in used_queries:
                    continue  # 已搜过，跳过，直接回到开头补队列
                used_queries.add(query)

                budget_remaining -= 1
                attempt_count += 1
                report.total_searches = self.total_budget - budget_remaining

                print(f"\n  [尝试 {attempt_count}] '{query}' (预算剩余: {budget_remaining})")
                raw_results = await self.retriever.search(
                    query,
                    num_results=8,
                    target_name=report.target_name or report.query,
                    context_terms=report.context_terms,
                )

                raw_results = self._filter_previously_seen_results(report, raw_results)

                if not raw_results:
                    print(f"  → 搜索无结果，换词...")
                    await self._extend_queue_with_corrective_queries(
                        search_queue, query, report.target_name or report.query, report.context_terms, task_focus,
                        self._make_empty_reflection_result(),
                        [], attempt_count, used_queries, queued_queries
                    )
                    continue

                # 抓取完整内容（传人名用于内容验证）
                print(f"  → 抓取 {len(raw_results)} 个页面的完整内容...")
                person_for_verify = report.target_name or report.query
                fetch_tasks = [
                    self.retriever.fetch_full_content(
                        r,
                        person_name=person_for_verify,
                        context_terms=report.context_terms,
                    )
                    for r in raw_results
                ]
                search_results = await asyncio.gather(*fetch_tasks)

                # 只保留真正有效的（字数多）
                valid_results = [
                    r for r in search_results
                    if r.word_count > 100 and r.is_verified
                ]
                unique_results = self._merge_unique_results(task, valid_results)
                new_fact_count, new_fields = self._register_new_facts(report, task, unique_results)
                print(f"  → 有效结果: {len(unique_results)}/{len(search_results)}")
                if unique_results:
                    print(f"  → 新事实: {new_fact_count} 条, 新字段: {new_fields[:4]}")

                # 打印有效结果
                for r in unique_results[:3]:
                    print(f"    ✓ {r.source_title[:35]}... [{self._url_domain(r.source_url)}] ({r.word_count}字)")
                if len(unique_results) > 3:
                    print(f"    ... 还有 {len(unique_results)-3} 条")

                # ---- 反思：只对有效结果做评估 ----
                print(f"  [反思] 开始调用反思引擎...")
                refl = await self._reflect_on_valid_results(task, report.target_name or report.query)
                print(f"  [反思] passed={refl.passed}, sufficiency={refl.sufficiency:.2f}, "
                      f"missing={refl.missing_aspects[:2]}")
                print(f"\n  [反思] {refl.assessment[:80]}")

                # 记录成功搜索词
                if len(unique_results) >= 2 and refl.passed:
                    if query not in self.successful_queries:
                        self.successful_queries.append(query)
                        print(f"  ★ 记录成功搜索词: '{query}'")

                # ---- 完成判定（多维） ----
                if self._is_task_complete(task, attempt_count):
                    total_words = sum(r.word_count for r in self._task_effective_results(task))
                    print(f"\n  ✓ 子任务完成 (尝试={attempt_count}, 有效素材={total_words}字)")
                    task.status = TaskStatus.COMPLETED
                    break

                # 纠错：基于反思结果生成新搜索词
                brought_new_evidence = bool(unique_results) and new_fact_count > 0
                consecutive_failures = 0 if (refl.passed and brought_new_evidence) else consecutive_failures + 1
                if unique_results and new_fact_count == 0:
                    refl.failure_type = "single_source_only"
                    refl.recommended_source_types = ["official_pages", "directory_pages", "internal_news", "reports", "minutes", "research_pages", "pdf"]
                    refl.next_actions = ["切换来源渠道", "围绕未覆盖字段补搜", "避免重复抓取旧来源"]
                await self._extend_queue_with_corrective_queries(
                    search_queue, query, report.target_name or report.query, report.context_terms, task_focus,
                    refl, search_results, attempt_count, used_queries, queued_queries
                )
                print(f"  [纠错] 队列长度: {len(search_queue)}, 连续失败: {consecutive_failures}")

            if task.status != TaskStatus.COMPLETED:
                task.status = TaskStatus.COMPLETED
                total_words = sum(r.word_count for r in self._task_effective_results(task))
                print(f"\n  (子任务完成，attempt={attempt_count}, 素材={total_words}字)")

        for task in report.sub_tasks:
            if task.status == TaskStatus.IN_PROGRESS:
                task.status = TaskStatus.COMPLETED

    async def _reflect_on_valid_results(
        self, task: SubTask, original_query: str
    ) -> ReflectionResult:
        """
        只对有效结果进行反思评估。
        返回结构化诊断结果（passed / missing_aspects / suggested_search_focus）。
        """
        from models import TaskStatus

        temp_task = SubTask(
            id=task.id,
            description=task.description,
            status=TaskStatus.IN_PROGRESS,
            search_results=self._task_effective_results(task),
        )

        result = await self.reflector.reflect(temp_task, original_query)
        # 把诊断结果同步回主 task
        task.score_sufficiency = result.sufficiency
        task.score_consistency = result.consistency
        task.score_relevance = result.relevance
        task.missing_aspects = result.missing_aspects
        task.suggested_search_focus = result.suggested_search_focus
        return result

    def _url_domain(self, url: str) -> str:
        try:
            return urlparse(url).netloc.split(":")[0]
        except Exception:
            return url

    def _split_query_target(self, query: str) -> tuple[str, list[str]]:
        """
        将用户查询拆分为核心对象和限定上下文。
        规则尽量简单保守：
        - 单段查询：整体作为目标
        - 多段查询：最后一段作为核心对象，前面作为上下文
        """
        parts = [part.strip() for part in query.split() if part.strip()]
        if len(parts) <= 1:
            return query.strip(), []
        target_name = parts[-1]
        context_terms = parts[:-1]
        return target_name, context_terms

    def _normalize_url(self, url: str) -> str:
        try:
            parsed = urlparse(url)
            return urlunparse((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "", ""))
        except Exception:
            return url

    def _compose_queries(
        self, person_name: str, context_terms: list[str], keywords: list[str]
    ) -> list[str]:
        base = " ".join([*context_terms, person_name]).strip()
        queries = []
        for keyword in keywords:
            keyword = (keyword or "").strip()
            if not keyword:
                query = base
            elif keyword.startswith(base):
                query = keyword
            elif keyword.startswith(person_name):
                query = " ".join([*context_terms, keyword]).strip()
            else:
                query = f"{base} {keyword}".strip()
            query = self._sanitize_query(query, person_name, context_terms)
            if query and query not in queries:
                queries.append(query)
        return queries

    def _result_signature(self, result) -> str:
        if getattr(result, "content_hash", None):
            return f"hash::{result.content_hash}"
        normalized_url = self._normalize_url(result.source_url)
        title = (result.source_title or "").strip().lower()
        return normalized_url or title

    def _task_effective_results(self, task: SubTask) -> list:
        seen = set()
        unique_results = []
        for result in task.search_results:
            if result.word_count <= 100 or not result.is_verified:
                continue
            sig = self._result_signature(result)
            if sig in seen:
                continue
            seen.add(sig)
            unique_results.append(result)
        return unique_results

    def _merge_unique_results(self, task: SubTask, new_results: list) -> list:
        existing = {self._result_signature(r) for r in self._task_effective_results(task)}
        accepted = []
        for result in new_results:
            sig = self._result_signature(result)
            if sig in existing:
                continue
            existing.add(sig)
            task.search_results.append(result)
            accepted.append(result)
        return accepted

    def _build_initial_queries(
        self, person_name: str, context_terms: list[str], task_focus: str
    ) -> list[str]:
        """
        构建初始搜索词队列。

        策略：优先基于 search_focus 生成短而准的查询，而不是直接切任务描述。
        """
        keywords = self._extract_query_keywords(task_focus)
        banned = {person_name, *context_terms}
        keywords = [kw for kw in keywords if kw not in banned]
        seeds = keywords[:3] if keywords else []
        seeds += self._base_query_keywords(person_name, context_terms)
        composed = self._compose_queries(person_name, context_terms, seeds)
        strategy = [
            self._sanitize_query(q, person_name, context_terms)
            for q in self._strategy_queries(
                person_name,
                context_terms,
                ["official_pages", "profile_pages", "directory_pages"],
                "initial",
            )
        ]
        return self._unique_queries(composed + strategy)

    def _is_task_complete(
        self, task: SubTask, attempt_count: int
    ) -> bool:
        """
        多维完成判定（严格版）：
        核心原则：sufficiency 必须真正反映"这个子任务所需的核心信息是否充足"，
        而不是"结果数量是否够多"。
        - 分数达标（充分性 >= 0.70 且 相关性 >= 0.70）—— 真正够用的素材
        - 来源多样性 >= 3 个不同域名 AND 充分性 >= 0.60 AND missing_aspects 不含核心缺失项
        - 尝试次数达硬上限（6次）AND 实质内容（>= 1000字）AND missing_aspects 无核心缺失
        """
        # 关键判断：有核心缺失项时，分数必须更高才算通过
        # 例如："家庭背景"、"教育经历"这类子任务核心信息，不允许缺失
        critical_keywords = {"家庭", "教育", "出生", "成长", "背景", "经历",
                           "音乐风格", "代表作品", "奖项", "成就", "电影", "商业"}
        missing_critical = any(
            any(kw in m for kw in critical_keywords)
            for m in task.missing_aspects
        ) if task.missing_aspects else False

        # 维度1：分数达标（严格标准）
        if missing_critical:
            # 有核心缺失项：充分性必须 >= 0.75 才算通过
            if task.score_sufficiency >= 0.75 and task.score_relevance >= 0.70:
                return True
        else:
            # 无核心缺失项：充分性 >= 0.70
            if task.score_sufficiency >= 0.70 and task.score_relevance >= 0.70:
                return True

        # 维度2：来源多样性 + 充分性（至少3个不同域名）
        domains = {self._url_domain(r.source_url) for r in task.search_results if r.word_count > 100}
        effective_results = self._task_effective_results(task)
        domains = {self._url_domain(r.source_url) for r in effective_results}
        unique_source_count = len(effective_results)
        if len(domains) >= 3 and task.score_sufficiency >= 0.60:
            # 有多样性支撑时，可适当放宽分数要求
            if not missing_critical:
                return True
            # 有核心缺失时，多样性不能弥补内容缺失
            if missing_critical and task.score_sufficiency < 0.70:
                pass  # 不通过，继续搜索

        # 维度3：尝试上限（必须实质内容足够 + 无核心缺失）
        total_words = sum(r.word_count for r in effective_results)
        if attempt_count >= 6 and total_words >= 1000:
            if not missing_critical and unique_source_count >= 2:
                return True
            # 有核心缺失时，即使达到尝试上限也不通过
            # 让它继续循环，直到找到核心信息

        return False

    def _generate_fallback_queries(
        self, person_name: str, context_terms: list[str], task_focus: str, attempt: int
    ) -> list[str]:
        """
        备用搜索词：基于 search_focus 和策略模板做保底。
        """
        keywords = self._extract_query_keywords(task_focus)
        banned = {person_name, *context_terms}
        keywords = [kw for kw in keywords if kw not in banned]
        seeds = []
        if keywords:
            index = min(attempt, len(keywords) - 1)
            seeds.extend([keywords[index], ""])
        else:
            seeds.extend(self._base_query_keywords(person_name, context_terms)[:2])
        composed = self._compose_queries(person_name, context_terms, seeds)

        strategy = []
        if attempt >= 2:
            strategy = [
                self._sanitize_query(q, person_name, context_terms)
                for q in self._strategy_queries(
                    person_name,
                    context_terms,
                    ["official_pages", "directory_pages", "pdf"],
                    "fallback",
                )
            ]

        return self._unique_queries(composed + strategy)

    def _extract_query_keywords(self, text: str) -> list[str]:
        """从 search_focus 中提取适合搜索的字段词，过滤动作话术和空泛描述。"""
        if not text:
            return []

        noise_terms = {
            "搜索", "确认", "梳理", "收集", "整理", "评估", "分析", "了解", "深入了解", "汇总", "建立",
            "基于", "第一步", "第二步", "第三步", "第四步", "第五步", "初步", "进一步", "相关", "情况",
            "信息", "内容", "方向", "画像", "人物画像", "基础", "核心", "价值", "公开", "可验证",
            "包括", "以及", "等", "其", "的", "并", "与", "或",
        }
        field_aliases = {
            "简介": "简介",
            "简历": "简历",
            "履历": "履历",
            "任职": "任职",
            "职务": "职务",
            "院系": "院系",
            "部门": "部门",
            "联系方式": "联系方式",
            "学历": "学历",
            "学位": "学位",
            "毕业院校": "毕业院校",
            "专业": "专业",
            "职称": "职称",
            "论文": "论文",
            "课题": "课题",
            "项目": "项目",
            "成果": "成果",
            "作品": "作品",
            "新闻": "新闻",
            "报道": "报道",
            "评价": "评价",
            "荣誉": "荣誉",
            "获奖": "获奖",
            "官网": "官网",
            "师资": "师资",
            "教师": "教师",
            "专家": "专家",
            "门诊": "门诊",
            "研究方向": "研究方向",
            "研究": "研究",
            "PDF": "PDF",
            "公示": "公示",
            "通知": "通知",
            "名单": "名单",
        }

        normalized = re.sub(r"[：:（）()，,。；;、/]", " ", text)
        tokens = [tok.strip() for tok in normalized.split() if tok.strip()]
        keywords = []
        for token in tokens:
            normalized_token = self._normalize_keyword_token(token)
            if not normalized_token or normalized_token in noise_terms:
                continue
            if any(bad in normalized_token for bad in ["基于第一步", "基于第二步", "基于", "第一步", "第二步", "第三步"]):
                continue
            for src, dst in field_aliases.items():
                if src in normalized_token and dst not in keywords:
                    keywords.append(dst)
            if (
                2 <= len(normalized_token) <= 8
                and normalized_token not in noise_terms
                and normalized_token not in keywords
            ):
                if not any(bad in normalized_token for bad in ["基本画像", "社会影响", "公众领域", "综合"]):
                    keywords.append(normalized_token)
        return keywords[:6]

    def _base_query_keywords(self, person_name: str, context_terms: list[str]) -> list[str]:
        source_profile = self._infer_source_profile(person_name, context_terms)
        profile_defaults = {
            "institutional": ["", "简介", "师资", "任职", "履历"],
            "clinical": ["", "简介", "医生", "专家", "论文"],
            "corporate": ["", "简介", "高管", "公告", "履历"],
            "general": ["", "简介", "任职", "履历"],
        }
        return profile_defaults.get(source_profile, profile_defaults["general"])

    def _normalize_keyword_token(self, token: str) -> str:
        token = token.strip()
        if not token:
            return ""
        token = re.sub(
            r"^(搜索|查找|确认|收集|整理|梳理|分析|了解|深入|评估|汇总|建立|明确|获取)",
            "",
            token,
        )
        token = re.sub(r"^(关于|有关|针对|基于)", "", token)
        token = re.sub(r"(的信息|的情况|的内容|等情况|等信息)$", "", token)
        token = re.sub(r"^[的关于]+|[的等]+$", "", token)
        if "的" in token:
            parts = [part for part in token.split("的") if part]
            token = parts[-1] if parts else token
        return token.strip()

    def _unique_queries(self, queries: list[str]) -> list[str]:
        unique = []
        for query in queries:
            if query and query not in unique:
                unique.append(query)
        return unique

    def _sanitize_query(
        self, query: str, person_name: str, context_terms: list[str]
    ) -> str:
        if not query:
            return ""

        normalized = " ".join(query.split())
        base = " ".join([*context_terms, person_name]).strip()
        phrases_to_strip = [
            "基于第一步",
            "基于第二步",
            "基于第三步",
            "基于",
            "第一步",
            "第二步",
            "第三步",
            "深入",
            "明确",
            "查找",
            "搜索",
            "确认",
        ]
        for phrase in phrases_to_strip:
            normalized = normalized.replace(phrase, " ")
        normalized = " ".join(normalized.split())

        if not normalized:
            return ""
        if normalized.startswith("site:") or normalized.startswith("filetype:"):
            return normalized
        if normalized == base:
            return normalized

        if normalized.startswith(base):
            suffix = normalized[len(base):].strip()
        else:
            suffix = normalized

        suffix = self._normalize_keyword_token(suffix)
        if not suffix:
            return base

        if suffix.startswith(base):
            return suffix

        if suffix.startswith(person_name):
            return " ".join([*context_terms, suffix]).strip()

        return f"{base} {suffix}".strip()

    async def _extend_queue_with_corrective_queries(
        self,
        queue: list,
        failed_query: str,
        person_name: str,
        context_terms: list[str],
        task_desc: str,
        reflection_result: ReflectionResult,
        results: list,
        attempt: int,
        used_queries: set,
        queued_queries: set,
    ):
        """根据结构化反思结果，添加真正的纠错搜索词"""
        # 生成新查询词（async）
        new_queries = await self._build_query_from_diagnosis(
            person_name,
            context_terms,
            task_desc,
            reflection_result.missing_aspects,
            reflection_result.suggested_search_focus,
            reflection_result.failure_type,
            reflection_result.recommended_source_types or [],
            reflection_result.next_actions or [],
            attempt,
        )

        added = 0
        for q in new_queries:
            if q not in used_queries and q not in queued_queries:
                queue.append(q)
                queued_queries.add(q)
                added += 1

        print(f"    [纠错] 生成 {added} 个新搜索词（基于反思诊断）")
        if added > 0:
            print(f"    [纠错] 新队列前3个: {queue[:3]}")

    async def _build_query_from_diagnosis(
        self,
        person_name: str,
        context_terms: list[str],
        task_desc: str,
        missing_aspects: list[str],
        suggested_focus: Optional[str],
        failure_type: str,
        recommended_source_types: list[str],
        next_actions: list[str],
        attempt: int,
    ) -> list[str]:
        """
        根据反思诊断生成具体搜索词。
        使用宽松的模式匹配 + 严格的二次验证。
        """
        aspects_text = "；".join(missing_aspects) if missing_aspects else task_desc
        focus_text = suggested_focus or ""
        direct_queries = self._deterministic_diagnostic_queries(
            person_name,
            context_terms,
            missing_aspects,
            suggested_focus,
            recommended_source_types,
            next_actions,
            failure_type,
        )
        if direct_queries:
            print(f"    [查询生成] 结构化建议: {direct_queries[:4]}")
            return direct_queries[:6]

        # 人名的多种写法（用于匹配 LLM 输出中可能不带 middle dot 的情况）
        name_variants = {person_name, person_name.replace("·", ""), person_name.replace("·", " ")}
        base_prefix = " ".join([*context_terms, person_name]).strip()
        prefix_variants = {base_prefix, *{" ".join([*context_terms, n]).strip() for n in name_variants}}

        query_prompt = f"""生成3个中文搜索查询词。

人物：{person_name}
缺失信息：{aspects_text}
{('搜索重点：' + focus_text) if focus_text else ''}

输出格式：每行一个搜索词，格式为"{{人物名}} {{关键词}}"，例如：
{(" ".join([*context_terms, person_name])).strip()} 背景信息
{(" ".join([*context_terms, person_name])).strip()} 职业生涯
{(" ".join([*context_terms, person_name])).strip()} 主要成就

只输出3行，不要任何解释或说明。"""

        try:
            text = await self.planner.llm.generate(
                prompt=query_prompt,
                temperature=0.3,
                max_tokens=200,
            )
            if not text:
                raise ValueError("generate() 返回空")

            # 宽松清洗：先提取所有含人物名（任意变体）的行
            raw_lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
            queries = []

            for line in raw_lines:
                # 去掉常见前缀（数字编号、bullet符号）
                line = re.sub(r"^[\d一二三四五六七八九十]、?\s*", "", line)
                line = re.sub(r"^[-*·※►▼○●]\s*", "", line)
                line = line.strip()

                # 必须含人物名的任意变体
                if not any(name in line for name in name_variants):
                    continue
                # 跳过含句号的行（完整句子）
                if "。" in line or "；" in line:
                    continue
                # 跳过过长（>25字，搜索词不应太长）
                if len(line) > 25:
                    continue

                queries.append(line)

            # 二次验证：每行必须是"人物名 关键词"格式（用空格分隔）
            valid_queries = []
            meta_terms = {
                "信息不足", "内容不足", "资料不足", "信息缺失", "内容缺失", "资料缺失",
                "缺失", "不足", "完全缺失", "相关评价", "相关信息", "基本信息缺失",
                "基于第一步", "基于第二步", "基于", "第一步", "第二步", "第三步",
            }
            for q in queries:
                # 找到人名部分，提取关键词
                matched_prefix = next((p for p in sorted(prefix_variants, key=len, reverse=True) if q.startswith(p)), None)
                if not matched_prefix:
                    continue
                keyword = q[len(matched_prefix):].strip()
                # 跳过空关键词或指示词
                stop_words = set("的了是在和有我他她它们和与及与或这那哪些怎样怎么为什么")
                if not keyword or len(keyword) > 15 or all(c in stop_words for c in keyword):
                    continue
                # 跳过关键词已以人名开头的情况（如 LLM 输出"周杰伦演唱会信息"，
                # 会被 q.startswith("周杰伦") 匹配，但关键词仍是"周杰伦演唱会信息"）
                # 检查关键词是否以任意人名变体开头——这说明 LLM 已把姓名作为关键词一部分
                if any(keyword.startswith(v) for v in name_variants) or any(keyword.startswith(v) for v in prefix_variants):
                    continue
                if any(term in keyword for term in meta_terms):
                    continue
                # 替换回标准人名
                normalized = " ".join([*context_terms, person_name, keyword]).strip()
                valid_queries.append(normalized)

            if valid_queries:
                strategy_queries = self._strategy_queries(
                    person_name, context_terms, recommended_source_types, failure_type
                )
                merged = []
                for q in valid_queries + strategy_queries + direct_queries:
                    if q not in merged:
                        merged.append(q)
                result = merged[:4]
                print(f"    [查询生成] 清洗后: {result}")
                return result

            print(f"    [查询生成] 清洗后无有效结果，使用备用词")
            return self._safe_fallback(person_name, context_terms, aspects_text)

        except Exception as e:
            print(f"    [查询生成] 异常: {e}，使用备用词")
            return self._safe_fallback(person_name, context_terms, aspects_text)

    def _safe_fallback(self, person_name: str, context_terms: list[str], aspects_text: str) -> list[str]:
        """
        安全的 fallback：基于缺失项生成相关变种。
        关键修复：剥离括号及其中内容，避免切出半截括号字符。
        """
        # 0. 跳过"无有效搜索结果"等占位符（会导致循环query）
        # 先剥离括号，再做占位符检测（因为占位符可能被括号包裹）
        cleaned_raw = aspects_text
        for open_b, close_b in [("（", "）"), ("(", ")"), ("【", "】"), ("[", "]"),
                                  ("《", "》"), ("<", ">"), ("【", "】")]:
            while open_b in cleaned_raw:
                idx_open = cleaned_raw.find(open_b)
                idx_close = cleaned_raw.find(close_b, idx_open + 1)
                if idx_close != -1:
                    cleaned_raw = cleaned_raw[:idx_open] + cleaned_raw[idx_close + 1:]
                else:
                    # 没有配对的关闭括号，去掉开始括号
                    cleaned_raw = cleaned_raw[:idx_open] + cleaned_raw[idx_open + 1:]

        # 占位符检测：在清洗后的文本中检查是否包含占位符子串
        stop_placeholders = {"无有效搜索结果", "搜索无结果", "无结果", "查询失败"}
        meta_terms = {"信息不足", "内容不足", "资料不足", "信息缺失", "内容缺失", "资料缺失", "缺失", "不足"}
        # 去掉常见分隔符后再检测
        cleaned_for_check = cleaned_raw.replace("，", "").replace("。", "").replace("；", "").replace("：", "").replace(" ", "")
        if any(ph in cleaned_for_check for ph in stop_placeholders):
            return self._compose_queries(person_name, context_terms, [""])

        # 1. 剥离所有括号对及其内容（中文/英文/全角/半角）后的清理
        cleaned = cleaned_raw
        for sep in "：;,，；、":
            cleaned = cleaned.replace(sep, " ")

        # 2. 找第一个有意义的词（2-8字，不含语气词/助词）
        words = cleaned.split()
        stop_chars = set("的了是在和有我他她它们和与及与或")
        for word in words:
            # 去掉首位非汉字
            w = word.strip("——-–—:.。")
            # 长度必须合理（2-8字），过长说明是整个句子/分句，不能当关键词
            if len(w) >= 2 and len(w) <= 8 and w[0].isalnum():
                # 确认不含括号
                brackets = set("（）()【】[]《》<>")
                if not any(c in brackets for c in w):
                    # 再次检查不是占位符
                    if w not in stop_placeholders and not any(term in w for term in meta_terms):
                        fallback = self._compose_queries(person_name, context_terms, ["", w])
                        fallback.extend([
                            self._sanitize_query(q, person_name, context_terms)
                            for q in self._strategy_queries(
                                person_name,
                                context_terms,
                                ["official_pages", "directory_pages"],
                                "fallback",
                            )
                        ])
                        return self._unique_queries(fallback)

        # 3. 最后兜底：只用人物名
        fallback = self._compose_queries(person_name, context_terms, [""])
        fallback.extend([
            self._sanitize_query(q, person_name, context_terms)
            for q in self._strategy_queries(
                person_name,
                context_terms,
                ["official_pages", "profile_pages"],
                "fallback",
            )
        ])
        return self._unique_queries(fallback)

    def _strategy_queries(
        self,
        person_name: str,
        context_terms: list[str],
        source_types: list[str],
        failure_type: str,
    ) -> list[str]:
        """根据失败类型切换搜索策略，而不仅仅是换词。"""
        base = " ".join([*context_terms, person_name]).strip()
        source_profile = self._infer_source_profile(person_name, context_terms)
        query_map = {
            "official_pages": [f"{base} 官网", f"{base} 官方", f"{base} site:edu.cn", f"site:edu.cn {base}"],
            "profile_pages": [f"{base} 个人主页", f"{base} 简历", f"{base} 履历"],
            "directory_pages": [f"{base} 师资", f"{base} 教师", f"{base} 专家", f"{base} 通讯录"],
            "news": [f"{base} 新闻", f"{base} 公示", f"{base} 通知", f"site:gov.cn {base}"],
            "pdf": [f"{base} PDF", f"{base} 论文", f"{base} 课题", f"{base} filetype:pdf"],
            "internal_news": [f"{base} 校内新闻", f"{base} 活动", f"{base} 会议", f"{base} 讲话"],
            "reports": [f"{base} 年度报告", f"{base} 工作报告", f"{base} 领导分工"],
            "minutes": [f"{base} 会议纪要", f"{base} 讲话稿", f"{base} 发言"],
            "research_pages": [f"{base} 科研成果", f"{base} 代表论文", f"{base} 主持课题", f"{base} 著作 教材"],
        }
        profile_queries = {
            "institutional": [f"site:edu.cn {base}", f"{base} 师资", f"{base} 教师", f"{base} 领导分工", f"{base} 校内新闻", f"{base} 工作报告"],
            "clinical": [f"{base} 医生", f"{base} 主任医师", f"{base} 专家门诊", f"{base} 论文", f"{base} 科研成果", f"site:edu.cn {base}"],
            "corporate": [f"{base} 公司", f"{base} 简介", f"{base} 高管", f"{base} 公告", f"site:gov.cn {base}"],
            "general": [f"{base} 简介", f"{base} 履历", f"{base} 报道"],
        }
        queries = []
        for q in profile_queries.get(source_profile, []):
            if q not in queries:
                queries.append(q)
        for source_type in source_types:
            for q in query_map.get(source_type, []):
                if q not in queries:
                    queries.append(q)
        if failure_type == "wrong_person" and context_terms:
            quoted = " ".join([f"\"{term}\"" for term in [*context_terms, person_name]])
            queries.insert(0, quoted)
            if any(term in source_profile for term in ["institutional", "clinical", "corporate"]):
                queries.insert(1, f"site:edu.cn {quoted}")
        if failure_type in {"no_results", "extraction_failed"}:
            queries.extend(
                [
                    f"{base} filetype:pdf",
                    f"{base} 公示",
                ]
            )
        return self._unique_queries(queries)[:6]

    def _deterministic_diagnostic_queries(
        self,
        person_name: str,
        context_terms: list[str],
        missing_aspects: list[str],
        suggested_focus: Optional[str],
        recommended_source_types: list[str],
        next_actions: list[str],
        failure_type: str,
    ) -> list[str]:
        base = " ".join([*context_terms, person_name]).strip()
        texts = list(missing_aspects or [])
        if suggested_focus:
            texts.append(suggested_focus)
        texts.extend(next_actions or [])
        joined = " ".join(texts)

        keyword_map = {
            "职务": ["职务", "任职", "职位", "岗位"],
            "任职时间": ["任职时间", "任期", "时间线", "履历"],
            "分管工作": ["分管工作", "领导分工", "职责", "工作职责", "负责"],
            "代表论文": ["代表论文", "论文", "论文列表"],
            "主持课题": ["主持课题", "课题", "项目", "基金"],
            "著作教材": ["著作教材", "著作", "教材", "专著"],
            "公开活动": ["公开活动", "校内新闻", "活动", "会议", "论坛"],
            "讲话内容": ["讲话内容", "讲话", "讲话稿", "发言", "致辞", "会议纪要"],
        }

        detected = []
        for field, aliases in keyword_map.items():
            if any(alias in joined for alias in aliases):
                detected.extend(aliases[:2])

        queries = []
        for keyword in detected:
            queries.append(f"{base} {keyword}")

        queries.extend(self._strategy_queries(person_name, context_terms, recommended_source_types, failure_type))
        return self._unique_queries([
            self._sanitize_query(query, person_name, context_terms) for query in queries
        ])

    def _fact_signature(self, fact) -> tuple[str, str]:
        return (
            (getattr(fact, "field", "") or "").strip(),
            re.sub(r"\s+", " ", (getattr(fact, "value", "") or "")).strip(),
        )

    def _register_new_facts(self, report: ResearchReport, task: SubTask, results: list) -> tuple[int, list[str]]:
        existing = {self._fact_signature(fact) for fact in report.fact_cards}
        new_fact_count = 0
        new_fields = set()
        for result in results:
            for fact in getattr(result, "extracted_facts", []):
                signature = self._fact_signature(fact)
                if signature in existing:
                    continue
                existing.add(signature)
                report.fact_cards.append(fact)
                task.extracted_facts.append(fact)
                new_fact_count += 1
                if fact.field:
                    new_fields.add(fact.field)
        task.new_fact_count += new_fact_count
        task.known_fields = sorted({*task.known_fields, *new_fields})
        return new_fact_count, sorted(new_fields)

    def _report_known_fields(self, report: ResearchReport) -> set[str]:
        return {fact.field for fact in report.fact_cards if getattr(fact, "field", None)}

    def _task_focus_for_missing_fields(self, report: ResearchReport, task: SubTask) -> str:
        focus = task.search_focus or task.description
        known_fields = self._report_known_fields(report)
        field_aliases = {
            "职务": ["职务", "任职", "职位"],
            "任职时间": ["任职时间", "任期", "时间线", "履历"],
            "分管工作": ["分管工作", "领导分工", "职责"],
            "代表论文": ["论文", "代表论文"],
            "主持课题": ["课题", "项目", "基金"],
            "著作教材": ["著作", "教材", "专著"],
            "公开活动": ["活动", "会议", "新闻", "报道"],
            "讲话内容": ["讲话", "发言", "致辞", "讲话稿"],
        }
        filtered = focus
        for field, aliases in field_aliases.items():
            if field not in known_fields:
                continue
            for alias in aliases:
                filtered = filtered.replace(alias, " ")
        filtered = " ".join(filtered.split())
        return filtered or focus

    def _task_covered_by_existing_facts(self, report: ResearchReport, task: SubTask) -> bool:
        if not report.fact_cards:
            return False
        focus = task.search_focus or task.description
        relevant_fields = []
        field_map = {
            "职务": ["职务", "任职", "职位"],
            "任职时间": ["任职时间", "时间线", "履历"],
            "分管工作": ["分管", "职责", "领导分工"],
            "代表论文": ["论文", "成果"],
            "主持课题": ["课题", "项目"],
            "著作教材": ["著作", "教材"],
            "公开活动": ["活动", "新闻", "报道"],
            "讲话内容": ["讲话", "发言", "致辞"],
        }
        for field, aliases in field_map.items():
            if any(alias in focus for alias in aliases):
                relevant_fields.append(field)
        if not relevant_fields:
            return False
        known_fields = self._report_known_fields(report)
        return all(field in known_fields for field in relevant_fields)

    def _filter_previously_seen_results(self, report: ResearchReport, raw_results: list) -> list:
        seen = {self._result_signature(result) for result in self._report_effective_results(report)}
        filtered = []
        skipped = 0
        for result in raw_results:
            if self._result_signature(result) in seen:
                skipped += 1
                continue
            filtered.append(result)
        if skipped:
            print(f"  [增量控制] 跳过 {skipped} 个已抓取来源")
        return filtered

    def _infer_source_profile(self, person_name: str, context_terms: list[str]) -> str:
        """
        基于查询上下文推断更可能的来源生态，而不是写死人物职业模板。
        返回 institutional / clinical / corporate / general。
        """
        context = " ".join(context_terms + [person_name])
        if any(term in context for term in ["医院", "门诊", "医学", "医科", "附属医院"]):
            return "clinical"
        if any(term in context for term in ["大学", "学院", "学校", "研究院", "附属中学"]):
            return "institutional"
        if any(term in context for term in ["公司", "集团", "科技", "有限", "股份", "银行"]):
            return "corporate"
        return "general"

    @staticmethod
    def _make_empty_reflection_result() -> ReflectionResult:
        """无结果时的空反思结果"""
        return ReflectionResult(
            passed=False,
            assessment="搜索无结果",
            missing_aspects=["无有效搜索结果"],
            suggested_search_focus="更换搜索词或来源",
            failure_type="no_results",
            recommended_source_types=["official_pages", "profile_pages", "news", "pdf"],
            next_actions=["切换搜索策略", "加入站点定向词"],
        )
