import asyncio
import re
from datetime import datetime
from typing import Optional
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
        report = ResearchReport(
            topic=f"{query}人物画像",
            query=query,
            sub_tasks=[],
            status=TaskStatus.IN_PROGRESS,
            total_searches=0,
        )

        print(f"[Deep Research] 启动研究: {query}")

        try:
            # Phase 1: 规划
            print("[Phase 1] 任务规划中...")
            sub_tasks = await self.planner.plan(query)
            report.sub_tasks = sub_tasks
            print(f"[Phase 1] 生成 {len(sub_tasks)} 个子任务")

            # Phase 2: 搜索-反思闭环
            print("[Phase 2] 执行搜索-反思闭环...")
            await self._execute_research_loop(report)

            # Phase 3: 整合生成
            print("[Phase 3] 整合生成报告...")

            total_words = sum(
                r.word_count
                for task in report.sub_tasks
                for r in task.search_results
                if r.word_count > 100  # 只统计有效内容
            )
            total_results = sum(
                len(task.search_results) for task in report.sub_tasks
            )
            verified_results = sum(
                1 for task in report.sub_tasks
                for r in task.search_results if r.is_verified
            )

            print(f"[素材质量] 总结果: {total_results}, 有效抓取: {verified_results}, 总字数: {total_words}")

            if total_words < 500:
                print("[警告] 素材严重不足，报告可能基于模型内部知识生成！")

            final_report = await self.synthesizer.synthesize(
                report, enable_debate=self.enable_debate
            )

            report.final_report = final_report
            report.status = TaskStatus.COMPLETED

            sources = []
            for task in report.sub_tasks:
                for r in task.search_results:
                    if r.source_url and r.source_url not in sources and r.word_count > 100:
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

            print(f"\n{'='*50}")
            print(f"[子任务 {task.id}] {task.description}")
            print(f"{'='*50}")
            task.status = TaskStatus.IN_PROGRESS

            # 初始队列：子任务感知的短query
            search_queue = self._build_initial_queries(report.query, task.description)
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
                        report.query, task.description, attempt_count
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
                raw_results = await self.retriever.search(query, num_results=8)

                if not raw_results:
                    print(f"  → 搜索无结果，换词...")
                    await self._extend_queue_with_corrective_queries(
                        search_queue, query, report.query, task.description,
                        self._make_empty_reflection_result(),
                        [], attempt_count, used_queries, queued_queries
                    )
                    continue

                # 抓取完整内容（传人名用于内容验证）
                print(f"  → 抓取 {len(raw_results)} 个页面的完整内容...")
                person_for_verify = report.query
                fetch_tasks = [
                    self.retriever.fetch_full_content(r, person_name=person_for_verify)
                    for r in raw_results
                ]
                search_results = await asyncio.gather(*fetch_tasks)

                # 只保留真正有效的（字数多）
                valid_results = [
                    r for r in search_results
                    if r.word_count > 100 and r.is_verified
                ]
                print(f"  → 有效结果: {len(valid_results)}/{len(search_results)}")

                if valid_results:
                    task.search_results.extend(valid_results)

                # 打印有效结果
                for r in valid_results[:3]:
                    print(f"    ✓ {r.source_title[:35]}... [{self._url_domain(r.source_url)}] ({r.word_count}字)")
                if len(valid_results) > 3:
                    print(f"    ... 还有 {len(valid_results)-3} 条")

                # ---- 反思：只对有效结果做评估 ----
                print(f"  [反思] 开始调用反思引擎...")
                refl = await self._reflect_on_valid_results(task, report.query)
                print(f"  [反思] passed={refl.passed}, sufficiency={refl.sufficiency:.2f}, "
                      f"missing={refl.missing_aspects[:2]}")
                print(f"\n  [反思] {refl.assessment[:80]}")

                # 记录成功搜索词
                if len(valid_results) >= 2 and refl.passed:
                    if query not in self.successful_queries:
                        self.successful_queries.append(query)
                        print(f"  ★ 记录成功搜索词: '{query}'")

                # ---- 完成判定（多维） ----
                if self._is_task_complete(task, attempt_count):
                    total_words = sum(r.word_count for r in task.search_results)
                    print(f"\n  ✓ 子任务完成 (尝试={attempt_count}, 有效素材={total_words}字)")
                    task.status = TaskStatus.COMPLETED
                    break

                # 纠错：基于反思结果生成新搜索词
                consecutive_failures = 0 if refl.passed else consecutive_failures + 1
                await self._extend_queue_with_corrective_queries(
                    search_queue, query, report.query, task.description,
                    refl, search_results, attempt_count, used_queries, queued_queries
                )
                print(f"  [纠错] 队列长度: {len(search_queue)}, 连续失败: {consecutive_failures}")

            if task.status != TaskStatus.COMPLETED:
                task.status = TaskStatus.COMPLETED
                total_words = sum(r.word_count for r in task.search_results)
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
            search_results=[r for r in task.search_results if r.word_count > 100],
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
            from urllib.parse import urlparse
            return urlparse(url).netloc.split(":")[0]
        except Exception:
            return url

    def _build_initial_queries(self, person_name: str, task_desc: str) -> list[str]:
        """
        构建初始搜索词队列。

        策略：从 task_desc 末尾提取维度词，生成"人物+维度"的短query。
        不做截断，保持维度词完整。
        """
        # 从句末提取维度词（顿号/逗号/和分隔的最后一段）
        for sep in ["、", "，", "和"]:
            if sep in task_desc:
                # 取最后一个 sep 后面的部分作为核心维度
                core = task_desc.split(sep)[-1].strip()
                # 维度词长度合理（2-10字）则使用，过短或过长则用人物名+背景
                if 2 <= len(core) <= 10:
                    return [
                        f"{person_name} {core}",  # 完整维度，如"{人名} 童年经历"
                        person_name,               # 基础
                        f"{person_name} 背景",    # 背景变种
                    ]
        # 无分隔符：只用人物名
        return [person_name, f"{person_name} 背景"]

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
        if len(domains) >= 3 and task.score_sufficiency >= 0.60:
            # 有多样性支撑时，可适当放宽分数要求
            if not missing_critical:
                return True
            # 有核心缺失时，多样性不能弥补内容缺失
            if missing_critical and task.score_sufficiency < 0.70:
                pass  # 不通过，继续搜索

        # 维度3：尝试上限（必须实质内容足够 + 无核心缺失）
        total_words = sum(r.word_count for r in task.search_results)
        if attempt_count >= 6 and total_words >= 1000:
            if not missing_critical:
                return True
            # 有核心缺失时，即使达到尝试上限也不通过
            # 让它继续循环，直到找到核心信息

        return False

    def _generate_fallback_queries(
        self, person_name: str, task_desc: str, attempt: int
    ) -> list[str]:
        """
        备用搜索词：弱化版，只在队列彻底空时做方向引导。
        策略：从 task_desc 提取维度词，避免重复泛化搜索。
        关键词长度严格限制在 2-8 字，防止超长 query。
        """
        # 从 task_desc 末尾提取维度词（参考 _build_initial_queries 逻辑）
        for sep in ["、", "，", "和"]:
            if sep in task_desc:
                core = task_desc.split(sep)[-1].strip()
                # 去掉括号及其内容
                for b in ["（", "）", "(", ")"]:
                    if b in core:
                        core = core[:core.find(b)]
                if 2 <= len(core) <= 8:
                    return [f"{person_name} {core}"]

        # 无分隔符：用中文句子分隔符拆分
        for sep in ["，", "。", "、"]:
            if sep in task_desc:
                parts = task_desc.split(sep)
                for part in parts:
                    words = part.split()
                    meaningful = []
                    stop = set("的了是在和有我他她它们和与及与或")
                    for w in words:
                        stripped = w.strip("的了是在和有我他她它们和与及与或")
                        # 去掉含冒号的开头（"个人特质：" → "个人特质"）
                        stripped = stripped.rstrip("：:")
                        if len(stripped) >= 2 and len(stripped) <= 8 and stripped not in stop:
                            meaningful.append(stripped)
                    if meaningful:
                        return [f"{person_name} {meaningful[-1]}"]

        # 完全无法提取有效关键词：只用人物名
        return [person_name]

    async def _extend_queue_with_corrective_queries(
        self,
        queue: list,
        failed_query: str,
        person_name: str,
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
            task_desc,
            reflection_result.missing_aspects,
            reflection_result.suggested_search_focus,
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
        task_desc: str,
        missing_aspects: list[str],
        suggested_focus: Optional[str],
        attempt: int,
    ) -> list[str]:
        """
        根据反思诊断生成具体搜索词。
        使用宽松的模式匹配 + 严格的二次验证。
        """
        aspects_text = "；".join(missing_aspects) if missing_aspects else task_desc
        focus_text = suggested_focus or ""

        # 人名的多种写法（用于匹配 LLM 输出中可能不带 middle dot 的情况）
        name_variants = {person_name, person_name.replace("·", ""), person_name.replace("·", " ")}

        query_prompt = f"""生成3个中文搜索查询词。

人物：{person_name}
缺失信息：{aspects_text}
{('搜索重点：' + focus_text) if focus_text else ''}

输出格式：每行一个搜索词，格式为"{{人物名}} {{关键词}}"，例如：
{person_name} 背景信息
{person_name} 职业生涯
{person_name} 主要成就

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
            for q in queries:
                # 找到人名部分，提取关键词
                matched_name = next((n for n in name_variants if q.startswith(n)), None)
                if not matched_name:
                    continue
                keyword = q[len(matched_name):].strip()
                # 跳过空关键词或指示词
                stop_words = set("的了是在和有我他她它们和与及与或这那哪些怎样怎么为什么")
                if not keyword or len(keyword) > 15 or all(c in stop_words for c in keyword):
                    continue
                # 跳过关键词已以人名开头的情况（如 LLM 输出"周杰伦演唱会信息"，
                # 会被 q.startswith("周杰伦") 匹配，但关键词仍是"周杰伦演唱会信息"）
                # 检查关键词是否以任意人名变体开头——这说明 LLM 已把姓名作为关键词一部分
                if any(keyword.startswith(v) for v in name_variants):
                    continue
                # 替换回标准人名
                normalized = f"{person_name} {keyword}"
                valid_queries.append(normalized)

            if valid_queries:
                result = valid_queries[:3]
                print(f"    [查询生成] 清洗后: {result}")
                return result

            print(f"    [查询生成] 清洗后无有效结果，使用备用词")
            return self._safe_fallback(person_name, aspects_text)

        except Exception as e:
            print(f"    [查询生成] 异常: {e}，使用备用词")
            return self._safe_fallback(person_name, aspects_text)

    def _safe_fallback(self, person_name: str, aspects_text: str) -> list[str]:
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
        # 去掉常见分隔符后再检测
        cleaned_for_check = cleaned_raw.replace("，", "").replace("。", "").replace("；", "").replace("：", "").replace(" ", "")
        if any(ph in cleaned_for_check for ph in stop_placeholders):
            return [person_name]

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
                    if w not in stop_placeholders:
                        return [person_name, f"{person_name} {w}"]

        # 3. 最后兜底：只用人物名
        return [person_name]

    @staticmethod
    def _make_empty_reflection_result() -> ReflectionResult:
        """无结果时的空反思结果"""
        return ReflectionResult(
            passed=False,
            assessment="搜索无结果",
            missing_aspects=["无有效搜索结果"],
            suggested_search_focus="更换搜索词或来源",
        )
