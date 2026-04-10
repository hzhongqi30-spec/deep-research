import asyncio
from urllib.parse import urlparse, urlunparse
from llm import llm
from config import settings
from models import SubTask, ResearchReport, SearchResult


SYNTHESIZER_SYSTEM_PROMPT = """你是一个专业的研究报告撰写专家。你负责将大量研究素材整合为结构清晰、内容详实的长篇报告。

## 人物画像报告结构
请按以下结构组织报告：
1. 人物概览
2. 基本信息与背景
3. 职业生涯与成就
4. 重大事件与转折
5. 公众形象与社会评价
6. 影响与遗产

## 写作原则
- 严格基于提供的素材撰写：绝对不能编造素材中没有的事实、数据、日期、名称
- 使用第三人称叙述
- 关键信息标注来源（格式：^[来源序号]^）
- 保持客观中立
- 逻辑连贯，层层递进
- 如果素材中没有某个方面的信息，明确说明"根据现有资料，该方面的信息较为有限"，不要臆造
- 禁止在参考来源中列出你没有实际看到内容的来源

## 输出要求
直接输出报告正文，不要包含JSON或其他格式包装。
"""


class LongContextSynthesizer:
    """长上下文整合器 - 解决中间遗忘问题，分层生成报告"""

    def __init__(self):
        self.llm = llm
        self.chunk_size = settings.CHUNK_SIZE

    async def synthesize(
        self, report: ResearchReport, enable_debate: bool = True
    ) -> str:
        """将所有子任务的研究结果整合为完整的报告"""
        self._dedupe_results(report)
        self._prune_mismatched_results(report)
        report.fact_cards = self._collect_current_fact_cards(report)
        valid_results = self._collect_unique_results(report, min_words=200)
        total_words = sum(r.word_count for r in valid_results)
        unique_sources = {self._normalize_url(r.source_url) for r in valid_results if r.source_url}

        print(f"[合成质量检查] 有效页面: {len(valid_results)}, 总字数: {total_words}")

        if total_words == 0:
            print("[错误] 未能获取到任何有效素材，生成素材不足说明")
            return await self._generate_empty_report(report.topic)

        if total_words < 200:
            print("[严重警告] 素材严重不足，生成的报告将基于模型内部知识，可能存在事实错误！")
        elif total_words < 1000:
            print("[警告] 素材较少，报告内容可能不完整")

        if len(unique_sources) <= 1:
            print("[合成警告] 当前有效素材主要来自单一来源，报告将强调资料有限")
        if report.fact_cards:
            print("[合成] 切换到字段驱动报告")
            return self._build_field_driven_report(report)
        if len(unique_sources) <= 1 or len(valid_results) <= 2:
            print("[合成] 切换到有限资料版报告")
            return self._build_limited_report(report)

        print("[合成] 开始生成摘要...")
        subtask_summaries = await self._generate_summaries(report.sub_tasks, report.topic)
        print(f"[合成] 摘要生成完成: {len(subtask_summaries)} 个")

        print("[合成] 开始生成大纲...")
        outline = await self._generate_outline(report.topic, subtask_summaries)
        # 大纲保底：若生成过短或为 None，用简单结构
        if not outline or len(str(outline)) < 50:
            outline = f"""# {report.topic} 人物画像报告

## 一、人物概览
## 二、基本信息与背景
## 三、职业生涯与成就
## 四、重大事件与转折
## 五、公众形象与社会评价
## 六、影响与遗产
"""
            print(f"[大纲] 过于简短（{len(outline)}字），使用默认结构")
        report.final_outline = outline
        print(f"[合成] 大纲生成完成 ({len(outline)}字)")

        print("[合成] 开始生成分节正文...")
        sections = await self._generate_sections(
            report.topic, outline, subtask_summaries, report.sub_tasks
        )
        print(f"[合成] 分节正文生成完成: {len(sections)} 节")

        print("[合成] 开始整合最终报告...")
        print(f"[整合] outline={len(str(outline))}字, sections={len(sections)}节, max_tokens=2048")
        import time
        start = time.time()
        try:
            final_report = await asyncio.wait_for(
                self._finalize_report(report.topic, outline, sections, report.sub_tasks),
                timeout=180
            )
            if not final_report or not final_report.strip():
                raise ValueError("最终整合返回空字符串")
            elapsed = time.time() - start
            print(f"[整合] 完成，耗时 {elapsed:.1f}s，字数 {len(final_report)}")
        except (asyncio.TimeoutError, ValueError):
            elapsed = time.time() - start
            print(f"[整合] 主整合失败或超时 {elapsed:.1f}s，尝试降级重试...")
            # 超时降级：用摘要 + 大纲直接生成简略报告，不过度依赖章节正文
            try:
                final_report = await asyncio.wait_for(
                    self._finalize_report_fallback(report.topic, outline, report.sub_tasks),
                    timeout=120
                )
                if not final_report or not final_report.strip():
                    raise ValueError("降级整合返回空字符串")
                print(f"[整合] 降级重试成功，字数 {len(final_report)}")
            except Exception:
                print(f"[整合] 降级重试也失败，使用规则化保底报告")
                final_report = self._build_plain_report(report.topic, report.sub_tasks)
        print("[合成] 最终报告生成完成")

        if enable_debate:
            try:
                final_report = await asyncio.wait_for(
                    self._multi_agent_debate(report.topic, final_report, report.sub_tasks),
                    timeout=120
                )
            except asyncio.TimeoutError:
                print("[辩论] 超时，跳过辩论阶段")
            except Exception as e:
                print(f"[辩论] 异常: {e}，跳过辩论阶段")

        return final_report

    def _normalize_url(self, url: str) -> str:
        try:
            parsed = urlparse(url)
            return urlunparse((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "", ""))
        except Exception:
            return url

    def _result_signature(self, result: SearchResult) -> str:
        normalized_url = self._normalize_url(result.source_url)
        title = (result.source_title or "").strip().lower()
        return normalized_url or title

    def _collect_unique_results(
        self, report: ResearchReport, min_words: int = 100
    ) -> list[SearchResult]:
        unique_results = []
        seen = set()
        for task in report.sub_tasks:
            for result in task.search_results:
                if result.word_count < min_words or not result.is_verified:
                    continue
                signature = self._result_signature(result)
                if signature in seen:
                    continue
                seen.add(signature)
                unique_results.append(result)
        return unique_results

    def _collect_current_fact_cards(self, report: ResearchReport) -> list:
        facts = []
        seen = set()
        for task in report.sub_tasks:
            task.extracted_facts = []
            for result in task.search_results:
                for fact in getattr(result, "extracted_facts", []):
                    signature = self._fact_signature(fact)
                    if signature in seen:
                        continue
                    seen.add(signature)
                    facts.append(fact)
                    task.extracted_facts.append(fact)
        return facts

    def _fact_signature(self, fact) -> tuple[str, str]:
        return (
            (getattr(fact, "field", "") or "").strip(),
            (getattr(fact, "value", "") or "").strip(),
        )

    def _dedupe_results(self, report: ResearchReport):
        """按规范化 URL 和标题去重，避免单一来源被重复累计。"""
        for task in report.sub_tasks:
            seen = set()
            deduped = []
            removed = 0
            for result in task.search_results:
                sig = self._result_signature(result)
                if sig in seen:
                    removed += 1
                    continue
                seen.add(sig)
                deduped.append(result)
            if removed:
                print(f"[合成去重] 子任务 {task.id} 去除 {removed} 条重复来源")
            task.search_results = deduped

    def _prune_mismatched_results(self, report: ResearchReport):
        """在合成前移除与目标人物明显不一致的素材。"""
        person_name = (report.target_name or report.query).strip()
        variants = self._build_name_variants(person_name)
        context_terms = report.context_terms or []

        for task in report.sub_tasks:
            kept = []
            removed = 0
            for result in task.search_results:
                haystacks = [
                    result.source_title or "",
                    result.content_snippet or "",
                    (result.content_full or "")[:2500],
                ]
                person_match = any(self._matches_target_person(text, variants) for text in haystacks)
                context_match = self._matches_context_terms(haystacks, context_terms)
                if person_match and (not context_terms or context_match):
                    kept.append(result)
                else:
                    removed += 1
            if removed:
                print(f"[合成净化] 子任务 {task.id} 移除 {removed} 条错人素材")
            task.search_results = kept

    def _matches_context_terms(self, haystacks: list[str], context_terms: list[str]) -> bool:
        if not context_terms:
            return True
        normalized_text = " ".join(haystacks).replace("\n", " ").lower()
        compact_text = normalized_text.replace(" ", "")
        for term in context_terms:
            normalized_term = (term or "").strip().lower()
            if not normalized_term:
                continue
            if normalized_term in normalized_text:
                return True
            compact_term = normalized_term.replace(" ", "")
            if compact_term and compact_term in compact_text:
                return True
        return False

    async def _generate_empty_report(self, topic: str) -> str:
        """素材为0时，生成简短说明而非调用大模型"""
        return f"""# {topic} 研究说明

本次研究未能获取到任何有效的网络素材，搜索结果为空或所有目标页面均无法正常访问。

可能原因：
1. 检索词未能命中目标人物的高价值来源
2. 搜索结果多为无关页面或错人页面，已被系统过滤
3. 目标站点抓取失败，或正文质量不足以通过校验
4. 当前公开可获取资料本身较少，难以支撑人物画像

建议后续可以通过以下方式获取更完整的信息：
- 直接搜索机构官网、师资页、专家页、PDF、公示等高价值来源
- 在查询中加入机构、单位、院系、医院等上下文限定词
- 如已知人物所在单位，可优先使用定向站点检索
"""

    def _build_name_variants(self, name: str) -> set[str]:
        if not name:
            return set()
        variants = {
            name,
            name.replace("·", ""),
            name.replace("·", " "),
            name.replace(" ", ""),
            name.replace("_", " "),
            name.replace("_", ""),
        }
        return {v.strip().lower() for v in variants if v and v.strip()}

    def _matches_target_person(self, text: str, variants: set[str]) -> bool:
        normalized = (text or "").replace("_", " ").replace("\n", " ").lower()
        compact = normalized.replace(" ", "")
        for variant in variants:
            if variant in normalized:
                return True
            compact_variant = variant.replace(" ", "")
            if compact_variant and compact_variant in compact:
                return True
        return False

    async def _generate_summaries(self, sub_tasks: list[SubTask], topic: str) -> list[str]:
        """为每个子任务生成摘要"""
        # 从 topic 提取人名（如"{人名}人物画像" → "{人名}"）
        person_name = topic.replace("人物画像", "").replace("人物", "").strip()
        person_lower = person_name.lower()
        person_variants = {person_lower, person_lower.replace("·", ""), person_lower.replace(" ", "")}
        summaries = []

        for task in sub_tasks:
            if not task.search_results:
                summaries.append("")
                continue

            # --- 证据分层：主条目优先，子条目靠后 ---
            def is_main_article(r: SearchResult) -> bool:
                url_lower = r.source_url.lower()
                path = url_lower.split("/wiki/")[-1] if "/wiki/" in url_lower else ""
                path_segments = path.split("/")
                if len(path_segments) > 2:
                    return False
                subtopic_suffixes = {"(歌曲)", "(专辑)", "_(song)", "_(album)", "(film)", "_(film)",
                                    "_(tv_series)", "_(tv show)", "(tv series)", "音樂作品列表",
                                    "音乐作品列表", "获奖记录", "获奖列表", "演唱会", "作品列表"}
                for suffix in subtopic_suffixes:
                    if suffix in path:
                        return False
                return True

            main_results = [r for r in task.search_results if is_main_article(r)]
            sub_results = [r for r in task.search_results if not is_main_article(r)]

            # --- 按人名相关性排序 ---
            def relevance(r: SearchResult) -> int:
                text = ((r.content_full or "")[:500] + (r.content_snippet or "")).lower()
                return sum(pv in text for pv in person_variants)

            sorted_main = sorted(main_results, key=relevance, reverse=True)
            sorted_sub = sorted(sub_results, key=relevance, reverse=True)

            print(f"  [摘要] 子任务 {task.id}: {task.description[:30]}...")
            if task.extracted_facts:
                summary = self._build_task_fact_summary(task)
                print(f"  [摘要] ✓ 基于结构化事实生成")
                summaries.append(summary)
                task.summary = summary
                continue
            content_parts = []

            # 主条目内容优先（最多 2000 字）
            if sorted_main:
                content_parts.append((sorted_main[0].content_full or "")[:2000])

            # 子条目内容补充（最多 2 个，每个 500 字）
            for r in sorted_sub[:2]:
                mat = r.content_full or r.content_snippet
                if mat:
                    content_parts.append(mat[:500])

            combined_content = "\n\n".join(content_parts)

            # 跳过 Wikipedia 模板区（前2000字通常是导航/Infobox），取中间正文段
            SKIP_PREFIX = 2000
            MAX_COMBINED = 5000
            body = combined_content[SKIP_PREFIX:] if len(combined_content) > SKIP_PREFIX else combined_content
            truncated = body[:MAX_COMBINED] if len(body) > MAX_COMBINED else body

            prompt = f"""## 子任务
{task.description}

## 研究素材
{truncated}

请生成100-200字的内容摘要，突出关键信息。直接输出摘要，不要JSON。"""

            print(f"  [摘要] 调用LLM，素材长度: {len(truncated)}...")
            summary = await self.llm.generate_with_retry(
                prompt=prompt,
                temperature=0.5,
                max_tokens=256,  # 256 tokens ≈ 150-180汉字，强制压缩
            )
            # 强制截断到200字，避免LLM指令遵循不稳定
            summary = summary.strip()[:200]

            # 检查摘要是否含人名，无人名说明素材本身不相关
            person_found = any(pv in summary.lower() for pv in person_variants)
            institution_found = any(
                fact.field == "所属机构" and fact.value and fact.value in summary
                for fact in task.extracted_facts
            )
            duty_found = any(
                fact.field == "职务" and fact.value and fact.value in summary
                for fact in task.extracted_facts
            )
            fact_found = bool(task.extracted_facts)
            if person_found or institution_found or duty_found or fact_found:
                print(f"  [摘要] ✓ 摘要含人名")
            else:
                print(f"  [摘要] ⚠ 人名未出现在摘要中，素材可能不相关，标记为低质量")
                summary = f"[⚠素材存疑] {summary}"

            print(f"  [摘要] LLM返回（截断后）: {len(summary)} 字")
            summaries.append(summary)
            task.summary = summary

        return summaries

    async def _generate_outline(
        self, topic: str, summaries: list[str]
    ) -> str:
        """生成全文大纲"""
        summaries_text = "\n".join(
            [f"- {s[:100]}..." for s in summaries if s]
        )

        prompt = f"""## 研究主题
{topic}

## 各章节素材摘要
{summaries_text}

请根据以上素材，为一篇完整的人物画像报告生成详细大纲。
大纲应包含：
- 引言/概览
- 各章节标题和要点
- 结论/总结

直接输出大纲，使用Markdown格式。"""

        outline = await self.llm.generate_with_retry(
            prompt=prompt,
            temperature=0.6,
            max_tokens=1024,
        )
        return outline

    async def _generate_sections(
        self,
        topic: str,
        outline: str,
        summaries: list[str],
        sub_tasks: list[SubTask],
    ) -> list[str]:
        """分节生成正文（并行）"""
        section_prompts = self._prepare_section_prompts(topic, outline, summaries, sub_tasks)

        async def generate_one(prompt: str) -> str:
            try:
                result = await self.llm.generate_with_retry(
                    prompt=prompt,
                    system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
                    temperature=0.7,
                    max_tokens=6144,
                )
                if result is None:
                    return "[章节内容为空]"
                return str(result).strip() or "[章节内容为空]"
            except Exception as e:
                print(f"  [章节异常] {e}")
                return f"[该章节内容生成失败: {str(e)[:50]}]"

        # 并行生成所有章节，return_exceptions=True 防止一个失败导致全部中断
        results = await asyncio.gather(
            *[generate_one(p) for p in section_prompts],
            return_exceptions=True
        )

        sections = []
        for i, r in enumerate(results):
            if not isinstance(r, str):
                # 异常情况（Exception 或其他非字符串类型）
                err_msg = str(r)[:80] if r is not None else "未知错误"
                print(f"  [章节 {i+1}] 生成失败: {err_msg}")
                sections.append(f"[章节 {i+1} 生成失败]")
            elif not r or not r.strip():
                sections.append(f"[章节 {i+1} 内容为空]")
            else:
                sections.append(r)

        return sections

    def _prepare_section_prompts(
        self, topic: str, outline: str, summaries: list[str], sub_tasks: list[SubTask]
    ) -> list[str]:
        """准备每个章节的生成提示"""
        prompts = []

        # 从 topic 提取人名（如"{人名}人物画像" → "{人名}"）
        person_name = topic.replace("人物画像", "").replace("人物", "").strip()
        # 人名小写变体（用于 URL/内容匹配）
        person_lower = person_name.lower()
        person_variants = {person_lower, person_lower.replace("·", ""), person_lower.replace(" ", "")}

        for i, (task, summary) in enumerate(zip(sub_tasks, summaries)):
            if not task.search_results:
                continue

            # --- 证据分层：区分主条目 vs 子条目 ---
            main_article_results = []
            subtopic_results = []

            for r in task.search_results:
                url_lower = r.source_url.lower()
                path = url_lower.split("/wiki/")[-1] if "/wiki/" in url_lower else ""
                path_segments = path.split("/")
                # 主条目：URL path 段数 <= 2（不含子页面路径如 /wiki/稻香_(歌曲)）
                is_main = len(path_segments) <= 2
                # 进一步确认：path 中不含常见子页面关键词后缀
                subtopic_suffixes = {"(歌曲)", "(专辑)", "_(song)", "_(album)", "(film)", "_(film)",
                                    "_(tv_series)", "_(tv show)", "(tv series)", "音樂作品列表",
                                    "音乐作品列表", "获奖记录", "获奖列表", "演唱会", "作品列表"}
                for suffix in subtopic_suffixes:
                    if suffix in path:
                        is_main = False
                        break

                if is_main:
                    main_article_results.append(r)
                else:
                    subtopic_results.append(r)

            # --- 评分函数：人名出现次数越多越相关 ---
            def relevance_score(r: SearchResult) -> int:
                text = ((r.content_full or "")[:500] + (r.content_snippet or "")).lower()
                return sum(person_lower in text for person_lower in person_variants)

            # --- 组合素材：主条目优先，子条目补充 ---
            # 主条目内容（最多 2000 字）
            main_content = ""
            if main_article_results:
                sorted_main = sorted(main_article_results, key=relevance_score, reverse=True)
                main_content = (sorted_main[0].content_full or "")[:2000]

            # 子条目内容（最多 2 个，每个最多 1000 字，总共不超过 1500 字）
            sub_content_parts = []
            if subtopic_results:
                sorted_sub = sorted(subtopic_results, key=relevance_score, reverse=True)
                for r in sorted_sub[:2]:
                    sub_content_parts.append((r.content_full or "")[:1000])
            sub_content = "\n\n".join(sub_content_parts)[:1500]

            # 拼接：主条目为主，子条目为辅
            combined = (main_content + "\n\n[补充材料]\n" + sub_content) if sub_content else main_content

            # 限制总素材长度
            MAX_MATERIAL = 3000
            truncated = combined[:MAX_MATERIAL] if len(combined) > MAX_MATERIAL else combined

            # 判断素材质量
            if not main_content:
                quality_note = "\n\n[警告] 主证据为空，仅有补充材料，报告内容可能不完整。"
            elif sub_content:
                quality_note = "\n\n[注] 以上内容以主条目为主，补充材料为辅。"
            else:
                quality_note = ""

            prompt = f"""## 人物画像报告 - {task.description}

## 研究主题
{topic}

## 素材摘要
{summary}

## 原始素材（主条目 + 补充材料，共截取前{MAX_MATERIAL}字）
{truncated}{quality_note}

请基于以上素材，撰写完整的报告章节。直接输出正文，不要标题。"""

            prompts.append(prompt)

        return prompts

    async def _finalize_report(
        self,
        topic: str,
        outline: str,
        sections: list[str],
        sub_tasks: list[SubTask],
    ) -> str:
        """合并所有章节，生成最终报告"""
        print(f"[最终] 开始整合，outline={len(outline)}字")
        sections_text = "\n\n".join(
            [f"## 章节 {i+1}\n{s}" for i, s in enumerate(sections)]
        )

        sources = self._collect_unique_sources(sub_tasks, min_words=200)

        ref_list = []
        for i, (title, url, words) in enumerate(sources, 1):
            ref_list.append(f"[{i}] {title} - {url} ({words}字)")

        references_text = "\n".join(ref_list) if ref_list else "（无有效来源）"
        source_quality_note = (
            "当前可用素材主要来自单一来源，请明确说明资料有限，不要将推断包装为确定事实。"
            if len(sources) <= 1 else
            "请优先综合多来源共识，避免过度依赖单一来源。"
        )

        # 限制各章节正文长度（适度宽松，保留更多素材）
        MAX_SECTIONS = 15000
        sections_truncated = sections_text[:MAX_SECTIONS] if len(sections_text) > MAX_SECTIONS else sections_text

        # 限制大纲长度
        MAX_OUTLINE = 3000
        outline_truncated = outline[:MAX_OUTLINE] if len(outline) > MAX_OUTLINE else outline

        prompt = f"""## 研究主题
{topic}

## 报告大纲（限制前{MAX_OUTLINE}字）
{outline_truncated}

## 各章节正文（截取前{MAX_SECTIONS}字）
{sections_truncated}

## 真实可查证的参考来源（共{len(sources)}条）：
{references_text}

请将以上内容整合为一篇完整、连贯的人物画像报告。
添加引言和总结（如缺失）。
确保逻辑连贯、风格统一。

**重要**：
- 只能引用上述列出的真实来源中的信息，不要编造引用来源
- 在报告末尾的"参考来源"章节中，如实列出上述来源
- 如果某个章节的素材不足（少于2个有效来源），明确注明"资料有限"
- {source_quality_note}
"""

        print(f"[最终] 调用LLM，prompt={len(prompt)}字，max_tokens=8192")
        final = await self.llm.generate_with_retry(
            prompt=prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            temperature=0.6,
            max_tokens=8192,
        )

        print(f"[最终] LLM返回完成，字数: {len(final)}")

        return final

    async def _finalize_report_fallback(
        self,
        topic: str,
        outline: str,
        sub_tasks: list[SubTask],
    ) -> str:
        """
        超时降级版整合：只用摘要 + 大纲生成简略报告，
        不依赖章节正文（正文已因超时无法使用）。
        """
        # 构建摘要文本
        summaries_text = "\n\n".join(
            f"## {t.description}\n摘要：{t.summary or '（无）'}"
            for t in sub_tasks if t.summary
        )

        # 构建参考来源（从有效 search_results）
        sources = self._collect_unique_sources(sub_tasks, min_words=100)
        ref_list = []
        for i, (title, url, words) in enumerate(sources, 1):
            ref_list.append(f"[{i}] {title} - {url} ({words}字)")
        references_text = "\n".join(ref_list) if ref_list else "（无有效来源）"
        source_quality_note = (
            "当前可用素材主要来自单一来源，请明确说明资料有限，不要把缺失信息补写成事实。"
            if len(sources) <= 1 else
            "请优先基于多来源共识进行整合。"
        )

        # 只用大纲 + 摘要，不过度依赖章节正文
        prompt = f"""## 研究主题
{topic}

## 报告大纲
{outline[:2000]}

## 各章节摘要
{summaries_text[:3000]}

## 参考来源（共{len(sources)}条）
{references_text[:1000]}

请将以上摘要整合为一篇完整的人物画像报告。
格式要求：包含引言、各章节简要总结、结语。
严格基于上述摘要和参考来源，不要编造信息。
在结语部分列出所有参考来源。
{source_quality_note}"""

        print(f"[最终-降级] 调用LLM，prompt={len(prompt)}字，max_tokens=4096")
        final = await self.llm.generate_with_retry(
            prompt=prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            temperature=0.6,
            max_tokens=4096,
        )
        return final

    def _build_plain_report(self, topic: str, sub_tasks: list[SubTask]) -> str:
        """当 LLM 合成失败时，基于已有摘要与来源构造非空报告。"""
        lines = [f"# {topic} 研究报告", "", "## 研究概览"]

        available = 0
        for task in sub_tasks:
            if task.summary:
                available += 1
                lines.extend([
                    "",
                    f"## {task.description}",
                    task.summary,
                ])

        if available == 0:
            lines.extend([
                "",
                "现有素材不足，暂时无法生成可靠的研究结论。",
            ])

        sources = []
        for title, url, _ in self._collect_unique_sources(sub_tasks, min_words=100):
            item = (title, url)
            if item not in sources:
                sources.append(item)

        if sources:
            lines.extend(["", "## 参考来源"])
            for i, (title, url) in enumerate(sources, 1):
                lines.append(f"{i}. {title} - {url}")

        return "\n".join(lines)

    def _build_limited_report(self, report: ResearchReport) -> str:
        """资料稀少时输出更紧凑、更诚实的有限资料版报告。"""
        lines = [f"# {report.topic} 有限资料报告", ""]
        lines.append("## 已确认信息")

        confirmed = 0
        for task in report.sub_tasks:
            if task.summary:
                confirmed += 1
                lines.append(f"- {task.description}：{task.summary}")

        if confirmed == 0:
            lines.append("- 暂未获得足以支撑人物画像的可靠公开资料。")

        lines.extend([
            "",
            "## 资料边界",
            "- 当前有效素材主要来自单一来源或少量重复来源，交叉验证能力有限。",
            "- 报告只应视为有限资料整理，不宜视为完整人物画像。",
        ])

        sources = []
        for title, url, _ in self._collect_unique_sources(report.sub_tasks, min_words=100):
            item = (title, url)
            if item not in sources:
                sources.append(item)
        if sources:
            lines.extend(["", "## 参考来源"])
            for i, (title, url) in enumerate(sources, 1):
                lines.append(f"{i}. {title} - {url}")

        return "\n".join(lines)

    def _build_task_fact_summary(self, task: SubTask) -> str:
        grouped = {}
        for fact in task.extracted_facts:
            grouped.setdefault(fact.field, [])
            if fact.value not in grouped[fact.field]:
                grouped[fact.field].append(fact.value)
        parts = []
        for field in ["职务", "任职时间", "分管工作", "代表论文", "主持课题", "著作教材", "公开活动", "讲话内容"]:
            values = grouped.get(field, [])
            if values:
                parts.append(f"{field}：{'；'.join(values[:2])}")
        return "；".join(parts[:4]) or "当前子任务尚未抽取到稳定结构化事实。"

    def _build_field_driven_report(self, report: ResearchReport) -> str:
        field_order = [
            "人物", "所属机构", "职务", "任职时间", "分管工作",
            "代表论文", "主持课题", "著作教材", "公开活动", "讲话内容",
        ]
        grouped = {}
        for fact in report.fact_cards:
            grouped.setdefault(fact.field, [])
            if fact.value not in [item.value for item in grouped[fact.field]]:
                grouped[fact.field].append(fact)

        lines = [f"# {report.topic} 字段驱动报告", ""]
        lines.append("## 已确认信息")
        confirmed = 0
        for field in field_order:
            facts = grouped.get(field, [])
            if not facts:
                continue
            confirmed += 1
            values = []
            for fact in facts[:4]:
                source = self._normalize_url(fact.source_url)
                values.append(f"{fact.value}（来源：{fact.source_title or source}）")
            lines.append(f"- {field}：{'；'.join(values)}")

        if confirmed == 0:
            lines.append("- 暂未抽取到足够稳定的结构化事实。")

        pending = []
        for task in report.sub_tasks:
            for missing in task.missing_aspects:
                if missing not in pending:
                    pending.append(missing)
        lines.extend(["", "## 待核实信息"])
        if pending:
            for item in pending[:10]:
                lines.append(f"- {item}")
        else:
            lines.append("- 当前没有明显待核实字段。")

        required_fields = ["职务", "任职时间", "分管工作", "代表论文", "主持课题", "著作教材", "公开活动", "讲话内容"]
        missing_fields = [field for field in required_fields if field not in grouped]
        lines.extend(["", "## 未发现字段"])
        if missing_fields:
            for field in missing_fields:
                lines.append(f"- {field}")
        else:
            lines.append("- 关键字段均已有一定公开证据。")

        lines.extend([
            "",
            "## 检索说明",
            "- 本报告按结构化事实卡片生成，优先保留可直接核验的信息。",
            "- 对于未抽取到稳定字段的维度，不做常识性扩写。",
            "- 若同一字段仅来自单一来源，应视为待进一步交叉验证。",
        ])

        sources = []
        for title, url, _ in self._collect_unique_sources(report.sub_tasks, min_words=100):
            item = (title, url)
            if item not in sources:
                sources.append(item)
        if sources:
            lines.extend(["", "## 参考来源"])
            for i, (title, url) in enumerate(sources, 1):
                lines.append(f"{i}. {title} - {url}")

        return "\n".join(lines)

    def _collect_unique_sources(
        self, sub_tasks: list[SubTask], min_words: int = 100
    ) -> list[tuple[str, str, int]]:
        sources = []
        seen = set()
        for task in sub_tasks:
            for result in task.search_results:
                if result.word_count < min_words or not result.is_verified:
                    continue
                signature = self._result_signature(result)
                if signature in seen:
                    continue
                seen.add(signature)
                sources.append((result.source_title, self._normalize_url(result.source_url), result.word_count))
        return sources

    async def _multi_agent_debate(
        self, topic: str, report: str, sub_tasks: list[SubTask]
    ) -> str:
        """多专家角色博弈：研究员撰稿人审稿人"""

        all_content = []
        for task in sub_tasks:
            for r in task.search_results:
                if r.content_full:
                    all_content.append(r.content_full[:2000])
        materials = "\n\n".join(all_content[:5])

        debate_prompt = f"""任务：审稿人角色

你是一个严格的审稿人，负责挑出报告中的逻辑漏洞和数据矛盾。

## 人物画像主题
{topic}

## 当前报告
{report[:4000]}

## 原始素材摘要
{materials}

请审查报告，指出：
1. 任何事实错误或矛盾
2. 逻辑不一致的地方
3. 信息缺失或待补充的内容

以JSON格式输出：
{{
    "issues": ["问题1", "问题2", ...],
    "missing": ["缺失信息1", ...],
    "overall_quality": "优秀/良好/需修订"
}}

如果没有重大问题，返回空的issues数组。"""

        critique = await self.llm.generate_with_retry(
            prompt=debate_prompt,
            temperature=0.3,
            max_tokens=2048,
        )

        import json
        try:
            json_start = critique.find("{")
            json_end = critique.rfind("}") + 1
            if json_start != -1 and json_end > json_start:
                critique_data = json.loads(critique[json_start:json_end])
                issues = critique_data.get("issues", [])
            else:
                issues = []
        except (json.JSONDecodeError, ValueError):
            issues = []

        if not issues:
            return report

        revision_prompt = f"""任务：修订报告

## 审稿人反馈
{chr(10).join([f"- {issue}" for issue in issues])}

## 原始报告
{report}

请根据审稿人的反馈修订报告，修正所有指出的问题。
直接输出修订后的完整报告。"""

        revised = await self.llm.generate_with_retry(
            prompt=revision_prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            temperature=0.6,
            max_tokens=8192,
        )

        return revised
