"""
检索引擎 - 基于 Wikipedia REST API + Firecrawl
架构：Wikipedia Search API (URL发现) → Wikipedia REST API (正文抓取) → Firecrawl (其他站点)
"""
import asyncio
import httpx
import re
from datetime import datetime
from typing import Optional
from urllib.parse import quote, urlparse
from config import settings
from models import SearchResult


# 域名质量评分（>= 5 才算优质；开放域发现时临时放宽到 >= 3）
DOMAIN_SCORE = {
    # 权威百科
    "en.wikipedia.org": 10,
    "zh.wikipedia.org": 10,
    "wikidata.org": 9,
    "baike.baidu.com": 8,
    "baike.eastday.com": 7,  # 百度百科镜像
    "wikiwand.com": 7,
    # 权威媒体 / 新闻
    "xinhua.net": 7,
    "china.com.cn": 7,
    "people.com.cn": 8,
    "guancha.cn": 6,
    "sina.com": 6,
    "sohu.com": 6,
    "163.com": 5,
    "thepaper.cn": 6,
    "jiemian.com": 6,
    "qq.com": 5,           # 腾讯网
    "ifeng.com": 5,        # 凤凰网
    "yy.com": 4,           # 歪阅
    "tophant.com": 7,      # 天眼查
    "tiwiki.com": 6,
    "askci.com": 6,
    "csdn.net": 5,
    "zhihu.com": 2,        # 降权：内容质量不稳定
    "zhuanlan.zhihu.com": 2,
    "weibo.com": 2,
    "xiaohongshu.com": 1,
    "toutiao.com": 2,
    "bilibili.com": 2,
    "douban.com": 2,
    # 代理 / 工具（低优先级）
    "api.allorigins.win": 4,
}



class RetrievalEngine:
    """检索与工具引擎 - Firecrawl 内容抓取 + 36kr/Wikipedia URL 发现"""

    def __init__(self):
        self.max_search_per_task = settings.MAX_SEARCH_PER_SUBTASK
        self.max_deep_search = settings.MAX_DEEP_SEARCH_PER_SUBTASK
        self.saturation_threshold = settings.SATURATION_THRESHOLD
        self.firecrawl_key = settings.FIRECRAWL_API_KEY
        self.query_history: dict[str, int] = {}

    def _get_domain_score(self, url: str) -> int:
        """获取 URL 对应的域名质量分数"""
        try:
            netloc = urlparse(url).netloc.split(":")[0]
            for domain, score in DOMAIN_SCORE.items():
                if domain in netloc:
                    return score
            return 1
        except Exception:
            return 1

    def _get_domain_name(self, url: str) -> str:
        """从 URL 提取域名"""
        try:
            return urlparse(url).netloc.split(":")[0]
        except Exception:
            return url

    async def search(self, query: str, num_results: int = 8) -> list[SearchResult]:
        """
        URL 发现策略（多源扩展）：
        1. Wikipedia Search API（英文 + 中文，获取真实词条 URL）
        2. 直接子话题 URL（根据 query 关键词直接添加已知相关 Wikipedia 页面）
        3. Wikipedia 子话题扩展（用 query 变体发现子主题页面）
        4. Wikipedia 多语言 URL（仅补充缺失语言，不重复主文章）
        """
        results = []

        # 策略1: Wikipedia Search API（获取真实词条标题，避免 URL 构造错误）
        wiki_api_results = await self._search_wikipedia_api(query, num_results)

        # 记录 API 已发现的语言+主文章标识
        api_domains = {self._get_domain_name(r.source_url) for r in wiki_api_results}
        seen_urls = {r.source_url for r in wiki_api_results}

        results.extend(wiki_api_results)

        # 策略2: 直接子话题 URL（根据关键词直接添加已知相关 Wikipedia 页面）
        direct_results = await self._build_direct_subtopic_urls(query, seen_urls)
        for r in direct_results:
            results.append(r)
            seen_urls.add(r.source_url)

        # 策略3: Wikipedia 子话题扩展（用 query 变体发现相关子页面）
        subtopic_results = await self._search_wikipedia_subtopics(query, num_results)
        for r in subtopic_results:
            if r.source_url not in seen_urls:
                results.append(r)
                seen_urls.add(r.source_url)

        # 策略4: Wikipedia 多语言 URL（只补充 API 没覆盖的语言，不重复主文章）
        wiki_fallback = await self._build_wikipedia_urls(query, api_domains)
        for r in wiki_fallback:
            if r.source_url not in seen_urls:
                results.append(r)
                seen_urls.add(r.source_url)

        # 去重（按 URL）
        seen = set()
        unique_results = []
        for r in results:
            if r.source_url not in seen:
                seen.add(r.source_url)
                unique_results.append(r)

        # 按域名质量排序
        unique_results.sort(key=lambda r: self._get_domain_score(r.source_url), reverse=True)

        # 过滤：只保留域名分数 >= 5 的 Wikipedia 结果
        filtered = [r for r in unique_results if self._get_domain_score(r.source_url) >= 5]

        # 进一步过滤：Wikipedia 结果必须在 snippet/title 中包含人名或其变体
        person_name = query.split()[0] if query.split() else query
        person_variants = {
            person_name,
            person_name.replace("·", ""),
            person_name.replace(" ", ""),
            person_name.replace("·", " "),
            person_name.replace("_", ""),
        }
        relevant, rejected = [], []
        for r in filtered:
            title_lower = r.source_title.lower()
            snippet_lower = r.content_snippet.lower()
            if any(v.lower() in title_lower or v.lower() in snippet_lower for v in person_variants):
                relevant.append(r)
            else:
                rejected.append(r)

        if rejected:
            print(f"  [噪声过滤] 剔除 {len(rejected)} 个无关结果（如 {rejected[0].source_title[:20]}...）")

        print(f"  [URL发现] Wikipedia 轨找到 {len(relevant)} 个相关 URL")

        # ==================== 第二轨：开放域发现 ====================
        # 当 Wikipedia 轨无结果时，用 Firecrawl Search 做开放域发现
        if not relevant:
            print(f"  [开放域] Wikipedia 无相关结果，启用 Firecrawl Search...")
            firecrawl_results = await self._search_with_firecrawl(query, person_name)

            if firecrawl_results:
                # 优先保留 domain >= 3 的结果（高质量来源）
                open_filtered = [
                    r for r in firecrawl_results
                    if self._get_domain_score(r.source_url) >= 3
                ]
                print(f"  [开放域] 高质量 {len(open_filtered)}/{len(firecrawl_results)} 个（domain >= 3）")

                # 如果高质量结果 < 2，补充其余结果一起进入内容验证阶段
                if len(open_filtered) < 2:
                    extra = [r for r in firecrawl_results if r not in open_filtered]
                    if extra:
                        print(f"  [开放域] 补充 {len(extra)} 个结果用于内容验证（domain < 3）")
                        open_filtered.extend(extra)

                # 开放域宽松人名过滤：标题或描述中含人名任意变体
                open_relevant = []
                for r in open_filtered:
                    title_lower = r.source_title.lower()
                    snippet_lower = r.content_snippet.lower()
                    if any(v.lower() in title_lower or v.lower() in snippet_lower for v in person_variants):
                        open_relevant.append(r)

                if open_relevant:
                    print(f"  [开放域] 人名过滤后 {len(open_relevant)} 个相关 URL")
                    relevant = open_relevant
                else:
                    # 人名过滤后为空：开放域结果（新闻/公司页/活动页）即使标题不含人名也可能相关
                    # 至少尝试抓取——内容验证在 fetch_full_content 阶段做
                    if open_filtered:
                        print(f"  [开放域] 人名未命中 {len(open_filtered)} 个，尝试抓取验证...")
                        relevant = open_filtered
            else:
                print(f"  [开放域] Firecrawl Search 无结果")

        print(f"  [URL发现] 共 {len(relevant)} 个相关 URL")
        for r in relevant[:5]:
            print(f"    · {r.source_title[:40]} [{self._get_domain_name(r.source_url)}]")

        return relevant

    async def _search_wikipedia_api(self, query: str, num_results: int) -> list[SearchResult]:
        """
        用 Wikipedia Search API 发现真实词条 URL。
        策略：
        1. 如果 query 包含多词，只搜索完整 query（不拆分为关键词单独搜索）
        2. 如果完整 query 无结果或结果少，额外搜索人名单独词（找主条目）
        关键原则：绝不搜索不带人名的关键词，会找到完全无关的条目
        """
        results = []
        now = datetime.now().isoformat()

        raw_query = query.strip()

        # 提取人名（query 第一段）和关键词部分（人名之后的内容）
        parts = raw_query.split(maxsplit=1)
        person_name = parts[0] if parts else raw_query
        keyword_part = parts[1].strip() if len(parts) > 1 else ""

        # Wikipedia API 要求 User-Agent
        headers = {
            "User-Agent": "DeepResearch/1.0 (https://github.com/deep-research; contact@example.com)",
            "Accept": "application/json",
        }

        # 搜索策略：先搜索完整 query，再在结果不足时补充人名单独搜索
        primary_terms = []
        if len(raw_query) <= 40:
            primary_terms.append(raw_query)  # 完整 query

        # 如果有关键词部分且与 query 不同，补充搜索人名单独词（找主条目）
        if keyword_part and person_name != raw_query:
            primary_terms.append(person_name)

        seen_terms = set()

        for search_term in primary_terms:
            if not search_term or search_term in seen_terms:
                continue
            seen_terms.add(search_term)

            # 英文 Wikipedia Search API
            try:
                en_url = (
                    f"https://en.wikipedia.org/w/api.php"
                    f"?action=query&list=search&srsearch={quote(search_term)}"
                    f"&format=json&srlimit={num_results}&origin=*"
                )
                resp = await httpx.AsyncClient(timeout=15, headers=headers, trust_env=False).get(en_url)
                print(f"  [Wikipedia EN API] 状态码: {resp.status_code}, URL: {en_url[:60]}")
                if resp.status_code == 200:
                    data = resp.json()
                    hits = data.get("query", {}).get("search", [])
                    print(f"  [Wikipedia EN API] 搜索'{search_term}'得到 {len(hits)} 个结果")
                    for hit in hits[:4]:
                        title = hit.get("title", "")
                        snippet = re.sub(r'<[^>]+>', '', hit.get("snippet", ""))[:100]
                        results.append(SearchResult(
                            source_url=f"https://en.wikipedia.org/wiki/{quote(title, safe='')}",
                            source_title=f"{title} - Wikipedia (EN)",
                            content_snippet=snippet,
                            retrieved_at=now,
                        ))
            except Exception as e:
                print(f"  [Wikipedia EN API] 失败: {type(e).__name__}: {e}")

            # 中文 Wikipedia Search API
            try:
                zh_url = (
                    f"https://zh.wikipedia.org/w/api.php"
                    f"?action=query&list=search&srsearch={quote(search_term)}"
                    f"&format=json&srlimit={num_results}&origin=*"
                )
                resp = await httpx.AsyncClient(timeout=15, headers=headers, trust_env=False).get(zh_url)
                print(f"  [Wikipedia ZH API] 状态码: {resp.status_code}, URL: {zh_url[:60]}")
                if resp.status_code == 200:
                    data = resp.json()
                    hits = data.get("query", {}).get("search", [])
                    print(f"  [Wikipedia ZH API] 搜索'{search_term}'得到 {len(hits)} 个结果")
                    for hit in hits[:4]:
                        title = hit.get("title", "")
                        snippet = re.sub(r'<[^>]+>', '', hit.get("snippet", ""))[:100]
                        results.append(SearchResult(
                            source_url=f"https://zh.wikipedia.org/wiki/{quote(title, safe='')}",
                            source_title=f"{title} - 维基百科",
                            content_snippet=snippet,
                            retrieved_at=now,
                        ))
            except Exception as e:
                print(f"  [Wikipedia ZH API] 失败: {type(e).__name__}: {e}")

        return results

    async def _build_direct_subtopic_urls(self, query: str, seen_urls: set[str]) -> list[SearchResult]:
        """
        根据 query 动态发现相关 Wikipedia 子话题 URL。
        完全动态化：对任何人物都适用，不硬编码任何具体 URL。
        策略：用 Wikipedia Search API 搜索"人名+关键词"组合，找到相关子话题页面。
        关键原则：绝不搜索不带人名的关键词。
        """
        results = []
        now = datetime.now().isoformat()

        # Wikipedia API 要求 User-Agent
        headers = {
            "User-Agent": "DeepResearch/1.0 (https://github.com/deep-research; contact@example.com)",
            "Accept": "application/json",
        }

        # 提取人名和关键词部分
        parts = query.split(maxsplit=1)
        person = parts[0] if parts else query
        keyword_part = parts[1].strip() if len(parts) > 1 else ""

        # 从关键词部分提取有意义的中文词作为 topic 搜索词
        # 去掉常见无意义前缀
        topic = keyword_part
        for prefix in ["收集", "梳理", "了解", "分析", "研究", "评估", "整理", "深入"]:
            if topic.startswith(prefix):
                topic = topic[len(prefix):]
        topic = topic.strip()

        if not topic:
            return results

        # 动态生成搜索词：人名 + topic 关键词
        search_term = f"{person} {topic}" if topic else person
        if len(search_term) > 50:
            # 太长则截断 topic 而非去掉人名
            excess = len(search_term) - 50
            topic_truncated = topic[:-excess] if excess < len(topic) else topic[:10]
            search_term = f"{person} {topic_truncated}"

        # 用 EN API 搜索该组合词，找相关子话题（取前3个非主文章结果）
        async def search_for_subtopics(term: str, lang: str, domain: str) -> list:
            try:
                url = (
                    f"https://en.wikipedia.org/w/api.php"
                    f"?action=query&list=search&srsearch={quote(term)}"
                    f"&format=json&srlimit=5&origin=*"
                )
                resp = await httpx.AsyncClient(timeout=10, headers=headers, trust_env=False).get(url)
                if resp.status_code != 200:
                    return []
                data = resp.json()
                hits = data.get("query", {}).get("search", [])
                found = []
                for hit in hits:
                    title = hit.get("title", "")
                    # 跳过主文章（标题以人名开头，或等于人名）
                    if title.startswith(person) or title == person or title == person.replace("·", ""):
                        continue
                    snippet = re.sub(r'<[^>]+>', '', hit.get("snippet", ""))[:80]
                    found.append((title, snippet, lang, domain))
                return found
            except Exception:
                return []

        # 只搜索"人名+topic"组合，绝不搜索 topic 单独词
        hits = await search_for_subtopics(search_term, "EN", "en.wikipedia.org")

        for title, snippet, lang, domain in hits[:3]:
            url = f"https://{domain}/wiki/{quote(title, safe='')}"
            if url not in seen_urls:
                results.append(SearchResult(
                    source_url=url,
                    source_title=f"{title} - Wikipedia ({lang})",
                    content_snippet=f"相关子话题: {snippet}",
                    retrieved_at=now,
                ))
                seen_urls.add(url)

        if results:
            print(f"  [直接子话题] 动态发现 {len(results)} 个相关 Wikipedia 页面")

        return results

    async def _search_wikipedia_subtopics(self, query: str, num_results: int) -> list[SearchResult]:
        """
        发现与 query 相关的 Wikipedia 子话题页面。
        完全动态化：对任何人物都适用。
        策略：提取 query 中的关键词，用"人名+关键词"组合搜索并过滤主文章。
        """
        results = []
        now = datetime.now().isoformat()

        # 提取人名
        parts = query.split(maxsplit=1)
        person = parts[0] if parts else query
        keyword_part = parts[1].strip() if len(parts) > 1 else ""

        # 从关键词部分提取有意义的词（去掉句子引导词）
        stop_prefixes = {"收集", "梳理", "了解", "分析", "研究", "评估", "整理", "深入",
                        "包括", "涵盖", "关于", "针对"}
        topic_words = []
        for word in keyword_part.split():
            w = word.strip("，、。：和")
            for prefix in stop_prefixes:
                if w.startswith(prefix):
                    w = w[len(prefix):]
            if w and len(w) >= 2:
                topic_words.append(w)
        topic_words = topic_words[:4]  # 最多用前4个词

        # 动态生成搜索词列表：人名 + 每个 topic 词（绝不搜索 topic 单独词）
        search_terms = []
        for word in topic_words:
            term = f"{person} {word}"
            if len(term) <= 40:
                search_terms.append(term)

        seen_titles = set()

        # Wikipedia API 要求 User-Agent
        headers = {
            "User-Agent": "DeepResearch/1.0 (https://github.com/deep-research; contact@example.com)",
            "Accept": "application/json",
        }

        for term in search_terms[:6]:
            for lang, base_url, domain in [
                ("EN", "https://en.wikipedia.org/w/api.php", "en.wikipedia.org"),
                ("ZH", "https://zh.wikipedia.org/w/api.php", "zh.wikipedia.org"),
            ]:
                try:
                    url = (
                        f"{base_url}?action=query&list=search&srsearch={quote(term)}"
                        f"&format=json&srlimit=3&origin=*"
                    )
                    resp = await httpx.AsyncClient(timeout=10, headers=headers, trust_env=False).get(url)
                    if resp.status_code != 200:
                        continue
                    data = resp.json()
                    hits = data.get("query", {}).get("search", [])
                    for hit in hits[:2]:
                        title = hit.get("title", "")
                        # 跳过主文章：标题以人名开头
                        if title.startswith(person) or title == person:
                            continue
                        if title in seen_titles:
                            continue
                        seen_titles.add(title)
                        snippet = re.sub(r'<[^>]+>', '', hit.get("snippet", ""))[:80]
                        results.append(SearchResult(
                            source_url=f"https://{domain}/wiki/{quote(title, safe='')}",
                            source_title=f"{title} - Wikipedia ({lang})",
                            content_snippet=f"相关子话题: {snippet}",
                            retrieved_at=now,
                        ))
                except Exception:
                    continue

        return results

    async def _build_wikipedia_urls(self, query: str, api_domains: Optional[set[str]] = None) -> list[SearchResult]:
        """
        为查询词构造 Wikipedia 多语言 URL。
        只补充 API 没覆盖的语言版本；不重复已发现的主文章 URL。
        动态查找：正确 Wikipedia 标题，不依赖硬编码映射。
        """
        results = []
        now = datetime.now().isoformat()
        api_domains = api_domains or set()

        # 从 query 提取第一词作为人物名
        raw_person = query.split()[0] if query.split() else query

        # 动态查找 EN 和 ZH Wikipedia 标题
        en_title = None
        zh_title = None

        for lang, base_url, domain, search_lang in [
            ("EN", "https://en.wikipedia.org/w/api.php", "en.wikipedia.org", "en"),
            ("ZH", "https://zh.wikipedia.org/w/api.php", "zh.wikipedia.org", "zh"),
        ]:
            if domain in api_domains:
                continue  # API 已覆盖该语言

            try:
                url = (
                    f"{base_url}?action=query&list=search&srsearch={quote(raw_person)}"
                    f"&format=json&srlimit=3&origin=*"
                )
                resp = await httpx.AsyncClient(
                    timeout=10,
                    headers={
                        "User-Agent": "DeepResearch/1.0 (https://github.com/deep-research; contact@example.com)",
                        "Accept": "application/json",
                    },
                    trust_env=False,
                ).get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    hits = data.get("query", {}).get("search", [])
                    for hit in hits[:2]:
                        title = hit.get("title", "")
                        # 取第一个匹配结果（最相关）
                        if title:
                            if lang == "EN":
                                en_title = title
                            else:
                                zh_title = title
                            break
            except Exception:
                continue

        # 添加缺失语言版本
        if en_title and "en.wikipedia.org" not in api_domains:
            results.append(SearchResult(
                source_url=f"https://en.wikipedia.org/wiki/{quote(en_title, safe='')}",
                source_title=f"{en_title} - Wikipedia (EN)",
                content_snippet=f"Wikipedia article",
                retrieved_at=now,
            ))
        if zh_title and "zh.wikipedia.org" not in api_domains:
            results.append(SearchResult(
                source_url=f"https://zh.wikipedia.org/wiki/{quote(zh_title, safe='')}",
                source_title=f"{zh_title} - 维基百科",
                content_snippet=f"关于 {zh_title} 的维基百科条目",
                retrieved_at=now,
            ))

        return results

    async def fetch_full_content(
        self, search_result: SearchResult, person_name: Optional[str] = None
    ) -> SearchResult:
        """
        内容抓取策略：
        1. Wikipedia: REST API 直接拿 prose（干净正文）
        2. 其他站点: Firecrawl REST API
        抓取后做内容验证：检查内容前1000字是否包含人名，
        如果不包含则说明抓到了无关页面，丢弃。
        """
        domain = self._get_domain_name(search_result.source_url)
        domain_score = self._get_domain_score(search_result.source_url)

        print(f"  [抓取] {domain} ({domain_score}分) | {search_result.source_url[:70]}")

        # 域名质量 < 3 直接跳过（开放域发现时已宽容到 3，不能再低）
        if domain_score < 3:
            print(f"    ↳ 跳过：{domain} 质量分数过低（{domain_score}<3）")
            search_result.content_full = ""
            search_result.word_count = 0
            return search_result

        # Wikipedia：优先用 REST API（直接返回干净 prose）
        if "wikipedia.org" in search_result.source_url:
            success, content = await self._fetch_wikipedia_rest_api(search_result.source_url)
            if success and content:
                # 内容验证：检查 Wikipedia title 对应的人名是否出现在正文中
                # 如果连 title 的人都对不上，说明是无关页面
                title_name = self._extract_name_from_url(search_result.source_url)
                if title_name and not self._content_contains_name(content, title_name):
                    print(f"    ↳ 内容验证失败：'{title_name}' 未出现在正文中（可能是错误页面）")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                search_result.content_full = content[:15000]
                search_result.word_count = len(content)
                search_result.is_verified = True
                print(f"    ↳ Wikipedia API 成功({len(content)}字)")
                return search_result
            # REST API 失败，fallback 到 Firecrawl
            print(f"    ↳ Wikipedia API 失败，尝试 Firecrawl...")
            success2, content2 = await self._fetch_with_firecrawl(search_result.source_url)
            if success2 and content2:
                search_result.content_full = content2[:10000]
                search_result.word_count = len(content2)
                search_result.is_verified = True
                print(f"    ↳ Firecrawl fallback 成功({len(content2)}字)")
                return search_result
        else:
            # 非 Wikipedia：Firecrawl（新闻/企业官网/社交资料页等）
            success, content = await self._fetch_with_firecrawl(search_result.source_url)
            if success and content:
                # 内容验证：开放域来源即使标题/描述含人名，正文也可能不相关
                # 只要传入了人名，就检查正文前1000字是否含人名或其变体
                if person_name:
                    person_variants = {
                        person_name,
                        person_name.replace("·", ""),
                        person_name.replace(" ", ""),
                    }
                    name_found = any(
                        v in content[:1000]
                        for v in person_variants
                    )
                    if not name_found:
                        print(f"    ↳ 内容验证失败：'{person_name}' 未出现在正文中")
                        search_result.content_full = ""
                        search_result.word_count = 0
                        search_result.is_verified = False
                        return search_result
                search_result.content_full = content[:10000]
                search_result.word_count = len(content)
                search_result.is_verified = True
                print(f"    ↳ Firecrawl 成功({len(content)}字)")
                return search_result

        # 全都失败
        print(f"    ↳ 所有方式均失败")
        search_result.content_full = ""
        search_result.word_count = 0
        search_result.is_verified = False
        return search_result

    async def _fetch_wikipedia_rest_api(self, url: str) -> tuple[bool, str]:
        """
        用 Wikipedia MediaWiki API 获取完整正文。
        使用 action=parse&prop=text 返回完整 HTML，再去除 HTML 标签得到纯文本。
        优先级：英文 > 中文
        """
        parsed = urlparse(url)
        path = parsed.path

        if "/wiki/" not in path:
            return False, ""

        title = path.split("/wiki/")[-1]

        for lang_prefix, api_base in [
            ("EN", "https://en.wikipedia.org/w/api.php"),
            ("ZH", "https://zh.wikipedia.org/w/api.php"),
        ]:
            try:
                api_url = (
                    f"{api_base}?action=parse&prop=text&page={quote(title)}"
                    f"&format=json&disableeditsection=true&disabletoc=true"
                    f"&origin=*"
                )
                resp = await httpx.AsyncClient(timeout=30, trust_env=False).get(
                    api_url,
                    headers={
                        "User-Agent": "DeepResearch/1.0 (contact@example.com)",
                        "Accept": "application/json",
                    }
                )
                if resp.status_code == 200:
                    data = resp.json()
                    html = data.get("parse", {}).get("text", {}).get("*", "")
                    if html and len(html) > 500:
                        text = self._strip_html_tags(html)
                        if len(text) > 500:
                            print(f"    ↳ Wikipedia {lang_prefix} parse 成功({len(text)}字)")
                            return True, text
            except Exception as e:
                print(f"    ↳ Wikipedia {lang_prefix} parse 失败: {e}")
                continue

        return False, ""

    def _strip_html_tags(self, html: str) -> str:
        """
        去除 HTML 标签，保留纯文本。
        保留段落换行，合并多余空白。
        """
        if not html:
            return ""
        # 先去除非内容块
        html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<ref[^>]*>.*?</ref>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<ref[^>]*/>', '', html)
        html = re.sub(r'<!--.*?-->', '', html, flags=re.DOTALL)
        # 去除所有 HTML 标签
        text = re.sub(r'<[^>]+>', ' ', html)
        # 解码 HTML 实体
        entities = {
            "&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">",
            "&quot;": '"', "&#39;": "'", "&mdash;": "—",
            "&ndash;": "–", "&hellip;": "…", "&rsquo;": "'",
            "&lsquo;": "'", "&rdquo;": '"', "&ldquo;": '"',
            "&ndash;": "-", "&middot;": "·", "&copy;": "(C)",
            "&times;": "x", "&divide;": "÷", "&le;": "<=",
            "&ge;": ">=", "&theta;": "θ", "&pi;": "π",
            "&alpha;": "α", "&beta;": "β", "&gamma;": "γ",
        }
        for entity, char in entities.items():
            text = text.replace(entity, char)
        # 数字形式的实体
        text = re.sub(r'&#(\d+);', lambda m: chr(int(m.group(1))), text)
        # 合并多余空白
        text = re.sub(r'[\t ]+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()

    async def _search_with_firecrawl(self, query: str, person_name: str) -> list[SearchResult]:
        """
        用 Firecrawl Search API 做开放域网页搜索（Wikipedia 失败时的兜底）。
        返回与人物相关的网页结果，来自新闻、企业官网、社交资料页、活动报道等。

        Firecrawl Search 返回格式：
        - title: 结果标题
        - url: 结果链接
        - description: 结果摘要
        """
        if not self.firecrawl_key or self.firecrawl_key == "fc-your-key-here":
            return []

        now = datetime.now().isoformat()

        try:
            payload = {
                "query": query,
                "pageOptions": {"onlyMainContent": False},
            }
            resp = httpx.AsyncClient(timeout=30).post(
                "https://api.firecrawl.dev/v0/search",
                headers={
                    "Authorization": f"Bearer {self.firecrawl_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp = await resp

            if resp.status_code == 200:
                data = resp.json()
                items = data.get("data", []) or []
                print(f"  [Firecrawl Search] 获得 {len(items)} 个结果")

                results = []
                for item in items[:10]:  # 最多取10个
                    title = item.get("title", "") or ""
                    url = item.get("url", "") or ""
                    description = item.get("description", "") or ""

                    if not url or not title:
                        continue

                    results.append(SearchResult(
                        source_url=url,
                        source_title=title,
                        content_snippet=description[:500],
                        retrieved_at=now,
                    ))

                return results
            elif resp.status_code == 402:
                print(f"  [Firecrawl Search] 额度不足（下次搜索将跳过）")
            elif resp.status_code == 429:
                print(f"  [Firecrawl Search] 限流（下次搜索将跳过）")
            else:
                print(f"  [Firecrawl Search] HTTP {resp.status_code}: {resp.text[:200]}")

        except httpx.ReadTimeout:
            print(f"  [Firecrawl Search] 超时")
        except Exception as e:
            print(f"  [Firecrawl Search] 异常: {type(e).__name__}: {e}")

        return []

    async def _fetch_with_firecrawl(self, url: str) -> tuple[bool, str]:
        """用 Firecrawl REST API 抓取页面"""
        if not self.firecrawl_key or self.firecrawl_key == "fc-your-key-here":
            return False, ""

        # Wikipedia 指定正文节点，过滤掉模板/导航栏
        page_options = {}
        if "wikipedia.org" in url:
            page_options = {
                "pageOptions": {
                    "onlyMainContent": True  # 只抓主内容区域，绕过 Wikipedia 模板
                }
            }

        payload = {"url": url, "formats": ["markdown"], **page_options}

        try:
            resp = await httpx.AsyncClient(timeout=60, trust_env=False).post(
                "https://api.firecrawl.dev/v0/scrape",
                headers={
                    "Authorization": f"Bearer {self.firecrawl_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

            if resp.status_code == 200:
                data = resp.json()
                if data.get("success"):
                    content = data.get("data", {}).get("markdown", "")
                    # 检查是否真的拿到了内容（百度会返回假内容）
                    if content and len(content) > 200 and "百度" not in content[:200]:
                        # Firecrawl 作为 fallback，主要用于非 Wikipedia 站点的正文抓取
                        # Wikipedia 正文已由 REST API 提供，这里只做简单截断
                        return True, content
                    # 检查是否是百度搜索页（百度会把 Firecrawl 重定向）
                    if "baidu.com" in url and ("网页" in content[:500] or "百度" in content[:200]):
                        print(f"    ↳ Firecrawl 返回百度假页面，重试...")
                        return False, ""
            elif resp.status_code == 402:
                print(f"    ↳ Firecrawl 额度不足")
            elif resp.status_code == 429:
                print(f"    ↳ Firecrawl 限流，稍后重试")
                await asyncio.sleep(2)
            else:
                print(f"    ↳ Firecrawl {resp.status_code}: {resp.text[:100]}")

        except Exception as e:
            print(f"    ↳ Firecrawl 异常: {e}")

        return False, ""

    async def close(self):
        """关闭浏览器"""
        pass  # 浏览器由 asyncio 统一清理，这里不做额外操作

    def check_saturation(self, results: list, new_results: list) -> bool:
        """检查信息饱和度"""
        if not results or not new_results:
            return False
        existing = " ".join([r.content_snippet.lower() for r in results if r.content_snippet])
        overlap = sum(
            1 for r in new_results
            if r.content_snippet and any(
                w in existing for w in r.content_snippet.lower().split()[:10] if len(w) > 4
            )
        )
        return (overlap / max(len(new_results), 1)) >= self.saturation_threshold

    def get_best_queries(self) -> list[str]:
        """返回历史中表现最好的搜索词"""
        return [q for q, count in self.query_history.items() if count >= 2]

    def _extract_name_from_url(self, url: str) -> Optional[str]:
        """
        从 Wikipedia URL 中提取页面标题（即人物名称）。
        例如：https://en.wikipedia.org/wiki/Jay_Chou → "Jay Chou"
        """
        if "/wiki/" not in url:
            return None
        try:
            title = url.split("/wiki/")[-1]
            # URL decode
            from urllib.parse import unquote
            title = unquote(title)
            # 去掉括号后缀，如 "Jay_Chou_(singer)" → "Jay Chou"
            import re
            title = re.sub(r"\s*\(.*?\)\s*$", "", title)
            title = title.replace("_", " ").strip()
            return title if title else None
        except Exception:
            return None

    def _content_contains_name(self, content: str, name: str) -> bool:
        """
        检查 content（前1000字）中是否包含 name 或其变体。
        对中文人名和英文人名都适用。
        """
        if not name or not content:
            return False
        check_range = content[:1000]
        # 直接匹配
        if name in check_range:
            return True
        # 英文名：去掉空格/下划线变体
        normalized = name.replace(" ", "").replace("_", "")
        if normalized in check_range.replace(" ", "").replace("_", ""):
            return True
        # 中文名：常见替换（· → 空格 → 无）
        for variant in [name, name.replace("·", ""), name.replace("·", " ")]:
            if variant in check_range:
                return True
        return False

