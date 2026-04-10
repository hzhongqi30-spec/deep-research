"""
检索引擎 - 基于 SearXNG + Firecrawl 本地部署
架构：SearXNG (URL发现) → Firecrawl (内容抓取)
"""
import asyncio
import hashlib
import httpx
import re
from datetime import datetime
from typing import Optional
from urllib.parse import quote, urlparse
from config import settings
from models import FactCard, SearchResult


# 域名质量评分（>= 5 才算优质；开放域发现时临时放宽到 >= 3）
DOMAIN_SCORE = {
    # 权威百科
    "en.wikipedia.org": 10,
    "zh.wikipedia.org": 10,
    "wikidata.org": 9,
    "baike.baidu.com": 8,
    "baike.eastday.com": 7,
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
    "qq.com": 5,
    "ifeng.com": 5,
    "yy.com": 4,
    "tophant.com": 7,
    "tiwiki.com": 6,
    "askci.com": 6,
    "csdn.net": 5,
    "zhihu.com": 2,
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
        self.firecrawl_base_url = settings.FIRECRAWL_BASE_URL
        self.searxng_base_url = settings.SEARXNG_BASE_URL
        self.proxy = settings.GLOBAL_PROXY
        self.query_history: dict[str, int] = {}

    def _should_bypass_proxy(self, url: str) -> bool:
        """本地服务请求不走系统代理，避免 localhost / VPN 干扰。"""
        try:
            host = (urlparse(url).hostname or "").lower()
        except Exception:
            return False

        local_hosts = {
            "localhost",
            "127.0.0.1",
            "0.0.0.0",
            "host.docker.internal",
            "firecrawl",
            "playwright-service",
            "redis",
            "rabbitmq",
            "nuq-postgres",
            "searxng",
        }
        if host in local_hosts:
            return True

        if host.startswith("192.168.") or host.startswith("10.") or host.startswith("172."):
            return True

        return False

    def _build_client(
        self,
        timeout: int | float,
        *,
        headers: Optional[dict] = None,
        target_url: Optional[str] = None,
    ) -> httpx.AsyncClient:
        """
        统一创建 HTTP 客户端。
        - 本地 Firecrawl / SearXNG：禁用 env proxy，也不走 GLOBAL_PROXY
        - 外部站点：仅使用 config.GLOBAL_PROXY，不继承 shell 代理环境
        """
        bypass_proxy = bool(target_url and self._should_bypass_proxy(target_url))
        proxy = None if bypass_proxy else self.proxy
        return httpx.AsyncClient(
            timeout=timeout,
            headers=headers,
            trust_env=False,
            proxy=proxy,
        )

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

    async def search(
        self,
        query: str,
        num_results: int = 8,
        *,
        target_name: Optional[str] = None,
        context_terms: Optional[list[str]] = None,
    ) -> list[SearchResult]:
        """
        URL 发现策略（多源扩展）：
        1. SearXNG 搜索（优先）
        2. SearXNG 子话题扩展
        """
        results = []

        # 策略1: SearXNG 搜索（优先）
        print(f"  [URL发现] 启用 SearXNG 搜索...")
        searxng_results = await self._search_with_searxng(query, query.split()[0] if query.split() else query)
        results.extend(searxng_results)

        # SearXNG 不可用时，回退到 Wikipedia API，至少保证主条目发现能力
        if not results:
            print(f"  [URL发现] SearXNG 无结果，回退到 Wikipedia API...")
            wiki_results = await self._search_wikipedia_api(query, num_results)
            results.extend(wiki_results)

        # 记录已发现的 URL
        seen_urls = {r.source_url for r in results}

        if searxng_results:
            # 策略2: SearXNG 子话题扩展
            subtopic_results = await self._search_searxng_subtopics(query, num_results)
            for r in subtopic_results:
                if r.source_url not in seen_urls:
                    results.append(r)
                    seen_urls.add(r.source_url)
        else:
            # SearXNG 不可达时，用 Wikipedia 子话题 / 主词条 URL 做保底发现
            direct_results = await self._build_direct_subtopic_urls(query, seen_urls)
            for r in direct_results:
                if r.source_url not in seen_urls:
                    results.append(r)
                    seen_urls.add(r.source_url)

            wiki_fallback = await self._build_wikipedia_urls(query)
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

        # 过滤：只保留域名分数 >= 5 的结果
        filtered = [r for r in unique_results if self._get_domain_score(r.source_url) >= 5]

        # 进一步过滤：结果必须在 snippet/title 中包含人名或其变体
        person_name = target_name or (query.split()[-1] if query.split() else query)
        relevant, rejected = [], []
        for r in filtered:
            if self._is_person_search_hit(r, person_name, context_terms or []):
                relevant.append(r)
            else:
                rejected.append(r)

        if rejected:
            print(f"  [噪声过滤] 剔除 {len(rejected)} 个无关结果（如 {rejected[0].source_title[:20]}...）")

        source_label = "SearXNG" if searxng_results else "Wikipedia 回退"
        print(f"  [URL发现] {source_label} 策略找到 {len(relevant)} 个相关 URL")

        # ==================== 第二轨：开放域兜底 ====================
        # 当主策略无结果时，用 Firecrawl 做开放域发现
        if not relevant:
            print(f"  [开放域] 主策略无结果，启用 Firecrawl Search...")
            firecrawl_results = await self._search_with_firecrawl(query, person_name)
            if firecrawl_results:
                relevant = firecrawl_results
            else:
                print(f"  [开放域] Firecrawl Search 也无结果")

        print(f"  [URL发现] 共 {len(relevant)} 个相关 URL")
        for r in relevant[:5]:
            print(f"    · {r.source_title[:40]} [{self._get_domain_name(r.source_url)}]")

        return relevant

    async def _search_wikipedia_api(self, query: str, num_results: int) -> list[SearchResult]:
        """
        用 Wikipedia MediaWiki Search API 做 URL 发现。
        当本地 SearXNG 不可达时，至少保证能拿到人物主条目。
        """
        results = []
        now = datetime.now().isoformat()

        headers = {
            "User-Agent": "DeepResearch/1.0 (https://github.com/deep-research; contact@example.com)",
            "Accept": "application/json",
        }
        person_name = query.split()[0] if query.split() else query
        search_terms = []
        if query.strip():
            search_terms.append(query.strip())
        if person_name and person_name not in search_terms:
            search_terms.append(person_name)

        seen_urls = set()
        for term in search_terms:
            for lang, api_base, domain, label in [
                ("zh", "https://zh.wikipedia.org/w/api.php", "zh.wikipedia.org", "维基百科"),
                ("en", "https://en.wikipedia.org/w/api.php", "en.wikipedia.org", "Wikipedia (EN)"),
            ]:
                try:
                    async with self._build_client(15, headers=headers, target_url=api_base) as client:
                        resp = await client.get(
                            api_base,
                            params={
                                "action": "query",
                                "list": "search",
                                "srsearch": term,
                                "format": "json",
                                "srlimit": min(num_results, 5),
                                "origin": "*",
                            },
                        )
                    if resp.status_code != 200:
                        continue

                    hits = resp.json().get("query", {}).get("search", []) or []
                    for hit in hits:
                        title = hit.get("title", "") or ""
                        if not title:
                            continue
                        url = f"https://{domain}/wiki/{quote(title, safe='')}"
                        if url in seen_urls:
                            continue
                        snippet = re.sub(r"<[^>]+>", "", hit.get("snippet", ""))[:200]
                        results.append(SearchResult(
                            source_url=url,
                            source_title=f"{title} - {label}",
                            content_snippet=snippet,
                            retrieved_at=now,
                        ))
                        seen_urls.add(url)
                except Exception as e:
                    print(f"  [Wikipedia API] {lang} 搜索失败: {type(e).__name__}: {e}")
                    continue

        if results:
            print(f"  [Wikipedia API] 搜索'{query}'得到 {len(results)} 个结果")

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
                async with self._build_client(10, headers=headers, target_url=url) as client:
                    resp = await client.get(url)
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

    async def _search_searxng_subtopics(self, query: str, num_results: int) -> list[SearchResult]:
        """
        用 SearXNG 做子话题扩展搜索。
        使用主搜索相同的 SearXNG API，但搜索更具体的子话题关键词。
        """
        results = []
        now = datetime.now().isoformat()

        # 提取人名和可能的关键词
        parts = query.split(maxsplit=1)
        person = parts[0] if parts else query
        keyword_part = parts[1].strip() if len(parts) > 1 else ""

        if not keyword_part:
            return results

        # 提取有意义的关键词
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
        topic_words = topic_words[:4]

        # 生成搜索词：人名 + 每个 topic 词
        search_terms = []
        for word in topic_words:
            term = f"{person} {word}"
            if len(term) <= 40:
                search_terms.append(term)

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json",
        }

        seen_urls = set()

        for term in search_terms[:6]:
            try:
                async with self._build_client(
                    15, headers=headers, target_url=f"{self.searxng_base_url}/search"
                ) as client:
                    resp = await client.get(
                        f"{self.searxng_base_url}/search",
                        params={"q": term, "format": "json", "num": 5},
                    )
                if resp.status_code != 200:
                    continue
                data = resp.json()
                items = data.get("results", []) or []
                for item in items[:3]:
                    url = item.get("url", "")
                    title = item.get("title", "")
                    content = item.get("content", "") or ""
                    if url and title and url not in seen_urls:
                        # 跳过主文章
                        if title.startswith(person) or person in title:
                            continue
                        seen_urls.add(url)
                        results.append(SearchResult(
                            source_url=url,
                            source_title=title,
                            content_snippet=content[:200] if content else "",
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
                async with self._build_client(
                    10,
                    headers={
                        "User-Agent": "DeepResearch/1.0 (https://github.com/deep-research; contact@example.com)",
                        "Accept": "application/json",
                    },
                    target_url=url,
                ) as client:
                    resp = await client.get(url)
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
        self,
        search_result: SearchResult,
        person_name: Optional[str] = None,
        context_terms: Optional[list[str]] = None,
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
            title_name = self._extract_name_from_url(search_result.source_url)
            if person_name and title_name and not self._is_same_person(person_name, title_name):
                print(f"    ↳ 内容验证失败：页面人物 '{title_name}' 与目标 '{person_name}' 不一致")
                search_result.content_full = ""
                search_result.word_count = 0
                search_result.is_verified = False
                return search_result

            success, content = await self._fetch_wikipedia_rest_api(search_result.source_url)
            if success and content:
                # 内容验证：检查 Wikipedia title 对应的人名是否出现在正文中
                # 如果连 title 的人都对不上，说明是无关页面
                if title_name and not self._content_contains_name(content, title_name):
                    print(f"    ↳ 内容验证失败：'{title_name}' 未出现在正文中（可能是错误页面）")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                if person_name and not self._matches_target_person(content, person_name):
                    print(f"    ↳ 内容验证失败：正文未体现目标人物 '{person_name}'")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                if context_terms and not self._matches_any_context(content, search_result, context_terms):
                    print(f"    ↳ 内容验证失败：正文未体现限定上下文 {context_terms}")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                search_result.content_full = content[:15000]
                search_result.word_count = len(content)
                search_result.is_verified = True
                search_result.content_hash = self._build_content_hash(content)
                search_result.extracted_facts = self._extract_structured_facts(
                    search_result,
                    content,
                    person_name,
                    context_terms or [],
                )
                print(f"    ↳ Wikipedia API 成功({len(content)}字)")
                return search_result
            # REST API 失败，fallback 到 Firecrawl
            print(f"    ↳ Wikipedia API 失败，尝试 Firecrawl...")
            success2, content2 = await self._fetch_with_firecrawl(search_result.source_url)
            if success2 and content2:
                if person_name and not self._matches_target_person(content2, person_name):
                    print(f"    ↳ 内容验证失败：Wikipedia fallback 未匹配目标人物 '{person_name}'")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                if context_terms and not self._matches_any_context(content2, search_result, context_terms):
                    print(f"    ↳ 内容验证失败：Wikipedia fallback 未体现限定上下文 {context_terms}")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                search_result.content_full = content2[:10000]
                search_result.word_count = len(content2)
                search_result.is_verified = True
                search_result.content_hash = self._build_content_hash(content2)
                search_result.extracted_facts = self._extract_structured_facts(
                    search_result,
                    content2,
                    person_name,
                    context_terms or [],
                )
                print(f"    ↳ Firecrawl fallback 成功({len(content2)}字)")
                return search_result
        else:
            # 非 Wikipedia：Firecrawl（新闻/企业官网/社交资料页等）
            success, content = await self._fetch_with_firecrawl(search_result.source_url)
            if success and content:
                # 内容验证：开放域来源即使标题/描述含人名，正文也可能不相关
                # 不同站点的导语、转载头、栏目导航长度差异较大，综合标题/摘要/正文判断相关性
                if person_name and not self._is_relevant_person_page(search_result, content, person_name):
                    print(f"    ↳ 内容验证失败：'{person_name}' 未出现在有效内容中")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                if context_terms and not self._matches_any_context(content, search_result, context_terms):
                    print(f"    ↳ 内容验证失败：正文未体现限定上下文 {context_terms}")
                    search_result.content_full = ""
                    search_result.word_count = 0
                    search_result.is_verified = False
                    return search_result
                search_result.content_full = content[:10000]
                search_result.word_count = len(content)
                search_result.is_verified = True
                search_result.content_hash = self._build_content_hash(content)
                search_result.extracted_facts = self._extract_structured_facts(
                    search_result,
                    content,
                    person_name,
                    context_terms or [],
                )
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
                async with self._build_client(30, target_url=api_url) as client:
                    resp = await client.get(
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

    async def _search_with_searxng(self, query: str, person_name: str) -> list[SearchResult]:
        """
        用 SearXNG 做开放域网页搜索。
        返回格式：results[{title, url, content}]
        """
        if not self.searxng_base_url:
            return []

        now = datetime.now().isoformat()

        try:
            # 添加必要的 headers 绕过 bot detection
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "application/json",
                "Accept-Language": "en-US,en;q=0.9",
            }
            async with self._build_client(
                30, headers=headers, target_url=f"{self.searxng_base_url}/search"
            ) as client:
                resp = await client.get(
                    f"{self.searxng_base_url}/search",
                    params={
                        "q": query,
                        "format": "json",
                        "num": 10
                    },
                )

            if resp.status_code == 200:
                data = resp.json()
                items = data.get("results", []) or []
                print(f"  [SearXNG Search] 获得 {len(items)} 个结果")

                results = []
                for item in items[:10]:
                    title = item.get("title", "") or ""
                    url = item.get("url", "") or ""
                    content = item.get("content", "") or ""

                    if not url or not title:
                        continue

                    results.append(SearchResult(
                        source_url=url,
                        source_title=title,
                        content_snippet=content[:500] if content else "",
                        retrieved_at=now,
                    ))

                return results
            else:
                print(f"  [SearXNG Search] HTTP {resp.status_code}: {resp.text[:200]}")

        except httpx.ReadTimeout:
            print(f"  [SearXNG Search] 超时")
        except Exception as e:
            print(f"  [SearXNG Search] 异常: {type(e).__name__}: {e}")

        return []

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
            async with self._build_client(
                30, target_url=f"{self.firecrawl_base_url}/v0/search"
            ) as client:
                resp = await client.post(
                    f"{self.firecrawl_base_url}/v0/search",
                    headers={
                        "Authorization": f"Bearer {self.firecrawl_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )

            if resp.status_code == 200:
                data = resp.json()
                items = data.get("data", []) or []
                print(f"  [Firecrawl Search] 获得 {len(items)} 个结果")

                results = []
                for item in items[:10]:  # 最多取10个
                    if not isinstance(item, dict):
                        continue

                    url = (
                        item.get("url")
                        or item.get("link")
                        or item.get("sourceURL")
                        or ""
                    )
                    title = (
                        item.get("title")
                        or item.get("name")
                        or item.get("metadata", {}).get("title", "")
                        or (self._get_domain_name(url) if url else "")
                    )
                    description = (
                        item.get("description")
                        or item.get("snippet")
                        or item.get("content")
                        or item.get("markdown")
                        or ""
                    )

                    if not url:
                        continue

                    results.append(SearchResult(
                        source_url=url,
                        source_title=title,
                        content_snippet=description[:500],
                        retrieved_at=now,
                    ))

                if items and not results:
                    print("  [Firecrawl Search] 返回了数据，但未解析出有效 url")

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

        for attempt in range(1, 3):
            try:
                async with self._build_client(
                    60, target_url=f"{self.firecrawl_base_url}/v0/scrape"
                ) as client:
                    resp = await client.post(
                        f"{self.firecrawl_base_url}/v0/scrape",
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
                            return True, content
                        # 检查是否是百度搜索页（百度会把 Firecrawl 重定向）
                        if "baidu.com" in url and ("网页" in content[:500] or "百度" in content[:200]):
                            print(f"    ↳ Firecrawl 返回百度假页面，重试...")
                            return False, ""

                elif resp.status_code == 402:
                    print(f"    ↳ Firecrawl 额度不足")
                    break
                elif resp.status_code == 429:
                    print(f"    ↳ Firecrawl 限流，稍后重试")
                    await asyncio.sleep(2)
                else:
                    error_text = resp.text[:200]
                    print(f"    ↳ Firecrawl {resp.status_code}: {error_text}")
                    # Firecrawl 偶发 document_antibot，短暂等待后重试一次
                    if "document_antibot" in error_text and attempt < 2:
                        await asyncio.sleep(2)
                        continue
                    break

            except Exception as e:
                print(f"    ↳ Firecrawl 异常: {e}")
                if attempt < 2:
                    await asyncio.sleep(2)
                    continue
                break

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

    def _normalize_text(self, text: str) -> str:
        return (text or "").replace("_", " ").replace("\n", " ").strip().lower()

    def _matches_target_person(self, text: str, person_name: str) -> bool:
        normalized = self._normalize_text(text)
        compact = normalized.replace(" ", "")
        for variant in self._build_name_variants(person_name):
            if variant in normalized:
                return True
            compact_variant = variant.replace(" ", "")
            if compact_variant and compact_variant in compact:
                return True
        return False

    def _is_same_person(self, expected: str, actual: str) -> bool:
        expected_variants = self._build_name_variants(expected)
        actual_variants = self._build_name_variants(actual)
        return bool(expected_variants & actual_variants)

    def _is_encyclopedia_result(self, result: SearchResult) -> bool:
        domain = self._get_domain_name(result.source_url)
        return any(
            key in domain for key in ("wikipedia.org", "baike.baidu.com", "wiki.y.qq.com")
        )

    def _is_person_search_hit(
        self, result: SearchResult, person_name: str, context_terms: list[str]
    ) -> bool:
        """
        搜索阶段的人物相关性判定。
        百科类结果要求标题或 URL 直接命中目标人物，避免 snippet 带出错人页面。
        """
        title = result.source_title or ""
        snippet = result.content_snippet or ""
        url = result.source_url or ""

        if self._is_encyclopedia_result(result):
            title_name = self._extract_name_from_url(url) if "wikipedia.org" in url else title
            return self._matches_target_person(title_name, person_name) or self._matches_target_person(title, person_name)

        person_hit = (
            self._matches_target_person(title, person_name)
            or self._matches_target_person(snippet, person_name)
            or self._matches_target_person(url, person_name)
        )
        if not person_hit:
            return False

        if not context_terms:
            return True

        context_hit = any(
            self._matches_target_person(title, term)
            or self._matches_target_person(snippet, term)
            or self._matches_target_person(url, term)
            for term in context_terms
        )
        return context_hit

    def _is_relevant_person_page(
        self, search_result: SearchResult, content: str, person_name: str
    ) -> bool:
        """综合标题、摘要和正文片段判断页面是否与目标人物相关。"""
        haystacks = [
            search_result.source_title or "",
            search_result.content_snippet or "",
            content[:2500],
        ]

        normalized_haystacks = [
            text.replace("_", " ").replace("\n", " ")
            for text in haystacks
            if text
        ]
        return any(self._matches_target_person(text, person_name) for text in normalized_haystacks)

    def _matches_any_context(
        self, content: str, search_result: SearchResult, context_terms: list[str]
    ) -> bool:
        haystacks = [
            search_result.source_title or "",
            search_result.content_snippet or "",
            content[:2500],
            search_result.source_url or "",
        ]
        return any(
            self._matches_target_person(text, term)
            for term in context_terms
            for text in haystacks
        )

    def _build_content_hash(self, content: str) -> str:
        normalized = re.sub(r"\s+", " ", (content or "")).strip()
        return hashlib.sha1(normalized[:4000].encode("utf-8", errors="ignore")).hexdigest()

    def _extract_structured_facts(
        self,
        search_result: SearchResult,
        content: str,
        person_name: Optional[str],
        context_terms: list[str],
    ) -> list[FactCard]:
        text = (content or "").strip()
        if not text:
            return []

        title = search_result.source_title or ""
        combined = f"{title}\n{text[:8000]}"
        sentences = [
            s.strip()
            for s in re.split(r"[。\n；!？]", combined)
            if s and len(s.strip()) >= 8
        ]

        facts: list[FactCard] = []
        seen = set()

        def add_fact(field: str, value: str, evidence: str, confidence: float = 0.6):
            value = re.sub(r"\s+", " ", (value or "")).strip(" ：:;，,")
            evidence = re.sub(r"\s+", " ", (evidence or "")).strip()
            if not value or len(value) < 2:
                return
            signature = (field, value)
            if signature in seen:
                return
            seen.add(signature)
            facts.append(
                FactCard(
                    field=field,
                    value=value[:120],
                    evidence=evidence[:200],
                    source_title=search_result.source_title,
                    source_url=search_result.source_url,
                    confidence=confidence,
                )
            )

        if person_name:
            add_fact("人物", person_name, title or text[:120], 1.0)

        for term in context_terms[:3]:
            if term and (term in combined):
                add_fact("所属机构", term, title or term, 0.9)

        role_patterns = [
            r"(?:现任|曾任|任)\s*([^，。；]{2,30}(?:校长|院长|书记|副校长|副院长|主任医师|教授|主任|董事长|总经理|专家))",
            r"([^，。；]{2,30}(?:校长|院长|书记|副校长|副院长|主任医师|教授|主任|董事长|总经理|专家))",
        ]
        time_patterns = [
            r"((?:19|20)\d{2}年(?:\d{1,2}月)?(?:至今|起|以来))",
            r"((?:19|20)\d{2}年(?:\d{1,2}月)?至(?:19|20)\d{2}年(?:\d{1,2}月)?)",
        ]

        field_keyword_rules = {
            "分管工作": lambda s: any(keyword in s for keyword in ["分管", "负责", "主持工作", "全面工作", "协助", "联系"]),
            "代表论文": lambda s: ("论文" in s) or ("发表于" in s) or ("发表" in s and "论文" in s),
            "主持课题": lambda s: "主持" in s and any(keyword in s for keyword in ["课题", "项目", "基金"]),
            "著作教材": lambda s: any(keyword in s for keyword in ["著作", "教材", "专著", "出版"]),
            "公开活动": lambda s: any(keyword in s for keyword in ["出席", "参加", "调研", "考察", "会议", "论坛", "活动"]),
            "讲话内容": lambda s: any(keyword in s for keyword in ["讲话", "指出", "强调", "表示", "致辞", "发言"]),
        }

        carry_context = 0
        for sentence in sentences[:120]:
            sentence_has_context = (
                (person_name and person_name in sentence)
                or any(term in sentence for term in context_terms)
            )
            if sentence_has_context:
                carry_context = 2
            elif carry_context > 0:
                carry_context -= 1
            else:
                continue

            for pattern in role_patterns:
                match = re.search(pattern, sentence)
                if match:
                    add_fact("职务", match.group(1), sentence, 0.85)
                    break

            for pattern in time_patterns:
                for match in re.finditer(pattern, sentence):
                    add_fact("任职时间", match.group(1), sentence, 0.75)

            for field, matcher in field_keyword_rules.items():
                if matcher(sentence):
                    add_fact(field, sentence, sentence, 0.65)

        return facts[:18]
