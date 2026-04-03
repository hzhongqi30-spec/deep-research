from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # MiniMax API Configuration
    MINIMAX_API_KEY: str = "minimax-your-key-here"
    MINIMAX_BASE_URL: str = "https://api.minimax.chat/v1"
    MINIMAX_MODEL: str = "MiniMax-M2.7"

    # Firecrawl API Configuration
    FIRECRAWL_API_KEY: str = "fc-your-key-here"
    FIRECRAWL_BASE_URL: str = "http://localhost:3002"  # 本地部署地址

    # SearXNG Configuration
    SEARXNG_BASE_URL: str = "http://localhost:8080"  # 本地部署地址

    # Global Proxy for external sites only (Wikipedia, etc.).
    # Local services like Firecrawl / SearXNG should bypass this proxy.
    GLOBAL_PROXY: Optional[str] = None

    # Search Configuration
    MAX_SEARCH_PER_SUBTASK: int = 5  # 广度搜索次数
    MAX_DEEP_SEARCH_PER_SUBTASK: int = 3  # 深度下钻次数
    SATURATION_THRESHOLD: float = 0.90  # 信息饱和阈值
    BUDGET_MAX_TOTAL_SEARCHES: int = 30  # 总搜索次数上限（预算锚定）

    # Reflection Thresholds
    REFLECTION_SUFFICIENCY_THRESHOLD: float = 0.7
    REFLECTION_CONSISTENCY_THRESHOLD: float = 0.6
    REFLECTION_RELEVANCE_THRESHOLD: float = 0.75

    # Synthesis Configuration
    CHUNK_SIZE: int = 4000  # 每节生成的token预算

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
