from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # MiniMax API Configuration
    MINIMAX_API_KEY: str = "sk-cp-qBpBRH7HeJhK88MYJdnscj3-1f0af4Gh-kiZTwf5KgqE_4X3dJRBkWOq_1zRXsp7pqAMtY6-w8kjIT10aHkdyp4PFOM9gfPW1Yu9dNUombsIMLSZUrXZo30"
    MINIMAX_BASE_URL: str = "https://api.minimax.chat/v1"
    MINIMAX_MODEL: str = "MiniMax-M2.7"

    # Firecrawl API Configuration
    FIRECRAWL_API_KEY: str = "fc-5db899fcb53741d8b52196a00a49f538"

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
