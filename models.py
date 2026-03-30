from pydantic import BaseModel, Field
from typing import Optional, Literal
from enum import Enum


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class SubTask(BaseModel):
    id: int
    description: str
    status: TaskStatus = TaskStatus.PENDING
    search_results: list["SearchResult"] = Field(default_factory=list)
    summary: Optional[str] = None
    score_sufficiency: float = 0.0
    score_consistency: float = 0.0
    score_relevance: float = 0.0
    reflection_notes: Optional[str] = None
    missing_aspects: list[str] = Field(default_factory=list)  # 反思诊断：缺失的方面
    suggested_search_focus: Optional[str] = None  # 反思建议：下一步搜索重点
    depth_level: int = 0  # 0=广度搜索, 1+=深度下钻
    # 搜索历史（用于去重）
    searched_queries: list[str] = Field(default_factory=list)
    searched_urls: list[str] = Field(default_factory=list)  # URL级去重


class SearchResult(BaseModel):
    source_url: str
    source_title: str
    content_snippet: str
    content_full: Optional[str] = None
    retrieved_at: str
    word_count: int = 0
    is_verified: bool = False


class ResearchReport(BaseModel):
    topic: str
    query: str
    sub_tasks: list[SubTask]
    final_outline: Optional[str] = None
    final_report: Optional[str] = None
    sources: list[str] = Field(default_factory=list)
    total_searches: int = 0
    status: TaskStatus = TaskStatus.PENDING
    error_message: Optional[str] = None


class ResearchRequest(BaseModel):
    query: str = Field(..., description="要研究的人物或主题")
    enable_debate: bool = Field(default=True, description="是否启用多专家博弈")
    depth_mode: Literal["fast", "standard", "deep"] = Field(default="standard")


class ResearchResponse(BaseModel):
    task_id: str
    status: str
    progress: float = 0.0
    message: str
    report: Optional[ResearchReport] = None
