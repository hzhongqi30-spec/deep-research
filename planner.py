from llm import llm
from models import SubTask, TaskStatus


PLANNER_SYSTEM_PROMPT = """你是一个专业的Deep Research任务规划专家。你的职责是将复杂的研究任务拆解为结构化的子任务。

## 核心原则
1. 每个子任务应该是具体、可执行、有逻辑递进关系的
2. 子任务数量控制在3-7个为宜
3. 考虑任务的依赖关系和执行顺序
4. 优先规划“可验证、可搜索、可交叉印证”的任务，不要为了结构完整而加入难以获得证据的维度
5. 如果研究对象公开资料可能有限，应优先围绕基础身份、任职/经历、作品/成果、公开评价等可验证信息组织任务
6. 只有当任务本身明显适合时，才加入公众形象、社会影响等高抽象维度

## 输出格式
请严格按以下JSON格式输出，不要包含任何其他内容：
{
    "sub_tasks": [
        {
            "id": 1,
            "description": "子任务描述",
            "search_focus": "这个任务重点搜索什么"
        }
    ],
    "execution_order": "串行|并行",
    "reasoning": "规划理由简述"
}
"""


class AutonomousPlanner:
    """自主规划器 - 将宏大任务拆解为具体的子任务"""

    def __init__(self):
        self.llm = llm

    async def plan(
        self,
        query: str,
        target_name: str | None = None,
        context_terms: list[str] | None = None,
    ) -> list[SubTask]:
        """
        将用户的查询拆解为具体的子任务
        """
        context_text = "、".join(context_terms or [])
        prompt = f"""请为以下研究任务制定执行计划：

研究主题：{query}
核心研究对象：{target_name or query}
{f"限定上下文：{context_text}" if context_text else ""}

请分析这个任务并拆解为3-7个有逻辑递进关系的子任务。每个子任务应该：
- 描述清晰、可执行
- 有明确的搜索重点
- 符合研究任务的内在逻辑
- 优先搜索可以被公开网页直接验证的信息
- 如果资料可能稀少，避免强行加入“公众形象”“社会影响力”等难以支撑的维度

请以JSON格式输出计划。"""

        response = await self.llm.generate_with_retry(
            prompt=prompt,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            temperature=0.7,
            max_tokens=4096,
        )

        import json

        try:
            # 提取JSON
            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            if json_start != -1 and json_end > json_start:
                plan_data = json.loads(response[json_start:json_end])
            else:
                raise ValueError("No JSON found")

            sub_tasks = []
            for idx, task_data in enumerate(plan_data.get("sub_tasks", [])):
                sub_tasks.append(
                    SubTask(
                        id=task_data["id"],
                        description=task_data["description"],
                        search_focus=task_data.get("search_focus"),
                        status=TaskStatus.PENDING,
                        search_results=[],
                        depth_level=0,
                    )
                )
            return sub_tasks
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Fallback: 生成默认的子任务
            return self._fallback_plan(query, target_name=target_name, context_terms=context_terms)

    def _fallback_plan(
        self,
        query: str,
        target_name: str | None = None,
        context_terms: list[str] | None = None,
    ) -> list[SubTask]:
        """当LLM解析失败时使用的默认规划"""
        subject = target_name or query
        context_prefix = f"{' '.join(context_terms)} " if context_terms else ""
        scoped_subject = f"{context_prefix}{subject}".strip()
        base_tasks = [
            SubTask(
                id=1,
                description=f"确认{subject}的基础身份信息，包括姓名、任职身份、所属机构及公开可验证的基本轮廓",
                search_focus=f"{scoped_subject} 基本信息 任职单位 简介",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
            SubTask(
                id=2,
                description=f"梳理{subject}的教育背景、工作经历或发展轨迹，明确其主要经历与时间线",
                search_focus=f"{scoped_subject} 教育背景 履历 工作经历",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
            SubTask(
                id=3,
                description=f"整理{subject}的代表成果、项目、作品或公开贡献，提炼其核心价值",
                search_focus=f"{scoped_subject} 论文 项目 成果 作品",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
            SubTask(
                id=4,
                description=f"收集外界对{subject}的公开评价、媒体提及或权威介绍，评估现有资料中的影响力信息",
                search_focus=f"{scoped_subject} 新闻 介绍 评价 报道",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
        ]
        if context_terms:
            for task in base_tasks:
                task.description = f"结合{'、'.join(context_terms)}这一上下文，{task.description}"
        return base_tasks

    async def add_subtask(
        self, existing_tasks: list[SubTask], new_focus: str
    ) -> SubTask:
        """在执行过程中动态添加新的子任务"""
        new_id = max(t.id for t in existing_tasks) + 1
        new_task = SubTask(
            id=new_id,
            description=f"针对'{new_focus}'进行深入调查",
            status=TaskStatus.PENDING,
            search_results=[],
            depth_level=1,  # 深度下钻任务
        )
        return new_task
