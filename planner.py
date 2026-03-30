from llm import llm
from models import SubTask, TaskStatus


PLANNER_SYSTEM_PROMPT = """你是一个专业的Deep Research任务规划专家。你的职责是将复杂的研究任务拆解为结构化的子任务。

## 核心原则
1. 每个子任务应该是具体、可执行、有逻辑递进关系的
2. 子任务数量控制在3-7个为宜
3. 考虑任务的依赖关系和执行顺序
4. 对于人物画像类任务，必须包含：基本信息、职业生涯、重大事件、公众形象/评价等维度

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

    async def plan(self, query: str) -> list[SubTask]:
        """
        将用户的查询拆解为具体的子任务
        """
        prompt = f"""请为以下研究任务制定执行计划：

研究主题：{query}

请分析这个任务并拆解为3-7个有逻辑递进关系的子任务。每个子任务应该：
- 描述清晰、可执行
- 有明确的搜索重点
- 符合研究任务的内在逻辑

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
                        status=TaskStatus.PENDING,
                        search_results=[],
                        depth_level=0,
                    )
                )
            return sub_tasks
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Fallback: 生成默认的子任务
            return self._fallback_plan(query)

    def _fallback_plan(self, query: str) -> list[SubTask]:
        """当LLM解析失败时使用的默认规划"""
        base_tasks = [
            SubTask(
                id=1,
                description=f"搜索并整理{query}的基本信息（出生、教育、背景）",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
            SubTask(
                id=2,
                description=f"搜索{query}的职业生涯和主要成就",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
            SubTask(
                id=3,
                description=f"搜索{query}的重大事件和关键转折点",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
            SubTask(
                id=4,
                description=f"搜索{query}的公众形象、社会评价和影响",
                status=TaskStatus.PENDING,
                search_results=[],
                depth_level=0,
            ),
        ]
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
