import sys
# Windows 事件循环策略修复
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
import uuid
import asyncio
from typing import Optional

from models import ResearchRequest, ResearchResponse, ResearchReport, TaskStatus
from research_engine import DeepResearchEngine


# 存储研究任务状态
research_tasks: dict[str, ResearchReport] = {}
task_results: dict[str, ResearchReport] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动
    print("Deep Research API 启动")
    yield
    # 关闭
    print("Deep Research API 关闭")


app = FastAPI(
    title="Deep Research API",
    description="人物画像联网搜索 Deep Research 系统",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root():
    return {
        "service": "Deep Research API",
        "version": "1.0.0",
        "endpoints": {
            "research": "POST /research - 启动研究任务",
            "status": "GET /research/{task_id} - 查询任务状态",
            "stream": "GET /research/{task_id}/stream - 流式获取报告",
            "health": "GET /health - 健康检查",
        },
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/research", response_model=ResearchResponse)
async def create_research(request: ResearchRequest):
    """
    创建一个新的 Deep Research 任务
    """
    task_id = str(uuid.uuid4())

    # 初始化任务状态
    report = ResearchReport(
        topic=f"{request.query}人物画像",
        query=request.query,
        sub_tasks=[],
        status=TaskStatus.PENDING,
    )
    research_tasks[task_id] = report

    # 后台执行研究
    asyncio.create_task(_run_research(task_id, request))

    return ResearchResponse(
        task_id=task_id,
        status="pending",
        progress=0.0,
        message=f"研究任务已创建: {request.query}",
    )


async def _run_research(task_id: str, request: ResearchRequest):
    """后台运行研究任务"""
    engine = DeepResearchEngine(
        enable_debate=request.enable_debate, depth_mode=request.depth_mode
    )

    try:
        report = await engine.research(request.query)
        task_results[task_id] = report
        research_tasks[task_id] = report
    except Exception as e:
        report = ResearchReport(
            topic=f"{request.query}人物画像",
            query=request.query,
            status=TaskStatus.FAILED,
            error_message=str(e),
        )
        task_results[task_id] = report
        research_tasks[task_id] = report


@app.get("/research/{task_id}", response_model=ResearchResponse)
async def get_research_status(task_id: str):
    """
    查询研究任务状态和结果
    """
    if task_id not in research_tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    report = research_tasks[task_id]

    # 计算进度
    progress = 0.0
    if report.status == TaskStatus.COMPLETED:
        progress = 1.0
    elif report.status == TaskStatus.IN_PROGRESS:
        completed_tasks = sum(
            1 for t in report.sub_tasks if t.status == TaskStatus.COMPLETED
        )
        progress = completed_tasks / max(len(report.sub_tasks), 1) * 0.8

    return ResearchResponse(
        task_id=task_id,
        status=report.status.value,
        progress=progress,
        message=f"任务{report.status.value}",
        report=report,
    )


@app.get("/research/{task_id}/stream")
async def stream_research(task_id: str):
    """
    流式获取研究报告（Server-Sent Events）
    """
    if task_id not in research_tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    report = research_tasks[task_id]

    async def event_generator():
        if report.status == TaskStatus.PENDING:
            yield f"data: {ResearchResponse(task_id=task_id, status='pending', message='任务等待中').model_dump_json()}\n\n"

        elif report.status == TaskStatus.IN_PROGRESS:
            for i, subtask in enumerate(report.sub_tasks):
                yield f"data: {ResearchResponse(task_id=task_id, status='in_progress', progress=i/len(report.sub_tasks), message=f'完成子任务: {subtask.description[:30]}').model_dump_json()}\n\n"
                await asyncio.sleep(0.5)

        elif report.status == TaskStatus.COMPLETED and report.final_report:
            # 流式输出报告
            yield f"data: {ResearchResponse(task_id=task_id, status='completed', progress=1.0, message='报告生成完成').model_dump_json()}\n\n"

            # 逐段发送报告内容
            chunk_size = 1024
            for i in range(0, len(report.final_report), chunk_size):
                chunk = report.final_report[i:i+chunk_size]
                import json
                yield f"data: {json.dumps({'type': 'content', 'chunk': chunk})}\n\n"
                await asyncio.sleep(0.01)

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        elif report.status == TaskStatus.FAILED:
            yield f"data: {ResearchResponse(task_id=task_id, status='failed', message=report.error_message or '任务失败').model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/research/{task_id}")
async def cancel_research(task_id: str):
    """取消研究任务"""
    if task_id not in research_tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    report = research_tasks[task_id]
    report.status = TaskStatus.SKIPPED

    return {"message": "任务已取消", "task_id": task_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
