#!/usr/bin/env python
"""
Deep Research CLI - 命令行方式运行人物画像研究
"""
import asyncio
import argparse
import json
import sys

# Windows 事件循环策略修复：切换为 SelectorEventLoop 避免 Proactor 的清理警告
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from research_engine import DeepResearchEngine


async def main():
    parser = argparse.ArgumentParser(description="Deep Research 人物画像搜索")
    parser.add_argument("query", type=str, help="要研究的人物名称")
    parser.add_argument(
        "--no-debate", action="store_true", help="禁用多专家博弈"
    )
    parser.add_argument(
        "--depth",
        type=str,
        choices=["fast", "standard", "deep"],
        default="standard",
        help="研究深度",
    )
    parser.add_argument(
        "--output", type=str, help="输出文件路径 (JSON格式)"
    )

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Deep Research 人物画像系统")
    print(f"{'='*60}")
    print(f"研究主题: {args.query}")
    print(f"深度模式: {args.depth}")
    print(f"多专家博弈: {'启用' if not args.no_debate else '禁用'}")
    print(f"{'='*60}\n")

    engine = DeepResearchEngine(
        enable_debate=not args.no_debate, depth_mode=args.depth
    )

    report = await engine.research(args.query)

    if report.status == "completed":
        print(f"\n{'='*60}")
        print("研究完成!")
        print(f"{'='*60}")
        print(f"总搜索次数: {report.total_searches}")
        print(f"引用来源数: {len(report.sources)}")
        print(f"\n--- 报告正文 ---\n")
        print(report.final_report)

        if args.output:
            output_data = {
                "topic": report.topic,
                "query": report.query,
                "final_report": report.final_report,
                "sources": report.sources,
                "total_searches": report.total_searches,
                "sub_tasks": [
                    {
                        "id": t.id,
                        "description": t.description,
                        "summary": t.summary,
                        "search_count": len(t.search_results),
                    }
                    for t in report.sub_tasks
                ],
            }
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            print(f"\n报告已保存到: {args.output}")
    else:
        print(f"\n研究失败: {report.error_message}")
        return 1

    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
