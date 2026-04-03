# Deep Research - 人物画像联网研究系统

基于“规划 → 检索 → 反思 → 合成”闭环的人物画像研究系统，适合对公众人物做多维度资料整理，并生成带来源约束的长文报告。

## 当前实现

- 输入一个人物名，自动拆解为多个子任务并串行研究
- 使用 `SearXNG` 做 URL 发现
- 使用 `Wikipedia API` 和 `Firecrawl` 做正文抓取
- 使用 `MiniMax` 负责规划、反思、摘要、整合与审校
- 内置预算控制、搜索纠错、素材充分性评估
- 已加入“目标人物一致性校验”，避免错人物页面混入最终报告

## 流程概览

```text
用户查询
  ↓
自主规划器 Planner
  ↓
检索引擎 Retriever
  - SearXNG 发现链接
  - Wikipedia API 抓取百科正文
  - Firecrawl 抓取开放网页
  - 人物一致性校验
  ↓
反思引擎 Reflector
  - 评估充分性 / 一致性 / 相关性
  - 生成纠错搜索词
  ↓
长上下文整合器 Synthesizer
  - 摘要
  - 大纲
  - 分节正文
  - 最终整合
```

## 核心特点

### 1. 自主规划

- 自动拆分为 3 到 7 个研究子任务
- 聚焦人物画像常见维度，如背景、职业生涯、作品成就、公众形象等

### 2. 多阶段检索

- 优先使用 SearXNG 获取相关候选页面
- Wikipedia 页面优先走 API 抓取干净正文
- 其他页面使用 Firecrawl 抓取主内容

### 3. 人物一致性保护

- 搜索阶段会过滤与目标人物不一致的百科/维基结果
- 抓取阶段会再次校验页面人物与目标人物是否一致
- 合成前会清理错人物素材，避免整篇报告被错误来源带偏

### 4. 反思与纠错

- 每轮搜索后评估当前素材是否足够支撑子任务
- 若结果不足，会自动生成更具体的搜索词继续补搜

### 5. 分层合成

- 先做子任务摘要，再生成大纲、章节和最终报告
- 如果最终整合失败，会退化到规则化保底报告，而不是输出空字符串

## 项目结构

```text
config.py            配置加载
llm.py               MiniMax 封装
planner.py           子任务规划
retriever.py         搜索与抓取
reflector.py         结果反思
research_engine.py   主研究流程
synthesizer.py       报告合成
run_research.py      CLI 入口
main.py              API 服务入口
```

## 安装

```bash
pip install -r requirements.txt
```

如果你使用本地服务，还需要确保：

- `SearXNG` 可访问
- `Firecrawl` 可访问
- `MiniMax API Key` 已配置

## 配置

优先通过环境变量或 `.env` 配置，不建议把真实密钥直接写进 `config.py`。

示例：

```env
MINIMAX_API_KEY=your-minimax-key
MINIMAX_BASE_URL=https://api.minimax.chat/v1
MINIMAX_MODEL=MiniMax-M2.7

FIRECRAWL_API_KEY=your-firecrawl-key
FIRECRAWL_BASE_URL=http://localhost:3002

SEARXNG_BASE_URL=http://localhost:8080
```

常用配置项：

- `MINIMAX_API_KEY`：MiniMax API Key
- `MINIMAX_MODEL`：使用的模型名
- `FIRECRAWL_API_KEY`：Firecrawl API Key
- `FIRECRAWL_BASE_URL`：Firecrawl 服务地址
- `SEARXNG_BASE_URL`：SearXNG 服务地址
- `BUDGET_MAX_TOTAL_SEARCHES`：总搜索预算
- `MAX_SEARCH_PER_SUBTASK`：每个子任务的最大搜索轮次

## 使用方式

### 命令行

```bash
python run_research.py "林俊杰"
python run_research.py "林俊杰" --depth deep
python run_research.py "林俊杰" --no-debate --output result.json
```

参数说明：

- `--depth`：研究深度，可选 `fast`、`standard`、`deep`
- `--no-debate`：关闭多专家辩论阶段
- `--output`：将结果保存为 JSON 文件

### API 服务

```bash
python main.py
# 或
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

接口：

- `POST /research`：创建研究任务
- `GET /research/{task_id}`：查询任务状态
- `GET /research/{task_id}/stream`：流式获取研究进度

## API 调用示例

```python
import httpx

resp = httpx.post(
    "http://localhost:8000/research",
    json={
        "query": "林俊杰",
        "enable_debate": True,
        "depth_mode": "standard",
    },
)

task_id = resp.json()["task_id"]

status = httpx.get(f"http://localhost:8000/research/{task_id}")
print(status.json())
```

## 已知限制

- 如果 Firecrawl 遇到 `document_antibot`，开放网页抓取成功率会明显下降
- 某些中文站点会返回噪声结果，虽然系统已加入人物一致性校验，但仍建议关注日志
- 当有效来源过少时，最终报告会明确提示“资料有限”

## 排障建议

### 1. 报告为空或很短

- 检查 `MINIMAX_API_KEY` 是否有效
- 检查 `Firecrawl` 和 `SearXNG` 是否正常运行
- 查看日志里是否出现大量抓取失败

### 2. 搜索结果很多，但有效素材很少

- 通常是目标站点开启了反爬
- 优先检查 Firecrawl 日志
- 可以尝试更具体的搜索词

### 3. 报告写成了错误人物

- 当前版本已加入搜索、抓取、合成三层人物一致性校验
- 如果仍发生，请重点检查搜索结果标题、Wikipedia URL 和抓取后的正文是否与目标人物一致

## 输出说明

命令行运行后会输出：

- 总搜索次数
- 有效来源数
- 最终报告正文

如果指定 `--output`，还会额外输出 JSON，包含：

- 研究主题
- 最终报告
- 来源列表
- 子任务摘要

