# Deep Research - 人物画像联网搜索系统

基于四大组件闭环架构的联网深度研究系统，支持人物画像全自动研究。

## 核心架构

```
┌─────────────────────────────────────────────────────────────┐
│                     Deep Research 流水线                      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  自主规划器   │───▶│ 检索与工具   │───▶│  反思与修正   │  │
│  │  Planner     │    │  Engine      │    │  Reflector   │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│         │                                       │          │
│         │            目标锚定 ◀─────────────────┘          │
│         │                                       │          │
│         │    ┌──────────────────────────────┐   │          │
│         └───▶│     长上下文整合器            │◀──┘          │
│              │  Long-Context Synthesizer   │              │
│              └──────────────────────────────┘              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 四大组件

### 1. 自主规划器 (Autonomous Planner)
- 将宏大任务拆解为 3-7 个有逻辑递进关系的子任务
- 动态规划：执行中如发现新线索，实时更新任务树

### 2. 检索与工具引擎 (Retrieval & Tool Engine)
- 集成 DuckDuckGo 搜索引擎
- 深度解析网页内容（BeautifulSoup + html2text）
- 支持广度搜索 + 深度下钻

### 3. 反思与修正 (Reflection & Self-Correction)
- 三维评估：充分性、一致性、相关性
- 双重锚定：目标锚定 + 预算锚定
- 防止陷入无限死循环

### 4. 长上下文整合 (Long-Context Synthesis)
- 分层生成：摘要 → 大纲 → 分节正文 → 全文审校
- 可选：多专家角色博弈（研究员→撰稿人→审稿人）

## 安装

```bash
pip install -r requirements.txt
playwright install chromium  # 安装浏览器（用于动态网页抓取）
```

## 使用方式

### 方式1: 命令行

```bash
python run_research.py "张三"
python run_research.py "张三" --depth deep
python run_research.py "张三" --no-debate --output result.json
```

### 方式2: API 服务

```bash
python main.py
# 或
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API 端点：
- `POST /research` - 创建研究任务
- `GET /research/{task_id}` - 查询状态
- `GET /research/{task_id}/stream` - 流式获取报告

## 配置

环境变量或 `config.py`：
- `MINIMAX_API_KEY` - MiniMax API Key
- `MINIMAX_MODEL` - 模型名称（默认 MiniMax-Text-01）
- `MAX_SEARCH_PER_SUBTASK` - 每个子任务最大搜索次数
- `BUDGET_MAX_TOTAL_SEARCHES` - 总搜索次数上限（预算锚定）

## 示例：API 调用

```python
import httpx

# 创建任务
resp = httpx.post("http://localhost:8000/research", json={
    "query": "马斯克",
    "enable_debate": True,
    "depth_mode": "standard"
})
task_id = resp.json()["task_id"]

# 查询状态
resp = httpx.get(f"http://localhost:8000/research/{task_id}")
print(resp.json())
```
