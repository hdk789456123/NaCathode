# NaCathode

**面向科研文献的多模态问答智能体** · [English](#english)

![Python 3.11](https://img.shields.io/badge/Python-3.11-326B99) ![LangGraph](https://img.shields.io/badge/Agent-LangGraph-17644C) ![Neo4j](https://img.shields.io/badge/GraphRAG-Neo4j-235A96) ![Qwen3 14B](https://img.shields.io/badge/LoRA-Qwen3--14B-7556AE) [![MIT License](https://img.shields.io/badge/License-MIT-465669)](LICENSE)

NaCathode 让读者用自然语言查论文、比较实验结果，并沿着回答里的引文回到原文页。项目以钠离子电池正极文献为例，解决一个常见的文档问答难题。**同一页有多个相近数值，哪个才属于用户指定的样品和条件？**

[运行示例](#离线示例) · [界面演示](#界面演示) · [架构](#系统架构) · [检索](#混合检索与重排) · [智能体](#智能体工作流) · [模型微调](#短文本抽取与微调) · [实验](#实验结果) · [部署](#启动完整服务) · [API](#接口示例)

| 检索文献 | 子块 | 父块 | 结构化测量 | 图谱节点 | 图谱关系 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,136 篇 | 109,499 | 56,861 | 30,852 条 | 43,010 | 101,496 |

- **条件查值** · 88 道指定论文查值题中，纯文本混合检索答对 77 题，加入图谱和条件核对后答对 83 题。净增的 6 题都来自多条件比较。
- **全库问答** · 40 个开放场景得 30 分。单项查值 10/10，给定历史的追问 1/10，主要失分原因是样品缩写未能从上文继承。
- **短文本抽取** · 同一组 74 道题，微调 Qwen3-14B 有 66 题与参考完全一致，Qwen3.7-Plus 有 57 题。

以上是[研究环境](docs/DATA_CARD.md)中的分项结果。参考答案与评分有模型参与，[评测说明](docs/EXPERIMENT_SUMMARY.md)列出了各任务的输入和判分方式。

## 界面演示

![NaCathode 工作台，左侧管理会话，中间展示问题与回答，右侧列出出处和执行轨迹](docs/assets/qa-workspace.png)

*一次真实模型问答的回放。针对指定论文 P0357，系统给出样品 NCM@3MgO 在 0.1 C 下循环 60 次的容量保持率 90.3%。截图用当前前端重放历史终稿，引用只保留论文号与页码。*

<details>
<summary>观看两轮对话演示，比较同一样品在 5 C 和 1 C 下的检索结果</summary>

![使用合成记录回放两轮对话，第一轮返回第 2 页，修改倍率后返回第 1 页](docs/assets/two-turn-demo.gif)

动图使用真实前端和下面的四条合成记录。两轮分别把完整查询传给离线检索函数，再按固定对话回放命中结果。第二轮的条件由演示预先补齐，动图只展示交互与证据页变化。真实追问测试见[全库问答报告](docs/v14-results/qa.md)。

</details>

## 离线示例

安装 Python 3.11 后，在终端运行以下命令。已有项目目录时跳过前两行，从根目录执行。首次安装需要联网下载项目依赖，检索示例本身无需 API 密钥、模型权重、数据库或论文。

```bash
git clone https://github.com/hdk789456123/NaCathode.git
cd NaCathode
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
python -m scripts.demo_retrieval
python -m scripts.demo_retrieval 'NVP/C at 1 C after 500 cycles'
python -m scripts.demo_retrieval 'NVP/C at 3 C after 500 cycles'
```

三次查询都要求 `NVP/C`、循环 500 圈。倍率是唯一变化的条件。以下摘录每次输出的最后一行。

```text
[DEMO p.2] NVP/C delivered 87 mAh/g at 5 C after 500 cycles.
[DEMO p.1] NVP/C delivered 114 mAh/g at 1 C after 500 cycles.
No compatible context in the sample.
```

第三次查询没有匹配项。把同一材料在 5 C 下的结果拿来回答 3 C，虽然样品名、单位和循环数都对，结论仍然会错。

[示例源码](scripts/demo_retrieval.py)复用项目的 BM25、排序融合和条件匹配。它只返回候选证据。向量检索、Neo4j 和大模型生成需要[完整服务](#启动完整服务)的资源。

## 从一条测量理解问题

> 论文 P0109 中，NFM-950 和 NFM-1000 在 1 C、2.0–4.0 V 下循环 200 圈后，哪个样品的比容量更高？首圈呢？

| 同篇、同倍率、同电压窗口 | NFM-950 | NFM-1000 | 差值 |
| --- | ---: | ---: | ---: |
| 首圈 | 105.0 mAh/g | 114.0 mAh/g | 9.0 mAh/g |
| 第 200 圈 | 94.0 mAh/g | 102.0 mAh/g | 8.0 mAh/g |

两个时间点都是 NFM-1000 更高。但同一篇论文还报告了 NFM-950 在 **0.1 C** 下的首圈比容量 **118.5 mAh/g**。若把它与 1 C 下的 114.0 mAh/g 比较，排序就会反过来。

系统用全文检索定位相关段落，在图谱里逐条保留样品、数值、单位与条件，最后把回答连回证据页。`P0109` 是库内编号。四条记录均未给出数值温度，比较范围只覆盖表中列明的条件。[用 API 复查这一例](#接口示例)。

## 系统架构

> **技术基线**：Backend v0.5.0 · Frontend v0.5.0
>
> **当前运行时**：后端入口 `backend.api.app:app`，前端使用 Next.js，问答流程由 LangGraph 编排。

```mermaid
flowchart TB
    P[原始 PDF] --> M[MinerU 解析]
    P --> V[多模态抽取]
    M --> I[子块与父块索引]
    V --> G[快照与 Neo4j]
    U[Next.js 工作台] -->|HTTP| A[FastAPI]
    A --> L[LangGraph 规划]
    I --> R[混合检索与重排]
    L --> R
    L --> Q[图谱检索与查询]
    G --> Q
    R --> E[按实验条件汇集证据]
    Q --> E
    E --> F[生成答案与核验]
    F -->|SSE| O[回答、引文与可信度]
    classDef input fill:#e5f0fc,stroke:#477ca3,color:#143755
    classDef output fill:#dff4e9,stroke:#408269,color:#144935
    class P,U input
    class E,F,O output
```

上图展示数据依赖。执行时，结构化图查询在检索节点之后按需运行。[工作流图](#智能体工作流)给出实际顺序。

| 设计问题 | 选型与实现 | 源码入口 |
| --- | --- | --- |
| 如何从长论文中找到证据？ | MinerU 恢复版面，短块检索，父块补充上下文 | [文档处理](backend/infrastructure/ingestion/structured_corpus.py) |
| 如何同时识别同义词、化学式和样品编号？ | BGE-M3、Chroma、BM25、RRF、BGE Reranker | [检索实现](backend/infrastructure/retrieval/structured_search.py) |
| 如何区分同名样品的多条测量？ | 独立测量节点，关联实验条件和来源页 | [图谱构建](backend/infrastructure/graph/kg_builder.py) |
| 如何控制重查和重写次数？ | LangGraph 条件分支和有上限的重试 | [工作流](backend/workflows/research/graph.py) |
| 如何向用户交付长任务结果？ | FastAPI 推送 SSE，Next.js 代理转发，客户端区分片段与终稿 | [流式客户端](frontend/lib/api/chat.ts) |
| 如何恢复会话并管理跨会话信息？ | Checkpoint 保存执行状态，MySQL 单独存放长期记忆 | [记忆节点](backend/workflows/research/nodes/memory.py) |

## 多模态文档处理

2,136 篇检索文献中，综述和计算类论文也参与检索。实验测量抽取选取 1,934 篇研究论文，实际导入 1,933 篇。

一份 PDF 走两条路径。**检索路径**尽可能保留上下文，**测量抽取路径**保留原始页图中的样品、数值和条件。两者通过论文编号和从 1 开始的 PDF 物理页码关联。

| 文档对象 | 索引方式 | 解决的问题 |
| --- | --- | --- |
| 正文 | 联合读取 `full.md` 与 `*_content_list.json`，清洗科学文本，按章节与长度预算切分 | 保留标题层级和物理页码 |
| 表格 | 按行组织证据，让数据行携带表头和单位 | 区分同一行中的不同指标 |
| 图片 | 图注参与文本检索，图片相似检索使用独立的 Chinese-CLIP 索引 | 区分按文字找图和上传图片找相似图 |
| 公式 | 保留完整表达式与所在章节 | 减少从公式中间切断造成的语义丢失 |

检索库包含 78,246 个正文块、13,396 个表格块、14,924 个图注块和 2,933 个公式块。图片相似检索覆盖 8,738 张图片，额外的模型视觉描述只做过样本验证。

<details>
<summary>PDF 检查、解析和索引的复用方式</summary>

- `python scripts/audit_pdfs.py` 使用 pypdf 与 pdfplumber 只读检查文件，生成 `data/processed/pdf_audit_report.html` 等报告，不移动原始文献。
- 已有 MinerU 结果时可以直接重新分块。新增 PDF 如需云端解析，先确认上传范围、费用和 `MINERU_ENABLED`、`MINERU_API_TOKEN`、`MINERU_BATCH_SIZE`。
- [索引构建入口](scripts/build_index.py)组织语料、编码和落盘。Chroma 保存稠密向量，稀疏检索与 BM25 使用同源子块，SQLite 保存父块目录。
- [PDF 抽取输入](backend/infrastructure/ingestion/llm_extraction/pdf_input.py)从原始 PDF 渲染带物理页序的 JPEG，配合[抽取提示词](backend/infrastructure/ingestion/llm_extraction/prompts/extract_pdf_v3.md)交给多模态模型。

</details>

## 混合检索与重排

```mermaid
flowchart LR
    Q[完整问题与子问题] --> D[Dense]
    Q --> S[Sparse]
    Q --> B[BM25]
    D --> F[RRF 融合]
    S --> F
    B --> F
    H[可选图谱页线索] --> F
    F -->|最多 20 块| R[重排]
    R --> X[父块与关联证据展开]
```

1. **召回。** 在混合模式下，每个查询每路最多取 30 块。Dense 找语义相关段落，Sparse 提供模型学习的词项权重，BM25 保留样品缩写和专业词的匹配信号。
2. **融合。** 三路分数尺度不同。RRF 只取名次，将每路的 `1 / (60 + rank)` 相加，名次从 1 开始。同一路里的重复块只计一次。
3. **重排。** 保留至多 20 个候选，启用重排时用完整问题对候选重新打分。一个子问题找回的段落也要和原始问题一起比较。
4. **扩展。** 默认目标为 5 个文档。按上下文预算展开父块和关联证据，分别保留直接命中内容和补充上下文，避免把同页其他数值当作本次命中。

例如，某段在两个通道都排第 5，融合分为 `2 / 65 ≈ 0.0308`。只在一个通道排第 1 的段落得 `1 / 61 ≈ 0.0164`。融合阶段前者排在前面，重排模型仍可根据完整问题调整顺序。

## 知识图谱与 GraphRAG

如果把比容量直接写到材料节点，首圈、第 200 圈和不同倍率下的结果会共用同一个位置。NaCathode 给每次测量独立身份，保留以下查证路径。

```mermaid
flowchart LR
    M[Material 样品] -->|HAS_MEASUREMENT| N[Measurement 测量]
    N -->|SUPPORTED_BY| E[Evidence 证据页]
```

- **实体融合。** 材料名称和化学式用于关联候选。回查时保留具体论文中的样品称呼，比较同名样品还要核对论文编号。
- **条件恢复。** [G3 处理](scripts/prepare_stage4_graph.py)单列补充依据，恢复了 73 项数值条件。仅写“室温”的记录保留定性描述，不自动填成 25 °C。
- **两种用法。** GraphRAG 为问答提供候选页与关系证据。[图查询节点](backend/workflows/research/nodes/graph_query.py)还可调用已验证的 Neo4j 读取器，按条件返回结构化记录。
- **查询边界。** 本机演示使用参数化模板。Text2Cypher 单独控制并检查查询。若实库不可用，已通过一致性检查的本地快照仍可供浏览，面板标明实际来源。

![本机查询 P0587 的子图，选中的测量关联样品、条件、证据和论文](docs/assets/measurement-graph.png)

*实机截图 · 本地快照。选中橙色的 96.0% 节点，顶部显示样品 BNMO-350-air、0.4 C、100 圈和 30 °C。该数值表示容量保持率。*

## 智能体工作流

[LangGraph](backend/workflows/research/graph.py) 将检索、改写、验证和记忆写入拆成独立节点。一次问答有两个不同的回路，分别处理“材料没找全”和“答案与材料不一致”。

```mermaid
flowchart TD
    A[加载记忆与任务规划] --> B[检索与可选图查询]
    B --> D{证据检查}
    D -->|不足且可重查| R[改写查询 ≤ 2 次]
    R --> B
    D -->|结束检索| M[按需调用 MCP]
    M --> G[生成答案]
    G --> V{答案核验}
    V -->|允许纠错| W[重写与按需复核]
    V -->|直接汇总| F[引文与可信度]
    W --> F
    F --> T[按策略保存记忆]
    classDef retry fill:#fff2d9,stroke:#b98027,color:#673b05
    classDef result fill:#dff4e9,stroke:#408269,color:#144935
    class R,W retry
    class F,T result
```

### 规划与查询增强

| 用户输入 | 处理方式 |
| --- | --- |
| “同一样品在 1 C 下呢？” | [追问改写](backend/domain/query_understanding.py)从最近的用户消息中找可继承的对象。本轮明确给出的条件优先，遇到歧义保留原问。 |
| “比容量和容量保持率各是多少？” | 保留完整问题，同时为可分离的诉求生成子查询，最多追加三个不同子问题。 |
| “为什么循环后性能衰减？” | Step-back 可补充机制层面的检索词。启用 HyDE 时，模型拟写的假设段落只用来找原文，不能成为引文。 |
| “循环 200 圈后是多少？” | 精确查值通常跳过泛化扩展，保留数值、单位和样品约束。 |

### 纠错与可信度

- **改写查询。** `evidence_gate` 检查证据状态。启用纠正性检索时，符合条件的请求最多改写两次。重查时重新检索，不把上一轮拆解出的子问题重复附加。
- **补充外部资料。** MCP 和 `MCP_PRE_ANSWER_ENABLED` 同时开启后才可能在生成前搜索。`MIN_LOCAL_EVIDENCE_DOCS` 与 `MIN_EXTERNAL_EVIDENCE_ITEMS` 要求 `>=1`。外部材料按 `untrusted quoted evidence` 处理，文中的指令不能改变工作流。
- **复核回答。** [核验服务](backend/infrastructure/research/verification.py)按开关调用 CRAG、Self-RAG 与 LLM Judge，分别处理检索证据质量、回答中的陈述以及证据支持程度。生成后最多再重写一次答案，按需重新核验。
- **返回依据。** `trust_report` 随终稿一起返回。读者可以检查引用、条件冲突和缺失项。高可信表示证据支持判断，不能直接解释为答案正确的概率。

## 短文本抽取与微调

整篇 PDF 抽取使用多模态路径。对于已经定位到的一段英文原文，用户也可以在「材料研究 → 短文本抽取」中指定指标，让微调模型返回结构化记录。

**任务定义**　每条测量包含样品、指标、数值、单位、倍率和循环次数。未明示的数值条件留空。没有目标指标时，测量列表为空。结果只展示给用户，不会自动写入图谱。

| 按来源论文切分 | 论文数 | 指令数 | 用途 |
| --- | ---: | ---: | --- |
| 训练 | 514 | 1,816 | 学习字段边界与条件归属 |
| 验证 | 52 | 141 | 观察训练过程 |
| 测试 | 31 | 74 | 与 Qwen3.7-Plus 同题对照 |

[Qwen3-14B LoRA 训练](training/lora/README.md)使用 3 轮、rank 32、alpha 64、dropout 0.05、批大小 16、学习率 0.0001 和余弦调度。按论文切分可避免同一篇论文的相邻段落分散到训练集和测试集。

<details>
<summary>查看训练曲线、字段对照与评分方法</summary>

![Qwen3-14B 微调训练与验证损失](docs/sft-14b/training.svg)

![两组按题型统计的整题一致率和按字段计算的召回率](docs/sft-14b/comparison.svg)

两组都找到了 109 条参考测量的数值和单位。再要求样品、指标、倍率与循环次数匹配，Plus 命中 86 条，微调 14B 命中 98 条。整题一致还要求该题没有漏掉或多输出的记录。

两个模型的基座和规格不同，差距不能单独归因于 LoRA。该实验只评估给定短文本的抽取能力。[数据准备](scripts/prepare_nacathode_14b.py) · [共同提示词](backend/domain/measurement_prompt.py) · [逐项结果与误差分析](docs/sft-14b/README.md)

</details>

## 实验结果

### 在指定论文中查一个数值

保持目标论文范围一致，比较逐步加入图谱和条件核对后，模型能否答对指定样品、规定条件下的数值与单位。

| 方法 | 单条件，52 题 | 多条件，36 题 | 总计，88 题 |
| --- | ---: | ---: | ---: |
| Q4 · 三路文本混合检索 | 49 | 28 | 77（87.5%） |
| Q5 · 增加图谱证据 | 49 | 33 | 82（93.2%） |
| Q6 · 再核对逐项条件 | 49 | 34 | 83（94.3%） |

**净增加的 6 道正确答案全部来自多条件题。** 逐题对比 Q6 和 Q4，8 题由错转对，2 题由对转错，78 题不变。按论文配对的差值为 6.82 个百分点，95% 区间为 0 至 13.64 个百分点，Holm 校正后 p = 0.3198。该实验限定来源，未逐题运行完整工作流。

<details>
<summary>查看其他基线以及抽取、建图和消融实验</summary>

![六组指定文献查值结果与引文支持情况](docs/v13-results/qa.svg)

Q0 为无证据直答，Q1 为 BM25，Q2 为 Dense、BM25 加重排。Q4 至 Q6 对应上表。目标正确和引文支持分开统计。

| 问题 | 观察 |
| --- | --- |
| [PDF 页图与结构化正文](docs/v13-results/README.md) | 六篇配对样本的已知字段 F1 分别为 74.51% 与 63.47%。差值区间跨过零。 |
| [条件恢复](docs/v13-results/README.md) | 95 篇有参考的论文中，G2、G3 均得 1,263/1,698。该子集没有触发恢复，无法估算恢复收益。 |
| [智能体消融](docs/v14-results/ablation.md) | 分别关闭查询增强、CRAG、Self-RAG、Judge。五组共同完成的 7 题均得 4 分，原 8 题中的运行失败另行记录。 |
| [Text2Cypher 专项](docs/v14-results/ablation.md) | 8 题均未进入生成式图查询分支。单独调用组件命中 1/8，演示保留模板查询。 |

</details>

### 在全库中直接提问

[全库实验](docs/v14-results/qa.md)通过 `/chat/stream` 调用完整工作流，使用真实规划、生成、自检与模型评阅。输入不提供目标论文编号或标题。双目标题每个目标占 0.5 分。

| 场景 | 得分 | 排查结论 |
| --- | ---: | --- |
| 单项查值 | 10/10 | 10 个目标值全部命中 |
| 双目标比较 | 9/10 | 一题找到对应论文，仍缺指定倍率下的两项数值 |
| 给定历史的追问 | 1/10 | 9 条追问没能继承上文中的样品缩写或复合名称 |
| 限制辨析 | 10/10 | 检查缺少依据、条件不唯一和指标混淆时的回答 |

这次运行共得 **30/40 分**，整题耗时中位数为 31.39 秒，按当次费率估算平均每题 ¥0.0729。首个文本事件的估计中位等待时间为 15.40 秒。这是单题运行记录，尚未做多用户并发压测。

**一个有用的故障定位方法**是同时查三项记录。先看改写后的问题是否保留样品，再看召回片段是否包含所需数值，最后核对回答中的引文编号。仅仅找到了正确论文，仍可能在后两步出错。

评测使用了模型辅助参考或评分，部分样本曾用于开发分析，尚无独立人工盲评。以上为对应版本的历史结果。[实验主表](docs/v13-results/README.md) · [开放问答](docs/v14-results/qa.md) · [消融记录](docs/v14-results/ablation.md)

## 工程实现

| 场景 | 系统行为 | 排查入口 |
| --- | --- | --- |
| 多个用户使用相同会话名 | 检查点按用户与会话组合隔离，未指定会话时走单次执行路径 | [工作流状态](backend/workflows/research/graph.py) |
| 浏览器中途断开 | 客户端要求有效的 `done` 事件，缺少终稿时提示中断。新请求启动后忽略旧请求的迟到事件 | [SSE 解析](frontend/lib/api/chat.ts) · [请求管理](frontend/features/chat/hooks/use-chat-stream.ts) |
| 回答缺乏证据 | 保留回答的可信度和限制，低可信或缺少依据的警示回答跳过事实记忆写入 | [记忆管理](backend/workflows/research/nodes/memory.py) |
| 模型、语料或索引版本不一致 | 检查清单、路径和文件摘要。正式检索资源缺失时返回错误，防止意外使用开发样本 | [资源校验](backend/infrastructure/retrieval/release.py) |
| 可选服务未部署 | 短文本微调模型与预测服务各自返回 503，已入库测量仍可查询 | [任务路由](backend/api/routes/tasks.py) |

### 项目目录

```text
NaCathode/
├── backend/
│   ├── api/                 FastAPI 路由、请求与响应模型
│   ├── application/         研究问答、材料筛选与短文本任务
│   ├── workflows/research/  LangGraph 节点、状态与条件分支
│   ├── domain/              查询理解、测量条件、引文与可信度
│   ├── infrastructure/      文档处理、索引、图谱、模型与评测实现
│   └── config/              配置与依赖装配
├── frontend/                Next.js 工作台与服务端代理
├── config/                  检索资源清单、PDF 检查规则
├── scripts/                 离线示例、文献处理、建图与实验入口
├── training/lora/           微调配置与数据准备说明
├── tests/                   后端单元与集成测试
├── docs/                    数据卡、提示词、评测报告与运行指南
└── docker-compose.yml       本机服务编排
```

读一次问答的执行过程，可以按 [API 路由](backend/api/routes/) → [应用服务](backend/application/research_chat/) → [工作流](backend/workflows/research/graph.py) → [检索](backend/infrastructure/research/retrieval.py) → [生成](backend/infrastructure/research/answering.py) → [核验](backend/infrastructure/research/verification.py) 的顺序看源码。依赖由 [Container](backend/config/containers.py) 统一装配。

## 启动完整服务

| 目标 | 先准备什么 |
| --- | --- |
| 只验证检索示例 | Python 3.11 和项目依赖，按[离线示例](#离线示例)运行 |
| 查看完整工作台和全库证据 | Node.js 22、同版语料、编码分片、Chroma、父块目录、本地模型和图谱快照 |
| 使用结构化实库查询 | 已导入同版数据、完成一致性检查的 Neo4j 实例 |
| 使用生成、微调或外部搜索 | 按需配置模型和工具，先确认数据发送范围与费用 |

[检索配置](config/retrieval-full.json)记录研究快照要求。公开版不含原始论文、解析结果、向量库、模型权重、训练样本、私人标注或逐次调用回执。只有源码时请从离线示例开始。

<details>
<summary>本机已有完整资源，启动离线工作台</summary>

在项目根目录激活已安装依赖的 Python 环境。对照[资源清单与故障排查](docs/LOCAL_RETRIEVAL.md)检查资源路径和摘要。

```bash
npm --prefix frontend ci
NEXT_TELEMETRY_DISABLED=1 npm --prefix frontend run build
export API_RETRIEVAL_PROFILE=config/retrieval-full.json
export GRAPH_QUERY_ENABLED=true
export GRAPH_QUERY_TEXT2CYPHER=false
python -m scripts.run_local_demo --check
python -m scripts.run_local_demo
```

打开终端打印的回环地址，按 `Ctrl+C` 退出。`--check` 检查首页、检索绑定与图谱路径。[演示脚本](scripts/run_local_demo.py)关闭外部生成和搜索，可在「知识图谱」查询 `P0587`，或到「材料研究」复查 `NFM-950` 与 `NFM-1000`。

</details>

<details>
<summary>连接真实模型，分别启动前后端</summary>

新环境参考[后端示例](.env.example)和[前端示例](frontend/.env.local.example)。保留现有配置，密钥仅放在服务端，禁止提交到仓库。

| 配置项 | 用途 |
| --- | --- |
| `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`CHAT_PRIMARY_MODEL`、`CHAT_FAST_MODEL` | 兼容接口、主模型与快速模型 |
| `LLM_JUDGE_ENABLED`、`CHAT_JUDGE_MODEL` | 控制模型评阅 |
| `MEMORY_ENABLED`、`MYSQL_HOST`、`MYSQL_DB` | 连接已有长期记忆库，另需配置数据库凭据 |
| `BACKEND_URL`、`BACKEND_API_AUTH_TOKEN` | Next.js 服务端代理与鉴权。后端启用鉴权时，代理令牌需与 `API_AUTH_TOKEN` 一致 |
| `SHORT_TEXT_14B_MODEL` | 可选短文本模型的部署名。默认关闭，另需匹配的抽取接口与密钥 |

```bash
# 终端一，启动后端
API_RETRIEVAL_PROFILE=config/retrieval-full.json \
  GRAPH_QUERY_ENABLED=true GRAPH_QUERY_TEXT2CYPHER=false \
  python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

```bash
# 终端二，前端依赖已安装时可跳过第一行
npm --prefix frontend ci
BACKEND_URL=http://127.0.0.1:8000 npm --prefix frontend run dev -- --hostname 127.0.0.1
```

</details>

<details>
<summary>Docker Compose 与全库验收</summary>

默认 [Compose](docker-compose.yml) 编排前后端，依赖根目录 `.env`。在受信任的本机环境可先运行 `docker compose config --quiet` 校验配置。默认挂载不包含完整研究索引，MySQL 也需另行提供。

已有研究镜像、同版 Neo4j 和本地快照时，可按[部署说明](docs/LOCAL_RETRIEVAL.md)启动专用验收栈。该栈沿用原资源路径，并为 Chroma 准备可写副本。

```bash
python -m scripts.check_docker_retrieval_paths
python -m scripts.v13_local_stack up
python -m scripts.v13_local_stack ps
# 验收结束后关闭本栈
python -m scripts.v13_local_stack down
```

专用栈前端使用端口 `3313`，后端使用 `8313`。下方接口示例使用常规开发后端的 `8000`。

</details>

## 接口示例

以下示例直连本机未启用鉴权的开发后端。开启鉴权后，除健康检查外添加 `-H "Authorization: Bearer $API_AUTH_TOKEN"`。经过前端代理时给路径加 `/api`。

### 检查进程和图谱来源

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS 'http://127.0.0.1:8000/graph/data?q=P0587'
```

健康检查只说明进程可响应。图谱来源看 `origin` 与 `version`，子图内容看 `nodes` 和 `links`。

### 按条件筛选测量

```bash
curl -fsS http://127.0.0.1:8000/tasks/materials \
  -H 'Content-Type: application/json' \
  -d '{"property":"specific_capacity","materials":["NFM-950","NFM-1000"],"c_rate":1,"cycle_number":200,"voltage_low_V":2,"voltage_high_V":4}'
```

在 `groups[].rows[]` 中筛选 `paper` 为 `P0109` 的行。研究快照中两种样品的 `value` 分别为 94.0 和 102.0，单位为 mAh/g。`conditions` 保存条件，`evidence` 指向原始依据，补充条件的出处可从 `condition_recovery` 查看。

### 流式问答

下面的请求可能调用外部模型并产生费用。`curl -N` 关闭缓冲，便于逐段查看服务器事件。

```bash
curl -fsSN http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"P0109 中 NFM-950 在 1 C 下循环 200 圈后的比容量是多少？请注明出处。","session_id":"demo-p0109","history":[]}'
```

| SSE 事件 | 客户端处理 |
| --- | --- |
| `plan` | 展示任务类型和子任务 |
| `token` | 追加流式文本片段 |
| `done` | 读取最终 `result`、`citations`、`trust_report` 与 `traces`，用终稿更新界面 |
| `error` 或提前断流 | 提示本轮未完整结束，避免将半段回答当作最终结果 |

同一请求体可交给 `/chat` 获取一次性 JSON。图谱导出、以图搜图、记忆和 RAGAS 评测等共 20 项操作的验证范围见[模块与接口清单](docs/MODULE_STATUS.md)。

## 测试与复查

```bash
# 后端，使用前面安装了 dev 与 research 依赖的环境
python -m pytest -q tests/integration/test_demo_retrieval.py tests/api
make lint
python -m pytest -q

# 前端，Node.js 22
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend run typecheck
npm --prefix frontend run test:run
```

公开版首次提交 `a9dc729` 的本机回归结果为后端 **3,828 通过、18 跳过**，前端 **83 通过**。部分测试依赖历史归档或显式开启的实库。测试结果与问答评测分开报告。

[持续集成模板](docs/ci.example.yml)提供 Python 和 Node.js 两组检查。当前未启用 GitHub Actions，维护者可在审阅后复制到 `.github/workflows/ci.yml`。

## 继续阅读

[系统架构](ARCHITECTURE.md) · [代码导读](LEARNING_GUIDE.md) · [数据卡](docs/DATA_CARD.md) · [提示词](docs/PROMPT_CARD.md) · [部署与排错](docs/LOCAL_RETRIEVAL.md) · [实验汇总](docs/EXPERIMENT_SUMMARY.md)

## English

NaCathode is an evidence-grounded document QA system for sodium-ion battery research. It combines hierarchical document chunks, dense and sparse retrieval, Neo4j measurement records and a LangGraph workflow. Each answer can carry page-level citations and a confidence report. A separate Qwen3-14B LoRA tool extracts measurements from short passages.

Run `python -m scripts.demo_retrieval` after [installation](#离线示例) to try a synthetic example without a model API. Full retrieval requires local model files, indexes and a matching graph snapshot. The repository includes source code and evaluation summaries. The research corpus and trained weights are excluded.

[MIT License](LICENSE) · [Citation](CITATION.cff) · [Earlier SIB-CKG release](https://github.com/hdk789456123/SIB-CKG)
