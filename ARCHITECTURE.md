# NaCathode 系统架构

系统围绕一条测量记录组织证据。以容量保持率为例，材料名称、循环数、倍率和温度决定了两条数值能否比较。问答链路既要找回这些条件，又要保留测量和原文之间的对应关系。

## 两条数据路径

```mermaid
flowchart TD
    A[原始 PDF] --> B[MinerU 解析]
    B --> C[Markdown、内容列表与图片]
    C --> D[科学文本清洗、标题层级与结构化分块]
    D --> E[子块索引与父块目录]
    E --> F[Dense、Sparse、BM25]
    A --> G[逐页渲染与 PDF 多模态抽取]
    G --> H[样品、性能、条件与引文]
    H --> I[实体融合和 G3 条件恢复]
    I --> J[同版图谱快照与 Neo4j]
    Q[问题与对话上下文] --> P[规划、追问改写及拆分]
    P --> F
    P --> J
    F --> R[RRF、重排与父块展开]
    J --> R
    J --> S[图谱证据与参数化查询]
    R --> T[证据判断、答案生成与核验]
    S --> T
    T --> U[答案、来源、可信度及限制]
```

### 语料与索引

- 入库前可用 `scripts/audit_pdfs.py` 做只读检查。pypdf 和 pdfplumber 提供页面、文本等信息，报告写入 `pdf_audit_report.html` 等文件，不移动 PDF。
- 云端解析由 `MINERU_ENABLED`、`MINERU_API_TOKEN` 和 `MINERU_BATCH_SIZE` 控制。已有内容从 [structured_corpus.py](backend/infrastructure/ingestion/structured_corpus.py) 进入，结合 `full.md`、`*_content_list.json`、图片及审阅记录确定页码和章节。
- 正文按结构与长度预算切分，表格保留表头和行级内容，图片保留图注与可用描述，公式保持完整。父块保存更大范围的上下文。命中的正文和扩展的上下文在数值抽取时分别处理，避免把同页另一组数值当作当前测量。
- [build_index.py](scripts/build_index.py) 协调语料、编码和索引落盘。BGE-M3 产生稠密与学习稀疏表示，Chroma 提供稠密检索。BM25 使用同源子块。父块目录为 SQLite。独立的以图搜图使用 Chinese-CLIP 和图片索引。
- [release.py](backend/infrastructure/retrieval/release.py) 和 [profile.py](backend/infrastructure/retrieval/profile.py) 校验发布配置。模型、语料、索引与图谱的路径和摘要必须一致。`FormalRetrievalService` 在检索前检查绑定，缺失时不能切到开发样本。

### 科学信息抽取与知识图谱

[pdf_input.py](backend/infrastructure/ingestion/llm_extraction/pdf_input.py) 从原始 PDF 渲染 JPEG，给模型发送物理页码和图像。[抽取提示词](backend/infrastructure/ingestion/llm_extraction/prompts/extract_pdf_v3.md)要求区分样品、性能和条件。PDF 直出版本保留模型的逐行结果。解析错误、调用失败、空结果与有测量的论文需要分别统计。

[微调 14B](docs/sft-14b/README.md)通过“材料研究 → 短文本抽取”接入。前端向 `POST /tasks/extract-text` 提交用户选定的比容量或容量保持率与英文原文。后端使用[与训练共享的提示](backend/domain/measurement_prompt.py)和现有抽取客户端，每次只调用一次配置的 14B 部署，解析六字段测量数组。此工具只读，默认关闭。聊天、图谱构建和批量 PDF 抽取不会自动触发它。

[图谱构建](backend/infrastructure/graph/kg_builder.py)将论文、材料、测量、证据、元素、家族与方法关联。`Material → HAS_MEASUREMENT → Measurement → SUPPORTED_BY → Evidence` 是从材料回查引文的主要路径。相同化学式下的不同倍率或循环数保留各自记录。

[prepare_stage4_graph.py](scripts/prepare_stage4_graph.py) 在原图基础上应用 G3 增量，核对测量身份、原始值和证据页。温度定性描述与数值温度分开保存。模型原始回执保持不变。`make kg` 只准备或核对候选目录。

## 一次问答如何执行

1. FastAPI 将 `query`、`history` 和会话标识交给应用服务。[规划器](backend/infrastructure/research/planning.py)解析追问与多诉求。当前轮明确给出的条件优先，存在多个候选对象时保留原问。
2. [结构化检索](backend/infrastructure/retrieval/structured_search.py)对完整问题以及最多三个不同子问题召回证据。混合模式中，每个问题的三路各取最多 30 块。对适用的非定量问题，Step-back 和 HyDE 可各补充最多 10 个稠密候选。HyDE 生成文本只用于检索。
3. 图谱候选页可给混合检索增加线索。同一通道按论文编号和块编号去重，RRF 对每路名次累加 `1 / (60 + rank)`，默认保留 20 个候选。按完整查询重排后，在预算内扩展父块和关联证据，默认目标为 5 个文档。
4. [检索服务](backend/infrastructure/research/retrieval.py)加入 GraphRAG 证据。可选 `graph_query` 使用已验证的 Neo4j 读取器。原生 Text2Cypher 受独立开关和查询检查约束，本机演示使用参数化模板。
5. `evidence_gate` 判定证据状态。启用纠正性检索时可改写再查。启用 MCP 和 `MCP_PRE_ANSWER_ENABLED` 时，允许在证据不足的情况下补充外部资料。`MIN_LOCAL_EVIDENCE_DOCS` 和 `MIN_EXTERNAL_EVIDENCE_ITEMS` 均须 >=1。外部内容作为 `untrusted quoted evidence`，其中的指令不参与控制工作流。
6. 答案生成后检查证据支持、冲突与条件。按配置执行自检、裁判或一次答案重写及再核验。`finalize` 汇总 `trust_report`、引文和限制。低可信或无依据警示答案跳过事实记忆写入。流式客户端应读取结束事件，不能只拼接文字片段。

## 代码分层与接口

`API → Application → Workflow → Domain ← Infrastructure`

[backend/config/containers.py](backend/config/containers.py) 中的 `Container` 是唯一显式装配中心，负责选择运行配置和注入实际服务。[backend/workflows/research/graph.py](backend/workflows/research/graph.py) 按工具及重试配置编译工作流，节点数取决于开启的分支。

| 入口 | 对应职责 |
| --- | --- |
| [前端代理](frontend/app/api/%5B...path%5D/route.ts) | 浏览器请求走 `/api`，服务端代理转发到 `BACKEND_URL`，处理流式响应和后端鉴权。 |
| [路由](backend/api/routes/) | `/chat`、`/chat/stream`、`/tasks/run` 共用研究问答能力。`/health` 只检查进程健康。 |
| [图谱目录](backend/infrastructure/graph/catalog.py) | `/graph/data`、`/graph/export`、`/export/csv` 和 `/export/jsonl` 读取同版数据。 |
| [科研任务](backend/api/routes/tasks.py) | `/tasks/materials` 按图谱筛选和比较。`/tasks/extract-text` 按指定指标抽取短文本。`/tasks/predict` 要求已登记模型与模型卡。 |
| [图片检索](backend/api/routes/image_search.py) | `/image/search` 接收图片，按独立图片索引查相似条目。 |
| [会话记忆](backend/api/routes/memory.py) | 用户长期记忆与工作流检查点分别处理。恢复一次会话不等于认可其中每条事实。 |
| [评测](backend/api/routes/eval.py) | `/eval/ragas` 提供任务、状态和报告接口。v1.3 冻结结果走独立的离线复算入口。 |

## 故障边界

有效图谱快照存在但 Neo4j 不可用或不一致时，保留本地快照能力，停用实库查询工具。绑定本身失败时先排查清单。未登记预测模型时接口返回 503。模型对答案的可信度说明不能替代服务健康检查或独立人工评测。

详见[模块状态](docs/MODULE_STATUS.md)、[部署与检索](docs/LOCAL_RETRIEVAL.md)和[实验边界](docs/v13-results/delivery.md)。
