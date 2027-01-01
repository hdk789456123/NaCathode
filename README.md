# NaCathode

**面向科研文献的多模态问答智能体** · LangGraph / GraphRAG / Hybrid Retrieval / Neo4j / Qwen LoRA

NaCathode 从论文正文、表格和图注中定位证据，再按样品、单位和测试条件查询知识图谱。回答附带引文、页码和可信度，方便读者核对原始文献。

[离线示例](#离线示例) · [系统架构](ARCHITECTURE.md) · [代码导读](LEARNING_GUIDE.md) · [评测结果](docs/EXPERIMENT_SUMMARY.md) · [服务配置](docs/LOCAL_RETRIEVAL.md) · [English](#english)

> **技术基线**：Backend v0.5.0 · Frontend v0.5.0
>
> **当前运行时**：后端入口 `backend.api.app:app`，前端使用 Next.js，问答流程由 LangGraph 编排。

## 一个容易答错的问题

> 论文 P0109 中，NFM-950 和 NFM-1000 在 1 C、2.0–4.0 V 下循环 200 圈后，哪个样品的比容量更高？首圈呢？

| 相同倍率和电压范围 | NFM-950 | NFM-1000 | 差值 |
| --- | ---: | ---: | ---: |
| 首圈 | 105.0 | 114.0 | 9.0 mAh/g |
| 第 200 圈 | 94.0 | 102.0 | 8.0 mAh/g |

按图谱中的记录，NFM-1000 在两个时间点均更高。同篇还报告了 NFM-950 在 **0.1 C** 下的首圈比容量 118.5 mAh/g。若混用这条数据，首圈比较的结论就会反过来。这也是系统将实验条件和原文证据绑定到每条测量的原因。这里的论文编号来自研究语料，四条记录均未提供数值温度。

```mermaid
flowchart LR
    PDF[PDF 文献] --> M[MinerU 结构解析] --> I[父子块与混合索引]
    PDF --> V[多模态抽取] --> G[Neo4j 测量图谱]
    Q[提问与对话历史] --> P[LangGraph 任务规划]
    P --> R[检索与重排]
    I --> R
    P --> T[条件查询]
    G --> T
    R --> E{证据是否充分}
    T --> E
    E -->|不足且可重试| W[改写查询] --> R
    E -->|充分或达到上限| A[生成与核验] --> O[回答、引文、可信度]
```

## 离线示例

使用 Python 3.11。在仓库根目录执行以下命令。首次安装需要下载依赖。示例本身无需 API 密钥、模型权重、数据库或原始论文。

```bash
git clone https://github.com/hdk789456123/NaCathode.git
cd NaCathode
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
python -m scripts.demo_retrieval
python -m scripts.demo_retrieval 'NVP/C at 1 C after 500 cycles'
```

两次检索使用四条**合成记录**。只改变倍率，得到的证据页从第 2 页变成第 1 页。

```text
[DEMO p.2] NVP/C delivered 87 mAh/g at 5 C after 500 cycles.
[DEMO p.1] NVP/C delivered 114 mAh/g at 1 C after 500 cycles.
```

[示例代码](scripts/demo_retrieval.py)复用 BM25、排名融合与上下文条件匹配。它只返回候选证据，不调用大模型。完整系统另需本地模型、索引、图谱和可用的生成服务。[部署指南](docs/LOCAL_RETRIEVAL.md)列出资源要求。

## 系统实现

| 模块 | 实现与入口 |
| --- | --- |
| 文档处理 | [结构化解析](backend/infrastructure/ingestion/structured_corpus.py)联合处理 Markdown、版面 JSON、表格行、图注和公式。检索命中短块后按预算展开父块。 |
| 智能体 | [LangGraph 工作流](backend/workflows/research/graph.py)拆解问题、继承追问条件、控制重查。HyDE、Step-back、CRAG、自检与模型评阅按条件启用。 |
| 混合检索 | [三路召回](backend/infrastructure/retrieval/structured_search.py)结合 BGE-M3 稠密与稀疏向量、BM25。各路最多召回 30 块，经 RRF 融合保留 20 个候选，重排后默认取 5 个文档。 |
| 图谱证据 | [Neo4j 查询](backend/workflows/research/nodes/graph_query.py)与图谱快照围绕测量记录组织样品、条件与证据页。查询模板和 Text2Cypher 分别配置。 |
| 应用服务 | [FastAPI](backend/api/routes/)通过 SSE 推送计划和答案。[Next.js](frontend/)展示引文及可信度。MySQL 长期记忆和会话检查点独立管理。 |
| 短文本抽取 | [LoRA 实验](docs/sft-14b/README.md)按论文划分训练、验证和测试集。可选的 14B 工具默认关闭，整篇 PDF 沿用多模态抽取。 |

## 实验结果

研究环境覆盖 **2,136 篇检索文献、109,499 个子块、30,852 条测量**。图谱含 43,010 个节点与 101,496 条关系。[数据范围](docs/DATA_CARD.md)列出抽取和检索的不同分母。

| 离线任务 | 对照 | 联合方案或微调模型 |
| --- | --- | --- |
| [指定论文查值](docs/v13-results/README.md) | 文本混合检索 77/88 | 加入图谱与条件核验 83/88 |
| 其中，多条件查值 | 28/36 | 34/36 |
| [短文本整题抽取](docs/sft-14b/README.md) | Qwen3.7-Plus 57/74 | 微调 Qwen3-14B 66/74 |

指定论文实验仅向模型提供目标来源，未逐题运行完整工作流。另一次开放全库的 40 个场景中，完整系统得 30 分，固定历史追问仅得 1/10。参考答案与评分有模型辅助，尚无独立人工盲评。[评测方法与局限](docs/EXPERIMENT_SUMMARY.md)解释了各组的适用范围。

## 开发与验证

```bash
# 在上面的 Python 3.11 环境运行
python -m pytest -q tests/integration/test_demo_retrieval.py tests/api
make lint
python -m pytest -q

# Node.js 22，在项目根目录执行
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend run typecheck
npm --prefix frontend run test:run
```

[持续集成模板](docs/ci.example.yml)提供 Python 和 Node.js 两组检查。维护者可在审阅后复制到 `.github/workflows/ci.yml` 启用。

仓库包含前后端源码、抽取提示词、索引与建图脚本、合成样例、测试、部署配置与汇总结果。未分发出版物、私有标注、模型权重、向量库、数据库、训练样本或逐题回执。依赖历史资料或显式开启实库的测试会标记跳过。部分研究脚本按冻结的输入数量及摘要做校验，无法在空目录重建原始研究快照。

- **配置**　从[后端示例](.env.example)和[前端示例](frontend/.env.local.example)开始。密钥只放在服务端。正式检索缺少绑定资源时会返回 503，健康检查仅代表进程可用。
- **PDF 审查**　`scripts/audit_pdfs.py` 使用 pypdf 与 pdfplumber 检查输入，生成 `pdf_audit_report.html`，不移动原文件。MinerU 云端解析由 `MINERU_ENABLED`、`MINERU_API_TOKEN` 和 `MINERU_BATCH_SIZE` 控制。
- **证据与外部调用**　`evidence_gate` 判断证据状态。启用 MCP 与 `MCP_PRE_ANSWER_ENABLED` 后可补查外部资料。`MIN_LOCAL_EVIDENCE_DOCS` 和 `MIN_EXTERNAL_EVIDENCE_ITEMS` 均须 >=1。外部文本按 `untrusted quoted evidence` 处理，最终响应包含 `trust_report`。启用外部服务前请确认数据权限和费用。
- **功能范围**　[模块和接口清单](docs/MODULE_STATUS.md)区分本地实测、合成验证与可选功能。RAGAS 评测接口和本次离线计分是两条独立路径。详见[提示词说明](docs/PROMPT_CARD.md)。

## English

NaCathode is a research implementation of evidence-grounded document QA for sodium-ion cathode literature. It combines hierarchical document chunks, dense and sparse retrieval, Neo4j queries and a LangGraph workflow. Run `python -m scripts.demo_retrieval` after installation for a small synthetic example. The research corpus, model weights and database snapshots are excluded.

[MIT License](LICENSE) · [Citation](CITATION.cff) · [Earlier SIB-CKG release](https://github.com/hdk789456123/SIB-CKG)
