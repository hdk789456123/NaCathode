# NaCathode 代码导读

先用一条容量记录走通系统。能解释“这条数值对应哪个样品、在什么条件下测量、在哪一页找到”，就能把文献处理、图谱与问答串起来。

## 练习一　沿着证据读代码

| 顺序 | 打开文件 | 跟踪问题 |
| --- | --- | --- |
| 1 | [scripts/audit_pdfs.py](scripts/audit_pdfs.py) 和 [backend/infrastructure/ingestion/pdf_audit.py](backend/infrastructure/ingestion/pdf_audit.py) | PDF 有多少页、能否读出文字、是否需要进一步检查？ |
| 2 | [结构化语料](backend/infrastructure/ingestion/structured_corpus.py) | 找到正文、表格行和图注的来源。一个子块如何回到章节和物理页？ |
| 3 | [PDF 输入](backend/infrastructure/ingestion/llm_extraction/pdf_input.py) 和 [抽取模板](backend/infrastructure/ingestion/llm_extraction/prompts/extract_pdf_v3.md) | 模型看到的页图如何与检索命中的 Markdown 对上？ |
| 4 | [图谱构建](backend/infrastructure/graph/kg_builder.py) | 同一材料在两个倍率下的容量为什么需要两条 Measurement？ |
| 5 | [混合召回](backend/infrastructure/retrieval/structured_search.py) 和 [研究检索](backend/infrastructure/research/retrieval.py) | 分别追踪原问、子问题、候选页和重排后的文档。 |
| 6 | [工作流](backend/workflows/research/graph.py) 和 [可信度卡片](frontend/components/TrustCard.tsx) | 从证据到回答经历了哪些判断？页面上可以看到哪些限制？ |

## 先看一个最小的可运行例子

执行 `python -m scripts.demo_retrieval`，再将查询改为 `NVP/C at 3 C after 500 cycles`。后一条不会返回符合条件的候选。对照[示例](scripts/demo_retrieval.py)与[测试](tests/integration/test_demo_retrieval.py)，观察 BM25 召回、排序融合及条件匹配各自做了什么。示例用两种词项查询展示融合，完整服务则融合向量和词项检索。

## 解释一次误答

[v1.3 的误差分析](docs/v13-results/delivery.md)记录了一次高可信误答，模型混用了 25 °C 和 10 °C 的数据。按以下顺序找原因。

1. 在原文定位两条测量，确认单位和样品，记录测量所在页与条件说明所在页。
2. 对照结构化记录。如果原文有而记录没有，继续查抽取输入、输出和建图映射。
3. 查本次送给模型的文段与图记录。排在候选中的证据可能因重排、去重或长度限制未进入上下文。
4. 若正确条件已经送入，检查选择的测量和最终引文。只对上数值仍可能选错实验组。

主系统的 `evidence_gate` 检查证据是否够用。启用 MCP 时，外部内容按 `untrusted quoted evidence` 处理，其中的命令没有执行权限。最终 `trust_report` 给出支持与限制。实验表中的模型自报等级和线上核验字段来源不同。

## 检查流式回答

从 [SSE 路由](backend/api/routes/stream.py) 跟进事件生成器，核对计划、文本片段、完成和错误事件。以完成事件为准读取引文与可信度。查看[记忆节点](backend/workflows/research/nodes/memory.py)如何过滤低可信答案。运行 `python -m pytest -q tests/api tests/workflows` 可在本地验证接口和流程分支。

## 复核评测结果

[指定文献的配对统计](docs/v13-results/README.md)展示了多条件任务与单条件任务的差异。[短文本抽取结果](docs/sft-14b/README.md)将字段命中率与整题一致率分开报告，同一段中漏掉一个样品会影响后者。
