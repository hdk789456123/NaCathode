# NaCathode 提示词卡

## PDF 测量抽取

现用提示词是 [extract_pdf_v3.md](../backend/infrastructure/ingestion/llm_extraction/prompts/extract_pdf_v3.md)。[输入构造](../backend/infrastructure/ingestion/llm_extraction/pdf_input.py)从一篇原始 PDF 生成按物理页编号的 JPEG。模型收到 `PDF page N` 标签和页图。全量建设批次使用百炼 qwen3.7-plus，开启思考，要求只返回 JSON。

| 需要保留的内容 | 处理约定 |
| --- | --- |
| 材料与样品 | `materials` 保存原文名称、化学式、家族和掺杂等信息。区分改性样品、对照和老化状态。 |
| 实测值 | `measurements` 分别保存比容量、容量保持率、平均放电电压、首次库仑效率、能量密度和扩散系数。保留原值、标准单位、样品和电池类型。 |
| 实验条件 | 分列电流密度、倍率、电压下限和上限、循环数、测试温度。不从倍率推算电流密度，不把合成温度当作测试温度。未知填 `null`，明确的零保留。 |
| 证据 | `evidence_page` 与 `evidence_quote` 指向测量。跨段条件在 `condition_evidence` 中附页码、引文与适用字段。不同条件下的相同数值分别记录。 |
| 排除范围 | 不估读曲线，不使用理论值、文献比较值和无法归属正极的结果。找不到符合条件的记录允许返回空数组。 |

例如，方法页仅写“室温”时，温度数值留空。如果同一测试另有明确 23 °C 的说明，记录 23 并保存该页条件引文。若只知道 0.5 C，电流密度仍然未知。

[输出处理](../backend/infrastructure/ingestion/llm_extraction/runner.py)的 PDF 版本为 `r2_pdf_direct_v6`。系统按模型返回记录导入，保留解析、格式和来源信息，不用旧版逐条文本匹配筛除测量。响应无法解析、空数组与存在记录分别登记。图谱的条件恢复、问答的证据核验和实验的计分各自独立。

## 其他模板的适用范围

| 文件 | 用途 |
| --- | --- |
| [extract_v3](../backend/infrastructure/ingestion/llm_extraction/prompts/extract_v3.md) | 结构化文本抽取。v1.3 的正文对照与 PDF 组分开统计。 |
| [extract_v1](../backend/infrastructure/ingestion/llm_extraction/prompts/extract_v1.md)、[extract_v2](../backend/infrastructure/ingestion/llm_extraction/prompts/extract_v2.md) | 历史抽取与回放。不要覆盖 PDF 版本下的回执。 |
| [screen_v1](../backend/infrastructure/ingestion/llm_extraction/prompts/screen_v1.md) | 论文类别筛选。 |
| [figure_v1](../backend/infrastructure/ingestion/llm_extraction/prompts/figure_v1.md) | 图片理解样本。坐标和数值读数仍需对照原图。 |

## 主系统问答

- [通用提示](../backend/infrastructure/ai/prompts.py)与[规划器](../backend/infrastructure/research/planning.py)负责问题理解、上下文和任务拆分。HyDE 生成的假设文本用于召回，不能作为论文引文。
- [图查询](../backend/infrastructure/tools/text2cypher.py)有单独示例和结构约束。本机演示明确关闭原生生成，使用 Neo4j 参数化模板。
- [生成](../backend/infrastructure/research/answering.py)与[核验](../backend/infrastructure/research/verification.py)处理证据、冲突和不确定性。MCP 外部资料只作为引文。检查回答时连同 `trust_report` 和引用一起看。

## 复现实验

v1.3 指定论文数值题使用 qwen4-max 生成、deepseek-v4.1-flash 评阅，温度 0，关闭思考。Q6 增加逐条件提示和选中记录的投影检查。题目限定来源，未逐题运行完整 LangGraph。见[交付说明](v13-results/delivery.md)。

复算沿用原始响应。修改提示词时另存版本、输入摘要、模型、思考开关、采样参数、后处理与评分规则，并为新请求单独核算用量。旧批次的许可不延续到新实验。
