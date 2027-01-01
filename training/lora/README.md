# 短文本测量抽取

任务使用英文片段及指定指标，要求返回 JSON 数组。输出字段包括样品、指标、值、单位、倍率和循环次数。未明示的条件留空，没有目标记录时返回空数组。

## Qwen3-14B

[数据准备](../../scripts/prepare_nacathode_14b.py)按来源论文隔离训练、验证和测试。训练 514 篇、1,816 条指令，验证 52 篇、141 条指令，测试 31 篇、74 条指令。云端 LoRA 训练配置为 3 轮、rank 32、alpha 64、dropout 0.05、batch size 16、学习率 0.0001、余弦调度。训练数据、云端部署标识和权重均未公开。

![训练和验证损失](../../docs/sft-14b/training.svg)

[离线对照](../../docs/sft-14b/README.md) · [统一提示词](../../backend/domain/measurement_prompt.py) · [服务配置](../../docs/LOCAL_RETRIEVAL.md)

## 4B 研究配置

`config_qwen3_4b.yaml` 和 `merge_and_serve.sh` 供已有自备样本与权重的 4B 本地实验使用。二者与 14B 云端训练独立。执行外部训练或推理脚本前，确认输入内容、访问权限和计费范围。
