# 本机检索、演示与部署

本页记录具备完整研究数据时的部署方式。首次使用源码请先运行 `python -m scripts.demo_retrieval`。`sib-rag-py311` 是原研究环境的名称，可替换成本地 Python 3.11 环境。已有数据的机器可以直接做离线演示。新检出需先按[项目首页](../README.md)准备依赖，另行配置本机数据资源。

## 1　检查全库绑定

[全库配置](../config/retrieval-full.json)由[应用容器](../backend/config/containers.py)读取。先核对清单与资源，再启动前端和后端。

| 资源 | 本机要求 |
| --- | --- |
| 语料与编码 | `outputs/indices/structured-rc3/{corpus,encoding,index}` 与 `inputs/reviews.json` 完整。保留原始论文、MinerU 文件和清单引用的相对链接。 |
| 检索 | `structured_rc3` 集合。BGE-M3、对应分词器和 bge-reranker-v2-m3 的本机快照路径见配置。 |
| 图谱 | `outputs/stage4-v6/neo4j-g3-rc1` 及 [P0644 排除清单](../config/pdf-extraction-exclusions.json)。快照、索引和排除清单均有固定摘要。 |
| Neo4j | 本机实例 `sib-neo4j`，宿主机 `bolt://127.0.0.1:27687`。需要已配置的本机数据库凭据。 |
| 以图搜图 | 独立图片索引与 Chinese-CLIP 缓存。全库文本检索成功不能证明图片查询可用。 |

已有 Neo4j 时先用 `docker compose --profile kg ps` 查看状态。需要启动已有服务时执行 `docker compose --profile kg up -d neo4j`。空库需另行导入和验证，`make kg` 只校验或准备 G3 文件。谨防将写入式测试指向业务数据库。

### 已有工作区的名称与数据绑定

NaCathode 的默认包名为 `nacathode`。既有安装沿用原来的物理目录、MySQL 库名和 Neo4j 网络。索引清单及审计记录含原绝对路径，挪动目录前需先迁移并验证这些绑定。现有数据库连接请保留本机 `MYSQL_DB`，新建数据库时才使用示例默认值。Git 远程地址与引用的仓库位置单独管理。

## 短文本抽取工具

在“材料研究 → 短文本抽取”提交一个指标和一段英文原文。后端 `POST /tasks/extract-text` 只接受 `property` 和 `excerpt`。可选指标为 `specific_capacity` 和 `capacity_retention`，原文最多 1,100 字符。返回 `measurements` 数组，包含样品名、指标、数值、单位、倍率与循环次数。仅展示模型结果，不写入图谱。

- 默认 `SHORT_TEXT_14B_MODEL` 为空，接口返回 503。离线演示脚本强制关闭此项。本轮按量服务已下线，保留的训练模型不能直接作为服务调用。
- 经授权重新按量部署本轮 14B 后，在后端环境将 `SHORT_TEXT_14B_MODEL` 设为该部署的调用名，使用与之匹配的 `EXTRACTION_BASE_URL` 和 `EXTRACTION_API_KEY`，重启常规后端。保留原 `EXTRACTION_MODEL`。仅在受控访问环境启用，提交原文会产生费用。
- 只发送本次片段与指定指标的指令，温度 0，关闭思考，输出上限 768 tokens。未报告指标可返回空数组，输入不合规返回 422，模型调用失败、截断或结构异常返回 502。不会自动重发或改用 Plus。清空部署名并重启后端即可停用入口，云端资源需另行管理。

## 2　离线演示

```bash
conda activate sib-rag-py311
export API_RETRIEVAL_PROFILE=config/retrieval-full.json
export GRAPH_QUERY_ENABLED=true
export GRAPH_QUERY_TEXT2CYPHER=false
NEXT_TELEMETRY_DISABLED=1 npm --prefix frontend run build
python -m scripts.run_local_demo --check
python -m scripts.run_local_demo
```

[演示脚本](../scripts/run_local_demo.py)监听本机回环地址，关闭外部生成、HyDE、CRAG、Self-RAG、模型裁判、原生 Text2Cypher、MCP 和外部追踪。`--check` 经前端代理检查首页、发布绑定和 P0101 图谱，然后退出。正式演示打开终端打印的地址，按 Ctrl+C 停止。前端代码没有改动且存在有效生产构建时可复用。

- 在图谱面板查 NFM-950，观察来源标识。到材料研究对比 NFM-950 与 NFM-1000。未加条件时全库分别有 4 和 6 条比容量记录，包含 P1081。仅 P0109 分别有 3 和 5 条。界面每组最多列 5 条。限定 1 C、200 圈、2.0–4.0 V，P0109 应分别返回 94 和 102 mAh/g。
- 按 25 °C 筛选 Na-LNM，展开测量和原始证据。下载 CSV 或 JSONL，均应有 30,852 条记录。GraphML 应有 43,010 个节点、101,496 条边。
- 上传已入库图片检查缩略图。原图首位可验证服务已通，评价相似图片排序需排除自身。

## 3　启用已配置模型的日常服务

下面的方式读取本机配置，可能发送问题与文献片段并产生费用。外部模型、联网工具及追踪应逐项确认。仅做离线演示时跳过本节。

```bash
# 终端一
conda activate sib-rag-py311
API_RETRIEVAL_PROFILE=config/retrieval-full.json GRAPH_QUERY_ENABLED=true GRAPH_QUERY_TEXT2CYPHER=false python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

```bash
# 终端二
BACKEND_URL=http://127.0.0.1:8000 npm --prefix frontend run dev -- --hostname 127.0.0.1
```

使用前端打印的地址。后端启用 `API_AUTH_ENABLED=true` 时，前端服务端 `BACKEND_API_AUTH_TOKEN` 需与 `API_AUTH_TOKEN` 相同。参考[后端示例](../.env.example)和[前端示例](../frontend/.env.local.example)。凭据只保存在本机。两个终端分别按 Ctrl+C 停止。更改运行配置后重启对应进程。

## 4　Docker 验收栈

先检查 Docker、业务 Neo4j 所在的 Compose 网络（默认按项目目录名生成，可设置 `NEO4J_DOCKER_NETWORK`）、业务 Neo4j、同版镜像和本地缓存。`python -m scripts.check_docker_retrieval_paths` 在断网临时容器中核对路径与清单，依赖本机 Python 基础镜像。它不做完整部署或检索。

默认 Compose 没有全库挂载。以下专用栈按原路径只读挂载数据，给 Chroma 使用可写副本。前端初始化可能通过 npm 下载依赖。构建、版本和历史验收范围见[交付说明](v13-results/delivery.md)。

```bash
python -m scripts.v13_local_stack up
python -m scripts.v13_local_stack ps
```

访问 [本机页面](http://127.0.0.1:3313) 和 [后端健康检查](http://127.0.0.1:8313/health)。结束时执行 `python -m scripts.v13_local_stack down`，仅关闭验收栈。

## 5　常见问题

| 现象 | 排查顺序 |
| --- | --- |
| 健康检查成功，聊天或任务 503 | 检查加载的配置、模型快照、索引、语料、编码分片、图谱摘要及排除记录。缺失时恢复对应版本，避免用旧库覆盖。 |
| 能看图谱，无法执行实库查询 | 确认面板来源、Neo4j 连接和快照一致性。实库未通过比对时仍可能看到文件快照。 |
| 明确查值时没有 HyDE | 此类查询通常跳过扩展。查执行轨迹和演示开关。 |
| 材料能查，但预测 503 | 开发模型没有发布。保持该状态，筛选和比较已有测量即可。 |
