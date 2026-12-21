# MedResearch

Evidence-Grounded Multi-Agent System for Medical Literature Research

## 项目简介

MedResearch 面向医学文献调研。输入研究问题后，系统从 PubMed 获取文献元数据和摘要，逐篇提取研究结论，核对引文，再生成包含支持性发现、不确定性、研究局限和参考文献的结构化报告。

系统将**证据审核**与**报告发布**分开。Review 检查研究主张能否追溯到本次检索的文献，具备权限的人工审批人决定是否允许发布当前版本。报告供科研人员复核，审批不代表医学专家对结论有效性的背书。

## 系统架构

```mermaid
flowchart TD
    Q[研究问题] --> API[FastAPI 身份认证与幂等提交]
    API --> RQ[Redis / RQ 队列]
    RQ --> W[Worker 与任务调度]
    W --> R[Research 研究分析]
    R -->|确定性检索或工具调用| P[PubMed 检索工具]
    P --> E[(EvidenceBundle 证据快照)]
    E -->|标题、摘要及 PMID| R
    C[本地 PDF 混合检索与历史记忆] -. 可选辅助线索 .-> R
    R -->|逐篇主张与原文摘录| V[Review 证据审核]
    E --> V
    V -->|通过审核的主张| A[Analysis 综合分析]
    V -->|未通过| X[隔离问题批次或阻断下游]
    E --> A
    A --> D[结构化研究报告]
    D --> H{人工发布审批}
    H -->|批准且版本一致| F[JSON / Markdown 导出]
    H -->|未批准或版本失效| B[禁止正式导出]
```

一个 Workflow 关联各阶段的 Run ID。Worker 按任务依赖执行，阶段进度通过 SSE 推送。客户端断线后可用 `Last-Event-ID` 续传，最终执行结果以持久化的 Workflow 和 Run 状态为准。

## 核心特性

- **检索与工具调用**　默认按确定性流程检索 PubMed。可选模式允许 Research 自主提出工具调用，Worker 通过专用白名单执行，支持本地 MCP 标准输入输出通信。租户、工作流身份和证据引用由应用侧绑定。
- **证据溯源**　[EvidenceStore](src/harness/orchestrator/evidence.py) 保存文献快照并校验内容哈希。Review 核对主张与原文摘录，Analysis 再检查纳入的 PMID、标题、DOI 和正文引用，拒绝未知来源。
- **混合检索与记忆**　PDF 分块保留页码、字符偏移和文本哈希。[混合检索](src/harness/orchestrator/medical_hybrid_retrieval.py) 用 RRF 融合 384 维向量和 BM25 排名，命中后回读原文。PDF 片段与历史记忆仅作为未审核线索。
- **上下文管理**　优先保留完整证据。分批 Analysis 的最终聚合输入超过 58,000 字节时，切换到[确定性本地聚合](src/harness/agents/analysis_batches.py)，该聚合步骤不新增模型请求。
- **结构化输出**　[统一处理组件](src/harness/agents/medical_structured_output.py) 支持唯一 JSON 候选提取、围栏剥离及字符串外尾逗号修复，随后重新执行结构与业务校验。受控重新生成默认关闭，医学证据错误不会触发自动补写。
- **故障恢复与预算**　[恢复账本](src/harness/orchestrator/medical_recovery.py) 在发送前记录调用预约。结果不明时进入 `UNCERTAIN` 并禁止自动重发。可选的共享限流、熔断和精确缓存由 Redis 协调。
- **发布控制**　[人工审批](src/harness/orchestrator/medical_approval.py) 绑定报告和证据版本，禁止提交者自批。下载时重新核验发布许可及文件 SHA-256。

## 技术栈

| 层次 | 技术与实现 |
| --- | --- |
| 服务与调度 | Python 3.12、FastAPI、Redis、RQ、Docker Compose |
| 智能体编排 | [HarnessAgent](https://github.com/thepradip/HarnessAgent) 的 BaseAgent、TaskPlan、Scheduler、AgentRunner |
| 模型与工具 | LLMRouter、OpenAI 兼容接口、ToolRegistry、MCP stdio、PubMed E-utilities |
| 检索与上下文 | PyMuPDF、FastEmbed、BGE-small-en-v1.5、Chroma、BM25、RRF |
| 校验与观测 | Pydantic、SHA-256、JWT、Trace、Redis Streams、SSE |

## 快速开始

**先运行本地示例测试。** 在仓库根目录使用 Python 3.12 和支持锁文件格式 2.1 的 Poetry 2.x。首次安装需要可用的依赖源或本地缓存。

```bash
poetry env use 3.12
poetry install --with dev -E api -E workers -E openai -E vector -E ingestion -E mcp -E sql -E observe
poetry run python -m pytest tests/unit/test_analysis_structured_governance.py::test_both_agents_regenerate_in_one_workflow
```

该用例使用固定文献、模拟模型和 FakeRedis，在同一工作流中分别注入 Review 与 Analysis 的格式错误，检查额外生成额度、检索次数和恢复防重。无需模型密钥。

**可选启动本地服务。** 将 [.env.example](.env.example) 复制为本地 `.env`，为 `JWT_SECRET_KEY` 设置独立的随机签名密钥。已有配置请保留。仅在需要真实推理时配置对应模型密钥。

```bash
docker compose config --quiet
docker compose up -d --build
curl http://127.0.0.1:8000/health/live
```

服务启动后可查看 [API 文档](http://127.0.0.1:8000/docs)。通过认证后，向 `POST /research-workflows` 提交任务并设置唯一的 `Idempotency-Key`。完整三阶段任务使用 `mode=pubmed` 和 `include_analysis=true`，会访问 PubMed 并可能产生模型费用。可通过 `GET /research-workflows/{workflow_id}` 查询进度。

结束本地服务时运行 `docker compose down`。

## 测试与评测

```bash
poetry run python -m pytest tests evaluation -rs
```

向量集成测试需要设置 `HARNESS_PDF_MODEL_PATH`，指向包含校验清单和 ONNX 权重的本地 BGE 模型目录。仓库不分发权重，缺少模型时相关测试会跳过。

| 验证范围 | 已记录结果 | 统计口径 |
| --- | --- | --- |
| 发布版离线测试 | **412 项通过，0 项失败** | 首轮 384 项通过，指定本地模型后补齐 28 项，重复用例只计一次 |
| 本地服务联合验收 | **54/54 项检查通过** | 开发版历史验收，真实 HTTP、Redis 和 RQ Worker，模拟模型与 PubMed |
| 医学报告引用核对 | **18 个唯一 PMID，18 条参考文献** | 历史单次工作流，2 篇被隔离文献未进入最终报告 |
| Review 结构化输出 | **7/8 次输出有效** | 历史真实模型请求，1 次 JSON 解析失败，样本不足以估计医学准确率 |
| 三路检索对照 | **24 篇文献、47 个文本块、8 个查询** | 已生成 192 个查询与文献配对，缺少独立人工确认，尚不能判断哪种方法更优 |

公开仓库提供[检索指标实现](evaluation/retrieval_metrics.py)、[审核评分逻辑](evaluation/review_scoring.py)和合成测试。历史医学原文、模型响应及费用账本未随仓库发布。引用集合一致只能证明来源关联，医学结论是否得到充分支持仍需专业复核。
