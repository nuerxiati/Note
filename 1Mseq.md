# Agentic 1M 长序列支持
## 1. 背景与问题描述

### 1.1 业务与运行环境背景

目标是为 SWE-Marathon 这类长时、多轮、上下文可达 1M 的 agent 任务，补齐从 uni-agent 任务执行、verl/vLLM rollout 到训练的完整长序列支持，并定位、规避 1M 训练 OOM，最终在 8 机 128 卡上跑通 1M 训练 step。

* 模型：`Qwen3.5-35B-A3B-yarn4`
* 架构：Qwen3.5 MoE + Gated Delta Net（GDN）混合架构
* 并行配置：PP=8、CP=8、TP=2、EP=16
* 上下文长度：prompt 32768 + response 1015808，总长 `1048576`
* 训练框架：`verl` + Megatron/MindSpeed/Megatron-Bridge
* Rollout：vLLM + vllm-ascend

### 1.3 1M场景下的主要问题链

```mermaid
flowchart TD
    A["1M token 训练样本"] --> B["模型原生仅支持约 200K 上下文<br/>需 YaRN 外推至 1M"]
    A --> C["Megatron-Bridge THD 路径<br/>先 embedding 后 pack"]
    A --> D["GDN 长序列激活<br/>full recompute 未覆盖"]
    A --> E["GDN kernel 长 varlen 数值异常"]
    E --> F["MoE router 异常 / 路由塌缩"]
    F --> G["token 集中派发到少数专家<br/>dispatch 显存放大约 16 倍"]
    C --> H["约 8 GiB 额外峰值"]
    D --> I["多层 GDN 激活常驻<br/>backward 峰值超限"]
    G --> J["训练 OOM"]
    H --> J
    I --> J
```

## 2. 系统链路与改动分布

### 2.1 分层改动图

1M 训练的主链路可以简化为：

```text
uni-agent task / rollout
        |
        v
verl (Ray + vLLM rollout server)
        |
        v
Megatron / MindSpeed / Megatron-Bridge 训练引擎
        |
        +-- MindSpeed GatedDeltaNet 子类
        |       +-- gdn_backend -> fla_npu AscendC GDN 算子
        |
        +-- Megatron-LM 标准 Transformer / MoE / GDN 层
        |
        +-- Megatron-Bridge Qwen3.5 provider / model
        |
        v
Ascend NPU (CANN / torch_npu / triton-ascend)
```

### 2.2 正式上游 PR 与本地脚本补丁的边界

| 层次         | 改动位置                | 职责                                                                             |
| ------------ | ----------------------- | -------------------------------------------------------------------------------- |
| 任务层       | `uni-agent` PR #415     | SWE-Marathon 任务、Claude Code system prompt、OpenYuanrong 容错                  |
| 训练配置层   | `verl` PR #9410 / #9415 | 放开 YaRN 1M 校验、LCE Triton 兼容、BSHD per-token-loss 修正等                   |
| 训练执行层   | 补丁区   | 镜像内 MindSpeed/Megatron-LM/Megatron-Bridge 临时修复、GDN recompute、诊断与兜底 |
| 运行时环境层 | 脚本          | sandbox 隧道、PYTHONPATH、日志归档                                               |
| 组件升级层   | 后续工作                | `fla_npu`、Megatron-LM、Megatron-Bridge、vllm-ascend 等上游升级与最终修复        |

设计上刻意区分：

- **上游代码 PR**：通用、长期有效、可被其他用户复用的修复与优化；
- **本地脚本补丁**：依赖当前镜像版本、只对当前集群部署有效的兼容/诊断/兜底逻辑。

### 2.3 关键改动

| 改动 | 为什么改 | 改完后有什么用 | 当前判断 |
| --- | --- | --- | --- |
| `VERL_ALLOW_LONG=1` | Qwen3.5 原始位置上限 262144，但 YaRN 要服务 1M | 不改变默认校验，显式允许长上下文 | 上游保留 |
| THD 先 pack 再 embedding | 原来先构造并 clone 全量 1M embedding，额外约 8 GiB | embedding 只构造本地 CP 分片，直接砍掉全量峰值 | 有效，推荐上游 |
| GDN activation recompute | 外层 full recompute 没覆盖 GDN 层，激活常驻 | 用重算换显存，把“多层常驻”降为“单层峰值” | 当前镜像必需，Megatron-LM 新版可替代 |
| GDN 非有限值兜底 | GDN 长输入产出 NaN/Inf，继续传到 MoE router | 阻断 NaN 传播和路由塌缩引发的显存暴涨 | 临时兜底，不应上游 |
| LCE DriverConfig 兼容 | triton-ascend 3.2 没有旧代码读取的 `_active` 属性 | 修复 1M 首次 fused LCE forward 的 `AttributeError` | 上游保留 |
| uni-agent 长时稳定性 | SWE-Marathon 任务、system prompt、沙箱返回值、长上下文日志 | 让长时任务可执行、可评测、可定位 | 上游保留 |

## 3. 8 机跑通结果

关键指标：

| 指标 | 数值 |
| --- | --- |
| 节点/加速卡 | 8 节点 / 128 NPU |
| 并行配置 | PP=8、CP=8、TP=2、EP=16 |
| `global_seqlen` | `1048576` |
| `max_memory_allocated_gb` | `31.4811` |
| `max_memory_reserved_gb` | `33.3125` |
| NPU allocator 峰值 | 约 `36.55 GiB`（最高 rank 15） |
| `gen` | `~8h` |
| `update_actor` | `644.03s` |
| `update_weights` | `32.45s` |
| `step` | `690.92s` |
| 状态 | 128 rank `[NPU-MEM] state=ok`，无 OOM/NaN/Traceback |

---

## 4. 当前现状与下一步

### 4.1 已完成

- `uni-agent` 已支持 SWE-Marathon 任务、verifier reward、Claude Code 长时执行和 OpenYuanrong 容错；
- `verl` 已完成 v0.10.0 与 main 两条正式 PR；
- 8 机 128 NPU 上已跑通 1M token 训练 step；
- 关键补丁已统一收口到启动脚本，并完成组件级审计。

### 4.2 仍待解决

```mermaid
flowchart LR
    A["最高优先级<br/>升级 fla_npu"] --> B["关闭 TND 绕行与 GDN_NANFIX"]
    B --> C["重跑 1M 验证"]
    C --> D{"GDN NaN 是否消失"}
    D -->|是| E["删除临时兜底补丁"]
    D -->|否| F["GDNDUMP 定位具体算子<br/>向 fla_npu 提 issue/PR"]

    G["训练侧 YaRN 确认"] --> H["避免 rollout 与 actor 位置编码不一致"]
    I["完整 OpenYuanrong rollout 端到端验证"] --> J["验证真实任务执行到训练闭环"]
```

重点风险：

- **优先升级 `fla_npu`**：当前镜像版本偏旧，上游已移除 TND 护栏并有多项 GDN 修复；升级后再关闭兜底重新验证；
- **确认训练侧 YaRN/mRoPE 生效**：避免 vLLM rollout 使用 YaRN、而 actor 训练侧位置编码未一致生效；
- **补齐真实 rollout 闭环**：当前 8 机 1M 训练验证主要使用缓存回放样本，SWE-Marathon 的完整 OpenYuanrong rollout 仍需端到端验证；
- **跟踪上游版本演进**：Megatron-LM 新版本已有原生 GDN selective recompute，后续可替代脚本补丁。
