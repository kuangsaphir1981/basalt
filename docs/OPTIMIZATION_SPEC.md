# Basalt Desktop 智能优化方案（基于官方文档 + 本机实测）

> 依据：`github.com/kuangsaphir1981/basalt` 的 `docs/models/*`、`docs/configuration/index.md`
> （仓库 commit `695c8ab`，2026-12-04 读取）+ 本机 RTX 5070 Ti 16GB 实测（2026-12-04）。

## 一、官方文档揭示的核心认知（先纠正几个误区）

### 1. Basalt 的性能来自「专家分层」，不是单纯量化

官方设计：MoE 模型的专家按「路由热度」分三层摆放——
- **主卡 VRAM**：最常路由的专家（= `expert-cache` 计数）；
- **系统 RAM（page-locked）**：次要专家，CPU 计算；
- **文件/SSD**：最冷专家，按行读取（RAM 不足时）。

`expert-cache` 是**每层专家数**（DeepSeek 文档明确 "count per all layers, divided by layer count"），
不是全局总量。设 `auto` 时引擎按「权重 + 会话 + reserve」后剩余显存自适应填满；设具体数字则**精确执行，装不下就拒绝启动**。

### 2. 上下文窗口的真实瓶颈是 KV 显存，不是模型文档上限

每个模型有「文档上限」（Inkling 1,048,576 / Gemma 262,144），但能否启动取决于 KV 是否装得进显存。
官方给出的每位置 KV 成本（Inkling，`docs/models/inkling2.md`）：

| KV 格式 | 每位置 | 8 个全注意力 visit |
|---|---|---|
| fp16 | 32 KiB | 默认 |
| int8 | 18 KiB | 18 KiB/pos + drafter 2.06 KiB |
| fp8 | 16 KiB | E4M3 unit-scale |
| **nvfp4** | **10 KiB** | 最快且最省 |

模型版本还有 **elastic KV**（context > 32K 时只预置前 32K，其余按需从专家层级借），
但注意：**Inkling 不支持 `--vram-elastic`**（官方明确 "No `--vram-elastic` ... is needed or accepted"），
它的弹性靠专家副本搬迁实现。

### 3. `--kv-resident` 只对少数模型有效（之前的误区）

官方 `docs/configuration/index.md`：`kv-resident` **仅 Flash-Next 和 Qwen3.8-27B 支持**。
- Gemma4 实测报 `unknown argument` — 与官方一致，不是配置问题；
- Inkling 也不需要（它的专家副本机制代替了 KV 流式）；
- Qwen3.8-27B 支持，但官方警告：**每个放到 RAM 的位置让每个 token 多读 33 KiB 总线**，decode 急剧变慢（200K 位置在 RAM 时 3.1 tok/s vs 全在卡上 45.4）。

### 4. 官方内置三层工具，各司其职

| 工具 | 作用 | 局限 |
|---|---|---|
| `suggest`（我们按显存算） | 秒出、离线、给「能启动」的配置 | 估算，未必最快 |
| `basalt-probe`（官方实测） | 测**本机硬件**参数（pool-workers / adapt-every 等），与模型无关 | 部分模型运行时未开放接口（如 Inkling "has no probe"），属正常现象；**不是「不支持官方优化」**——按模型的官方推荐配置由 `suggest` 给出 |
| `basalt-bench`（我们新集成） | 真实 decode tok/s，找最快配置 | 独占显卡、每配置 1-3 分钟 |

三者互补——没有谁替代谁。这正是我们 UI 里三块并存的原因。

## 二、优化决策树（按模型 × 显存，给「一键优化」用）

```
输入：模型文件名 + 显存总量 + 内存总量 → 输出：推荐配置 + 理由
```

### 第 1 步：识别模型族（从文件名匹配）

| 族 | 代表文件 | 类型 | 文档上限 | 支持 KV | 默认 KV |
|---|---|---|---|---|---|
| Inkling | `Inkling-2-Mini-*` | MoE, 24 层循环 48 visit | 1,048,576 | fp16/fp8/int8/nvfp4 | fp16 |
| Gemma4 | `Gemma-4-31B` / `26B-A4B` / `12B` | 31B/12B dense, 26B MoE | 262,144 | fp16/fp8 | fp16 |
| Qwen3.8-27B | `Qwen3.8-27B-QUASAR-*` | dense | 262,144 | fp16/int8/nvfp4/k8v5 | fp16 |
| Flash-Next | `Qwen3.8-FN-*` | MoE | 262,144 | fp16/int8/q4_0/k8v4/k8v5 | fp16 |
| DeepSeek | `DeepSeek-V4.1-Flash-*` | MoE | 1,048,576 | fp8/fp16 | fp8 |
| Hy4 | `Hy4-flash-NVFP4` | MoE | 1,048,576 | fp16/fp8 | fp16 |
| ERNIE | `ERNIE-5.5-*` | MoE | 1,048,576 | fp8/fp16 | fp8 |
| GLM | `GLM-5.3-Flash-*` | MoE | pack 自带 | fp16 | fp16 |

### 第 2 步：显存可行性检查（决定能不能启动）

**关键规则**：dense 模型权重必须全部在卡上；MoE 模型专家可 spill 到 RAM。

- **dense 权重 > 显存** → 直接判不可加载。例：Gemma-4-31B（24.3 GiB）在 16GB 卡上无解（官方原话 "The 31B's weights do not fit a 16 GB card"），本机 16 种参数组合实测全部失败，与此一致。
- **MoE 专家可 spill** → 只要 dense 部分 + KV + reserve 装得下就能启动，代价是 CPU 算溢出专家变慢。
- 显存计算公式（来自官方 + 本机校准）：
  ```
  usable = VRAM_total - fixed_card(dense权重 + drafter + vision + 共享缓冲)
  max_context = min(floor((usable - reserve) / kv_bytes_per_pos), 文档上限)
  ```
  本机 Inkling 校准：`fixed_card ≈ 11224 MiB`（含 1 GiB reserve），`kv_bytes_per_pos = 10 KiB (nvfp4)` → 16GB 卡安全值 524288。
  ⚠️ **2026-12-04 修订**：安全值只回答「能装下」，不回答「最快」。本机 bench 实测 131072+ec1600+vr300 = 95.9 tok/s，而 524288 = 44.0 tok/s（慢近一倍，KV 在显存里读取开销）。**本机推荐档改为 131072（最快），524288 仅作为显式长上下文高级选项**（Agent 需要 ≥524K 时手动切换）。

### 第 3 步：KV 精度选择（速度 vs 上下文的经典权衡）

优先级由目标决定：
- **要最快 decode**：选该模型支持的最低精度。Inkling → `nvfp4`（10 KiB/pos）；Qwen3.8-27B → `nvfp4`；Flash-Next → `k8v4`/`k8v5`；Hy4/DeepSeek/ERNIE → `fp8`。
- **要最长上下文**：同样低精度 KV 让同样显存装下更多位置；若仍不够，Qwen3.8-27B/Flash-Next 可用 `kv-resident` 把 KV 放 RAM（**代价：decode 变慢，官方实测 200K 位置在 RAM 时 3.1 tok/s**）。
- **Gemma4 特例**：只支持 fp8/fp16；16GB 卡的 26B-A4B 用 fp8 可在 262144 上下文放 83/128 专家（fp16 只 71/128）。

### 第 4 步：`expert-cache` 选择（MoE 加速的核心旋钮）

- **官方默认 `auto`**：适合多数用户，无需手填。
- **本机 Inkling 实测**：`1600` 比 `1200` 快 30-40%（95.9 vs 60.5 tok/s）；`1800` 在 16GB 上超显存预留。故本机推荐 `1600`。
- **其它模型**：先留 `auto`，用 `basalt-bench` 实测再定（这正是我们新集成的「实测最快配置」功能）。

### 第 5 步：多卡模式（如果 >1 张卡）

官方提供 `peer` / `split` / `tensor`（多数模型拒绝 tensor）：
- 单卡够用就**别拆**——官方 Inkling 文档："at default settings one card is the fastest setup up to 1M tokens"；split 比单卡慢约 25%。
- 只有「单卡装不下」时才 split；「有快卡 + 慢卡」用 peer（Fast 卡跑所有层，慢卡当专家 peer）。
- **同款显卡实测参考**：官方 ERNIE-5.5-Flash 用 **2× RTX 5070 Ti 16GB + 192GB RAM**（`gpu-mode peer`、`kv fp8`）实测 decode conv 36.9-40.5 / struct 87.6-88.8 / prose 45.3-46.4 tok/s，加载 152.6 GiB 需 38-46s。若本机未来加装第二张 5070 Ti，这是可直接对标的基线。
- 本项目当前 UI 暂不暴露多卡模式（用户单卡），先记录为未来扩展点。

### 第 6 步：其它实战要点

- **`fit-max-tokens: true`**：避免 WorkBuddy 等 agent 发大 `max_tokens` 时 400（本机已修的 bug）。
- **`vision: dynamic`**：不占常驻显存，图片请求时临时借用；已设。
- **drafter（`--spec`）**：默认开，输出与普通 decode 完全一致（speculative decoding 无损）；不要关。
- **lossy flags**（`--relaxed-drafting`/`--route-prior`/`--route-tail-skip`）：会改变输出，默认关；追求极限速度才碰，且需向用户说明。
- **RAM 足够时**：MoE 专家全部放 RAM（96GB 本机足够）→ 官方描述为 "the fastest setup"，比文件读取快得多（DeepSeek 实测 172.8GiB 专家在 SSD 时只有 2.8 tok/s，全在 RAM 则快 40 倍）。

## 三、落到本项目「一键优化」的具体改造清单

基于以上官方认知，我们现有的实现需要对账：

> **2026-12-04 已按本清单实际改码并构建新包**（`*_compat.exe`），逐条落地状态如下。

| 模块 | 现状 | 调整结果 |
|---|---|---|
| `suggest.rs` 的 KNOWN 表 | 已覆盖 9 个模型族 + 显存公式 | ✅ 保留；**新增 `loadable` / `incompatibleReason` 结构化字段**，31B dense 在 <28GB 卡上明确判不可加载（非文字警告） |
| `suggest.rs` 的 Gemma 警告 | 已有 "31B 需 32GB 卡" | ✅ 升级为「⛔ 本机不可运行」+ 替代建议（26B-A4B / 12B） |
| `suggest.rs` 的 Inkling 档位 | 推荐 524288 / nvfp4 / ec1600 / reserve 留空 | ✅ **改为 131072 / nvfp4 / ec1600 / reserve 300（bench 最快档）**；`vramReserveOfficial`(1024) / `vramReserveFastest`(300) 双值字段保留，UI 同时显示官方默认与本机实测 |
| `bench.rs` 的模型档位 | 按族选 KV，网格扫描 | ✅ 保留；Gemma 不可加载时全部跳过；**KV 现为多值数组维度** |
| `bench.rs` 的 KV 支持 | Gemma fp8、Inkling nvfp4、Flash int8 | ✅ **Flash-Next 改为 k8v4/k8v5/int8 三候选**（官方 816/928/1056 B/cell）；**Qwen3.8-27B 拆出独立档，nvfp4 优先**；DeepSeek/Hy4/ERNIE/GLM 归 fp8 档 |
| UI 展示 | 「按显存估算」+「实测最快配置」+「官方 probe」三块 | ✅ 保留三层；**模型卡片参考 strata 改为「版本名 + 下载体积 + 所需显存」下拉，不兼容版本标 ⛔ 且禁用下载；已下载列表也标红；不可运行模型拒绝应用/实测** |
| 多卡模式 | 未暴露 | 📌 未来扩展（官方支持 peer/split，需 UI 增加 gpu/gpu-mode 选择） |

## 四、本机（RTX 5070 Ti 16GB + 96GB RAM）最终建议配置表

| 模型 | 能否加载 | 推荐 KV | 推荐 max-context | expert-cache | 备注 |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | ✅ | nvfp4 | **131072**（最快，默认推荐）或 524288（最长，手动高级选项） | 1600 | 实测 131072+ec1600+vr300 = 95.9 tok/s；已应用此配置 |
| Gemma-4-31B | ❌ | — | — | — | 24.3GiB dense 权重装不进 16GB 卡，无解 |
| Hy4-flash | ⚠️ 可启动但很慢 | fp8 | 131072（当前） | 1200（当前） | 2026-12-05 实测能启动、仅 2 warn 但约 10 tok/s；warn「2337 experts on SSD (8.7 GiB)」= 专家溢出到 SSD 是瓶颈，需 32GB+ 卡或双 16GB `--gpu 0,1 --gpu-mode peer`；调 KV/上下文救不回速度 |

## 五、给用户的核心结论

1. **官方优化 = 「按显存定上下文 + 按模型选 KV + 按热度缓存专家」**，三件事缺一不可。
2. **不是上下文越大越好**：Inkling 在本机 131072 比 524288 快近一倍（95.9 vs 44 tok/s），长上下文的 KV 开销拖慢 decode；**默认推荐档就是 131072**，524288 仅作显式高级选项。
3. **dense 模型权重超显存 = 无解**（Gemma-31B），别浪费时间调参；MoE 才能靠 RAM spill 救。
4. **低精度 KV 是免费午餐**：Inkling nvfp4 比 fp16 省 3 倍显存且更快，官方推荐。
5. **官方默认 vs 本机实测冲突时信实测**：`expert-cache` 官方 auto、本机 1600 更快；这正是「实测最快配置」按钮存在的意义。
6. **本项目的三层 UI（估算 / 实测 / probe）与官方工具链一一对应**，设计方向正确。
7. **probe 不是「按模型优化」**：官方 probe 只测机器硬件参数，与模型无关；每个模型的官方推荐配置（KV 族 / 上下文上限 / expert-cache）在 `suggest.rs` 中，切换模型即时算出。个别模型报 "has no probe" 不代表没有官方优化方案。
8. **Hy4-flash 慢的根因是专家 spill 到 SSD**（2026-12-05 实测）：16GB 单卡可启动、仅 2 warn，但约 10 tok/s；warn 明确提示「2337 experts on SSD (8.7 GiB) · --gpu 0,1 --gpu-mode peer」。这是硬件配置问题，调 KV / 上下文 / expert-cache 无效，需 32GB+ 卡或双卡 peer。
