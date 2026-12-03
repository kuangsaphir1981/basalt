# Basalt Desktop

一个更简单的 Windows 桌面封装，用于 [Basalt](https://github.com/jesdga95/basalt) 本地大模型推理引擎。

![架构](docs/architecture.svg)

## 它解决什么问题

官方 Basalt 是命令行工具，安装需要：手动下载 zip、建 Python venv、装 CUDA 运行时、手写 `basalt_config.json`、从 HuggingFace 拉几十 GB 模型、敲命令启动。 Basalt Desktop 把这些包装成一个带图形界面的安装向导和启动器：

- **环境预检**：启动时用 `nvidia-smi` 检查显卡计算能力、驱动版本、显存、磁盘空间、Python，问题一目了然
- **一键装引擎**：从官方 GitHub release 下载 Windows 预编译包并解压，带进度条
- **模型下载**：内置官方模型清单，从 HuggingFace 流式下载，带进度和断点续传
- **配置生成**：图形化填写端口、KV 精度、GPU、模型路径，自动生成合法的 v2 配置文件
- **进程管理**：一键启动/停止 `basalt serve`，日志实时查看，Web UI 一键打开
- **自定义目录**：引擎安装目录和模型下载目录都可用原生文件夹选择器自由指定，偏好持久化保存
- **真实磁盘检测**：读取所有磁盘的真实可用空间，并优先显示模型目录所在盘
- **模型自动扫描**：递归扫描模型目录中的 `.basalt` 文件，校验 BASALTMF 文件头，识别可直接使用的模型
- **GGUF 转 .basalt**：扫描本地 GGUF 文件，转换前自动 preflight 预检，调用官方工具链转换，避免重复下载
- **aria2 加速下载**：16 连接分段下载 + 断点续传，实测 19.6GB 模型约 30 秒下完；aria2 不可用时自动回退内置下载
- **API 服务面板**：展示 Base URL、模型列表、延迟、真实请求列表，可一键复制 curl 示例并直接发起测试请求
- **API Key 管理**：随机生成 `sk-bslt-...` 密钥并保存到配置目录，支持显示/隐藏、复制、更换、移除；启动时通过 `--api-key-file` 生效，密钥不进进程列表
- **128K 上下文与会话复用**：默认 `max-context=131072`，自动裁剪过大的 `max_tokens`；支持 `x-session-id` 等会话亲和请求头
- **官方 probe 集成**：对支持的模型一键跑 `basalt-probe` 输出本机建议；Inkling 2 Mini 不支持官方 probe 时会明确说明并给出实测最优参数

## 硬件要求（无法绕开）

Basalt 只支持 NVIDIA Blackwell 架构（计算能力 12.0）：

- 显卡：RTX 50 系（如 5070 Ti / 5080 / 5090）或 PRO Blackwell
- 驱动：R580 或更新
- 系统：Windows 10 1903+ x64
- 内存：建议 32GB+（MoE 模型的专家层放在系统内存）
- 磁盘：模型文件 20GB~155GB，建议 60GB+ 可用空间

**不满足条件的机器，桌面版会在环境检测页明确提示，不会让你对着 CUDA 报错猜原因。**

## 开发

前置：Node 22+、Rust 1.77+、Python 3.10+、Windows 10 1903+ x64。

```bash
npm install                      # 安装 Tauri CLI
cd src-tauri && cargo check      # 校验 Rust 后端
cd .. && npm run tauri dev       # 启动开发模式
```

项目结构：

```
basalt-desktop/
├── src-tauri/
│   ├── src/
│   │   ├── main.rs       # 入口
│   │   ├── lib.rs        # Tauri 应用与命令注册
│   │   ├── state.rs      # 全局状态（子进程、数据目录）
│   │   ├── gpu.rs        # 环境检测（nvidia-smi）
│   │   ├── engine.rs     # 引擎包下载与解压
│   │   ├── models.rs     # 模型清单与下载
│   │   └── service.rs    # 配置生成与进程管理
│   ├── icons/            # 应用图标
│   └── tauri.conf.json
├── frontend/             # 纯静态 HTML/CSS/JS 启动器界面
├── scripts/              # 图标生成等辅助脚本
└── README.md
```

数据目录：`%APPDATA%\com.basalt.desktop\`，包含 `engines/`、`models/`、`configs/`、`logs/` 四个子目录，以及保存目录偏好的 `settings.json`。

**自定义存储位置**：在「存储设置」页面，用「浏览...」按钮选择引擎目录和模型目录，保存后即生效。模型文件很大，建议放到 D 盘等非系统盘。留空则恢复默认位置。注意：修改目录后已下载的文件不会自动迁移，需手动移动或重新下载。

## 打包

```bash
npm install               # 首次构建
npm run tauri build       # 生成 NSIS 安装包
```

产物位置：

- 独立可执行程序：`src-tauri/target/release/basalt-desktop.exe`
- Windows 安装包：`src-tauri/target/release/bundle/nsis/Basalt Desktop_0.1.2_x64-setup.exe`
- MSI 包（若本机具备 WiX Toolset）：`src-tauri/target/release/bundle/msi/`

也可以直接双击 `scripts/build.bat`。

## 低显存显卡运行（核心设计）

Basalt 的核心理念：**大模型不必全部塞进显存，放不下的 MoE 专家会自动转移到系统内存，由 CPU 计算**。因此 16GB 显卡也能跑 18GB+ 的模型。桌面版不会脱离这个核心，而是把它做成可调参数。

桌面版在「启动控制」页提供 **⚡ 16GB 显卡低显存预设**。预设会按模型路径自动选择参数：

| 参数 | 通用模型 | Inkling 2 Mini | 作用 |
| --- | --- | --- | --- |
| `expert-cache` | 1200 | **1600** | 驻留显存的专家数；其余卸载到内存（**最关键**） |
| `vram-reserve-mib` | 300 | 300 | CUDA 内核预留显存 |
| `kv` | nvfp4 | nvfp4 | KV cache 最低精度，约 10 KiB/位置 |
| `max-context` | 131072 | 131072 | 128K，兼容长时间 Agent 对话 |
| `vision` | dynamic | dynamic | 图像输入；`dynamic` 平时不占显存，仅处理图片时借用专家缓存 |
| `fit-max-tokens` | true | true | Agent 传入过大 `max_tokens` 时自动裁剪，避免 400 |

**为什么必须设置 `expert-cache`**：不设置时引擎 `auto` 模式会尽量把专家放显存，16GB 卡计算后 KV pool 分不到空间，报 `0 MiB are left beside the weights`。显式指定 `expert-cache` 强制专家卸载到内存，这是官方文档里低显存运行的推荐做法。

### Inkling 2 Mini 实测（RTX 5070 Ti 16GB，128K 上下文）

| `expert-cache` | 显存 / 内存 | expert hit | 短请求速度 | 结果 |
| --- | --- | --- | --- | --- |
| 1200 | 6.7 GiB / 10.3 GiB | ~75% | 69-88 tok/s | 可运行，偏保守 |
| **1600** | **8.6 GiB / 8.4 GiB** | **~86%** | **102-144 tok/s** | **最优，提升约 40-50%** |
| 1800 / 2000 | 加载失败 | — | — | 128K 下显存预留不足 |

70,422 token 长提示词实测仍返回 200，decode 约 112.7 tok/s。当前桌面版已把 Inkling 预设写为 1600；其他模型仍使用保守的 1200。

官方参考：[Inkling 2 Mini Limits](https://github.com/kuangsaphir1981/basalt/blob/main/docs/models/inkling2.md#limits) 明确记载 RTX 5060 Ti（同为 16GB）+ 约 1100 专家在 RAM 可跑。

## 运行环境依赖（首次启动需补齐）

官方 Windows 引擎包**不含 CUDA 库和 Python 环境**。桌面版「引擎安装」页的**一键补齐运行环境**会自动完成：

1. 从 NVIDIA 官方 redist 下载 cuBLAS 13.0.2（`cublas64_13.dll` / `cublasLt64_13.dll`，带 SHA256 校验）
2. 从显卡驱动目录复制 `nvcudart_hybrid64.dll`
3. 创建 `.venv` 并安装 `requirements.txt`

补齐后引擎才能从"缺 DLL 崩溃（退出码 0xC0000135）"变成正常启动。

## 模型完整性与断点续传

「模型管理」页的已下载模型会**校验完整性**：读取 `.basalt` 文件头声明的大小与实际文件大小对比。未下载完的模型显示实际进度百分比（如 `未完成 93.9%`），并提供**续传**按钮从断点继续下载，不再误标为"可用"。

## GGUF 转换说明

在「模型管理」页底部会列出模型目录里所有 `.gguf` 文件，点「预检并转换」：

1. 先跑官方 `convert.py --dry-run` 预检，几秒内判断是否可转，**不会白等几十分钟**
2. 预检通过后调用官方工具链转换，实时显示日志
3. 转换完成后模型自动出现在「已下载的模型」列表

**转换限制（实测）**：Basalt 只支持特定架构，且要求 embedding/head 为 BF16/F16/F32。第三方重度量化版通常无法转换：

- IQ2_XXS / IQ3_S 等量化的 head 多为 Q5_K → 不满足精度要求
- 第三方量化可能缺失专家张量（`ffn_*_exps.weight`）
- 分片模型必须所有分片齐全

能转换的典型情况：官方/社区发布的 BF16/F16 GGUF、完整分片、含专家张量的 MoE 模型。转换出的包比官方优化包慢。

## 下载加速与断点续传

模型下载由内置 aria2 引擎驱动（首次使用时自动获取，5MB）：

- **16 连接分段**：单文件切成 16 段并行下载，实测 19.6GB 模型约 30 秒（取决于带宽）
- **断点续传**：网络中断后重新点下载，从已下载部分继续，不重头开始
- **自动回退**：aria2 不可用时使用内置 HTTP 下载，也支持 Range 续传

下载进度条会实时显示速度、连接数和使用的引擎。

## API 服务与 Agent 接入

「API 服务」页提供 OpenAI 兼容接口信息：

- Base URL：`http://127.0.0.1:8080/v1`
- Models：`/v1/models`
- Chat：`/v1/chat/completions`
- 状态检测、延迟显示、请求列表（来自引擎真实 stats）
- 测试请求与自动生成的 curl 示例

启用 API Key 后，所有 `/v1/*` 请求需要 `Authorization: Bearer <key>` 或 `x-api-key`。密钥通过 `--api-key-file` 传入，不会出现在进程命令行中。修改密钥后需重启引擎。

长时间 Agent 对话建议同时设置会话亲和请求头，例如 `x-session-id`、`x-llm-flow-id`、`x-claude-code-session-id`；桌面版可测试和生成示例，实际 header 需在 Agent 客户端配置。

## 图像输入（vision）

模型能否看图取决于两件事，缺一不可：

1. **模型包自带视觉投影器**：官方 `Inkling-2-Mini-NVFP4-MX8.basalt` 内含 vision encoder + projector（BF16，约 0.6 GB），可以直接看图；自行从 GGUF 转换时若未提供 `--mmproj`，转出的包没有视觉能力。
2. **引擎配置开启 vision**：启动器「启动控制 → 高级设置 → 图像输入（vision）」。默认 `dynamic`，平时不占显存，仅在编码图片时借用专家缓存槽位，编码后原样归还。其他选项：`off`（关闭，API 会返回 `400 this server was started without image input`）、`cpu`（慢）、`0`（主卡独立编码器）。

低显存预设和默认配置都已启用 `dynamic`，重启引擎后即可发送图片。请求格式用 OpenAI 兼容的 content blocks：

```json
{"model": "Inkling-2-Mini-NVFP4-MX8", "messages": [{"role": "user", "content": [
  {"type": "text", "text": "描述这张图"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
]}]}
```

注意：图片不能放在 system prompt 里；单张图上限 64 兆像素、32 MiB；Inkling 2 Mini 不支持视频输入。

## 已知限制

- 当前版本不在安装包内捆绑 CUDA 13 运行时，需要用户已安装 R580+ 驱动（Basalt 官方 release 包也不含 CUDA 库）
- 官方 `basalt-probe` 仅支持带 adaptive tier 的模型；Inkling 2 Mini 会返回 `has no probe`，桌面版会明确说明并显示实测最优参数
- 模型下载使用 HuggingFace 直连，国内网络可能需要代理
- Windows 上接屏显卡可能触发 TDR，需按官方提示调整注册表 `TdrDelay`
- 本项目是社区封装，不代表 Basalt 官方

## 许可

MIT。Basalt 引擎本身也是 MIT，见 https://github.com/jesdga95/basalt 。
