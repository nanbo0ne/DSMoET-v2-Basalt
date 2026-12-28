# DSMoET v2 · Basalt

**在一张 RTX PRO 6000 Blackwell 96 GB 上运行首发版 DeepSeek-V4-Flash Preview。** 包含 Windows 源码、转换器、回归测试、网页聊天、性能面板和本机 API。非官方社区移植，与 Basalt、DeepSeek 及 NVIDIA 官方发行无关。

Windows x64 · single SM120 GPU · source only. Download the [original checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1) yourself, drop its directory onto `Prepare.cmd`, then launch `Start-DSMoET-v2.cmd` after all checks pass. The converter reads local files only. No model weights, experts, compiled libraries or personal chats are distributed.

**长上下文更新**　已有 v2 单文件模型只需更新源码并重新编译。请看[预填、内存快照及单路实测](LONG_CONTEXT.md)。

## 1. 准备电脑

- Windows x64，CPU 支持 AVX2，显卡为 GPU 0 上的 RTX PRO 6000 Blackwell 96 GB。实测平台有 64 GiB 系统内存，余量较小，建议 96 GiB 以上。保留系统管理的 Windows 页面文件和足够的 SSD 扩展空间。加载前关闭其他大模型，至少留出 86.5 GiB 显存，内存下限按上下文和当前空闲显存计算。
- 安装 [CPython 3.13 x64](https://www.python.org/downloads/windows/) 标准版（含 pip、venv）、[Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/vs/older-downloads/) 的 C++ 桌面工作负载及 Windows SDK、[CUDA Toolkit 13.2](https://developer.nvidia.com/cuda-toolkit-archive) 和配套显卡驱动。测试用 CUDA 13.2.1。`CUDA_PATH` 应指向含 `bin\nvcc.exe` 的目录。
- [下载本仓库源码](https://github.com/nanbo0ne/DSMoET-v2-Basalt/archive/refs/heads/main.zip)，解压到可写的短路径，如 `D:\DSMoET-v2`。初次使用选全新目录。可先在目录中运行 `py -3.13 -I -B tools\verify_source.py`，按 `SOURCE.sha256` 检查文件。请从可信版本获取清单。
- 原始文件约 148.67 GiB，转换结果约 118.17 GiB，输出盘另留至少 10 GiB。两份同盘时为模型预留约 277 GiB，编译环境和页面文件另计。推荐输出放 NVMe，原始文件可放机械盘。

## 2. 自行下载首发版权重

任选其一，下载完整文件到同一个目录。转换器不会联网获取模型，也不会改写原始权重。

- [国内 ModelScope 文件页](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash/files)
- [Hugging Face 固定快照 60d8d707](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1)

选包含 `model-00001-of-00046.safetensors` 至 `model-00046-of-00046.safetensors` 的**这一层**目录。其中还需要 `config.json`、`generation_config.json`、`model.safetensors.index.json`、`tokenizer.json`、`tokenizer_config.json`。`tools/preview.json` 锁定 51 个文件的大小和 SHA-256。若镜像更新导致不匹配，请取固定快照。0731、Vision、V4.1、GGUF 和其他打包格式均不适用。

## 3. 填路径，自动转换和测试

把权重目录拖到 `Prepare.cmd` 上，也可双击后粘贴完整路径。默认写入程序旁的 `models`。想指定另一块盘，可在 PowerShell 运行：

```powershell
.\Prepare.cmd "X:\Preview" --output "Y:\models\Preview.basalt"
```

首次运行会建立专用 `.venv`，按哈希安装锁定的 Python 依赖，调用 `Build.cmd` 编译本地 CUDA 模块，校验原始文件，再分层生成 `.basalt`。需要离线安装依赖时，把 `DSMOET_WHEELS` 指向已有对应 wheel 的目录。中途退出可用相同命令续转，请保留 `.partial`。不要并发写同一目标。

转换后自动回读校验，在临时回环端口实际加载，检查网页、API、两道固定中文贪心输出和流式思考，再卸载。通过后才写入 `acceptance.json` 和 `model.path`。这是可复现性与功能检查，不能证明量化后所有输出与官方模型相同。已有本项目的完整 v2 包可直接运行 `.\Prepare.cmd "Y:\models\Preview.basalt"` 重新验收。只有在理解不同编译环境的文本差异后，才考虑 `--allow-drift` 放宽贪心文本匹配，其他功能测试仍会运行。

## 4. 网页与 API

双击 `Start-DSMoET-v2.cmd`，浏览器会打开 [本机聊天页](http://127.0.0.1:18196/)。点击加载或发第一条消息，冷启动需要等待。后台客户端可运行 `.\Start-DSMoET-v2.cmd --load --no-browser`，待 `/health` 返回 ready。服务仅供本机使用，不要直接暴露到公网。

- 兼容地址 `http://127.0.0.1:18196/v1`，模型 `deepseek-v4-flash-preview`。客户端要求密钥时可填 `local`。
- 支持 `/v1/models`、`/v1/chat/completions`、`/v1/completions`、SSE 和 `/api/status?history=1`。思考参数 `reasoning_effort` 取 `none`、`high`、`max`。
- 纯文本，单请求执行，多请求排队。默认上下文预算为 204800 tokens，输入、思考和输出共享，不另设默认输出截断。预算值不能当作满长实测结果。此版未启用 MTP 和百万上下文。

```powershell
$body = @{model="deepseek-v4-flash-preview"; reasoning_effort="none"; messages=@(@{role="user"; content="17 加 25 等于多少？"})} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri "http://127.0.0.1:18196/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

## Chatbox 和默认采样

在 Chatbox 桌面版添加 OpenAI API 兼容提供方，API 主机填 `http://127.0.0.1:18196/v1`，路径用 `/chat/completions`，密钥可填 `local`。点「获取」，再用加号添加下列三项。三项共用同一个已加载实例。服务仅监听本机，控制接口仍限制同源。

| 模型 ID | 思考方式 |
| --- | --- |
| `deepseek-v4-flash-preview-none` | 直接回答 |
| `deepseek-v4-flash-preview-high` | High |
| `deepseek-v4-flash-preview-max` | Max |

带后缀的模型名会覆盖客户端自动填写的思考参数。无后缀的原始 ID 继续支持请求控制，未指定时默认直接回答。首发模板没有独立 Low 档。按[原始模型说明](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/README.md)，本地部署使用温度 1.0、Top P 1.0。其余采用中性值，Top K 和 Min P 均为 0，重复惩罚 1，频率、存在惩罚均为 0。网页可重置，客户端传入的采样参数优先。Max 推荐窗口至少 384K，此移植上限为 204800，长推理可能提前用完上下文。

### SSD 写入

新安装在 `Prepare.cmd` 转换时一次性保存低频专家。正常加载直接只读映射模型包，**不用另外生成 10.76 GiB 缓存**。操作系统页面文件、驱动等仍可能写盘。已有旧版双文件实验环境的维护者可参考 [旧版缓存适配](tools/legacy/README.md)。

## 技术路线与授权

沿用 DSMoET 的混合专家精度思路。v2 采用 [Basalt 指定版本](https://github.com/jesdga95/basalt/tree/16c67cbaebb324311faef42eb4f7e8690ff2c0d4) 的部分源码和针对首发 Flash 的 Windows/CUDA 适配。43 层各 256 个路由专家，每次每层选择 6 个。固定配置共 11,008 个专家，其中 4,288 个保留原生 MXFP4，5,088 个使用 IQ3_XXS，1,632 个使用 W2.25。`Fidelity/recipe.json` 给出精度分配用的编号。FP4 路径使用 Blackwell SM120a 矩阵指令，原生 E8M0 缩放与 NVFP4 格式有区别，低位路径另有量化激活。不要按全量 NVFP4 或全原精度估算质量。

本项目新增代码采用 [MIT](LICENSE)。保留 [Basalt 许可](engine/LICENSE)、[第三方声明](engine/THIRD_PARTY_LICENSES)、[DeepSeek 代码许可](WebUI/DeepSeek-LICENSE) 以及前端依赖各自的许可。模型使用与分发遵守原发布方条款。
