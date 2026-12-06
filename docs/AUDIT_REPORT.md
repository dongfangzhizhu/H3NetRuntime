# `h3-dotnet-runtime` 全面工程审核与后续开发指导报告（第 3 版）

- **审核日期**：2026-12-04
- **被审项目**：`D:\AI\convert\minimax\h3-dotnet-runtime`（运行时版本 `1.2.0`，vendored 引擎快照 `a474eca` / `H3_VERSION 0.2.3`）
- **对照源码**：`D:\AI\convert\minimax\hyperflow-h3-flash`（官方 Python / ComfyUI 实现）
- **报告原则**：**每一条结论均附带精确的文件路径、行号与代码依据**；未实际在 GPU 上运行基准测试或逐像素数值对比的项，均明确标注为「需实测验证」，绝不将推测当作事实。

---

## 0. 审核覆盖范围与证据分级

| 模块 | 审核方式与已读核心文件 |
|---|---|
| C ABI 与打包链接层 | 精读：`include/h3rt.h`、`src/h3rt.c`、`src/h3rt_links.c`、`CMakeLists.txt` |
| Win32 兼容层与第三方库 | 精读关键路径：`native/engine/platform/win32/h3_platform.h`、`h3_win_posix.c`、`h3_win_spawn.c`、`third_party/cJSON.c`（`print_number`） |
| 引擎主控、解析器与调度 | 精读关键路径：`native/engine/h3.c`、`h3_host.c`、`h3_dit_schedule.c`、`h3_safetensors.c`、`h3_gguf.c`、`h3_ffmpeg.c`、`h3_multimodal.c` |
| DiT / 文本编码器 / 视频 VAE / CUDA | 精读关键函数与开关：`h3_dit.c`、`h3_text_encoder.c`、`h3_video_vae.c`、`h3_gpu.cu`（显存池、流、同步、ConvRot、MMA、pinned staging） |
| 官方 Python 对照 | 精读：`hyperflow-h3-flash/src/hyperflow_h3_flash/schedule.py`、`blocks.py`、`int8.py` |
| .NET 封装层 | 全文精读：`H3Runtime.cs`、`H3Models.cs`、`NativeMethods.cs`、`H3NetRuntime.csproj` |
| WebUI 后端与前端 | 精读：`Program.cs`、`WebUiOptions.cs`、`RuntimeHost.cs`、`JobManager.cs`、`PreviewPipeline.cs`、`HistoryStore.cs`、`PngEncoder.cs`、`Presets.cs`、`ModelLocator.cs`、`ProgressPlan.cs`；定向核查 `wwwroot/app.js` |
| 构建、脚本与 CI/CD | 精读：`.github/workflows/ci.yml`、`publish-nuget.yml`、`scripts/build.sh`、`pack.sh`、`pack.cmd`、`build-native.cmd`、`run-webui.cmd`、`.gitignore` |

---

## 1. 问题与优化总览（按优先级排序）

| 优先级 | 编号 | 类别 | 严重度 | 核心结论（均有代码实证） |
|---|---|---|---|---|
| **P0** | **C-01** | 内存安全/UB | **高** | `src/h3rt.c:1104-1111` 局部栈数组 `trimmed` 出作用域后仍被 `slot` 指针引用（**悬垂栈指针 / C 未定义行为**） |
| **P0** | **R-01** | 并发/崩溃 | **高** | `h3rt_cache_clear`（`src/h3rt.c:1531`）与 WebUI `/api/cache/clear`（`Program.cs:225`）**无锁**，生成中调用会直接释放正在使用的 DiT/VAE（UAF / CUDA 崩溃） |
| **P0** | **R-02** | 正确性/降质 | **高** | `sol_attn`/`fbc`/`H3_LORA` 通过 `setenv` 写入进程环境且**永不 `unsetenv`**（`h3.c:1462,1584,1591,1714`），一次开启永久污染后续请求（官方自注降质至 ~17.6 dB PSNR） |
| **P0** | **I-01** | 互操作/崩单 | **高** | `cJSON.c` `print_number` 对 `> 2^31-1` 的 `double` 使用 `%1.15g` 输出科学计数法（如 `1e+15`）；`H3Models.cs:293` 用 `long Seed` 反序列化抛 `JsonException`，**整条视频生成完才报错并删成片**；`> 2^53` 种子精度静默丢失 |
| **P0** | **S-01** | 安全 | **高** | `JobManager.cs:478-490` `ResolveUpload` 接受**任意本地绝对路径**且 `/files/uploads/` 分支存在 **`..` 路径穿越**，可诱导服务端读取任意本地媒体或 UNC 触发 NTLM 外联 |
| **P0** | **R-03** | 并发/UAF | **中高** | `H3Runtime.cs` 除 `Generate` 外的所有成员未做 `DangerousAddRef`，与 `Dispose()` 并发存在 UAF 窗口；WebUI `Recreate` / `/api/model/select` 不经 `_engineGate` |
| **P1** | **S-02** | 安全 | **中高** | 高级版 `/api/model/select` 与每请求 `ModelDir` 无目录白名单，可指向任意路径并触发链接/复制 |
| **P1** | **S-03** | 安全 | **中** | WebUI 无认证、无 Host/Origin 校验、`DisableAntiforgery()`；易受 DNS rebinding / CSRF，`--host 0.0.0.0` 时对局域网裸奔 |
| **P1** | **S-04** | 安全/稳定性 | **中** | 上传全局 512 MB 且双倍落盘、无配额与清理；`JobManager._jobs` 永不淘汰且 `Job.Cts` 不释放，长跑内存泄露 |
| **P1** | **B-01** | 功能缺陷 | **中** | `ssd_streaming` 暴露在 .NET/WebUI API 中，但 `h3_dit.c:2282-2287` 对所有 INT8 ConvRot 权重**直接硬报错** |
| **P1** | **B-02** | 编码/兼容 | **中** | Windows 下 `h3_win_mkdir`/`h3_win_open`/`_stat64`/`GetFileAttributesA`/`fopen` 全走 **ANSI 代码页**，与 .NET UTF-8 封送冲突，中文路径易失败 |
| **P1** | **B-03** | 算法/UI | **中** | HyperFlow 权重遇非 4/6/8 步在 `h3.c:1455,1572` **静默改成 6 步**，但进度/ETA 仍按用户传入步数估算 |
| **P1** | **R-04** | 取消语义 | **中** | `h3rt.c:1688` 入口清零 `cancel` 会丢弃提前到达的取消；成功后晚到的取消会丢弃已生成的视频；取消后 `ClearCache()` 误杀常驻 DiT（`JobManager.cs:389`） |
| **P1** | **P-01** | 性能/显存 | **高 ROI** | 视频 VAE（1.99 GB INT8 文件）在主机侧全展开成 F32（`h3_video_vae.c:140-143`），占约 **9.5 GiB 显存**，且随后又对注意力层做 `INT8→F32→INT8` 往返（`:409-418`） |
| **P1** | **P-02** | 性能/I/O | **高 ROI** | Qwen3-VL-32B 文本编码器每次生成都从盘重读 14.6 GB GGUF + CPU 反量化为 ~50 GB BF16 + 每层同步一次（50 次 `cudaStreamSynchronize`），且 WebUI 默认**未开启 `TextCacheDir`** |
| **P1** | **P-03** | 性能/Kernel | **中-高 ROI** | `h3_gpu.cu:9319` **已写好融合核 `h3_gpu_convrot_rotate_int8` 但零调用者**！`h3_dit.c` 每块仍调 4 次未融合 `h3_gpu_convrot_rotate_bf16` 写全序列 HBM 中间缓冲 |
| **P1** | **D-01** | CI/工程 | **中** | CI 仅编译 .NET，不编译/测试原生 C/CUDA；无 `ENABLE_CUDA=OFF` 桩构建；预编译二进制直接入库；`CMakeLists.txt` 编入 14 个未暴露的辅助模型引擎（~750 KB 源码） |
| **P2** | **N-01~04** | 健壮性 | **中/低** | GGUF 嵌套数组无深度上限与整数回绕；`h3_global_error` 非线程局部；`SearchPathW` 搜当前目录；`tokenizer.json` 被重复链接为 `model.safetensors` |
| **P2** | **P-04~08** | 性能/显存 | **中 ROI** | 显存池 24 GiB 阈值不归还；20.5 GiB 预检仅告警不拦截；单 arch `sm_89` 无 PTX、`-O2`；帧回调先拷 3 MB 到 LOH 再按步长丢弃；VAE 3D 卷积未接 cuDNN 9 |

---

## 2. 缺陷与可靠性深度审核（逐条附代码依据）

### C-01【P0 / 高】`h3rt_compose_pack` 悬垂栈指针（C 未定义行为）

- **代码依据**：`src/h3rt.c:1099-1111`
  ```c
  if (h3rt_slots[i].accepts_parent && is_directory) {
      char nested[H3RT_PATH_CAPACITY];
      h3rt_join_path(nested, sizeof(nested), slots[i].target, "source");
      if (h3rt_is_directory(nested)) {
          char trimmed[H3RT_PATH_CAPACITY];           // 声明在内部 if 块
          snprintf(trimmed, sizeof(trimmed), "%s", slot);
          char *cut = strrchr(trimmed, '/');
          if (cut) *cut = '\0';
          slot = trimmed;                             // slot 指向已失效栈内存
      }
  }
  h3rt_join_path(link, sizeof(link), pack, slot);     // ← 越界/UB 读取！
  ```
- **触发条件**：当用户为 `video_vae`（`accepts_parent=1`）传入父目录（含 `source/` 子目录）时必现。在 `-O2` 优化下编译器可复用 `trimmed` 的栈槽，导致链接路径乱码或崩溃。
- **修复**：将 `char trimmed[H3RT_PATH_CAPACITY];` 提升到循环体外或外层 `for` 块顶部。

### R-01【P0 / 高】`h3rt_cache_clear` / `h3rt_set_text_cache_dir` 无锁并发释放

- **代码依据**：
  - `src/h3rt.c:1531-1546`：`h3rt_cache_clear`、`h3rt_set_text_cache_dir`、`h3rt_cache_info` 均**未获取 `handle->api_mutex`**，直接调用 `h3_cache_clear(handle->ctx)`（`native/engine/h3.c:143-156` 直接 `h3_dit_free(ctx->dit)`、`h3_video_vae_decoder_free(ctx->video_decoder)`）。
  - `dotnet/src/H3NetRuntime.WebUI/Program.cs:225-236`：`POST /api/cache/clear` 不检查任务状态、不获取 `_engineGate`，直接 `host.Ensure().ClearCache()`。
- **影响**：生成进行中点击“清空缓存”或并发调用 API，工作线程正在 GPU 上前向的 DiT 权重和张量被另一线程立即释放 → Use-After-Free / CUDA illegal memory access / 进程崩溃。
- **修复**：
  1. C 层：`h3rt_cache_clear`、`h3rt_set_text_cache_dir`、`h3rt_cache_info` 加 `api_mutex`；当 `handle->busy != 0` 时直接返回 `H3RT_ERR_BUSY`。
  2. WebUI：`/api/cache/clear`、`/api/model/select`、`/api/preload` 统一通过 `JobManager` 的 `_engineGate.Wait(0)` 串行化，忙时返回 HTTP 409。

### R-02【P0 / 高】`setenv` 传递请求级开关造成永久跨请求降质污染

- **代码依据**：
  - `native/engine/h3.c:1583-1591`：
    ```c
    if (params->sol_attn) { setenv("H3_SOL_ATTN", "1", 1); ... }
    if (params->fbc) setenv("H3_FBC", "1", 1);
    ```
  - `native/engine/h3.c:1461-1462, 1713-1714`：`if (params->pdd8 && !h3_env_on("H3_LORA")) setenv("H3_LORA", ...);`
  - 全仓库 grep 结果：**没有任何对称的 `unsetenv` 复位代码**。
  - 消费端：`h3_dit.c:1862`（读 `H3_FBC`）、`h3_dit.c:2640` & `h3_gpu.cu:4714`（读 `H3_SOL_ATTN`）。
- **影响**：高级版用户只要勾选过一次 `sol_attn` 或 `fbc`，同一进程内**此后所有请求即使显式传 `false` 仍继续生效**。`h3.c:1588` 自身日志已标明 `sol_attn` 会将画质降至 **~17.6 dB PSNR / 0.71 SSIM**。此外 `setenv` 在 POSIX 上非线程安全。
- **修复**：将 `sol_attn`、`fbc`、`lora_path` 作为显式结构体字段传入 DiT 加载与前向函数；短期过渡可在 `h3_generate` 入口先保存旧值、按请求显式 `setenv`/`unsetenv`，并在 `cleanup:` 恢复。

### I-01【P0 / 高】大 Seed（≥ 2^31 / ≥ 10^15）导致精度丢失与反序列化崩溃

- **代码依据**：
  1. 发送端：`H3Models.cs:191, 245` 将 `ulong? Seed` 序列化为 JSON number；`src/h3rt.c:157-158` 通过 `cJSON` 的 `double` 读取再强转 `(uint64_t)item->valuedouble` → 超过 `2^53` 静默丢失低位精度，≥ `2^64` 为 C UB。
  2. 回传端：`src/h3rt.c:1759` 执行 `cJSON_AddNumberToObject(result, "seed", (double)task.seed)`。
  3. 实查 `native/engine/third_party/cJSON.c` `print_number`：仅当 `d == (double)item->valueint`（32 位有符号 `int`，上限 `2,147,483,647`）时走 `%d`，否则走 **`sprintf(..., "%1.15g", d)`**！当 `seed = 1_000_000_000_000_000`（`1e15`，ComfyUI 合法 64 位种子常见范围）时，输出 JSON `"seed":1e+15`。
  4. 解析端：`H3Models.cs:293` 定义 `[JsonPropertyName("seed")] public long Seed { get; set; }`。`System.Text.Json` 反序列化 `1e+15` 到 `long` **直接抛 `JsonException`**，发生在 `H3GenerateResult.Parse`——即**耗费数分钟跑完整个生成后才失败**，且 `JobManager.cs:408` 随即删除刚生成的 MP4！
- **修复**：
  - 请求端 `H3GenerateRequest.ToJson()` 将 `seed` 序列化为字符串（`src/h3rt.c:155-156` 已支持 `strtoull` 解析字符串，同时需检查 `endptr` 与负号避免回绕）；
  - 结果端 `H3GenerateResult` 改从 `seed_string`（`src/h3rt.c:1760` 已输出精确的 `%llu`）反序列化为 `ulong`，忽略浮点 `seed`。

### R-03【P0 / 中高】`SafeHandle` 与 `RuntimeHost` 并发释放竞争

- **代码依据**：
  - `H3Runtime.cs:58-63, 116-133, 148, 292-299`：`DeviceInfoJson`、`ModelInfoJson`、`CacheInfoJson`、`ClearCache`、`SetTextCacheDir`、`Cancel`、`IsCancelled`、`Preload` 全部直接调用 `_handle.DangerousGetHandle()`，**未使用 `DangerousAddRef` / `DangerousRelease`**（仅 `Generate` 在 `:249` 正确使用了 `DangerousAddRef`）。一旦另一线程调用 `Dispose()`，存在原生句柄 Use-After-Free 窗口。
  - `Program.cs:210-217`：`/api/model/select` 仅检查 `queue.Active().Count > 0` 而非获取 `_engineGate`，存在 TOCTOU 竞态（检查后瞬间有新任务进入 `Execute` 时 `Recreate` 释放旧 `_runtime`）。
  - `RuntimeHost.cs:56-101`：`Ensure()` 在 `_sync` 锁内执行耗时的 `H3Runtime.Create`，而 `/api/config` 读取 `Discovery`/`IsLoaded` 争用同一把锁，导致加载期间所有配置查询阻塞；`/api/status`（`Program.cs:132`）调用 `TryEnsure` 会意外触发完整加载。
- **修复**：在 `H3Runtime` 封装 `UseHandle<T>(Func<nint, T>)` 统一 `DangerousAddRef/Release`；`RuntimeHost` 拆分状态锁与初始化锁，`/api/status` 只读不触发加载；`/api/model/select` 走 `_engineGate`。

### B-01【P1 / 中】`ssd_streaming` 对 HyperFlow INT8 权重完全不可用

- **代码依据**：
  - `H3Models.cs:212`、`JobManager.cs:440`、`src/h3rt.c:1591` 均暴露了 `ssd_streaming`。
  - `native/engine/h3_dit.c:2281-2287`：
    ```c
    if (dit->int8_checkpoint) {
        if (dit->ssd_streaming) {
            fail(error, error_size,
                 "INT8 ConvRot checkpoints store no BF16 shards, so SSD "
                 "streaming cannot be used (unset H3_SSD_STREAM)");
            goto failed;
        }
    ```
- **影响**：`ComfyUI_MiniMax-H3-V8` 分发的 FL2VA/Ref2VA 权重全部是 INT8 ConvRot，用户在高级版勾 `ssd_streaming` 想缓解 16–24 GiB 显存压力必然报错。
- **修复**：短期在 WebUI 高级版中对 INT8 checkpoint 禁用并标注该项；中期扩展 `h3_dit.c` 的 2-slot 双缓冲流式路径（`stream_slots[2]`，见 `:1777-1795`）直接支持 INT8 权重 + scale 分层流式加载。

### B-02【P1 / 中】Windows 非 ASCII（中文）路径处理不一致

- **代码依据**：.NET 侧通过 `[MarshalAs(UnmanagedType.LPUTF8Str)]` 传入 UTF-8，但 Windows 原生层混用了 UTF-16 与 ANSI API：
  - `native/engine/platform/win32/h3_win_posix.c:39`：`h3_win_mkdir` 调 `_mkdir(path)`（**ANSI**）
  - `native/engine/platform/win32/h3_win_posix.c:103`：`h3_win_open` 调 `_open(path, ...)`（**ANSI**）
  - `native/engine/platform/win32/h3_platform.h:137`：`#define stat _stat64`（**ANSI**）
  - `src/h3rt_links.c:56`：`GetFileAttributesA(path)`（**ANSI**）
  - `src/h3rt.c:173, 1087, 1139`：`fopen(path, ...)`（**ANSI**）
  - 仅 `src/h3rt_links.c:89-126` 的 `h3rt_link_path` 转换了 UTF-16（`MultiByteToWideChar(CP_UTF8, ...)`）。
- **影响**：中文 Windows（默认代码页 CP936/GBK，未开启系统级 UTF-8 Beta 时）若模型目录、用户名或输出路径含中文，会在 `stat`/`fopen`/`_open`/`_mkdir` 失败或建出乱码目录。
- **修复**：在 `h3_win_posix.c` 与 `h3rt_links.c` 统一用 `MultiByteToWideChar(CP_UTF8)` + `_wmkdir` / `_wopen` / `_wstat64` / `_wfopen` / `GetFileAttributesW`（或在 Windows 应用清单中声明 `activeCodePage=UTF-8`，两者同时做最稳妥）。

### B-03【P1 / 中】HyperFlow 非法步数静默改写导致进度条/ETA 失真

- **代码依据**：`native/engine/h3.c:1455-1456`（preload）与 `:1572-1573`（generate）遇到 `steps ∉ {4, 6, 8}` 时静默改成 `6`；而官方 `schedule.py:39-40` 直接 `raise ValueError`。WebUI `JobManager.cs:117` 允许 `2..1000`，且 `JobManager.cs:362-363` 用用户原始 `Request.Steps` 初始化 `ProgressPlan`。
- **修复**：HyperFlow 权重下对非法步数返回 `H3RT_ERR_INVALID_ARGUMENT`（或在结果 JSON 返回 `effective_steps`），并在 WebUI 检测到 HyperFlow 时锁定步数选择器为 `4 / 6 / 8`。

### R-04【P1 / 中】取消竞争、状态污染与误杀常驻 DiT

- **代码依据**：
  1. `src/h3rt.c:1688`：`h3rt_generate` 拿到 `api_mutex` 后执行 `__atomic_store_n(&handle->cancel, 0, __ATOMIC_SEQ_CST)`。`H3Runtime.cs:240-252` 先注册 `cancellationToken.Register(Cancel)` 再进原生——若取消在此间隙触发，会被 `:1688` 清零丢失。
  2. `src/h3rt.c:1732-1735`：即便 `task.ok == 1`（视频已生成完毕），只要 `handle->cancel` 在末尾被置 1，仍返回 `H3RT_ERR_CANCELLED` 并触发 `JobManager.cs:392` 删除成品。
  3. `JobManager.cs:389`：取消捕获块调用 `runtime.ClearCache()` → `h3_cache_clear` → **把 `ctx->dit` 一并释放**，导致 `KeepDit=true` 失效，下次生成重读 16 GB 权重。
  4. `native/engine/h3.c:1130-1135`：取消仅在 `h3_progress_emit` 触发，去噪单步内部和 VAE 单 tile 内不可中断；`h3rt_preload` 无取消检查。
- **修复**：引入单调递增的请求代际号（`generation_id`）替代布尔 `cancel`；`task.ok` 时以成功为准；拆分 `h3rt_cache_clear_flags`（取消后仅释 VAE/conditioning 与 `cudaMemPoolTrimTo`，保留 DiT）；在 DiT 层循环每 N 层检查原子取消标志。

### 其他已确认缺陷（P2）

| 编号 | 位置 | 依据与影响 | 修复 |
|---|---|---|---|
| **I-02** | `src/h3rt.c:1233` vs `H3Models.cs:40` | 原生默认 `cache_enabled=1`，而 .NET 与 README 强调默认必须 `false`（避免 24 GiB 卡常驻 VAE 抖动）；C/Rust 宿主直接踩坑。且 `cache_enabled` 同时耦合常驻 VAE 与 conditioning 缓存。 | 原生默认改为 `0`；拆为 `keep_resident_vae` 与 `cache_conditioning` |
| **N-01** | `native/engine/h3_gguf.c:255-273, 398, 524` | `cursor_skip_value` 对嵌套 `GGUF_ARRAY` 递归无深度上限（栈溢出）；`count * (uint64_t)size` 可整数回绕；`kv_count` 无上限；`data_start + tensor->offset` 未在解析期校验越界。 | 递归深度 ≤ 4；乘法前溢出检查；`kv_count ≤ 2^20`；解析末尾统一校验 `file_size` |
| **N-02** | `native/engine/h3.c:44, 760, 851-906` | `static char h3_global_error[512]` 为非线程局部全局缓冲，多句柄并发初始化失败会互相覆盖并触发数据竞争。 | 改为 `__thread` / `_Thread_local` |
| **N-03** | `src/h3rt.c:1046-1069` | 当 `models.tokenizer` 传入单个 `tokenizer.json` 文件时，`h3rt_compose_pack` 把它链接成 `FL2VA/tokenizer/model.safetensors`，再通过 `h3rt_link_sidecars` 链接 `tokenizer.json`（实测 `.cache/h3rt-packs/.../FL2VA/tokenizer/` 确有两个 7,032,403 字节的相同文件）。 | 对 `tokenizer` 槽保留原文件名 `tokenizer.json`，不套用 `model.safetensors` |
| **N-04** | `H3Runtime.cs:199, 229` | 托管回调 `catch { return 0; }` 静默吞掉用户异常且无日志。 | 记录异常并可选中止或汇总抛出 |
| **N-05** | `src/h3rt_links.c:214-222, 256-262` | `char parent[1024]` 用 `snprintf` 截断不检查返回值；`path_exists → remove → create` 存在 TOCTOU；`h3rt.c:1720` 默认临时 MP4 名可预测。 | 检查截断；pack 缓存建在用户私有目录（`0700`）；使用随机文件名 |

---

## 3. 安全漏洞审核（WebUI、原生层、CI/CD）

### S-01【P0 / 高】任意本地文件读取 + 路径穿越（`/api/generate`）

- **代码依据**：`dotnet/src/H3NetRuntime.WebUI/JobManager.cs:478-490`
  ```csharp
  private string? ResolveUpload(string? value)
  {
      ...
      if (trimmed.StartsWith("/files/uploads/", StringComparison.OrdinalIgnoreCase))
      {
          string name = Uri.UnescapeDataString(trimmed[prefix.Length..]);
          string candidate = Path.Combine(_options.UploadDir, name); // 未校验穿越
          return File.Exists(candidate) ? candidate : null;
      }
      return File.Exists(trimmed) ? trimmed : null;                 // 任意绝对路径！
  }
  ```
- **利用方式**：
  1. 传入 `firstFrame: "C:\\Users\\...\\secret.png"` 或 `/files/uploads/..%5c..%5cfoo.png`，服务端读取并编入输出视频，攻击者通过 `/files/outputs/{id}.mp4` 下载。
  2. 传入 UNC 路径 `\\attacker.com\share\a.png`，触发 Windows SMB 外联并泄露 NTLM 哈希。
- **修复**：统一 `Path.GetFullPath`，强制断言结果以 `Path.GetFullPath(_options.UploadDir) + Path.DirectorySeparatorChar` 开头；拒绝 UNC（`\\`）；高级版如确需本地路径，必须由配置文件显式白名单授权。

### S-02【P1 / 中高】高级版任意目录切换与链接/复制

- **代码依据**：`Program.cs:206-223`（`/api/model/select`）与 `JobManager.cs:333-338` 允许请求传入任意 `modelDir`/`configPath` 传给 `RuntimeHost.Recreate`，进而触发 `h3rt_compose_pack` 建链接或 `CopyFileW` 回退复制（`h3rt_links.c:193`）。
- **修复**：强制校验目标目录位于 `_options.ModelRoot` 之内；默认关闭 `CopyFileW` 静默回退。

### S-03【P1 / 中】无认证、无 Host/Origin 校验、CSRF/DNS Rebinding 风险

- **代码依据**：`Program.cs:41, 298`（`DisableAntiforgery()`，全端点匿名）。默认绑定 `127.0.0.1`，但：
  - 缺少 `Host` 头白名单 → 恶意网页可通过 **DNS Rebinding** 访问本地 API；
  - 缺少 `Origin` / 自定义头校验 → 跨站简单请求可直接触发 `/api/upload`（multipart）、`/api/cache/clear`、`/api/jobs/{id}/cancel`；
  - 一旦按 `WebUiOptions.cs:51` 注释用 `--host 0.0.0.0` 暴露到局域网，配合 S-01 即为局域网无鉴权任意文件读取。
- **修复**：添加中间件校验 `Host` 仅允许 `localhost`/`127.0.0.1`（或配置白名单）；启动生成随机 Bearer/Header Token（`X-H3-Token`）注入页面，变更类接口强制校验；绑定非 loopback 时强制启用 Token；添加响应头 `Content-Security-Policy: default-src 'self'`（注：已核查 `app.js` 全部 16 处 `innerHTML` 均为固定模板或清空，未发现直接 DOM XSS，CSP 作为纵深防御）。

### S-04【P1 / 中】上传与任务状态无配额导致的磁盘/内存 DoS

- **代码依据**：
  - `Program.cs:42, 263-298`：全局 512 MB 请求体上限；`ReadFormAsync()` 默认先落临时文件再 `CopyToAsync` 写到 `UploadDir`（双倍落盘），且仅校验文件扩展名不校验魔数；`UploadDir` 与 `work/outputs/<id>/` 永不自动清理。
  - `JobManager.cs:27, 90, 719`：`_jobs` 字典永不清理终态任务，每个 `Job` 持有的 `CancellationTokenSource` 永不 `Dispose`（直到进程退出），长跑会缓慢泄露内存与句柄。
- **修复**：按类型分限额 + `MultipartReader` 流式落盘 + 文件头魔数校验 + LRU 定期清理；`_jobs` 终态任务保留最近 N 条后移除并 `Dispose` 其 `Cts`。

### S-05【P2 / 中】Windows 进程/DLL 搜索劫持面

- **代码依据**：
  - `native/engine/platform/win32/h3_win_spawn.c:198, 352`：`SearchPathW(NULL, program, L".exe", ...)` 默认先搜应用目录与**当前工作目录**再搜 `PATH`；`h3_ffmpeg.c:24` 允许环境变量 `H3_FFMPEG`/`H3_FFPROBE` 指向任意可执行文件。
  - `NativeMethods.cs:60-71`：`ResolveLibrary` 向上遍历 8 层父目录查找 `dist/<rid>/h3rt.dll` 以及当前工作目录，在开发机/共享目录中易加载陈旧或被植入的原生库（也是 `python-to-native-cuda` 速查表记录的典型坑）。
- **修复**：`h3_win_spawn.c` 仅从显式配置或 `PATH` 解析绝对路径并传入 `CreateProcessW` 的 `lpApplicationName`；`NativeMethods.cs` 仅在显式 `H3RT_DEV=1` 时搜索父目录 `dist/` 与 cwd。

### S-06【P2 / 低】CI/CD 与供应链安全

- **代码依据**：`.github/workflows/publish-nuget.yml` 中 `VERSION="${{ inputs.version }}"` 直接拼接进 bash（应改经 `env:` 传递并做语义化版本正则校验）；Actions（`actions/checkout@v4`、`NuGet/login@v1`）未固定 commit SHA；原生二进制 `dist/win-x64/h3rt.dll` 与 `dist/linux-x64/libh3rt.so` 直接提交在仓库（`.gitignore:42-44`），CI 不做原生构建，无法审计二进制与源码一致性。

---

## 4. 与官方 `hyperflow-h3-flash` 算法对齐审核

| 项目 | 官方实现（`hyperflow-h3-flash`） | 本项目实现（`h3-dotnet-runtime`） | 对齐结论与依据 |
|---|---|---|---|
| 4/6/8 步 raw sigma 网格 | `schedule.py:24-28` (`SIGMA_GRIDS`) | `h3_host.c:158-162` (`knots4/6/8`) | **完全一致**（逐小数位核对无差） |
| 模态 shift 公式 | `schedule.py:32-33, 44-47`（video 12 / audio 3） | `h3_host.c:119-122, 171-173, 190-196` | **代数一致**（C 用 `double` 转 `float`，与 Python `float32` 差约 1e-7，可忽略） |
| 两时间嵌入 `temb` | `temb = te(t) + gate*(ee(r) - te(t))`，`r_i = 1 - σ_{i+1}` | `h3_dit_schedule.c:360-375, 669-695` | **语义一致**（边界小瑕疵：`:331` 当 `video >= 0.999f` 时复用了 `video_rows[step]` 导致 `r != t`，但 HyperFlow 4/6/8 步最大 `1-σ = 0.958 < 0.999`，当前网格不触发） |
| 条件行 `(t, r)` | `blocks.py:101` / `schedule.py:83-85`：视觉条件 `t=r=max(v_t, 0.999)`，音频条件 `t=r=1` | `h3_dit_schedule.c:358-374` | **HyperFlow 网格下一致**（同上） |
| INT8 ConvRot 旋转 | `int8.py:100-125, 161-179`：256 维块对角 Hadamard + per-token 量化 + W8A8 | `h3_dit.c:2279-2320` + `h3_gpu.cu:9300-9375` | **数学语义一致**（但存在严重未融合性能浪费，见 P-03） |
| 剪块（47 / 49 层） | `dropped_blocks` `[6,21,22]` / `[9]` | 转换版权重已物理删块，`h3_dit.c:2214-2227` 动态读取深度；`dit_layers < block_count` 时才二次剪块 | **默认 `DitLayers=50` 一致**；建议对 HyperFlow 权重禁止/警告二次剪块 |
| 非 4/6/8 步处理 | `schedule.py:39-40` 抛 `ValueError` | `h3.c:1455, 1572` 静默改为 `6` | **不一致**（见 B-03） |
| `block_chunk=16384` | 逐 token 分块控长序列峰值显存 | **未移植**（仅视频 VAE 有 `H3_VAE_TILE_PIXELS`） | **已知缺失**，长帧/多图 Ref2V 显存峰值更高 |
| 文本编码器 | FP8 / BF16 裁剪版 Qwen3-VL（第 51 层 / `hidden_states[50]`） | Q4_K_M GGUF 50 层（`h3_text_encoder.c:14, 1200` 无最终 RMSNorm） | **架构一致，量化格式不同**（Q4_K_M 提示词遵循度需用 L2/L4 门限实测） |
| Ref2V 音频/视频参考 | 支持图像、视频（含内嵌音轨）、独立音频 | `h3.c:1091-1105, 1788-1915` 已完整接入路径解析与编码 | **代码链路存在，但未与 Python 做逐例数值对齐**（需补 L4 回归） |

---

## 5. 性能优化空间与 ROI 排序（遵循 `python-to-native-cuda` 七层阶梯）

> **核心定量洞察**：`README.md:283-290` 记录 RTX 4090 上 `512×512 / 22 帧 / 6 步`：t2v **214 s**、fl2v **240 s**、ref2v **330 s**；而同一文档指出正常去噪仅 **~1.5 s/步**（6 步仅约 **9–10 s**）。也就是说 **90% 以上的时间（约 200 秒）并未花在 DiT 去噪 kernel，而是花在权重加载/反量化、文本编码器重跑、视频 VAE 主机端 F32 展开与解码、同步空泡上**。

### P-01【L1/L2/L3 · 最高 ROI】消除视频 VAE 的主机端 F32 展开与 `INT8→F32→INT8` 往返

- **代码依据**：
  - `native/engine/h3_video_vae.c:140-143`：*"The VAE kernels only speak F32, so F16 and I8 tensors are widened/dequantised on the host once at load time."*
  - `native/engine/h3_video_vae.c:409-418`：解码器刚在 CPU 把 1.99 GB 的 INT8 权重反量化成 F32 上传 GPU，紧接着又对注意力线性层调用 `h3_gpu_quantize_weight_f32_int8(...)` 重新量化回 INT8！
- **影响**：权重从 1.99 GB 膨胀 4–5 倍加上 F32 激活，直接导致 README 所述的 **~9.5 GiB 常驻显存**（迫使默认关闭 `KeepResidentVae`），且每次生成都要重新在 CPU 反量化并重传。
- **优化方案**：
  1. 去掉注意力层的 `INT8 → F32 → INT8` 往返，直接加载 checkpoint 里的 `I8 + scale` 到 GPU；
  2. 将其余 F16/I8 权重的展开移到 GPU 端（上传压缩权重，PCIe 带宽减 2–4×），并推进 VAE 激活/卷积向 FP16/BF16 迁移（GroupNorm 归约保留 FP32 累加）；
  3. 3D 因果卷积（当前为自写 F32 kernel，`h3_gpu.cu` 检索 `cudnn` 为 **0 命中**）按需通过 `LoadLibraryA`/`dlopen` 动态加载 **cuDNN 9** 走 NDHWC FP16 Tensor Core（带回退）。
- **预期收益**：常驻 VAE 显存从 ~9.5 GiB 降至 **~2.5–3.5 GiB**，使 24 GiB 卡安全同时开启 `KeepDit + KeepResidentVae`，并大幅缩短每次生成的 VAE 耗时。

### P-02【L0/L1 · 最高 ROI】解决 Qwen3-VL-32B 文本编码器的 I/O、CPU 反量化与 50 次同步空泡

- **代码依据**：
  1. `RuntimeHost.cs:84`：`TextCacheDir = Environment.GetEnvironmentVariable("H3_TEXT_CACHE_DIR")` 默认为 `null`；`h3.c:304` 对 `ref2va` 直接禁用文本缓存 → **每次生成都重跑 14.6 GB 的 32B 模型**。
  2. `h3_text_encoder.c:599-631`：`text_prefetch_threads()` 默认 **`1`**、`text_prefetch_depth()` 默认 **`1`**（上游针对 7200 RPM 机械盘 + WSL 9p 硬编码的保守默认值，在本地 NVMe SSD 上浪费数倍带宽）。
  3. `h3_text_encoder.c:1156`：50 层循环中**每一层末尾都调用 `h3_gpu_submit(gpu)`（即 `cudaStreamSynchronize`）**，随后 `retire_deferred` 释放整层权重再加载下一层，GPU 计算与 PCIe/磁盘加载无法流水重叠。
  4. `h3_gguf.c:890-945`：使用 OpenMP 在 CPU 上将 14.6 GB `Q4_K_M` 展开为约 **50 GB BF16** 再经 PCIe 上传（`h3_text_encoder.c:1237-1238` 结束即释放全部 GPU 资源）。
- **优化方案**：
  1. **立即可做**：WebUI 默认将 `TextCacheDir` 指向 `work/text-cache`，并为 `ref2va` 补齐按 `prompt + ref_hashes` 键控的文本缓存（同 prompt 换 seed/分辨率直接省掉整个 32B 编码阶段）；
  2. **短期**：针对非 `/mnt/` 本地 SSD 将 `H3_QWEN_PREFETCH` 默认提升至 `4`、`H3_QWEN_PREFETCH_DEPTH` 提升至 `2`，并用独立拷贝流（copy stream + `cudaEvent`）隐藏下一层加载；
  3. **中期**：将 Q4_K_M 原始块直接上传 GPU（PCIe 流量从 ~50 GB 降至 14.6 GB，**降 3.4×**），在 GPU 端做反量化或 Q4_K GEMM。

### P-03【L4 · 中-高 ROI】启用已存在但未调用的融合 `h3_gpu_convrot_rotate_int8`

- **代码依据**：
  - `h3_gpu.cu:9319`（声明在 `h3_gpu.h:522`）**已经实现了融合核 `h3_gpu_convrot_rotate_int8`**（单次 kernel 在 shared memory 内完成 256 点 Hadamard 旋转 + per-row absmax + INT8 量化）。
  - 全仓库 grep 确认该函数的**调用者数量为 0**！
  - `h3_dit.c:2006, 2612, 2714, 2780, 2791, 2809, 2830` 实际调用的是未融合的 `h3_gpu_convrot_rotate_bf16`：每个 DiT block 执行 **4 次**全序列 BF16 HBM 读+写（写到 `dit->convrot_scratch`），随后 `h3_gpu_linear_int8_bf16` 再读一次 `convrot_scratch` 做量化！每步 47/49 层即多出 **188–196 次全序列 BF16 HBM 读写**，同时迫使 `dit->fused_mlp` 关闭（`:2006`）。
- **优化方案**：
  1. 在 `h3_dit.c` 的 QKV、Out、FC1、FC2 入口改调 `h3_gpu_convrot_rotate_int8` + 直接接收已量化 INT8 激活的 `cublasLtMatmul`，省去 `convrot_scratch` 显存与 188+ 次 HBM 往返；
  2. 进一步对标 `hyperflow-h3-flash/src/hyperflow_h3_flash/int8.py:224-258` 的 **factored `H16 × H16`** 旋转量化，并把 `AdaLN / SwiGLU` 与旋转量化融合（每项配 `H3_DISABLE_FUSED_CONVROT=1` 回滚开关）。

### P-04【L2 · 高稳定性 ROI】显存预算器、WDDM 悬崖硬拦截与显存池回收

- **代码依据**：
  - `h3_gpu.cu:465-467`：`cudaMemPoolAttrReleaseThreshold` 硬编码为 `24 GiB`（`(uint64_t)24 << 30`），任务结束/取消后释放的显存块长期滞留在池内不归还系统。
  - `h3.c:1355-1395`：`h3_vram_preflight` 仅在 `< 20.5 GiB` 时向 `stderr` 打印警告并**继续运行**，直接触发 WDDM 换页悬崖（从 1.5 s/步退化至数小时/步）。
  - `h3_dit.c:2282`：`ssd_streaming` 拒绝 INT8 权重，导致 16–24 GiB 卡在显存紧张时无降级退路。
- **优化方案**：
  1. 默认将 `< 20.5 GiB` 预检改为硬返回 `H3RT_ERR_OUT_OF_MEMORY`（提供 `allow_low_vram` 覆写），并结合 `h3_gpu_device_memory_live` 区分本进程池占用与其他进程占用；
  2. 任务结束/取消后调用 `cudaMemPoolTrimTo(pool, keep_bytes)`；
  3. 实现基于 `min(total * 0.70 - margin, free - margin - 3 GiB)` 的驻留预算器，为 INT8 DiT 补齐双流异步层流式（85% 常驻 + 15% 零等待预取），并在高分辨率/Ref2V 补齐 `block_chunk` 切片。

### P-05【L1/L5/构建 · 中低 ROI】其余明确优化项

| 编号 | 代码依据 | 问题 | 优化建议 |
|---|---|---|---|
| **P-05** | `h3rt_links.c:191-193` | 跨盘符且无开发者模式时，`h3rt_create_file_link` 静默回退 `CopyFileW` 复制 **16 GB safetensors**，拖慢冷启动数分钟并吃满磁盘 | 默认拒绝复制并返回明确指引（同盘 `PackCacheDir` 或开开发者模式），仅在 `allow_copy=true` 时允许 |
| **P-06** | `CMakeLists.txt:24, 38-41, 85, 94` | 仅编译单一 `sm_89` 无 PTX 回退（RTX 3090/A100/RTX 5090 直接报无核镜像）；CUDA 仅 `-O2`；把未通过 ABI 暴露的 `wan22`/`zimage`/`qwen21` 共 **14 个文件（~750 KB）** 全编进 `h3rt.dll` | 新增 `H3_ENABLE_AUX_MODELS=OFF`（默认）；加 `compute_89` PTX 与多 arch 选项；评估 `-O3`（`--use_fast_math` 必须先过 L1–L4 数值门） |
| **P-07** | `H3Runtime.cs:208-215` & `JobManager.cs:509-516` | 开启实时预览时，.NET 回调对**每一帧**都分配 `stride*height`（1344×768×3 ≈ 3 MB，进 LOH 触发 Gen2 GC）并拷贝，随后 `OnFrame` 按 `PreviewStride`（默认 4）丢弃 75% | 改为传入 `Func<H3FrameMeta, bool> shouldCapture` 或仅在需要帧执行 `Marshal.Copy`；WebUI 550 ms 轮询可改为 SSE |
| **P-08** | `h3_gpu.cu:3938-3981, 419` | 注意力核已用 `mma.sync.m16n8k16`（BF16/FP16），但全引擎仅单 CUDA stream（`:419`）且 `h3_gpu_submit` 每次 `cudaStreamSynchronize`（12 处）。 | 在完成 P-01~P-04 并取得 `H3_PROFILE=1` 生产形状基线后，再评估合并 submit 同步与 SM89 SageAttention2（INT8 QK，需带开关与 occupancy 验证） |

---

## 6. 工程化与 CI/CD 缺陷（`D-01`）

1. **CI 无原生构建与测试**（`.github/workflows/ci.yml`）：仅跑 `dotnet build/pack`，原生库依赖手工编译并提交到 `dist/`（`.gitignore:42-44`）；`CMakeLists.txt:13, 106` 硬编码 `LANGUAGES C CXX CUDA` 与 `find_package(CUDAToolkit REQUIRED)`，无 `H3_ENABLE_CUDA=OFF` CPU 桩模式，导致无 GPU 的 GitHub runner 无法编译验证 C ABI 与冒烟测试。
2. **版本漂移**：`include/h3rt.h:38` 与 `H3NetRuntime.csproj:18` 为 `1.2.0`，但 `dotnet/samples/H3NetRuntime.PackageTest/H3NetRuntime.PackageTest.csproj:16` 与 `README.md:262` 仍写 `1.0.0`。应建立单点版本并在 CI 中校验一致性。
3. **测试缺口**：`H3NetRuntime.Smoke` 与 `h3rt_smoke` 仅做基础冒烟，缺少针对并发安全、路径穿越、大种子、取消竞争、恶意 GGUF、以及 L1–L4 数值对齐的自动化测试。

---

## 7. 后续开发路线图（可直接按阶段排期）

### 阶段 1（第 1–2 周）：P0 安全与崩溃止血
1. **修 C-01**：提升 `src/h3rt.c:1104` 的 `trimmed` 作用域。
2. **修 R-01 / R-03**：`h3rt_cache_clear`/`set_text_cache_dir`/`cache_info` 加 `api_mutex` 与 `BUSY` 检查；`H3Runtime` 全成员 `DangerousAddRef`；WebUI 变更型 API 统一经 `_engineGate`；`RuntimeHost` 拆锁、`/api/status` 不触发加载。
3. **修 R-02**：移除 `h3.c` 中的 `setenv` 请求级污染，改由 `h3_params` 透传。
4. **修 I-01**：Seed 请求端字符串化、结果端读 `seed_string` 解析为 `ulong`。
5. **修 S-01 / S-02 / S-03**：`ResolveUpload` 严格前缀校验并禁 UNC；`model/select` 限 `ModelRoot`；增加 Host 校验、随机 `X-H3-Token`、CSP。

### 阶段 2（第 3–4 周）：P1 健壮性、跨平台与 CI 工程化
1. **修 B-01 / B-02 / B-03**：WebUI 对 INT8 权重禁用 `ssd_streaming`；Windows Win32 shim 全面宽字符化（UTF-8 → UTF-16）；HyperFlow 非法步数报错 + 回显 `effective_steps`。
2. **修 R-04 / I-02 / S-04 / N-01~05**：代际取消、取消保 DiT；原生默认 `cache_enabled=0` 并拆开关；上传流式+魔数+LRU 清理、`_jobs` 淘汰+`Cts.Dispose`；GGUF 解析边界加固；`h3_global_error` 线程局部化；`tokenizer` 槽修正。
3. **修 D-01 / S-05 / S-06**：增加 `H3_ENABLE_CUDA=OFF` + `h3_gpu_stubs.c` 让 Win/Linux CI 编译并跑 ABI 单测；`CMakeLists.txt` 默认裁掉 `wan22/zimage/qwen21`；修复 `SearchPathW` 与 `ResolveLibrary` 搜索顺序；加固 `publish-nuget.yml`。

### 阶段 3（第 5–8 周）：按实测基线推进高 ROI 性能优化
1. **先建基线**：在 RTX 4090 空闲卡上对 `512×512×22f` 与生产形状 `864×480×124f`（含 `ref2v`）各跑**冷/热两遍** `H3_PROFILE=1`，记录 `phases[]`、每步耗时、峰值显存，归档至 `docs/perf/baseline.md`。
2. **落地 P-02（立竿见影）**：WebUI 默认启用 `work/text-cache` + `ref2va` 文本缓存；本地 SSD 调优 `H3_QWEN_PREFETCH=4` / `DEPTH=2` + 异步拷贝流；后续推进 Q4_K_M 直传 GPU。
3. **落地 P-03（零模型改动）**：在 `h3_dit.c` 切换调用已有的 `h3_gpu_convrot_rotate_int8` 替换 4 处 `h3_gpu_convrot_rotate_bf16`，过 L2/L4 数值门。
4. **落地 P-01（最大显存突破）**：消除 VAE `INT8→F32→INT8` 往返，推进 GPU 端反量化 + FP16 激活 + 动态加载 cuDNN 9 3D 卷积，把常驻 VAE 压到 ≤ 3.5 GiB。
5. **落地 P-04 / P-05 / P-06**：实现显存预算器、20.5 GiB 硬拦截、`cudaMemPoolTrimTo`、INT8 双流层流式、`block_chunk`、禁静默复制、多 arch/PTX 构建。

---

## 8. 验收与回归测试矩阵（开发门禁）

| 门禁项 | 对应编号 | 验收标准 |
|---|---|---|
| 并发压力测试 | R-01, R-03 | 生成中并发调用 `cache_clear`/`model_select`/`preload`/`Dispose` 100 次，零崩溃，忙时返回 `BUSY`/409 |
| 无状态回归 | R-02 | 连续请求 `[fbc=true, fbc=false]` 与独立 `[fbc=false]` 输出逐字节一致；`sol_attn` 同理 |
| 安全测试 | S-01~S-03 | `..%5c` 穿越、绝对路径、UNC 路径 → 400；非法 Host / 缺 Token → 403 |
| 64 位种子测试 | I-01 | `seed = 10^15`、`2^53+1`、`2^64-1` 端到端成功且结果 `Seed` 精确一致 |
| 中文路径 E2E | B-02 | Windows GBK 环境下在 `D:\模型 测试\H3 输出\` 目录完成 create → generate → 输出 MP4 |
| 取消回归 | R-04 | 取消后 `cache_info.prepared_dit == true`；提前取消不丢失；完成后取消不删成品 |
| 恶意 GGUF 模糊测试 | N-01 | 深度 1000 嵌套数组、`count*size` 溢出、`offset` 越界均返回错误码而非崩溃 |
| 双 OS CPU-only CI | D-01 | Windows + Linux `-DH3_ENABLE_CUDA=OFF` 0 警告编译并通过 `h3rt_smoke` + `.NET` 单元测试 |
| **L1 算子门** | P-01~P-03 | GEMM/Norm/RoPE/ConvRot vs 参考 `cos ≥ 0.999999`（INT8 逐比特一致） |
| **L2 模块门** | §4, P-01~P-03 | 单层 DiT、VAE、文本编码器 vs 冻结 PyTorch dump `cos ≥ 0.9995` |
| **L3 缓存不变性** | P-02, P-04 | 切换文本缓存/常驻/流式预取，输出 `max_abs_diff == 0.0` |
| **L4 端到端质量门** | 全部 | T2V/FL2V/Ref2V（含音视频参考）`PSNR ≥ 35 dB`、`SSIM ≥ 0.95`，冷/热两遍耗时与峰值 VRAM 达标 |

---

## 9. 保留的优秀工程实践

1. **`h3_ffmpeg.c` & `h3_win_spawn.c`**：全程 `posix_spawnp` / `CreateProcessW` + CRT 规则参数转义，不经过 shell，无命令注入漏洞。
2. **`h3_safetensors.c`**：仅读 8 字节长度 + JSON 头（上限 256 MiB），严格校验 `data_offsets` 越界与 shape/字节数匹配，核心解析文件零使用 `strcpy`/`sprintf`/`strcat`/`gets`。
3. **64 位文件偏移**：`h3_platform.h` 将 `off_t` 重定义为 `int64_t` 并加 `static_assert`，彻底规避 MSVC 32 位 `long` 截断 16 GB 模型文件的问题。
4. **C ABI 与预览管线设计**：UTF-8 JSON ABI 稳定可扩展；`PreviewPipeline` 采用 `BoundedChannel(1, DropOldest)` 与原子临时文件替换，慢盘/PNG 编码不阻塞 CUDA 主链；`HistoryStore` 采用 `tmp + File.Move` 原子写入。
5. **DiT 采样网格与核心算子基础**：HyperFlow 4/6/8 步网格与 shift 公式与官方完全一致；注意力已具备 `mma.sync.m16n8k16` 张量核与大量 `H3_DISABLE_*` 回滚开关，为后续优化留好了验证基础。
