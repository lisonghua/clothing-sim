# P0 环境检测报告 — SwiftTailor POC

| 项目 | 内容 |
|---|---|
| 阶段 | P0：GPU 环境检测与安装（任务 1 已执行；任务 2/3 因无 GPU 按任务书停机规则未执行） |
| 检测时间 | 2026-12-29 02:20–02:21 UTC |
| 检测对象 | 当前 Arena 工作沙箱（**不是** GPU 服务器） |
| 官方依据 | SwiftTailor 官方 `INSTALL.md` / `README.md`（Qualcomm-AI-research/garment-gen，main 分支，2026-12-29 核对） |
| 结论 | 🔴 **BLOCKED — 当前机器不满足官方前置条件，已按任务书要求停止安装，等待 GPU 服务器。不要在此机器上继续 P0 任务 2/3 或 P1。** |
| 原始证据 | `reports/P0_environment_evidence.json` / `reports/P0_environment_evidence.md`（由 `scripts/check_environment.py` 自动生成，退出码 2） |

> 说明：本文所有数值均为本机实测原始输出，未做任何推测性填充。24GB/32GB/48GB 显存是否够用、模型能否在租赁 GPU 上运行等问题，**尚未验证**，需在 GPU 服务器上实测后回填。

---

## 1. 任务 1：当前沙箱环境实测

| 检查项 | 要求（官方 INSTALL.md 前置条件） | 实测结果 | 判定 |
|---|---|---|---|
| 操作系统及版本 | Linux，官方测试 Ubuntu 20.04+ | Debian GNU/Linux 12 (bookworm)，kernel 6.1.158+，x86_64 | ⚠️ 非官方测试系统（沙箱镜像决定，不可改） |
| NVIDIA GPU 型号 | NVIDIA GPU with CUDA support（官方测试 H100、A100） | 无：`nvidia-smi: command not found`，`/dev/nvidia*` 不存在，`lspci` 无 VGA/NVIDIA 设备 | 🔴 阻断 |
| GPU 显存 | —（官方未公布最低显存，测试环境为 H100/A100） | 无 GPU，无显存 | 🔴 阻断 |
| NVIDIA 驱动版本 | 需与 CUDA 12.4 兼容的驱动 | 无驱动（`nvidia-smi` 不存在） | 🔴 阻断 |
| CUDA Toolkit 版本 | 11.5+，系统级安装，`nvcc` 在 PATH | `nvcc: command not found`，`/usr/local/cuda*` 不存在 | 🔴 阻断 |
| `nvcc --version` | 可执行 | 不可执行（未安装） | 🔴 阻断 |
| GCC 版本 | 7.2+ | gcc/g++ 12.2.0 (Debian 12.2.0-14) | ✅ |
| Python 版本 | 3.10（官方 conda 环境） | 系统 Python 3.11.2 (`/usr/bin/python3`) | ⚠️ 需 GPU 服务器上用 conda 新建 3.10 环境解决 |
| CPU 核数 | — | 2 个逻辑核，Intel Xeon @ 2.60GHz | ⚠️ 严重不足（PyTorch3D 源码编译会极慢） |
| 系统内存 | — | 总计 3.8 GiB（可用约 3.6 GiB），无 Swap | 🔴 严重不足（模型加载/编译极易 OOM） |
| 磁盘剩余空间 | — | 21 GB 总量，剩余约 20.7 GB | 🔴 不足（torch cu124 + 编译 + 权重 + 数据需数十 GB，建议 ≥100 GB） |
| conda / mamba | 需 conda（Miniconda/Anaconda）建 `swifttailor` 环境 | 未安装 | ⚠️ GPU 服务器上安装 |
| git / git-lfs | git 必需；git-lfs 仅 Warp 可选步骤需要 | git 2.39.5 ✅；git-lfs 未安装 | ⚠️ Warp 步骤前在服务器安装 |
| Blender | 用于结果检查（P1/P4） | 未安装 | ⚠️ 服务器或本地检查机安装 |
| PyTorch | 2.6.0+cu124（安装阶段） | 未安装（`ModuleNotFoundError: No module named 'torch'`） | ⏸ 安装未开始（见第 3 节） |

原始命令输出摘要：

```text
$ cat /etc/os-release        → PRETTY_NAME="Debian GNU/Linux 12 (bookworm)"
$ nvidia-smi                 → bash: nvidia-smi: command not found
$ nvcc --version             → bash: nvcc: command not found
$ gcc --version              → gcc (Debian 12.2.0-14+deb12u1) 12.2.0
$ python3 --version          → Python 3.11.2
$ nproc                      → 2
$ free -h                    → Mem: 3.8Gi total
$ df -h .                    → 21G total, 20G avail
$ python3 -c "import torch…" → ModuleNotFoundError: No module named 'torch'
```

完整机器可读证据见 `reports/P0_environment_evidence.json`。

## 2. GPU 检查结论

```text
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
→ 无法执行：torch 未安装，且本机无任何 NVIDIA 设备（torch.cuda.is_available() 在此机器上不可能为 True）。
```

按任务书 P0 任务 1 的停机规则——「如果 GPU 不可用、驱动不兼容、nvcc 缺失，不要继续安装模型，先生成环境诊断报告」——**P0 在任务 1 后停机**。这不是安装失败，而是前置条件不满足时按流程主动停机，没有在 CPU 沙箱上做注定失败且浪费资源的安装尝试，也没有擅自更换任何官方依赖版本。

## 3. 任务 2/3 状态（未执行，及原因）

| 任务 | 状态 | 原因 / 已核对的官方步骤 |
|---|---|---|
| 任务 2：安装 SwiftTailor（conda `swifttailor` / torch 2.6.0+cu124 / requirements / GarmentCode / SwiftTailor / 权重） | ⏸ **未执行** | 无 GPU、无 nvcc、无 conda。官方步骤已于 2026-12-29 与官方 INSTALL.md 逐条核对并写入 `configs/poc.yaml`；到 GPU 服务器后按第 5 节顺序执行并全程记录日志。 |
| 任务 3：模型加载检查（PatternMaker / GarmentSewer 导入、GPU 识别、权重完整性、显存） | ⏸ **未执行** | 依赖任务 2。官方导入检查命令已确认（见第 5 节），不猜测。 |

已核对的官方安装要点（来自 INSTALL.md，原文要点而非转述猜测）：

- 先装 PyTorch：`pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124`，再装其余依赖。
- PyTorch3D 为可选项（benchmark 用）：`FORCE_CUDA=1 pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation`，必须在 torch 已可导入之后执行（需 nvcc 编译）。
- GarmentSewer 导入：`from swifttailor.garmentsewer.dpt import DPTGIM`；PatternMaker 导入：`from swifttailor.patternmaker.st_model import SwiftTailorForCausalLM`。
- 权重：`bash scripts/download_weights.sh`，预期布局 `weights/patternmaker/{config.json, model.safetensors}`、`weights/garmentsewer/dpt.pt`。
- NVIDIA Warp（GarmentCode 自研 fork）为可选项：仅布料仿真需要，图片→网格推理不需要 → 按任务书要求不作为前置条件；flash-attn 安装失败时按官方说明回落标准 attention。
- 已知坑（官方 Troubleshooting）：GarmentCode 需把其目录加入 `PYTHONPATH`；`numpy<2` 被 requirements 锁定；`deepspeed` 缺失时需单独 `pip install deepspeed` 才能加载 checkpoint；warp.so 需要 GCC 7.2+ 与 CUDA 11.5+。

## 4. 本阶段实际产出（已验证可用）

| 产出 | 路径 | 说明 |
|---|---|---|
| 环境检查脚本 | `scripts/check_environment.py` | 仅标准库；采集任务 1 全部字段，缺工具不崩溃，输出 MD+JSON；有阻断项退出码 2、无阻断退出码 0。GPU 服务器上可直接复跑完成任务 1 的服务器版检测。 |
| 检查脚本测试 | `tests/test_environment.py` | 7 项 unittest（健康 GPU 机 / 缺 GPU / 缺 nvcc / torch 无 CUDA / Python 版本等判定逻辑）。本机运行结果：`Ran 7 tests ... OK` ✅ |
| POC 配置基线 | `configs/poc.yaml` | 官方版本与官方导入命令锁定在此，不自行替换架构/权重/核心依赖版本。 |
| 原始证据 | `reports/P0_environment_evidence.json` / `.md` | 本机实测原始值（沙箱版）。 |
| 样本目录骨架 | `assets/sample_garments/garment_001/details/` | 仅空目录占位。**未伪造任何民族服饰样本图片**（任务书 P2 要求）。 |

已遵守的项目约束：未另建平行项目；未把官方源码复制进本项目（尚未 clone）；未改动现有项目结构（仅新增 `scripts/ reports/ tests/ configs/ assets/`）；模型输出不适用（未运行模型，无输出可保存）；每个失败/阻断均已落盘成文，不靠终端打印。

## 5. 下一步：GPU 服务器到位后如何续跑 P0（请确认服务器信息）

需要的服务器规格（官方前置 + 本 POC 的工程下限建议）：

- NVIDIA GPU（官方测试机型 H100/A100；**显存下限官方未公布**——24GB 是否够用未知，必须实测，请勿先验假设。若租赁可选，建议优先 ≥48GB 或 A100/H100，以免下一步因显存不足重复租赁）。请告知实际租到机型的 GPU 型号与显存，报告将如实记录。
- Ubuntu 20.04+、系统级 CUDA Toolkit ≥11.5（建议 12.4 与 torch cu124 对齐，`nvcc --version` 可见）、GCC ≥7.2、conda、git（+git-lfs 仅 Warp 可选步骤需要）。
- 建议：RAM ≥32GB、可用磁盘 ≥100GB（torch+编译+权重+数据）、CPU 核数越多越好（PyTorch3D 编译耗时与之相关）。

接入方式（安全要求）：请提供服务器 SSH 地址/用户名等连接信息与登录方式（**请不要在对话中发送密码、密钥原文或任何凭据**；如需用已配置的 SSH key，请只告知主机信息与用户名，由本机用已有凭据登录；如无法安全接入，可将下附命令清单在服务器上执行并把输出贴回）。

续跑顺序（逐条记录命令、输出与错误，不跳步、不换版本）：

```bash
# 1) 服务器版任务 1 复检（把本仓库 scripts/check_environment.py 放到服务器运行）
python3 scripts/check_environment.py            # 期望退出码 0、无阻断项
nvidia-smi; nvcc --version; gcc --version

# 2) 官方安装（独立 clone，不进本项目源码树）
git clone https://github.com/Qualcomm-AI-research/garment-gen.git external/garment-gen && cd external/garment-gen
conda create -n swifttailor python=3.10 -y && conda activate swifttailor
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 \
    --extra-index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# 可选（benchmark 才需要）: FORCE_CUDA=1 pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation
pip install -r requirements.txt
git clone https://github.com/maria-korosteleva/GarmentCode.git && pip install -e ./GarmentCode
export PYTHONPATH=$PYTHONPATH:$(pwd)/src:$(pwd)/GarmentCode
pip install -e .
bash scripts/download_weights.sh

# 3) 任务 3 导入/权重/显存检查
python -c "from swifttailor.garmentsewer.dpt import DPTGIM; print('GarmentSewer OK')"
python -c "from swifttailor.patternmaker.st_model import SwiftTailorForCausalLM; print('PatternMaker OK')"
ls -lh weights/patternmaker weights/garmentsewer   # 核对 config.json / model.safetensors / dpt.pt
```

完成后更新本报告（更换为服务器实测值）、再进入 P1 官方示例验收。P1 未通过不进入 P2。

## 6. 待确认事项（阻塞项）与用户决策记录（2026-12-29）

用户已通过选择题确认如下（不含任何凭据信息）：

| 事项 | 用户决定 | 对执行的影响（不做先验推测） |
|---|---|---|
| 服务器接入方式 | 通过 SSH 使用已配置的密钥登录 | 还缺**非凭据**的连接信息：SSH 主机地址（域名/IP）+ 用户名（不是密码/私钥）。补齐后先测试连通性；注意当前工作沙箱的出站网络可能仅放行 github/PyPI 等白名单主机，若 SSH 不可达，则回退到「用户在服务器执行命令并贴回输出」的方式继续，结论不变。 |
| GPU 型号/显存 | 计划使用 24GB/32GB 级卡（具体型号待补） | 官方仅在 H100/A100 上测试过，最低显存官方未公布。若在 24/32GB 上出现加载/推理 OOM，将如实记录为「该显存下受限」并保留日志，不擅自换模型/降精度宣称成功；届时再与用户确认是否换更大显存卡。**补记：请告知GPU具体型号。** |
| 服务器环境（OS/CUDA/conda/内存/磁盘） | 完全未知 | 到服务器后第一步跑 `scripts/check_environment.py`（期望退出码 0）+ `nvidia-smi`/`nvcc --version` 复检，全部以该原始输出为准，不预填。 |
| 民族服饰真实样本 | P1 通过后再提供 | 符合任务书顺序：P0/P1 用官方示例与空目录骨架；P2 前再收到 `garment_001` 正/背照片。本阶段不伪造样本。 |

尚待用户补齐后才能续跑 P0 任务 2/3：GPU 具体型号（含显存数值）可由服务器上 `nvidia-smi` 输出自动给出，无需人工整理。SSH 主机地址与用户名已于下方第 7 节记录。

## 7. 2026-12-29 从当前沙箱尝试 SSH（失败原因已定位）

用户提供了连接信息（非凭据）：`ssh -p 27489 root@cpod-1zgv3qwb0tr0.podtcp.compshare.cn`。

实测（2026-12-29 02:37–02:39 UTC，3 次 SSH 尝试 + 原始 socket 复测）：

```text
DNS: cpod-1zgv3qwb0tr0.podtcp.compshare.cn → 117.50.190.229
TCP 连接: 成功建立到 117.50.190.229:27489，但服务器从不发送 SSH banner，连接随即被关闭/重置（recv = b""）
ssh:   kex_exchange_identification: read: Connection reset by peer / Connection closed by remote host（退出码 255）
```

对照实验（同一沙箱、同一方法测已知提供 SSH 服务的 github.com:22）：

```text
github.com:22  → 同样 TCP 后无 banner、ssh 同样在 kex_exchange_identification 被 reset（退出码 255）
github.com:443 → 连接正常（HTTPS 白名单内）
```

**结论：失败原因是当前沙箱的出站网络白名单（仅允许 github.com / PyPI / npm 等指定主机）拦截了 SSH 流量，而不是服务器宕机或地址错误。** 因此无法从本沙箱直连该服务器执行命令，也不应据此判定服务器状态（本机侧状态为未知）。请不要为此在对话中发送密码或私钥——即使发送，沙箱出站限制也不会放行 SSH。

回退方案（请用户在本机终端用你自己的密码/密钥登录服务器后执行，把输出贴回对话或作为文件附件发回）：

```bash
ssh -p 27489 root@cpod-1zgv3qwb0tr0.podtcp.compshare.cn   # 凭据只在你自己的终端输入

# 在服务器上执行（一次性命令，约 10 秒；不需要先装任何东西）：
nvidia-smi; echo ---; nvcc --version; echo ---; gcc --version; echo ---
python3 --version; free -h; df -h .; nproc; echo ---
git clone -b arena/303ae47a-clothing-sim https://github.com/lisonghua/clothing-sim.git \
  && cd clothing-sim && python3 scripts/check_environment.py; echo "EXIT:$?"

# 然后把这一条命令的输出贴回（在 clothing-sim 目录内）：
cat reports/P0_environment_report.json
```

收到服务器原始输出后，我会：(1) 把服务器实测值回填本报告（任务 1 的服务器版）；(2) 若无阻断项，给出并请你逐条执行第 5 节的官方安装命令、把每步日志贴回（或按步指导）；(3) P0 任务 3 导入检查通过后再汇报并等待确认进入 P1。在此之前不进入 P1、不在当前沙箱装模型。

---

### 结论分类（P0 阶段版）

- **已验证可用**：本机环境检测流程与检查脚本（7 项测试通过）；官方 INSTALL.md 步骤与关键命令已逐条核对并锁定到 `configs/poc.yaml`。
- **部分可用，需要人工修正**：当前沙箱本身（Debian 12 / Python 3.11 / 无 GPU）不满足官方前置——属于环境阻塞，不是模型结论。
- **尚未验证**：SwiftTailor 在任何 GPU 上能否安装/加载/推理；24GB/32GB/48GB 显存限制；官方示例端到端结果；民族服饰双视图效果。
- **当前无法实现**（在此沙箱机上）：torch CUDA 安装、PatternMaker/GarmentSewer 导入检查、任何模型推理。
- **下一阶段建议**：提供 GPU 服务器后先复跑本脚本确认无阻断项，再严格按官方 INSTALL.md 顺序安装并逐条留痕；通过任务 3 验收后停机汇报，确认后再进 P1。
