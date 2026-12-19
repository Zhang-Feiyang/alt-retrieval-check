# ALT 离线轨迹检索与阈值复核

本仓库提供 [StanfordMSL/alt](https://github.com/StanfordMSL/alt/tree/939ed620276f0088d7e86021dbf1bc37240f02e0) 的离线核对脚本和原始输出。研究对象是 [He 等的 ICLR 2026 论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/122ea6470232ee5e79a2649243348005-Paper-Conference.pdf) 第 4 节的双视角、无位姿配置。

这里的运行由本人在 Linux CPU 实验环境完成，包括依赖排错、默认脚本测试、阈值核对和计时。使用作者公开的图像、权重和轨迹库。未训练模型，未运行扩散策略对照，也未操作真实机械臂。

## 文件定位

网页中按前缀区分各组输出。报告内的目录名称在这里对应文件名前缀，例如 evidence/cases.csv 对应 [evidence_cases.csv](evidence_cases.csv)。两次计时分别见 [benchmark_latency.csv](benchmark_latency.csv) 和 [package_test_latency.csv](package_test_latency.csv)。

[alt-retrieval-check.zip](alt-retrieval-check.zip) 保留原始 29 个文件的目录结构，解压后可以单独使用。直接下载整个仓库也可在根目录运行以下命令。

## 直接核验已有结果

下载解压，在本目录打开终端，用 Python 3.12 运行下列命令。此步只读 CSV 和校验清单，无需联网或安装第三方库。

```bash
python verify.py
```

| 相似度阈值 | 分布内命中 | 8 个场景命中 | 误配 | 回退 |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | 31/31 | 6 | 2 | 0 |
| 0.75 | 31/31 | 6 | 0 | 2 |
| 0.90 | 31/31 | 5 | 0 | 3 |

三个阈值用同一批 39 对图像。分布内目标编号与图像编号相同，场景组的目标均为轨迹 5。0.50 时，样例 6、7 分别返回轨迹 7、6。0.75 时两者触发回退，0.90 时样例 5 也触发回退。回退只能说明阈值分支被激活，七维全零占位值未经物理验证。

论文表 3 在 0.75 和 0.90 两行各出现 2 个和 7 个 OOD 标记。图 3 的场景顺序与仓库文件顺序有差异。按图像内容比对，0.75 时论文标记的是两张光照变化图，公开样例触发的是猫和狗。未确认两边输入逐像素相同、权重完全相同或测试协议相同。

## 重新运行并保存新日志

需要 64 位 Python 3.12 和网络连接。建议先建立独立虚拟环境。Windows 在 PowerShell 中使用下列命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe run.py --time
```

Linux 使用以下命令。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python run.py --time
```

run.py 会下载固定版本源代码包和 ResNet-18 权重，核对 SHA-256 后只提取所需文件。去掉 --time 可跳过计时。运行输出写入 runs 下的新时间目录。原始图像、模型、下载缓存和本地新日志均不随本仓库发布。如需个人核验，保留新目录中的真实输出。平台与负载会影响计时。

## 各文件与测量范围

- evidence_session.log 保存运行环境、哈希值、命令和时间。evidence_rollout.log 保存默认测试。compat.py 在 PyTorch 的受限加载模式下允许所需的 NumPy 类型，执行未经改写的 rollout.py。
- thresholds.py 调用作者的 realtime_rollout。evidence_thresholds.log 与 cases.csv 为第一轮输出，repeats_ 开头的文件中是两轮复跑的逐例记录。三轮的 CSV 相同。第二次复跑采用 requirements.txt 中的图像库版本，首次主运行的依赖详见 session.log。
- time_alt.py 预先载入 31 对图像，预热一轮，再计时五轮，阈值为 0.75。latency.csv 记录 155 次调用。均值 67.51 ms，中位数 62.48 ms，P95 为 96.60 ms。计时包含图像预处理、编码、查询、动作读取和日志写入内存。与论文表 3 的 MIT 范围和设备未确认一致。
- 本仓库保留可公开的原始日志，不含学生报告、签名、个人路径或账号凭据。下载的制品遵循各自的上游许可。

## 对仓库脚本的复查

package_test_ 开头的文件保存 15:06 至 15:07 使用 run.py 从本地缓存的已校验原版压缩包和权重重新执行的记录。该次的 117 行检索记录与第一轮逐项一致。另一次 155 次计时的平均值为 80.88 ms，中位数为 76.47 ms，P95 为 110.66 ms。两批 CPU 测量分别列出，未选择较快一次代表全部结果。
