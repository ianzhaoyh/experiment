# PEGS × HexaShell 实验方案与交接

## 要交付的结果

在 PEGS 桌面起步任务上运行 HexaShell。先完成学习阶段，每个规格生成一个 skill，再使用冻结的 skill 和固定测试 seed，与我们的完整框架逐轮对比。

| 阶段 | 规格数 | 每档 seed | 合计 | 名单 |
|---|---:|---:|---:|---|
| 学习 | 16 | 3 | 48 | `splits/hexashell_learning.tsv` |
| 正式对比 | 16 | 10 | 160 | `splits/paired_test.tsv` |

16 档覆盖圆销和方销的 20/100 µm，三角销、五边形和八边形销的 50/100 µm，USB-A 的 50/100 µm，USB-C 的 40/50 µm，HDMI 的 40/80 µm。间隙均为单侧。RJ45 暂停。

## 固定运行设置

- 使用 HexaShell `11d48444ca8a09413cb03fe9d6e2521d3e1e8fa3`、PEGS 桌面适配和 1,800 步运行补丁。模型使用 **GPT-6 Astra，reasoning effort `high`**。
- 每轮从空夹爪、零件静置在桌面开始。校验 seed、规格和初态哈希。每个回合使用独立上下文。
- 每轮最多 **1,800 个仿真控制步、40 次模型回复**。用墙钟记录用时，包括模型推理与工具执行。连接中断或客户端启动失败记为基础设施中断，以同一 seed 补测。
- 系统提示提供环境与接口说明，包括相机、桌面、坐标系和动作指令。Agent 可用前视和腕部 RGB-D、相机标定、可见末端与夹爪状态及 HexaShell 的 Python 操作接口。学习时 skill 为空。Agent 的输入里没有腕力读数、仿真真值、预写抓取或插入策略。
- 使用共享 PEGS 判分。在 1,800 步内连续 30 个控制步满足对应零件的插入判据即记成功。加速度、穿透等仿真诊断另行记录。历史状态和诊断值只供评测日志使用。

## 顺序

1. **检查一轮。** 先确认能够打开板件、验证初态哈希、渲染两路相机，并收到同一模型的带图回复。保存结果 JSON 和事件日志。UMN1 已对 16 档各抽一个正式 seed，通过初态哈希、两路 RGB-D、HexaShell 状态请求、一个控制步和评测器的离线检查。换环境时可以用 `adapters/hexashell/check_adapter.py` 对 `splits/paired_test.tsv` 重做该检查。
2. **跑学习集。** 执行 48 轮，每档用名单上的三个 seed。已完成且协议一致的回合直接复用。退回执行错误的任务时使用同一个 seed。当前 UMN1 记录完成前两个圆销 20 µm 学习回合。第三轮中断源于客户端线程资源错误，属于下一轮待补测。
3. **冻结 skill。** 每档只用该规格三个学习回合的模型可见动作、观测反馈和最终评测结果，生成一个 Markdown skill。审核其中的经验与来源，记录所用 seed、模型及文件哈希。未验证的做法在 skill 里标明。
4. **跑正式测试。** 确认各档的 skill 已冻结后，跑正式名单中的 160 轮，每轮加载对应规格的 skill。模型不能看到完整框架的结果，也不能把测试轨迹写回 skill。使用同 seed 同初态与我们的完整框架对齐。完整框架的归档记录优先复用，原档提前截停的轮次按旧预算单独标记。

## 已部署 UMN1 环境的运行命令

以下命令用于已有 Agent_Robo、FINEST、mjfit、HexaShell 和 Astra 登录的 UMN1 实验环境。操作员使用自己的授权访问和有效 GPU 预约。若操作员使用独立安装，先按 [复现与迁移说明](reproduction.md) 配环境，再核对模型和场景。

```bash
cd ~/Robotics/Agent_Robo
bench="$PWD/results/hexashell_pegs_circle20_20261220"
gpubook g
printf 'GPU index from gpubook g: '
read -r PEGS_GPU
printf 'Booking ID from gpubook g: '
read -r PEGS_BOOKING
export PEGS_GPU PEGS_BOOKING

# 先运行或恢复学习集。命令会跳过已经完成的回合。
flock -n "$bench/learning-serial.lock" bash "$bench/run_learning_complete.sh"

# 核查进度。该命令只读已完成的结果。
python3 "$bench/summarize_learning.py" \
  "$bench/learning_roster.tsv" "$bench/learning_1800steps_40replies"

# 所有 skill 冻结后，再执行正式测试。
bash "$bench/run_roster.sh"
```

在提示中填入实际预约的 GPU 序号和预约 ID。UMN1 的原部署使用单回合串行，单次仿真与客户端共用 16 线程和进程额度。客户端遇到 `Resource temporarily unavailable` 时保留中断日志，核对现场资源，再恢复同一个学习 seed。实验者需要在开跑前确认 GPT-6 Astra high 可用。

## 返回材料

- 每轮的 `result.json`、`events.jsonl`、`cells.jsonl`、`trajectory.npz`，以及已保存的回放。学习阶段附上每个规格冻结的 skill 和生成清单。
- 逐轮记录包含任务、间隙、seed、初态哈希、成功、首次稳定插入步、总步数、模型回复数、墙钟秒数、动作执行时间、总 token 和未缓存 token。保留物理异常以及因资源问题中断的原因。
- 正式 HexaShell 的结果回填现有 **PEGS 主表**，消融继续维护现有 **PEGS 消融表**。沿用已锁定的 seed，正式对比不再按成功率筛选或替换。
