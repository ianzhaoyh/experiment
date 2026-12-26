# 要跑哪些实验：我们的方法和五个 baseline

这份是给跑实验的人看的，两个模型，六种方法，一共 1920 局。先跑主实验 1 和 2，再跑 Direct EEF。其余四个 baseline 见[第 5 节](#5-其余四个-baseline)。

## 1. 跑什么

| 编号 | 模型 | 推理强度 | 任务 | 每种设置几局 | 共几局 |
|---|---|---|---|---:|---:|
| 主实验 1 | GPT-6 Astra（`gpt-6-astra`） | high | 8 种零件 × 粗细 2 档 | 10 | 160 |
| 主实验 2 | Claude Opus 5.5（`claude-opus-5-5`） | high | 同上 | 10 | 160 |
| Direct EEF | 上面两个模型各一遍 | high | 同上 | 10 | 160 × 2 |
| ForceHarness | 上面两个模型各一遍 | high | 同上 | 10 | 160 × 2 |
| ORA | 上面两个模型各一遍 | high | 同上 | 10 | 160 × 2 |
| HexaShell（不带技能） | 上面两个模型各一遍 | high | 同上 | 10 | 160 × 2 |
| Show-Harness | 上面两个模型各一遍 | high | 同上 | 10 | 160 × 2 |

Direct EEF 是 baseline：agent 自己用末端指令做完全程，没有约束、`align` 和 `insert`，但看得到腕部力。

所有实验都一样：每局最多 **1800 控制步，不限回复次数**，接触用硬参数。另外有 1 小时的保险，只用来停掉卡死的局。我们的方法、Direct EEF、ORA 和 HexaShell 的脚本里已经写好，不要改；ForceHarness 和 Show-Harness 也要用同样的设置。

成功的标准：零件被抓起过，并且完全插入后连续保持 30 个控制步，在 1800 步以内。物理警告只记录，不影响成功与否。

## 2. 哪个任务用哪些种子

所有模型和方法用同一批种子。

| 零件 | 粗档 | 细档 |
|---|---|---|
| 圆 | 100 µm：31001, 31002, 31003, 31004, 31006, 31007, 31010, 31011, 31012, 31013 | 20 µm：31052, 31053, 31054, 31055, 31058, 31060, 31061, 31062, 31063, 31064 |
| 方 | 100 µm：31101, 31102, 31103, 31104, 31105, 31106, 31107, 31108, 31109, 31110 | 20 µm：31151, 31152, 31153, 31154, 31155, 31156, 31157, 31158, 31159, 31160 |
| 三角 | 100 µm：31201, 31202, 31203, 31204, 31205, 31206, 31207, 31208, 31209, 31210 | 50 µm：31251, 31252, 31253, 31254, 31255, 31256, 31257, 31258, 31259, 31260 |
| 五边 | 100 µm：31301, 31302, 31303, 31304, 31305, 31306, 31307, 31308, 31309, 31310 | 50 µm：31351, 31352, 31353, 31354, 31355, 31356, 31357, 31358, 31359, 31360 |
| 八边 | 100 µm：31401, 31402, 31403, 31404, 31405, 31406, 31407, 31408, 31409, 31410 | 50 µm：31451, 31452, 31453, 31454, 31455, 31456, 31457, 31458, 31459, 31460 |
| USB-A | 100 µm：31501, 31502, 31503, 31504, 31505, 31506, 31507, 31508, 31509, 31510 | 50 µm：31551, 31552, 31553, 31554, 31555, 31556, 31557, 31558, 31559, 31560 |
| USB-C | 50 µm：31601, 31602, 31603, 31604, 31605, 31606, 31607, 31608, 31609, 31610 | 40 µm：31651, 31652, 31653, 31654, 31655, 31656, 31657, 31658, 31659, 31660 |
| HDMI | 80 µm：31701, 31702, 31703, 31704, 31705, 31706, 31707, 31708, 31709, 31710 | 40 µm：31751, 31752, 31753, 31754, 31755, 31756, 31757, 31758, 31759, 31760 |

同一份名单在 [`splits/main_test.tsv`](../splits/main_test.tsv)，还带着每个种子的孔和零件的起始位置。种子是按编号顺序取的，没有看过结果再挑；圆形跳过的几个号，是零件放到桌上站不稳、没法开局。

## 3. 怎么跑我们的方法和 Direct EEF

需要 Linux、git、`uv`（或 Python 3.11），以及代码仓库 `Agent_Robo` 的访问权限（私有，找仓库主人开）。接触网络很小，用 CPU 就行；相机渲染用 EGL，最好有显卡：没有显卡也能跑，但会慢一倍以上，用时就不能拿来比较了。

```bash
git clone https://github.com/ianzhaoyh/experiment.git && cd experiment
bash scripts/run_ours.sh setup                                     # 拉代码、装环境、自检（不花钱）
# 按提示写好 key 文件：~/.config/openai/env 和 ~/.config/anthropic/env

bash scripts/run_ours.sh gpt-6-astra --part square usb_a --seeds 1       # 先试 4 局
bash scripts/run_ours.sh claude-opus-5-5 --part square usb_a --seeds 1

nohup bash scripts/run_ours.sh gpt-6-astra --parallel 8 > astra.log 2>&1 &     # 主实验 1
nohup bash scripts/run_ours.sh claude-opus-5-5 --parallel 8 > opus.log 2>&1 &     # 主实验 2（同时跑就加 --port 25000）

nohup bash scripts/run_ours.sh gpt-6-astra direct --parallel 8 > astra_direct.log 2>&1 &   # Direct EEF，Opus 5.5 同样加 direct

bash scripts/run_ours.sh summary gpt-6-astra                       # 随时可看结果
```

- **先试跑，再估费用。** 试跑的局在正式名单里，会直接算进去。
- **断了就用同一条命令接着跑。** 跑完的会跳过，模型服务出错的那局会自动重跑。**失败的局不要重跑。**
- `--parallel` 不要超过 CPU 核数。论文要比较用时，所以最好一个实验跑完再跑下一个，用一样的并行数，机器上不要跑别的。
- Claude 接口用本地假服务器测过，还没有用真 key 跑过，第一次一定先试跑。
- key 只放在本机文件里，不要写进命令、日志或仓库。

## 4. 要得到什么结果

我们的方法和 Direct EEF，跑完把整个 `.pegs-deps/Agent_Robo/results/pegs_paper/` 交回来。每个模型一个文件夹，里面有：

| 文件 | 内容 |
|---|---|
| `episodes.csv` | 每局一行：零件、间隙、种子、成功与否、控制步数、分钟、模型回复数、token（输入、缓存、输出） |
| `table_rows.tex` | 论文主表的行，每种方法一行（`full` 是我们，`agent only` 是 Direct EEF）：粗、细两档每种零件 10 局成功几局、总成功率，平均用时和 token |
| `full/零件_间隙/种子/`，Direct EEF 在 `both/` 里 | 每局的视频、模型的逐轮回复和事件记录 |

其余四个 baseline 交各自的结果文件夹，每局至少要有上面 `episodes.csv` 里的那些列。

交之前看一眼：`summary` 最后一行如果列出“没有结果”的局，再跑一次同样的命令；主实验每种设置都应该是 10 局。
另外说明：机器的 CPU 型号、并行数，有没有中断过。

## 5. 其余四个 baseline

| baseline | 官方仓库 | 用的版本 | PEGS 的适配 | 还要做什么 |
|---|---|---|---|---|
| ORA | https://github.com/fast-rua/ORA | `ccd1801` | `adapters/ora/`，说明见 [`ora-handoff.md`](ora-handoff.md) | GPT-6 Astra 可以跑；Opus 5.5 要加 Claude 接口 |
| HexaShell（不带技能） | https://github.com/HexaFuture/HexaShell | `11d4844` | `adapters/hexashell/`，说明见 [`hexashell-handoff.md`](hexashell-handoff.md) | 同上 |
| ForceHarness | https://github.com/showlab/ForceHarness | 交结果时写明 | 不在本仓库 | 换成新种子、硬接触，不限回复次数，两个模型都能跑 |
| Show-Harness | https://github.com/showlab/Show-Harness | 交结果时写明 | 还没有 | 要自己接到 PEGS 上，再加 Claude 接口。官方仓库没有 MuJoCo 环境；[这个第三方分支](https://github.com/KasLoot/Show-Harness)加了 MuJoCo 和插插头任务，可以参考 |

ORA 和 HexaShell 的脚本已经换成新种子和硬接触，不限回复次数：

```bash
bash scripts/setup.sh && source scripts/pegs_env.sh                        # 拉两个官方仓库的固定版本、装环境
bash scripts/pegs_python.sh verify-layouts splits/main_test.tsv --one-per-setting      # 核对起始状态，不花钱

python3 scripts/run_baseline.py ora test --family square --seed 31101 --out 结果目录         # 先试 1 局
python3 scripts/run_baseline.py hexashell test --family square --seed 31101 --out 结果目录   # HexaShell 不加 --skills 就是不带技能

python3 scripts/run_baseline.py ora test --out 结果目录                                      # 160 局，断了用同一条命令接着跑
python3 scripts/run_baseline.py hexashell test --out 结果目录
```

ForceHarness 和 Show-Harness 要满足下面几条，否则不能和我们的结果放进一张表：

1. **种子**用 `splits/main_test.tsv`，零件和孔的起始位置要和表里一致。
2. **接触**用硬参数：手指、零件和孔的 `solref 0.002 1`、`solimp 0.99 0.999 0.001 0.5 2`，仿真步长 1 ms，除圆形和方形外打开平面多点接触。直接用 `adapters/hexashell/pegs_session.py` 里的 `create_station`，这些就都设好了。
3. **上限和成功标准**同第 1 节，GPT-6 Astra 和 Claude Opus 5.5 都用 high。

四个 baseline 的旧结果都不能沿用，种子和接触变了，要全部重跑。
