# 验证环境 / Verification environment

这个目录是一套可复现的独立验证环境，用来检验本仓库的主要结论，尤其是推翻 Bétermin–Knüpfer–Nolte 猜想 2.7 的四粒子高斯反例。完整的中文验证报告见 [REPORT_zh.md](REPORT_zh.md)，计算资源统计见 [RESOURCE_USAGE.md](RESOURCE_USAGE.md)。

## 环境组成

| 组件 | 版本 | 用途 |
| --- | --- | --- |
| Lean 4 + mathlib | Lean 4.28.0，mathlib `v4.28.0`（由 `lean/lake-manifest.json` 锁定） | 重新检查仓库中的机器证明，另附独立复述与负面测试 |
| Python | 3.13 | 数值与符号验证 |
| python-flint（Arb 球算术） | 0.9.0 | 带严格误差界的区间计算：每个数都是一个保证包含真值的小区间 |
| mpmath / sympy / numpy / scipy | 1.3 / 1.14 / 2.5 / 1.18 | 高精度数值、符号推导、数值优化 |
| psutil | — | 资源计量 |

## 使用方法

```sh
bash verification/setup_env.sh   # 一次性安装：elan、Python 库、mathlib 预编译缓存（约 7 GB）
bash verification/run_all.sh     # 运行全部 24 项快速检查（约 1–2 分钟），任何一项失败都会报 FAIL
```

`run_all.sh` 通过 `tools/measure.py` 运行每个程序，记录它用了多少核、CPU 时间、峰值内存（PSS）和墙钟时间，写入 `results/ledger_run_all.jsonl`。各程序的输出在 `results/logs/`。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `setup_env.sh` · `run_all.sh` | 安装与一键运行 |
| `tools/measure.py` | 单程序资源计量器（对整个进程树每 0.1 秒采样，并读取 getrusage） |
| `tools/sysmon.py` | 全机采样器，每 2 秒记录一次 CPU 与内存 |
| `independent/lit_bkn/` | 对照 BKN 原文（arXiv v1–v3 与期刊版），按原文定义用 Arb 认证反例 |
| `independent/lit_context/` | 文献检索与引用统计，并检查与 GLL/BEGM 尖锐界面估计的关系 |
| `independent/rigorous_numerics/` | 用实空间直接求和与傅里叶/θ 函数两种方法，以 Arb 认证 $E(U)$、$E(X)$ 及证明中的各项事实 |
| `independent/audit_gauss/` | 逐行审计定理 1（高斯反例）与命题 2（局部不稳定性）的证明 |
| `independent/audit_riesz/` | 审计定理 3（指数核与里斯势），含 25,000 个随机构型的压力测试和 1,092 次优化 |
| `independent/landscape/` | 高斯链能量景观：阈值 $b_s$、$b_d$，以及各 $N$ 下的临界值 $b^*(N)$ |
| `independent/audit_dilute/` | 审计低密度结晶定理（$b\ge4$），用有理数与 Arb 认证全部常数 |
| `independent/lean_audit/` | Lean 审计：独立复述定理（`Restate.lean`），以及必须失败的负面测试（`Negative*.lean`） |
| `independent/critic/` | 交叉核对和补充检查，包括伸展指数族 $e^{-r^\alpha}$ 与二维 Bétermin–Faulhuber 猜想的初步检验 |
| `results/` | 资源账本、全机采样数据和运行日志 |

每个子目录中的 `*.out`、`*_out.txt`、`*.json` 是验证时实际运行的输出记录。耗时较长的程序（数值景观扫描、里斯势压力测试，每个单核运行几分钟到二十分钟）没有放进 `run_all.sh`，可以进入相应目录直接用 `python3 脚本名.py` 运行。

## 验证结论一览

| 结论 | 结果 | 依据 |
| --- | --- | --- |
| T1：四粒子高斯构型 $X=(0,\tfrac32,2,\tfrac52)$ 的能量严格低于等距链 | ✅ 正确 | 5 次独立 Arb 认证（每次两种方法）；逐行证明审计；Lean 机器证明并独立复述 |
| T1 确实推翻 BKN 猜想 2.7（期刊版 = arXiv v3；在 v2 中编号为猜想 2.6） | ✅ 成立 | 逐字核对原文的定义、符号约定和适用范围 |
| P2：局部不稳定性 | ✅ 正确（条件偏保守） | 证明审计与 Arb 分支定界 |
| T3：指数核混合与所有里斯势 $p>0$ | ✅ 正确，但可由已有结果（GLL/BEGM）推出；未覆盖对数势 | 符号复推与大规模压力测试，0 个反例 |
| T4：低密度 $b\ge4$ 时等距链全局最优 | ✅ 正确（一次审计，未形式化，常数余量很小） | 全部常数经严格认证，数值压力测试 |
| Lean 形式化 | ✅ 忠实可靠，只用 3 个标准公理 | 定义审计、独立复述、9+4 个负面测试 |
