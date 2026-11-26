# 本机仿真环境

2026-11-20 已验证单环境 UR5e reach 训练及旧 checkpoint 仿真运行。

## 运行版本

- Python 3.11.15，项目解释器为 `.venv/bin/python`。
- Isaac Sim 5.1.0.0，PyTorch 2.7.0+cu128。
- Isaac Lab v2.2.0，Python 包 0.44.9，commit `46dff135f44683f031edf346e544fcfd8456b2bb`。
- Isaac Lab Tasks 0.10.45，Assets 0.2.2，RL 0.2.3，RSL-RL 2.3.3。
- NVIDIA RTX 5090，驱动 595.99.02。

本机采用现有 Isaac Sim 5.1 运行库，历史训练使用 5.0.0-rc.45。当前组合通过短训练和 600 步旧模型检查，长期训练和 GUI 显示尚待验证。

`.venv` 使用 system-site-packages，复用 `/path/to/local_user/dynamic_lab/miniconda3/envs/dyndex` 的 Python、Isaac Sim、PyTorch 等运行库，同时在项目环境内安装固定版本的 Isaac Lab 与 RSL-RL。因此仍依赖该基础环境及其安装路径。

## 启动

在 `dapl_ur5` 目录运行一次短训练。

```bash
bash scripts/run_single_env_training.sh 1
```

原来的 625 次迭代训练命令如下。每次运行创建新的时间戳日志目录。

```bash
bash scripts/run_single_env_training.sh 625
```

评估旧 checkpoint 的命令如下。

```bash
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python scripts/evaluate_single_env.py \
  --headless --steps 600 \
  --checkpoint logs/rsl_rl/ur5e_reach_single_env_smoke/2026-11-05_16-28-46_baseline_only/model_624.pt
```

用户于 2026-11-20 明确同意 NVIDIA Omniverse 许可，训练启动器据此设置许可环境变量。

在本机重新创建项目环境时，运行以下命令。vendor 目录需保持已恢复的固定版本。

```bash
bash scripts/setup_local_environment.sh \
  /path/to/local_user/dynamic_lab/miniconda3/envs/dyndex/bin/python
```

## 验证结果及限制

- 一次 PPO 迭代完成 32 条交互，退出码为 0，并生成 `model_0.pt`。
- 旧 `model_624.pt` 完成 600 步仿真，退出码为 0，观测和动作保持有限。
- 600 步全程平均末端位置误差为 0.242364 m，平均姿态误差为 2.237203 rad。统计包含初始状态和重置，表示旧 reach 策略表现，任务尚未设定成功判据。
- 既有测试 31 项通过，1 项因硬编码的历史标定路径缺失失败。新标定候选文件单独结构核验通过，用户已报告抓取验证成功。
- 仿真日志保留了无显示服务器、空辅助 link 的 USD visual 引用和 Fabric 可视化警告。此次 headless 训练和评估正常退出，GUI 渲染效果尚未验证。
- readiness 工具现支持 pip 安装的 `isaacsim` 探测；完整 DAPL 的配置项仍会使其返回 2。

结果位于 `runtime/environment_restoration_20261120.json`、`runtime/checkpoint_evaluation.json` 和同目录日志。
