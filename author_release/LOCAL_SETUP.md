# 作者公开版本的本机搭建

此目录克隆自 `SteveOUO/IsaacLab-nonPrehensile` 的 main，提交为 `2b1ce446f1743b90b75f32fb805f5121ee1d726c`。

用户选择搭建该公开发布版本。它使用 Franka Panda、DGN 物体资产、CORN ICP 编码器和作者自定义 RSL-RL。它是 DAPL 项目页当前链接的公开模板，未包含论文中完整的 Clutter6D 和动力学世界模型训练代码。

公开资产被解压到 `data/extracted/DGN`，公开策略为 `ckpts/model_46000.pt`，公开 ICP 权重为 `ckpts/512-32-balanced-SAM-wd-5e-05-920`。上游 `env.py` 的硬编码资产路径已经改为读取 `DGN_DATA_ROOT`，未设置该变量时保留作者原始路径。

使用入口 `run_public_release.sh`，它设置资产根目录、Python 路径、项目本地 C/C++ 工具链和已获用户同意的 Omniverse EULA 环境变量。

## 本机验收结果（2026-11-20）

- Isaac Sim `5.0.0.0`、PyTorch `2.7.0+cu128`、FlashAttention `2.8.3`、PyTorch3D `0.7.8` 已在 RTX 5090 上导入；PyTorch3D 的 CUDA KNN 算子通过。
- `scripts/smoke_public_env.py` 已用 1 个 headless Franka 环境完成创建、reset 和两步零动作。该环境的策略观测形状为 `(1580,)`、动作形状为 `(1, 7)`。
- 作者提供的 `ckpts/model_46000.pt` 已加载并完成 1 个仿真 episode；产生的 `ckpts/eval_summary.json` 记录为 1/1 成功。该单次结果只验证端到端执行，不能作为论文或真实机器人成功率。
- 为支持小规模开发验收，修正了公开点云观测循环在 `num_envs < 资产数` 时对空资产组建立 `torch.arange` 的错误；完整批量的轮转采样保持不变。

有限环境验收命令：

```bash
./run_public_release.sh scripts/smoke_public_env.py --headless --num_envs 1 --steps 2
```

公开 checkpoint 的最小评估命令：

```bash
./run_public_release.sh scripts/eval.py --headless --task Isaac-nonPrehensile-Franka-v0 \
  --num_envs 1 --num_episodes 1 --checkpoint ckpts/model_46000.pt
```

```bash
./run_public_release.sh scripts/random_agent.py --headless --task Isaac-nonPrehensile-Franka-v0 --num_envs 1
```

`random_agent.py` 是无限循环示例；在自动验收中优先使用上述有限脚本，以避免强行终止 Omniverse 时的退出断言。Warp 的 `cuDeviceGetUuid` 警告、headless 显示警告和 point-instancer 警告在本机验收中没有阻止环境创建、动作执行或 checkpoint 推理。
