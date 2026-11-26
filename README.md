# DAPL UR5e Deployment — 工作快照

整理日期：2026-11-26。此仓库保存当前仿真、适配代码与验证边界；尚未完成 DAPL 论文复现或真实 UR5e 部署。

## 当前状态

| 部分 | 已完成 | 尚未完成 |
| --- | --- | --- |
| `author_release/` | Franka Panda 非抓取模板；单环境两步零动作验证；公开权重单回合推理 | UR5e 替换、多物体 DAPL 场景、完整训练验证 |
| `dapl_ur5/` | 历史 UR5e 六轴到点基线；接口、动作约束、论文结构模型原型 | 基于真实交互数据的世界模型训练、动力学表示与 PPO 完整闭环 |
| 实机 | 本机保存了标定检查和用户报告的抓方块验证 | 新策略的感知、接触控制和实机闭环 |

`model_624.pt` 是旧 UR5e 到点基线。`model_46000.pt` 是作者公开的 Franka CORN/ICP 策略；它们均不是已经训练完成的 UR5e DAPL 策略。权重不包含在本 Git 仓库内。

2026-11-20 的本地验证：Franka 观测为 1580 维、动作为 7 维；公开权重单回合脚本记录 1/1 成功，仅证明最小端到端执行。旧 UR5e 基线 600 步检查输出有限，平均位置误差 0.242364 m，平均姿态误差 2.237203 rad；该统计包含初始状态与重置。

## 当前场景

![Franka 场景几何预览](docs/current_environment_geometry.png)

此图来自 2026-11-21 加载的实际 USD 网格和物理位姿。灰色为 Franka，橙色为目标物体。这是软件生成的几何预览，不是 RTX 截图；当时 RTX 渲染启动崩溃，尚未解决。当前公开非抓取任务没有替换成 UR5e。

## 目录

- `author_release/`：公开非抓取仓库源码快照及本机兼容补丁。入口为 `run_public_release.sh`。
- `dapl_ur5/`：历史六轴适配工程、UR5e 资产、测试和到点训练脚本。实验室身份与路径已脱敏；内部每日记录和交接文档未上传。
- `vft/`：历史工程的隔离导入入口。
- `docs/`：场景预览及源码来源。

## 运行说明

这是源码快照，不是可以解压即用的完整运行环境。Python 环境、CUDA 编译工具、Isaac Lab 源码依赖、数据集、模型权重、标定原始文件与运行日志均未上传。

作者公开环境使用 Isaac Sim 5.0、Isaac Lab 2.2.0；本机验证使用 PyTorch 2.7.0+cu128、FlashAttention 2.8.3、PyTorch3D 0.7.8。安装要求和下载链接见 [上游说明](author_release/README.md)，历史本机配置见 [LOCAL_SETUP.md](author_release/LOCAL_SETUP.md)。需要在新机器上重建 `.venv`，安装任务扩展，并设置 `DGN_DATA_ROOT`。

完成依赖配置后，在 `author_release/` 中运行：

```bash
./run_public_release.sh scripts/smoke_public_env.py --headless --num_envs 1 --steps 2
./run_public_release.sh scripts/preview_public_env.py --headless --geometry-only \
  --output runtime/current_environment_geometry.png
```

使用公开策略前，还需下载上游说明中的 `model_46000.pt` 和 ICP 编码器权重到 `author_release/ckpts/`：

```bash
./run_public_release.sh scripts/eval.py --headless \
  --task Isaac-nonPrehensile-Franka-v0 --num_envs 1 --num_episodes 1 \
  --checkpoint ckpts/model_46000.pt
```

`run_public_release.sh` 的 EULA 配置来自原机器用户已同意许可的安装流程；在新机器运行前，请自行阅读并接受 NVIDIA 的适用许可。

旧工程的 `config/lab_ur5.json` 已改为未配置模板，机器人地址是回环占位地址 `127.0.0.1`。运行实机工具前须自行填写设备参数；实机运动开关保持关闭。文档中的 `/path/to/` 也是占位路径。

## 下一步

建立多物体接触场景和时间对齐的动力学数据采集，验证世界模型训练，再接入冻结编码器的 PPO 与交替训练。完成仿真方法验证后，再适配 UR5e 和真实感知/控制链路。

论文：https://arxiv.org/abs/2603.09882 。本仓库包含自主适配代码和第三方代码快照，不应标注为作者完整官方 DAPL 实现。
