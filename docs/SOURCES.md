# 源码与资产来源

- `author_release/` 来源：https://github.com/SteveOUO/IsaacLab-nonPrehensile ，提交 `2b1ce446f1743b90b75f32fb805f5121ee1d726c`。
- 该仓库自述为 DyWA 的 Isaac Lab 非抓取模板，使用 CORN/ICP 与自定义 RSL-RL；不是完整 DAPL 发布版。
- 本地补丁：DGN 路径改为环境变量；跳过小批量中没有环境对应的资产组；增加启动入口、有限运行检查和几何预览脚本。
- Isaac Lab 依赖的历史固定提交：`46dff135f44683f031edf346e544fcfd8456b2bb`，源码不随此快照上传。
- `dapl_ur5/assets/` 来源及修改见 [UR5E_ASSET_SOURCE.md](../dapl_ur5/assets/UR5E_ASSET_SOURCE.md)。
- `dapl_ur5/` 与 `vft/` 为恢复的历史适配工程；其中模型结构原型不等于已训练的 DAPL 模型。
- 保留各源码文件原有的版权和许可声明。第三方代码及资产受其各自条款约束；此快照没有为其重新授予统一许可。
- 不上传上游演示媒体、下载数据集、权重、虚拟环境、编译工具链和本机标定原始文件。

权重校验记录（权重需另行获取）：

| 权重 | SHA-256 |
| --- | --- |
| 公开 `model_46000.pt` | `7cfbc4b8b95617573bddeb87dc8155777936342211a03611534c78fa13ca80ed` |
| 公开 ICP `512-32-balanced-SAM-wd-5e-05-920` | `f4c72e764fe1cfe4e6f08add3e24c53001032338c3088669f09e8840883fea7a` |
| 历史 UR5e `model_624.pt` | `aabb761d2ed773d5f9be7d84c4d37197e6f88a13ac9fdc2ff6048e3330e17beb` |
