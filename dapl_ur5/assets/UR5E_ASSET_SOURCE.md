# UR5e 仿真资产来源

- 本目录中的 `ur5e/` 于 2026-11-05 从本机只读路径
  `/path/to/lab_user/baichuan/pmbs/assets/ur5e` 复制。
- 来源仓库：`https://github.com/arc-l/pmbs.git`
- 来源提交：`663e47f5213c879995a03963a442e3d6abffd42f`
- 唯一文本修改：副本 `ur5e/ur5e.urdf` 内 14 个
  `package://ur5e/` 网格 URI 改成可移植的相对路径。
- 原目录和原文件均未修改。

注意：该 URDF 明确说明默认运动学参数不等于当前物理机械臂的控制器标定参数。
它只用于本阶段仿真训练，不能视为实验室机械臂的精确数字孪生。
