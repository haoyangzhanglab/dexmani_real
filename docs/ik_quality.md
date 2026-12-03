# xArm7 IK 质量与奇异点诊断

## 范围

本次改动仅覆盖 xArm7 末端 IK 的求解质量诊断与奇异点附近的连续性正则。不会改变 Raw/Zarr 字段、策略动作表示、URDF、关节顺序、工作空间、速度边界、Ruckig 轨迹约束或设备提交协议。

## 求解终止状态

SciPy `least_squares` 的状态按以下语义记录：

- `status > 0`：满足至少一个正常终止条件，标记为 `converged`。
- `status == 0`：达到 `max_nfev`，标记为 `max_nfev`，不再误认为正常收敛。
- `status < 0`：优化器失败，保持原有异常路径。
- `h == 0`：不执行优化，标记为 `no_step`。

为避免破坏实时跟踪，`max_nfev` 的有限部分解仍可被考虑；但必须通过既有的关节/速度边界、目标函数不增、末端工作空间检查，并且归一化末端误差不能比本拍初始参考更差。该误差使用 hypot(欧氏距离 / 0.3, 相对旋转角)，而优化目标使用加权 SE(3) 对数残差及关节正则。该规则不宣称末端已经到达目标。

## 奇异点处理

在当前 command 关节状态计算 Pinocchio 的 6x7 末端局部雅可比，并按现有任务残差尺度进行行缩放：

`J_scaled = diag(1/0.3, 1/0.3, 1/0.3, 1, 1, 1) J`

使用最小奇异值 `sigma_min` 诊断局部可操作性。当最小奇异值小于等于 1e-12 时，条件数以有限哨兵值 `max(sigma_max, 1) / 1e-12` 记录，避免把 Infinity 写入 JSON；应结合 `min_singular_value` 解读。低于配置阈值时，提高现有 command/anchor 连续性正则：

`scale = min(max_scale, (threshold / sigma_min)^2)`

零奇异值直接取上限，阈值以上 scale 为 1。权重同时乘在 command 和 anchor 的残差上，二次代价因此随倍数的平方变化。该机制只改变优化目标中的软正则，不放宽也不替代关节限位、每周期速度边界、工作空间边界、Ruckig jerk/加速度约束或硬件安全功能。

配置项位于 `MotionConfig`：

- `ik_singularity_sigma_threshold`：默认 0.05。
- `ik_singularity_max_regularization_scale`：默认 1.0；显式设置大于 1 的值可启用缩放。

默认上限来自离线对照。阈值仍属实验参数，低奇异值描述局部任务几何，实际运动效果需要另行验证。[离线 A/B 实验](ik_ab_benchmark.md)

## 诊断

`IKResult.diagnostics` 新增：

- 求解终止类别、SciPy status、nfev、optimality。
- 末端位置误差（m）和旋转误差（rad）。
- 优化前后的归一化末端误差。
- 最小奇异值、条件数、实际正则缩放倍数。

遥操作和键盘点动的现有 timing 事件可选记录 `ik_diagnostics`。不写入训练 Raw/Zarr，因此不改变已有数据 schema；旧记录仍可读取。

## 测试

运行：

```bash
python -m unittest discover -s tests -v
```

测试通过真实 URDF 的有限差分检查 LOCAL 雅可比行序，覆盖部分解的质量与边界、旧配置、两个遥操作入口和提交失败。真实机器人运动效果、不同 TCP/工具配置、奇异点阈值和延迟仍须在安全工作区内通过仿真及受控实机实验验证。
