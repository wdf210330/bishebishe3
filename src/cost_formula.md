# Cost Formula

## 2026-05-04 18:24 静态避障越黄线与车队穿插修复

### 修改原因
静态障碍物避障时，原代价函数只惩罚轨迹误差、控制量、速度和障碍物距离，没有把黄线、实线、对向车道排除在可行空间外。优化器因此会把对向车道当成低代价绕行区。连续四障碍物车队中，障碍间距稍大时也容易被当成可穿插空隙。

### 修改后的作用
1. 参考轨迹现在携带左右合法横向边界：`left_bound`、`right_bound`。
2. 新增车道边界代价 `J_lane`，越过合法边界会被高权重惩罚。
3. 障碍物横向绕行目标只允许落在 `[ -right_bound, left_bound ]` 内。
4. 连续障碍聚类间距增大到 `18.0m`，让静态车队更像一个整体障碍段。

### 修改位置
- `src/cilqr_agent.py`
  - 计算参考点合法左右边界。
  - 输出 8 维参考点：`[x_ref, y_ref, yaw_ref, v_ref, 0, 0, left_bound, right_bound]`。
- `src/cilqr_controller.py`
  - 新增 `lane_boundary_margin = 0.20`。
  - 新增 `lane_boundary_weight = 900.0`。
  - 新增 `J_lane` 相关计算。
  - `obstacle_cluster_gap: 10.0 -> 18.0`。

### 当前总代价函数
对预测时域 `N`，总代价为：

```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_ref_k)
```

每一步运行代价：

```text
L = J_track + J_control + J_smooth + J_obstacle + J_lane + J_speed
```

终端代价：

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

各部分作用：

- `J_track`：跟踪参考轨迹，包含纵向误差、横向误差、航向角误差、速度误差、横向速度、横摆角速度。
- `J_control`：惩罚加速度和方向盘角，避免控制过猛。
- `J_smooth`：惩罚当前控制量相对上一时刻实际控制量的变化，减少抖动。
- `J_obstacle`：保证车身占用圆与静态车辆保持安全距离，并生成局部绕行目标。
- `J_lane`：新加入的合法车道边界惩罚，禁止把黄线外、实线外、对向车道当成可用空间。
- `J_speed`：惩罚超过目标速度上限的状态。

车道边界代价的具体形式：

```text
l = (p - p_ref) dot n_ref
J_lane = w_lane * max(0, l - left_bound)^2
       + w_lane * max(0, -right_bound - l)^2
```

其中：

- `l`：车辆中心相对参考线的横向偏移，左正右负。
- `left_bound`：当前参考点左侧允许的最大横向偏移。
- `right_bound`：当前参考点右侧允许的最大横向偏移。
- `w_lane = 900.0`：车道边界惩罚权重。

障碍绕行目标现在先求可通行横向区间，再和车道边界求交集。若黄线一侧不可跨越，该侧不会成为目标；若合法区域不足以绕开障碍，车辆会被限制在合法边界内，并通过原有减速项降低速度。

## 2026-05-04 20:48 静态障碍右侧合法绕行代价修正
### 修改原因
`static_obstacle` 场景中，障碍物左侧是黄实线或对向车道，右侧是白虚线同向车道。原来避障目标虽然带车道边界，但绕行方向仍可能由优化器在局部代价中摆动，导致用户看到车辆仍有向左绕行的倾向。

### 修改后的作用
1. 静态避障默认右侧合法通道优先：`obstacle_pass_side = -1.0`。
2. 新增错误侧代价 `J_wrong_side`：当本次绕障应走右侧时，车辆跑到参考线左侧会被额外惩罚。
3. 如果指定右侧绕行但右侧不可用，目标不会回退到左侧对向车道。
4. 参考线绕障开启时，也按右侧合法空间生成偏移。

### 修改位置
- `src/cilqr_controller.py`
  - `obstacle_pass_side = -1.0`
  - `obstacle_wrong_side_weight = 260.0`
  - `_free_corridor_lateral_target()`
  - `_obstacle_bypass_side()`
  - `_obstacle_cost_derivatives()`
- `src/cilqr_agent.py`
  - `_obstacle_reference_offset()`

### 当前总代价函数
对预测时域 `N`，总代价为：

```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

每一步运行代价：

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

终端代价：

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

其中：

- `J_track`：让车辆跟踪参考轨迹，包含纵向误差、横向误差、航向角误差、速度误差、横向速度和横摆角速度。
- `J_control_ref`：惩罚控制量偏离参考控制量，形式为 `(u - u_ref)^T R (u - u_ref)`；参考方向盘由参考航向角速度换算得到。
- `J_smooth`：惩罚当前控制量相对上一时刻控制量的变化，减少抖动。
- `J_obstacle`：障碍物相关代价，包含安全距离、横向绕障目标、错误侧绕行、绕障时车头平行、横向速度、横摆角速度和必要减速。
- `J_lane`：合法车道边界代价，禁止把黄线外、实线外、对向车道当成可用空间。
- `J_speed`：速度上限代价，惩罚超过目标速度上限的状态。

新增错误侧绕行代价：

```text
l = (p - p_ref) dot n_ref

如果本次应右侧绕行：
J_wrong_side = w_wrong * max(0, l)^2

如果本次应左侧绕行：
J_wrong_side = w_wrong * max(0, -l)^2
```

其中：

- `l`：车辆中心相对参考线的横向偏移，左正右负。
- `w_wrong = 260.0 * phase_weight`。
- `phase_weight`：绕障过程权重，越接近障碍物越强。

## 2026-05-05 14:17 弯道速度上限代价修正
### 修改原因
40km/h 在小半径城市路口转弯时会让车辆需要过大的横向加速度，导致车辆冲出参考轨迹。原来的速度上限代价只限制全局目标速度，没有把弯道曲率速度作为局部速度上限。

### 修改后的作用
1. 参考轨迹会按曲率生成局部速度上限：`v_curve = sqrt(a_y_max / kappa)`。
2. 参考速度会按舒适减速度提前下降，避免到弯道口才突然要求减速。
3. `J_speed` 改为惩罚超过局部速度上限的状态，弯道处使用 `min(v_global, v_curve_profile)`。

### 修改位置
- `src/cilqr_agent.py`
  - 新增曲率速度剖面、提前减速和加速恢复逻辑。
- `src/cilqr_controller.py`
  - `_speed_limit_cost_derivatives()` 使用局部参考速度上限。

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

各部分作用：
- `J_track`：跟踪参考轨迹，包括纵向误差、横向误差、航向误差、速度误差、横向速度和横摆角速度。
- `J_control_ref`：惩罚控制量偏离参考控制量，参考转角由参考航向角速度换算得到。
- `J_smooth`：惩罚控制量变化，减少加速度和方向盘抖动。
- `J_obstacle`：保持障碍物安全距离，并在合法通道内生成绕行目标。
- `J_lane`：禁止越过合法车道边界。
- `J_speed`：惩罚超过局部速度上限的状态；直道上限为全局目标速度，弯道上限为曲率速度剖面。

## 2026-05-05 15:25 避障方向默认值一致性修正

### 修改原因
代码里的 `obstacle_pass_side` 当前值与 2026-05-04 的“静态障碍右侧合法绕行”记录不一致。静态障碍场景中右侧是合法同向通道时，默认值应为 `-1.0`，否则错误侧代价和绕行目标会和记录里的设计相反。

### 修改后的作用
1. 默认静态障碍绕行侧恢复为右侧合法通道：`obstacle_pass_side = -1.0`。
2. 已有 `J_wrong_side` 继续生效：应右侧绕行时，车辆跑到参考线左侧会被额外惩罚。
3. 本次没有新增或删除代价项，总代价形式不变。

### 修改位置
- `src/cilqr_controller.py`
  - `obstacle_pass_side: 1.0 -> -1.0`

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

各部分作用：
- `J_track`：跟踪参考轨迹，包括纵向误差、横向误差、航向误差、速度误差、横向速度和横摆角速度。
- `J_control_ref`：惩罚控制量偏离参考控制量，参考转角由参考航向角速度换算得到。
- `J_smooth`：惩罚控制量变化，减少加速度和方向盘抖动。
- `J_obstacle`：保持障碍物安全距离，并在合法通道内生成绕行目标；其中 `J_wrong_side` 禁止走到错误绕行侧。
- `J_lane`：禁止越过合法车道边界。
- `J_speed`：惩罚超过局部速度上限的状态。

## 2026-05-05 15:58 弯道速度上限代价加严

### 修改原因
`straight_tracking` 第一处弯道入弯速度过快，实车冲出道路。根因是局部速度剖面偏激进，同时 CARLA 油门执行层让实际加速度大于 CILQR 模型中的加速度。速度上限代价需要更严格地约束超过局部弯道速度的状态。

### 修改后的作用
1. 曲率速度剖面的横向加速度上限从 `1.5m/s^2` 降到 `1.0m/s^2`。
2. 提前减速更早开始：舒适减速度从 `2.0m/s^2` 降到 `1.0m/s^2`。
3. 出弯恢复更慢：舒适加速度上限从 `1.2m/s^2` 降到 `0.8m/s^2`。
4. `J_speed` 加严：
   - `speed_limit_margin: 0.4 -> 0.1`
   - `speed_limit_weight: 120.0 -> 300.0`

### 修改位置
- `src/cilqr_agent.py`
  - `_max_reference_lateral_accel`
  - `_reference_comfort_decel`
  - `_reference_comfort_accel`
- `src/cilqr_controller.py`
  - `speed_limit_margin`
  - `speed_limit_weight`

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

各部分作用：
- `J_track`：跟踪参考轨迹，包括纵向误差、横向误差、航向误差、速度误差、横向速度和横摆角速度。
- `J_control_ref`：惩罚控制量偏离参考控制量，参考转角由参考航向角速度换算得到。
- `J_smooth`：惩罚控制量变化，减少加速度和方向盘抖动。
- `J_obstacle`：保持障碍物安全距离，并在合法通道内生成绕行目标。
- `J_lane`：禁止越过合法车道边界。
- `J_speed`：惩罚超过局部速度上限的状态；现在只允许 `0.1m/s` 的速度余量，并用更高权重抑制超速。

速度上限代价：
```text
v_limit = min(v_global, v_curve_profile)
overspeed = v - (v_limit + 0.1)
J_speed = 300.0 * max(0, overspeed)^2
```

## 2026-05-07 11:53 narrow_obstacles 双侧窄通道代价修复

### 修改原因
`narrow_obstacles` 的障碍车是左右成对布置，目标不是单侧绕行，而是从两车中间通过。原来的 `J_obstacle` 会把左右两侧障碍都作为软排斥源，车辆在通道中心也会承担较高代价，导致优化器倾向于停在障碍前。弯道处两对障碍被合并为一个长障碍段后，全局通道判断过严，也会让车辆停在第一个弯道前。

### 修改后的作用
1. 新增 `enable_obstacle_corridor_passage` 开关，默认关闭，只在 `narrow_obstacles` 地图中打开。
2. 双侧障碍同时存在且中间安全通道包含参考线时，横向目标设为中间通道 `l_target=0`。
3. 车辆足迹点位于安全通道内时，障碍软排斥距离从 `obstacle_influence_dist` 收缩到 `obstacle_safe_dist`，仍保留安全距离违规惩罚。
4. 弯道连续障碍按同一纵向位置的左右车组成局部门，避免把不同位置的多对障碍强行合成一个全局通道。

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

### 各部分作用
- `J_track`：让车辆跟随参考路线，约束纵向位置、横向位置、航向角、速度、横向速度和横摆角速度。
- `J_control_ref`：让加速度和方向盘角接近参考控制量，避免控制量无意义摆动。
- `J_smooth`：惩罚当前控制量相对上一时刻控制量的变化。
- `J_obstacle`：保持障碍物安全距离；单侧障碍时生成合法绕行目标，双侧窄通道时生成中间通行目标。
- `J_lane`：禁止越过合法车道边界。
- `J_speed`：惩罚超过局部速度上限的状态。

### 当前 `J_obstacle` 关键形式
普通障碍距离代价：
```text
clearance = distance(ego_footprint, obstacle) - obstacle_radius - ego_footprint_radius
J_obstacle_distance = w_obs * max(0, influence_dist - clearance)^2
J_obstacle_violation = w_violate * max(0, obstacle_safe_dist - clearance)^2
```

窄通道开启时：
```text
if corridor_passage_enabled and footprint_lateral in safe_corridor:
    influence_dist = obstacle_safe_dist
else:
    influence_dist = obstacle_influence_dist
```

横向目标：
```text
if corridor_passage_enabled and paired_left_right_obstacles_exist:
    l_target = 0
else:
    l_target = legal_free_corridor_target

J_side = w_side * phase_weight * (l - l_target)^2
```

弯道连续障碍的局部门判断：
```text
same_gate(member_i, member_j)
    = max(rear_edge_i, rear_edge_j) <= min(front_edge_i, front_edge_j)
```

只有同一纵向位置同时存在左侧和右侧障碍时，才把它们视为一组可从中间通过的窄通道。
## 2026-05-05 16:43 控制参考加速度修正

### 修改原因
用户实跑发现车辆起步后长期无法继续加速。检查后发现参考轨迹第 5 维原来固定为 `0`，而 `J_control_ref` 会惩罚控制量偏离参考控制量。这样 CILQR 在速度误差要求加速的同时，又被控制参考项惩罚“不要加速”，导致纵向控制偏保守。

### 修改后的作用
1. 参考控制量从 `[0, delta_ref]` 改为 `[a_ref, delta_ref]`。
2. `a_ref` 由局部参考速度剖面相邻两点速度差计算，并限制在车辆模型允许的加速度范围内。
3. `J_control_ref` 不再惩罚合理的持续加速，只惩罚偏离参考加速度和参考转角的控制量。
4. 初始控制也加入 `a_ref` 前馈，使 warm start 不再从“零加速度”开始。

### 修改位置
- `src/cilqr_agent.py`
  - 新增 `_reference_accelerations()`。
  - `_build_tracking_reference_trajectory()` 和 `_build_reference_trajectory()` 写入 `a_ref`。
- `src/cilqr_controller.py`
  - `_reference_control()` 返回 `[a_ref, delta_ref]`。
  - `_tracking_seed_control()` 使用 `a_ref + speed_kp * speed_error`。

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

其中：
```text
J_control_ref = (u_k - u_ref,k)^T R (u_k - u_ref,k)
u_k = [a_k, delta_k]^T
u_ref,k = [a_ref,k, delta_ref,k]^T
a_ref,k = clip((v_ref,k+1 - v_ref,k) / dt, acc_lbound, acc_ubound)
delta_ref,k = clip(atan(L * yaw_rate_ref,k / max(v_ref,k, v_min)), -delta_ref_max, delta_ref_max)
```

各部分作用：
- `J_track`：跟踪参考轨迹，包括纵向误差、横向误差、航向误差、速度误差、横向速度和横摆角速度。
- `J_control_ref`：让控制量接近期望加速度和期望转角，避免把正常加速当成错误控制。
- `J_smooth`：惩罚控制量变化，减少加速度和方向盘抖动。
- `J_obstacle`：保持障碍物安全距离，并在合法通道内生成绕行目标。
- `J_lane`：禁止越过合法车道边界。
- `J_speed`：惩罚超过局部速度上限的状态；局部速度上限来自曲率速度剖面，不等于全程固定 `40km/h`。

## 2026-05-05 18:58 静态避障进入和回正过程修正

### 修改原因
`static_obstacle` 实跑中，车辆开始绕行时距离障碍车偏近；绕过障碍后回到原车道的动作开始过早且转向生硬；连续障碍时，前方障碍车没有稳定并入同一障碍段，车辆会提前往原车道回正并卡死。

### 修改后的作用
1. 绕行目标提前约 `3m` 介入：
   - `obstacle_front_cost_distance: 9.0 -> 12.0`
2. 回正晚约 `1m` 开始，并拉长回正过程：
   - 新增 `obstacle_return_delay = 1.0`
   - `obstacle_return_distance: 3.2 -> 5.0`
   - 回正 profile 从线性下降改为 `_smoothstep()` 平滑下降。
3. 连续障碍更容易合并为同一障碍段：
   - `obstacle_cluster_gap: 18.0 -> 24.0`
   - 感知横向范围 `lateral_limit: 7.0 -> 12.0`

### 当前总代价函数
总代价形式不变：

```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

其中 `J_obstacle` 的结构不变，仍由以下部分组成：
- 近距离车身安全距离代价：防止剐蹭或碰撞。
- 横向绕行目标代价：在合法车道范围内生成旁车道绕行目标。
- 错误侧绕行代价：默认静态障碍右侧合法绕行，禁止跑到错误侧。
- 绕行姿态代价：约束车头方向、横向速度和横摆角速度。
- 必要减速代价：障碍在前方且横向避让不足时降低速度。

绕行阶段权重由障碍段 profile 控制：

```text
entry_start = 12.0
entry_full = 3.5
return_start = 原回正起点 - 1.0
return_end = return_start - 5.0
```

进入阶段：

```text
profile = smoothstep((entry_start - obstacle_ahead)
                     / (entry_start - entry_full))
```

回正阶段：

```text
profile = 1 - smoothstep((return_start - obstacle_front_edge)
                         / 5.0)
```

`J_obstacle` 中横向目标仍为：

```text
l = (p - p_ref) dot n_ref
J_side = w_side * phase_weight * (l - l_target)^2
```

连续障碍先按参考线方向合并：

```text
if next_obstacle_rear_edge - current_obstacle_front_edge <= 24.0:
    merge into one obstacle segment
```

这样同一段连续静态车只产生一个统一的旁车道保持目标，避免每超过一辆车就提前回原车道。
## 2026-05-05 19:45 静态避障进入和回正距离修改

### 修改原因
用户要求静态避障行为改为：在障碍车前 `8m` 开始避障，超过障碍车 `5m` 后回到原车道。该行为由 `J_obstacle` 的绕行阶段 profile 控制，因此需要同步记录代价函数设计。

### 修改后的作用
1. `J_side` 的横向绕行目标从障碍车前 `8m` 开始介入。
2. 横向目标在障碍车前 `3m` 左右达到完整绕行目标，避免到障碍车前才突然横移。
3. 车辆越过障碍段前缘约 `5m` 后开始回正，并用 `5m` 距离平滑衰减绕行 profile。

### 当前总代价函数

```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

### 各部分作用
- `J_track`：让车辆跟踪参考路线，包括纵向、横向、航向、速度、横向速度和横摆角速度误差。
- `J_control_ref`：让控制量接近期望加速度和期望转角。
- `J_smooth`：抑制加速度和方向盘指令突变。
- `J_obstacle`：保持障碍物安全距离，并生成合法空通道内的绕行横向目标。
- `J_lane`：限制车辆不越过合法车道边界。
- `J_speed`：限制车辆不超过局部参考速度上限。

### 当前 `J_obstacle` 绕行阶段

进入避障：

```text
entry_start = 8.0
entry_full = 3.0
profile = smoothstep((entry_start - obstacle_ahead)
                     / (entry_start - entry_full))
```

回到原车道：

```text
return_front_factor = max(2 * 0.5 - 1, 0) = 0
return_start_edge = -5.0
return_end_edge = return_start_edge - 5.0
profile = 1 - smoothstep((return_start_edge - obstacle_front_edge)
                         / 5.0)
```

## 2026-05-05 22:40 静态避障距离代价计算范围优化

### 修改原因
`static_obstacle` 实时性仍然偏紧。旧代码会对检测范围内每个障碍都做自车 5 圆距离、梯度和 Hessian 计算；但远处障碍在当前帧主要用于判断是否属于同一连续障碍段，不应提前承担完整安全距离代价。

### 修改后的作用
1. 总体代价函数结构不变。
2. 横向绕行目标仍由当前 `active_cluster` 决定。
3. 车身 5 圆安全距离代价只对当前 `active_cluster` 内、并且已经进入前向净距窗口的障碍计算。
4. 远处障碍仍参与聚类和禁入区构建，但不再重复计算 5 圆距离。

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

### 当前 `J_obstacle` 计算范围

先把检测到的静态障碍按路线方向合并：

```text
clusters = merge_obstacles_by_route_gap(obstacles, obstacle_cluster_gap)
active_cluster = argmax profile(cluster)
```

只有当前激活障碍段进入完整车身距离代价：

```text
front_clearance = obstacle_ahead - obstacle_half_length - ego_half_length

if obstacle in active_cluster and front_clearance <= obstacle_front_cost_distance:
    J_distance = sum over ego footprint circles:
        w_soft * max(0, influence_dist - clearance)^2
      + w_hard * max(0, safe_dist - clearance)^2
else:
    J_distance is not evaluated
```

横向绕行目标仍按 `active_cluster` 的禁入区计算：

```text
J_side = w_side * phase_weight * (l - l_target)^2
```

## 2026-05-05 21:47 最后弯道前静态障碍避障冲突修正

### 修改原因
`static_obstacle` 最后一个障碍原来位于 `route_index=118`。离线检查发现，该点后约 `2m` 就进入旁车道不可用的弯道段，横向边界从约 `3.97m` 收窄到约 `0.47m`。车辆还未完成绕行和回正，弯道车道边界就开始强约束，导致 `J_obstacle` 和 `J_lane` 同时变大，优化器选择停车。

同时，横向通道选择中存在一个不严谨点：当完整安全通道不存在时，旧逻辑返回原车道中心，会和障碍安全代价冲突；错误侧惩罚也没有优先尊重实际选中的 `desired_lateral`。

### 修改后的作用
1. 最后一个静态障碍前移到 `route_index=112`，保留足够的旁车道绕行和回正距离。
2. 避障进入净距使用 `5m`，含义仍是自车车头到障碍车尾的净距离。
3. 当完整安全横向通道不存在时，横向目标改为合法车道边界内离障碍最远的一侧，而不是退回原车道中心。
4. 错误侧惩罚优先服从实际选中的 `desired_lateral` 方向，避免合法绕行目标和固定绕行方向互相打架。

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

### 当前 `J_obstacle` 关键公式

车身前向净距：

```text
front_clearance = obstacle_ahead - obstacle_half_length - ego_half_length
```

进入避障：

```text
entry_start = 5.0
entry_full = 2.5
profile = smoothstep((entry_start - front_clearance)
                     / (entry_start - entry_full))
```

横向禁止区：

```text
required_lateral = obstacle_radius + ego_half_width + obstacle_safe_dist
corridor_half_width = max(required_lateral, obstacle_side_clearance)
forbidden_interval = [obstacle_lateral - corridor_half_width,
                      obstacle_lateral + corridor_half_width]
```

横向绕行目标：

```text
if full_free_corridor_exists:
    l_target = nearest_legal_free_corridor(margin=obstacle_free_corridor_margin)
else:
    l_target = legal_boundary_with_max_obstacle_clearance

desired_lateral = clip(l_target * profile, min_lateral, max_lateral)
J_side = w_side * phase_weight * (l - desired_lateral)^2
phase_weight = 0.35 + 0.65 * profile
```

错误侧惩罚方向：

```text
if desired_lateral < 0:
    bypass_side = right
elif desired_lateral > 0:
    bypass_side = left
else:
    bypass_side = configured_or_available_side
```

横向绕行目标代价：

```text
l = (p - p_ref) dot n_ref
J_side = w_side * phase_weight * (l - l_target)^2
phase_weight = 0.35 + 0.65 * profile
```

## 2026-05-05 20:10 静态避障车身净距和姿态约束修正

### 修改原因
用户实跑发现：进入旁车道时车身摆正不够快，横向误差峰值偏高；最后一个障碍前车辆停车。根因是避障进入距离原先按障碍中心近似计算，实际应按自车车头到障碍车尾的净距离计算。否则最后障碍前真实可用空间偏短，优化器会为了安全直接减速停车。

### 修改后的作用
1. `8m` 开始避障现在表示自车车头到障碍车尾的净距离约 `8m`。
2. 安全代价也按车身边界净距触发，避免中心距离造成实际触发过晚。
3. 回正开始点按自车后部超过障碍车前缘约 `5m` 后计算。
4. 加强绕行时航向、横向速度、横摆角速度代价，让车辆进入旁车道后更快摆正。
5. 保留较大的绕行横向净距，避免最后障碍处贴近障碍导致停车。

### 当前总代价函数

```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

### 当前 `J_obstacle` 关键公式

车身前向净距：

```text
front_clearance = obstacle_ahead - obstacle_half_length - ego_half_length
```

进入避障：

```text
entry_start = 8.0
entry_full = 3.0
profile = smoothstep((entry_start - front_clearance)
                     / (entry_start - entry_full))
```

回到原车道：

```text
return_front_factor = max(2 * 1.0 - 1, 0) = 1
return_start_edge = -(ego_half_length + 5.0)
return_end_edge = return_start_edge - 5.0
profile = 1 - smoothstep((return_start_edge - obstacle_front_edge)
                         / 5.0)
```

横向绕行目标：

```text
J_side = w_side * phase_weight * (l - l_target)^2
phase_weight = 0.35 + 0.65 * profile
```

绕行姿态和平顺约束：

```text
J_pose =
    w_yaw * yaw_error^2
  + w_vy * vy^2
  + w_yaw_rate * omega^2
```

其中当前权重：

```text
w_yaw = 8.0 * phase_weight
w_vy = 5.0 * phase_weight
w_yaw_rate = 10.0 * phase_weight
```

## 2026-05-05 20:20 静态避障触发距离和横向间距调整

### 修改原因
用户要求 `static_obstacle` 场景在距离障碍车 `5m` 时开始避障，并且车辆在旁车道绕行时可以稍微靠近障碍车一些。

### 修改后的作用
1. `5m` 开始避障现在表示自车车头到障碍车尾的净距离约 `5m`，不是障碍物中心距离。
2. 旁车道绕行目标从 `3.35m` 小幅收窄到 `3.15m`，让车辆绕行时横向误差峰值有机会降低。
3. 自由通道边界余量从 `0.35m` 小幅收窄到 `0.30m`，只做轻微调整，避免重新引入贴近障碍或停车风险。
4. 完整横移距离仍保持 `3.0m`，避免进入第一处障碍时转向过猛。

### 当前总代价函数
```text
J = Phi(x_N, r_N) + sum(k=0..N-1) L(x_k, u_k, r_k, o_k, u_smooth_k)
```

```text
L = J_track
  + J_control_ref
  + J_smooth
  + J_obstacle
  + J_lane
  + J_speed
```

```text
Phi = J_track_terminal + J_obstacle + J_lane + J_speed
```

### 当前 `J_obstacle` 关键公式

车身前向净距：

```text
front_clearance = obstacle_ahead - obstacle_half_length - ego_half_length
```

进入避障：

```text
entry_start = 5.0
entry_full = 3.0
profile = smoothstep((entry_start - front_clearance)
                     / (entry_start - entry_full))
```

横向绕行目标：

```text
required_lateral = max(required_lateral, 3.15)
l_target = legal_free_corridor(required_lateral, margin=0.30)
J_side = w_side * phase_weight * (l - l_target)^2
phase_weight = 0.35 + 0.65 * profile
```

回到原车道：

```text
return_front_factor = max(2 * 1.0 - 1, 0) = 1
return_start_edge = -(ego_half_length + 5.0)
return_end_edge = return_start_edge - 5.0
profile = 1 - smoothstep((return_start_edge - obstacle_front_edge)
                         / 5.0)
```
