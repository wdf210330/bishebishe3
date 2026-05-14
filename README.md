# Carla CILQR 轨迹跟踪控制

基于CARLA模拟器的车辆轨迹跟踪控制，采用**CILQR (Constrained Iterative Linear Quadratic Regulator)** 算法。

## 项目简介

本项目实现了基于迭代LQR的自动驾驶车辆轨迹跟踪控制器，集成于CARLA自动驾驶模拟环境中。相比MPC，CILQR具有更高的计算效率，能够实现实时的轨迹跟踪控制。

## 算法原理

### CILQR vs MPC

| 特性 | MPC | CILQR |
|------|-----|-------|
| 优化方法 | 非线性规划 (NLP) | 迭代LQR |
| 计算效率 | 较低 | 较高 |
| 实时性 | 较慢 | 快 |
| 约束处理 | 显式约束 | 投影梯度法 |

### 核心公式

**代价函数:**
$$J = \sum_{t=0}^{T-1} (x_t - x_{ref,t})^T Q (x_t - x_{ref,t}) + u_t^T R u_t + \Delta u_t^T R_d \Delta u_t$$

**LQR增益计算:**
$$K_t = -(R + B^T P_{t+1} B)^{-1} (B^T P_{t+1} A)$$

**状态反馈控制:**
$$u_t = u_{bar,t} + K_t (x_t - \bar{x}_t) + k_t$$

## 项目结构

```
carla_CILQR/
├── src/
│   ├── __init__.py              # Python包初始化
│   ├── cilqr_controller.py      # CILQR控制器核心算法
│   ├── cilqr_agent.py           # CILQR代理
│   ├── global_route_planner.py  # 全局路径规划
│   ├── interpolate.py           # 路径插值
│   └── carla_utils.py           # CARLA工具函数
├── env.py                       # CARLA环境封装
├── test_main.py                 # 主测试程序
├── requirements.txt             # 依赖
└── README.md                    # 本文件
```

## 环境要求

- **Python**: 3.7+
- **CARLA**: 0.9.14+
- **NumPy**: >= 1.19.0
- **SciPy**: >= 1.5.0
- **Matplotlib**: >= 3.3.0
- **Pygame**: >= 2.0.0 (可选，用于可视化)

## 安装

1. **安装CARLA模拟器**
   
   从 [CARLA GitHub](https://github.com/carla-simulator/carla) 下载并安装CARLA 0.9.14或更高版本。

2. **安装Python依赖**

   ```bash
   pip install -r requirements.txt
   ```

3. **配置CARLA**

   确保CARLA服务正在运行：
   ```bash
   # 启动CARLA (无渲染模式)
   cd path/to/carla
   ./CarlaUE4.exe -windowed -ResX=800 -ResY=600 -nosound
   ```

## 运行

### 方式一：SPEC模式 (无渲染，推荐)

```bash
cd carla_CILQR
python test_main.py
```

### 方式二：PYGMADE模式 (渲染)

修改 `test_main.py` 中的 `display_mode`:
```python
display_mode = "pygame"  # 改为pygame
```

然后运行:
```bash
python test_main.py
```

## 参数调节

### 1. 代价权重

在 `src/cilqr_controller.py` 中修改:

```python
# 状态权重 [x, y, yaw, vx, vy, omega]
self.Q = np.diag([3, 3, 1, 1, 0, 0])

# 控制权重 [acc, steer]
self.R = np.diag([1, 1])

# 控制增量权重 (平滑度)
self.Rd = np.diag([1, 10.0])
```

- **增大Q**: 更严格跟踪参考轨迹
- **增大R**: 控制更平滑省油
- **增大Rd**: 控制变化更平滑

### 2. 预测时域

```python
horizon = 10  # 预测步数
```

- **增大horizon**: 预见性更好，但计算更慢
- **减小horizon**: 实时性好，但跟踪性能下降

### 3. 控制约束

```python
self.steer_bound = 0.7    # 最大转向角 (rad), 约40度
self.acc_lbound = -6.0    # 最小加速度 (m/s²)
self.acc_ubound = 3.0    # 最大加速度 (m/s²)
```

### 4. 仿真参数

在 `test_main.py` 中修改:

```python
simu_step = 0.05      # 仿真时间步长 (秒)
target_v = 40         # 目标速度 (km/h)
sample_res = 2.0      # 路径采样分辨率 (米)
start_idx = 87        # 起点索引
end_idx = 70          # 终点索引
```

## 结果示例

运行后会生成以下结果图:
- 车辆轨迹 vs 规划路径
- 速度变化曲线
- 加速度变化曲线
- 转向角变化曲线

## 常见问题

### 1. CARLA连接失败
```
ClientError: time-out connecting to server
```
**解决**: 确保CARLA模拟器正在运行，端口2000未被占用。

### 2. 车辆无法移动
**解决**: 检查车辆是否正确生成，物理模拟是否启用。

### 3. 路径规划失败
**解决**: 确保起点和终点索引有效。

## 参考

- 原始MPC项目: [carla_MPC](https://github.com/hankwang712/carla_MPC)
- CARLA文档: [CARLA Simulator](https://carla.org/)
- iLQR算法: [Iterative LQR for Autonomous Driving](https://arxiv.org/abs/1705.01091)

## 许可证

MIT License
