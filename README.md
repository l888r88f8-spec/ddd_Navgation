# DDDMR Navigation

本仓库基于 DDDMR Navigation，提供差速车和阿克曼车的 ROS 2 三维导航。
主要功能包括基于 PCD 地图的多层地形规划、MPPI 局部控制、TARE 自主探索和双车协同任务。[上游 DDDMR Navigation](https://github.com/dfl-rlab/dddmr_navigation)

## 环境与构建

在 Ubuntu 22.04 / ROS 2 Humble 或 Ubuntu 24.04 / ROS 2 Jazzy 环境中构建。需要 C++17、`colcon`、`ament_cmake`，以及各包 `package.xml` 中声明的依赖。核心导航和探索依赖 PCL、Eigen、GTSAM 和 glog。CUDA MPPI 还需要 CUDA Toolkit 与 `nvcc`。

从 ROS 2 工作区根目录构建。以下示例采用 Jazzy，Humble 环境使用 `/opt/ros/humble/setup.bash`。

```bash
cd ~/navigation_ws
source /opt/ros/jazzy/setup.bash

colcon build --packages-up-to p2p_move_base grid_global_planner global_planner mcl_3dl \
  tare_planner terrain_analysis terrain_analysis_ext dddmr_coop_navigation \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DMPPI_ENABLE_CUDA=ON

source install/setup.bash
```

导航和探索配置的 `local_planner.ros__parameters.mppi.compute_backend` 默认是 `cuda`。
CPU-only 构建使用 `-DMPPI_ENABLE_CUDA=OFF`，并在所用的配置中将该参数改为 `cpu`。
修改源目录中的配置后，重新构建 `p2p_move_base` 并加载工作区。CUDA 后端不可用时会报错并清零控制命令，CPU 后端需要显式选择。

CMake 优先使用显式指定的 `CMAKE_CUDA_ARCHITECTURES`，否则尝试通过 `nvidia-smi` 检测 GPU 架构。检测不到时，CUDA 13 及以上使用 `87;110`，较早版本使用 `87`。

## 单车导航

准备同一坐标系下的 `GlobalMap.pcd` 和 `GroundMap.pcd`，放在同一目录。启动前先启动底盘、传感器和定位。使用 FAST-LIO2 定位时，在定位终端加载 `slam_ws`，将 `map_path` 指向 `GlobalMap.pcd`。

```bash
source ~/slam_ws/install/setup.bash

MAP_DIR="$HOME/map/hesai_sim_close"  # 换成实际地图目录
ROBOT=diff_drive                   # 阿克曼车使用 ackermann
ros2 launch localizer hesai_localization.launch.py \
  robot:="$ROBOT" use_namespace:=true map_path:="$MAP_DIR/GlobalMap.pcd" use_sim:=false
```

在导航终端将 `map_path` 指向**地图目录**，并使用与定位一致的车型和命名空间。

```bash
source ~/navigation_ws/install/setup.bash

MAP_DIR="$HOME/map/hesai_sim_close"
ROBOT=diff_drive
ros2 launch p2p_move_base p2p_move_base_navigation.launch.py \
  robot:="$ROBOT" namespace:="$ROBOT" planner:=grid \
  map_path:="$MAP_DIR" use_sim:=false
```

| 参数 | 作用 |
| --- | --- |
| `planner` | `grid` 启动多层栅格规划器（默认），`original` 启动原版全局规划器。 |
| `robot` | `diff_drive` 或 `ackermann` 加载对应的车体、控制和话题配置。`configured` 使用 YAML 配置，车型命名空间仍会选择对应车型。 |
| `raw_route_backend` | `auto` 使用配置中的后端。当前两种车型的 `grid` 配置均选择 `graph_a_star`。可用 `raw_route_backend:=hybrid_a_star` 显式切换。 |
| `use_rviz` | 默认 `false`。使用 RViz 时可传入 `use_rviz:=true` 和适配当前命名空间的 `rviz_config`。 |
| `use_sim` | 仿真或使用 `ros2 bag play … --clock` 时，定位和导航都设为 `true`，并使用同一 `/clock`。 |

以上命令使用下列接口，表中的 `{robot}` 为车型命名空间。

| 接口 | 类型或用途 |
| --- | --- |
| `map` → `{robot}/base_link` → `{robot}/lidar_link` | TF 必须能查询地图到车体及车体到雷达的变换。 |
| `/{robot}/localization/current_lidar` | `sensor_msgs/msg/PointCloud2`，定位侧发布的地图坐标系雷达点云。 |
| `/{robot}/odom` | `nav_msgs/msg/Odometry`，提供底盘速度反馈。 |
| `/{robot}/p2p_move_base` | `dddmr_sys_core/action/PToPMoveBase`，点到点导航目标。 |
| `/{robot}/cmd_vel` | 独立导航模式的底盘速度输出。 |

配置入口为 [grid 导航 YAML](src/dddmr_p2p_move_base/config/p2p_move_base_grid_localization.yaml)、[original 导航 YAML](src/dddmr_p2p_move_base/config/p2p_move_base_localization.yaml) 和 [车型配置](src/dddmr_p2p_move_base/config/mppi_vehicle_profiles.yaml)。使用车型配置时，launch 会重写所选车型的 TF 帧、话题和部分规划参数。

### 离线地形与地图缓存

`grid` 模式根据 `GroundMap.pcd` 重建多层地面，并从 `GlobalMap.pcd` 提取静态障碍。启动时会尝试读取地图目录中的 `GridMap.bin`。缓存缺失或校验失败时，会根据有效的地图点云重建。

可在启动导航之前，使用同一套规划器预生成地图缓存 `GridMap.bin` 和可视化网格 `GridMapMesh.wcb1`。离线工具使用自己的命令行参数，调整地形配置后应同步构建参数。

```bash
MAP_DIR="$HOME/map/hesai_sim_close"
ros2 run grid_global_planner build_offline_grid_map --map-dir "$MAP_DIR" --global-downsample 0.15
```

独立 MLS 地形模式以真实点云观测构建支撑面，RViz 灰色线框显示被拒绝或仅观测到的测量层。MLS 参数、支撑证据和可视化说明详见栅格全局规划器文档。 [栅格全局规划器文档](src/dddmr_grid_global_planner/README.md)

<details>
<summary>2026-11-10 独立 GroundMap 测量记录</summary>

该次验收使用 `0.20 m` 细栅格和 `0.35 m` 实测邻域，仅在点数、采样间隙或支撑凸包证据不足时允许一次同层扩展，扩展半径为 `0.45 m`。

- `14,-128` 从 3 个点恢复为 9 个点，拟合高度约 `1.352526 m`，RMS 约 `0.046613 m`。最大正残差约 `0.075658 m`，低于这次验收使用的 `0.08 m` 障碍高度差门限。
- `14,-130` 保持 `0.35 m` 邻域内的 5 点拟合。
- `20,-140` 因 RMS 过高被拒绝，`27,-130` 因本格凹陷被拒绝。两格均未生成受支撑的上层节点。

</details>

## TARE 自主探索

探索依赖建图侧的 `/pgo/base_odom`、`/pgo/current_lidar`、`map` 到 `{robot}/mapping_base_link` 的 TF，以及底盘 `/{robot}/odom`。先启动对应车型的建图，待这些输入可用后在另一终端启动探索。

```bash
# 建图终端
source ~/slam_ws/install/setup.bash
ros2 launch pgo hesai_mapping.launch.py robot:=diff_drive use_sim:=false
```

```bash
# 探索终端
source ~/navigation_ws/install/setup.bash
ros2 launch p2p_move_base p2p_move_base_exploration.launch.py \
  robot:=diff_drive use_sim:=false
```

两条命令的 `robot` 参数须一致。探索 launch 启动近场和扩展地形分析、TARE 选点、P2P 桥接与 MPPI 控制。`tare_to_p2p_bridge` 将 `/way_point` 转为 P2P 导航目标。当前 `kAutoStart: true`，输入就绪后会自动探索。配置见 [TARE 参数](src/dddmr_p2p_move_base/config/tare_exploration.yaml) 和 [探索控制参数](src/dddmr_p2p_move_base/config/p2p_move_base_exploration.yaml)。

## 双车协同与 Web 控制台

同一 ROS 域联调时，两辆车各启动一个车端 launch，地面站启动协调器。下面三条命令分别在各自的终端运行。车端终端先加载 `slam_ws/install/setup.bash`，再加载 `navigation_ws/install/local_setup.bash`，使进程代理能找到定位、建图和导航包。协调器终端加载 `navigation_ws/install/setup.bash` 即可。

```bash
ros2 launch dddmr_coop_navigation coop_vehicle.launch.py robot:=diff_drive
ros2 launch dddmr_coop_navigation coop_vehicle.launch.py robot:=ackermann
ros2 launch dddmr_coop_navigation coop_coordinator.launch.py
```

Web 控制台由外部工作区 `web_ws` 的 `web_control` 包提供。Web launch 默认会启动协调器。如果已按上面的命令启动协调器，使用 `start_coordinator:=false`。

```bash
source ~/slam_ws/install/setup.bash
source ~/navigation_ws/install/local_setup.bash
source ~/web_ws/install/local_setup.bash
ros2 launch web_control web_control.launch.py start_coordinator:=false
```

在地面站浏览器访问 `http://localhost:8080`。仿真时，车端、协调器和 Web 的 launch 使用 `use_sim_time:=true`。

车端进程代理负责启动定位、导航、建图和探索。协同导航使用 `cooperative:=true planner:=grid`，速度指令经 `/{robot}/coop/cmd_vel_nav` 交给 `motion_guard`，再由它发布到 `/{robot}/cmd_vel`。分布式部署使用各车的 Fast DDS 和 DDS Router 配置。 [双车部署说明](src/dddmr_coop_navigation/README.md#双设备)

## 更新日志

### 2026-12-09

- 接入 TARE 三维探索，新增地形分析、探索选点和 P2P 桥接。
- 双车协调器、速度仲裁、对端障碍桥接和进程代理迁移至 C++，探索桥接也改为 C++。
- 改进栅格地图构建与缓存、P2P 规划重试及目标处理，并修正实车启动 TF。

### 2026-11-10

- 增加 MLS 测量证据层、一次有界同层恢复、灰色 rejected/observed 线框、
  真实 PCD 四格与固定整条路径 CPU 验收、唯一 YAML 新键和中文说明。
- 保持 fine `0.20 m`、`R=0.35 m`、车辆几何和既有物理门限不变；新增扩展实际
  半径 `0.45 m`，`0.55 m` 未采用。

### 2026-05-29
- 适配Ubuntu 24.04相关编译环境，调整部分包依赖和构建配置。

### 2026-05-24
- 新增`dddmr_web_control`网页控制台。
- 支持浏览器查看3D地图、导航状态、建图状态和系统资源占用。
- 支持通过网页下发初始位姿、导航目标点，并统一管理定位、导航、建图launch。

### 2026-05-08
- 启用全局避障能力。
- 调整局部规划器与多层感知层的障碍物输入逻辑。

### 2026-04-27
- 增强RPP局部控制器的避障能力。
- 调整Ackermann轨迹生成器和碰撞模型，提升局部避障稳定性。

### 2026-04-21
- 新增Regulated Pure Pursuit（RPP）局部控制后端。

### 2026-04-20
- 新增Forward Hybrid A*全局规划器。

### 2026-04-10
- 基于`dddmr_navigation`适配Ackermann车型导航。
- 新增Ackermann轨迹生成器、前进速度偏好critic和P2P本地化launch。

## 致谢
- 感谢dfl-rlab的开源。
