# DDDMR Navigation

面向差速车和阿克曼车的 ROS 2 三维导航系统，支持 PCD 地图规划、MPPI 局部控制、TARE 自主探索和双车协同。 [上游项目](https://github.com/dfl-rlab/dddmr_navigation)

## 构建

使用 Ubuntu 22.04 / ROS 2 Humble 或 Ubuntu 24.04 / ROS 2 Jazzy。所需依赖见各包的 `package.xml`。CUDA MPPI 需要 CUDA Toolkit 和 `nvcc`。

```bash
cd ~/navigation_ws
source /opt/ros/jazzy/setup.bash  # Humble 环境改用 /opt/ros/humble/setup.bash
colcon build --packages-up-to p2p_move_base grid_global_planner global_planner mcl_3dl \
  tare_exploration dddmr_coop_navigation \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DMPPI_ENABLE_CUDA=ON
source install/setup.bash
```

使用 CPU 时，将构建参数改为 `-DMPPI_ENABLE_CUDA=OFF`，并将所用导航或探索 YAML 中的 `mppi.compute_backend` 设为 `cpu`。修改源 YAML 后重新构建对应的包，导航配置属于 `p2p_move_base`，探索配置属于 `tare_exploration`。

## 单车导航

先启动底盘、传感器和定位。将同一坐标系下的 `GlobalMap.pcd` 和 `GroundMap.pcd` 放在 `MAP_DIR` 指定的目录中。阿克曼车使用 `ROBOT=ackermann`。

```bash
source ~/navigation_ws/install/setup.bash
MAP_DIR="$HOME/map/my_map"
ROBOT=diff_drive
ros2 launch p2p_move_base p2p_move_base_navigation.launch.py \
  robot:="$ROBOT" namespace:="$ROBOT" planner:=grid map_path:="$MAP_DIR" use_sim:=false
```

导航需要 `map` 到 `{robot}/base_link` 及雷达的 TF、`/{robot}/localization/current_lidar` 点云和 `/{robot}/odom` 底盘里程计。导航目标通过 `/{robot}/p2p_move_base` action 下发，速度指令发往 `/{robot}/cmd_vel`。

- `planner:=grid` 使用多层栅格规划器，`planner:=original` 使用原版全局规划器。
- `use_rviz:=true` 启动 RViz。仿真或 rosbag 回放时，使用 `use_sim:=true` 并提供 `/clock`。
- 规划与车型参数见 [栅格导航配置](src/dddmr_p2p_move_base/config/p2p_move_base_grid_localization.yaml)、[原版导航配置](src/dddmr_p2p_move_base/config/p2p_move_base_localization.yaml)及车型叠加配置（[差速车](src/dddmr_p2p_move_base/config/vehicle_diff_drive.yaml) / [阿克曼车](src/dddmr_p2p_move_base/config/vehicle_ackermann.yaml)）。

### 地图缓存

栅格规划器会读取地图目录中的 `GridMap.bin`，缓存缺失时从 PCD 重建。可在导航终端预生成缓存和可视化网格。 [栅格规划器文档](src/dddmr_grid_global_planner/README.md)

```bash
ros2 run grid_global_planner build_offline_grid_map --map-dir "$MAP_DIR" --global-downsample 0.15
```

## TARE 自主探索

探索需要建图侧的 `/pgo/base_odom`、`/pgo/current_lidar` 和建图 TF，以及所选车型的底盘里程计。默认在输入就绪后自动探索。 [探索配置](src/dddmr_tare_exploration/config/tare_exploration.yaml)

```bash
source ~/navigation_ws/install/setup.bash
ros2 launch tare_exploration tare_exploration.launch.py robot:=diff_drive use_sim:=false
```

## 双车协同

加载导航工作区后，在两个车端终端启动对应车型，在地面站终端启动协调器。仿真时三条命令均加上 `use_sim_time:=true`。跨设备配置见双车部署说明。 [双车部署说明](src/dddmr_coop_navigation/README.md#双设备)

```bash
ros2 launch dddmr_coop_navigation coop_vehicle.launch.py robot:=diff_drive
ros2 launch dddmr_coop_navigation coop_vehicle.launch.py robot:=ackermann
ros2 launch dddmr_coop_navigation coop_coordinator.launch.py
```
