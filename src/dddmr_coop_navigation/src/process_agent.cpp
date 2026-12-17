#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <dddmr_coop_msgs/msg/process_status.hpp>
#include <dddmr_coop_msgs/msg/process_target_state.hpp>
#include <dddmr_coop_msgs/srv/get_process_logs.hpp>
#include <dddmr_coop_msgs/srv/process_control.hpp>
#include <nlohmann/json.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>

#include "coop_common.hpp"

namespace fs = std::filesystem;

namespace dddmr_coop
{
namespace
{
constexpr std::array<const char *, 7> kTargets = {
  "localization", "navigation", "mapping", "exploration", "chassis", "imu", "lidar"};
constexpr std::array<const char *, 3> kDriverTargets = {"chassis", "imu", "lidar"};
constexpr int kCanBitrate = 500000;
constexpr std::size_t kMaxLogLines = 500;
constexpr std::size_t kMaxLineLength = 4096;

bool isDriverTarget(const std::string & name)
{
  return std::find(kDriverTargets.begin(), kDriverTargets.end(), name) != kDriverTargets.end();
}

bool isRobotArgDriver(const std::string & pkg, const std::string & launch_file)
{
  return (pkg == "hunter_base" && launch_file == "hunter_base.launch.py") ||
         (pkg == "fdilink_ahrs" && launch_file == "ahrs_driver.launch.py") ||
         (pkg == "hesai_ros_driver" && launch_file == "start.py");
}

fs::path expandUser(const std::string & raw)
{
  if (!raw.empty() && raw[0] == '~' && (raw.size() == 1 || raw[1] == '/')) {
    const char * home = std::getenv("HOME");
    if (home != nullptr && home[0] != '\0') {
      return fs::path(home) / raw.substr(raw.size() == 1 ? 1 : 2);
    }
  }
  return fs::path(raw);
}

bool isPathUnder(const fs::path & child, const fs::path & parent)
{
  auto pit = parent.begin();
  auto cit = child.begin();
  for (; pit != parent.end(); ++pit, ++cit) {
    if (cit == child.end() || *pit != *cit) {
      return false;
    }
  }
  return true;
}

struct CmdResult
{
  int exit_code{-1};
  std::string stdout_text;
  std::string stderr_text;
};

CmdResult runCommand(const std::vector<std::string> & argv, double timeout_sec)
{
  CmdResult out;
  int out_pipe[2] = {-1, -1};
  int err_pipe[2] = {-1, -1};
  if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
    if (out_pipe[0] >= 0) {::close(out_pipe[0]); ::close(out_pipe[1]);}
    if (err_pipe[0] >= 0) {::close(err_pipe[0]); ::close(err_pipe[1]);}
    return out;
  }

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(out_pipe[0]); ::close(out_pipe[1]);
    ::close(err_pipe[0]); ::close(err_pipe[1]);
    return out;
  }
  if (pid == 0) {
    const int devnull = ::open("/dev/null", O_RDONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDIN_FILENO);
      ::close(devnull);
    }
    ::dup2(out_pipe[1], STDOUT_FILENO);
    ::dup2(err_pipe[1], STDERR_FILENO);
    ::close(out_pipe[0]); ::close(out_pipe[1]);
    ::close(err_pipe[0]); ::close(err_pipe[1]);
    std::vector<char *> cargs;
    cargs.reserve(argv.size() + 1);
    for (const auto & arg : argv) {
      cargs.push_back(const_cast<char *>(arg.c_str()));
    }
    cargs.push_back(nullptr);
    ::execvp(cargs[0], cargs.data());
    ::_exit(127);
  }

  ::close(out_pipe[1]);
  ::close(err_pipe[1]);
  ::fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
  ::fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

  auto drain = [](int fd, std::string & dst) {
      char buf[1024];
      while (true) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n > 0) {
          dst.append(buf, static_cast<std::size_t>(n));
        } else {
          break;
        }
      }
    };

  const double deadline = monoNowSec() + timeout_sec;
  int wstatus = 0;
  bool exited = false;
  while (monoNowSec() < deadline) {
    drain(out_pipe[0], out.stdout_text);
    drain(err_pipe[0], out.stderr_text);
    const pid_t r = ::waitpid(pid, &wstatus, WNOHANG);
    if (r == pid) {
      exited = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  if (!exited) {
    ::kill(pid, SIGKILL);
    ::waitpid(pid, &wstatus, 0);
    out.exit_code = -SIGKILL;
  } else if (WIFEXITED(wstatus)) {
    out.exit_code = WEXITSTATUS(wstatus);
  } else if (WIFSIGNALED(wstatus)) {
    out.exit_code = -WTERMSIG(wstatus);
  }
  drain(out_pipe[0], out.stdout_text);
  drain(err_pipe[0], out.stderr_text);
  ::close(out_pipe[0]);
  ::close(err_pipe[0]);
  return out;
}

std::string trim(const std::string & s)
{
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) {
    return {};
  }
  return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

std::pair<bool, std::string> verifyCanUp(const std::string & iface, int bitrate = kCanBitrate)
{
  const auto res = runCommand({"ip", "-j", "-details", "link", "show", iface}, 2.0);
  if (res.exit_code != 0) {
    const auto err = trim(res.stderr_text);
    return {false, err.empty() ? ("ip link show exited " + std::to_string(res.exit_code)) : err};
  }
  try {
    const auto links = nlohmann::json::parse(res.stdout_text);
    if (!links.is_array() || links.empty()) {
      return {false, "interface " + iface + " not found"};
    }
    const auto & link = links[0];
    const auto flags = link.value("flags", nlohmann::json::array());
    bool is_up = false;
    for (const auto & f : flags) {
      if (f.is_string() && f.get<std::string>() == "UP") {
        is_up = true;
        break;
      }
    }
    const auto linkinfo = link.value("linkinfo", nlohmann::json::object());
    const std::string info_kind = linkinfo.value("info_kind", "");
    int actual_bitrate = 0;
    if (linkinfo.contains("info_data") && linkinfo["info_data"].is_object() &&
      linkinfo["info_data"].contains("bittiming") &&
      linkinfo["info_data"]["bittiming"].is_object())
    {
      actual_bitrate = linkinfo["info_data"]["bittiming"].value("bitrate", 0);
    }
    const bool ok = (link.value("ifname", "") == iface) && is_up &&
      (info_kind == "can") && (actual_bitrate == bitrate);
    if (ok) {
      return {true, iface + " UP/CAN/" + std::to_string(bitrate)};
    }
    return {false, iface + " state=" + flags.dump() + " kind=" + info_kind +
            " bitrate=" + std::to_string(actual_bitrate)};
  } catch (const std::exception & exc) {
    return {false, std::string("invalid ip JSON output: ") + exc.what()};
  }
}

void ensureCanInterface(
  const std::string & iface,
  const std::function<void(const std::string &)> & log_fn,
  int bitrate = kCanBitrate)
{
  static const std::regex kCanRegex(R"(can[0-9]+)");
  if (!std::regex_match(iface, kCanRegex)) {
    throw std::invalid_argument("invalid CAN interface name: " + iface);
  }
  auto [ok, detail] = verifyCanUp(iface, bitrate);
  if (ok) {
    log_fn("[preflight] " + detail + "; continuing");
    return;
  }
  const std::vector<std::vector<std::string>> commands = {
    {"sudo", "-n", "modprobe", "can"},
    {"sudo", "-n", "ip", "link", "set", iface, "up", "type", "can", "bitrate",
     std::to_string(bitrate)},
  };
  for (const auto & cmd : commands) {
    const auto res = runCommand(cmd, 5.0);
    std::string joined;
    for (std::size_t i = 0; i < cmd.size(); ++i) {
      if (i > 0) {joined += ' ';}
      joined += cmd[i];
    }
    const std::string output = trim(res.stdout_text + "\n" + res.stderr_text);
    if (res.exit_code == 0) {
      log_fn("[preflight] " + joined + ": ok");
      continue;
    }
    if (output.find("Device or resource busy") != std::string::npos) {
      auto [up_ok, up_detail] = verifyCanUp(iface, bitrate);
      if (up_ok) {
        log_fn("[preflight] " + iface + " already up (" + up_detail + "); continuing");
        continue;
      }
    }
    throw std::runtime_error(
      "CAN setup failed (" + joined + "): " +
      (output.empty() ? ("exit " + std::to_string(res.exit_code)) : output));
  }
  std::tie(ok, detail) = verifyCanUp(iface, bitrate);
  if (!ok) {
    throw std::runtime_error("CAN interface verification failed: " + detail);
  }
  log_fn("[preflight] verified " + detail);
}
}  // namespace

class ProcessAgent : public RobotNode
{
public:
  ProcessAgent()
  : RobotNode("process_agent")
  {
    char host_buf[256] = {};
    if (::gethostname(host_buf, sizeof(host_buf) - 1) == 0) {
      host_ = host_buf;
    }
    const auto map_root_param = declare_parameter<std::string>("map_root", "~/map");
    const auto expanded = expandUser(map_root_param);
    map_root_ = fs::exists(expanded) ? fs::canonical(expanded) : fs::weakly_canonical(expanded);
    default_map_ = declare_parameter<std::string>("default_map", "hesai_sim2");
    enable_fault_injector_ = declare_parameter<bool>("enable_fault_injector", false);

    for (const char * cname : kTargets) {
      auto t = std::make_unique<Target>();
      t->name = cname;
      targets_[cname] = std::move(t);
    }

    static const std::regex kIdRegex(R"([A-Za-z][A-Za-z0-9_]*)");
    static const std::regex kLaunchRegex(R"([A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:py|xml|yaml))");

    for (const char * cname : kDriverTargets) {
      const std::string name(cname);
      const std::string def_pkg = (name == "chassis" && robot_ == "ackermann") ? "hunter_base" : "";
      const std::string def_file = (name == "chassis" && robot_ == "ackermann") ?
        "hunter_base.launch.py" : "";
      const auto pkg = declare_parameter<std::string>(name + ".package", def_pkg);
      const auto launch_file = declare_parameter<std::string>(name + ".launch_file", def_file);
      const auto raw_args = declare_parameter<std::vector<std::string>>(
        name + ".args", std::vector<std::string>{""});
      if (!pkg.empty() || !launch_file.empty()) {
        if (!std::regex_match(pkg, kIdRegex) || !std::regex_match(launch_file, kLaunchRegex)) {
          throw std::invalid_argument("invalid configured driver for " + name);
        }
        DriverConfig cfg;
        cfg.package = pkg;
        cfg.launch_file = launch_file;
        for (const auto & arg : raw_args) {
          if (!arg.empty()) {
            cfg.args.push_back(arg);
          }
        }
        drivers_[name] = std::move(cfg);
      }
    }

    status_pub_ = create_publisher<dddmr_coop_msgs::msg::ProcessStatus>("~/status", stateQos());
    control_srv_ = create_service<dddmr_coop_msgs::srv::ProcessControl>(
      "~/control",
      std::bind(&ProcessAgent::onControl, this, std::placeholders::_1, std::placeholders::_2));
    logs_srv_ = create_service<dddmr_coop_msgs::srv::GetProcessLogs>(
      "~/get_logs",
      std::bind(&ProcessAgent::onLogs, this, std::placeholders::_1, std::placeholders::_2));
    timer_ = create_wall_timer(
      std::chrono::seconds(1),
      std::bind(&ProcessAgent::publishStatus, this));
    param_cb_handle_ = add_on_set_parameters_callback(
      std::bind(&ProcessAgent::checkTimeMode, this, std::placeholders::_1));
  }

  ~ProcessAgent() override
  {
    stopAllTargets();
  }

  void stopAllTargets()
  {
    for (auto it = kTargets.rbegin(); it != kTargets.rend(); ++it) {
      auto found = targets_.find(*it);
      if (found != targets_.end()) {
        try {
          stopTarget(*found->second);
        } catch (const std::exception & err) {
          RCLCPP_ERROR(get_logger(), "%s: %s", found->first.c_str(), err.what());
        }
      }
    }
  }

private:
  struct DriverConfig
  {
    std::string package;
    std::string launch_file;
    std::vector<std::string> args;
  };

  struct Target
  {
    std::string name;
    pid_t pid{-1};
    std::string map_path;
    std::string planner;
    int exit_code{0};
    std::deque<std::string> logs;
    std::mutex log_mutex;
    std::thread reader_thread;
  };

  static int pollProcess(Target & target)
  {
    if (target.pid <= 0) {
      return 0;
    }
    int wstatus = 0;
    const pid_t r = ::waitpid(target.pid, &wstatus, WNOHANG);
    if (r == 0) {
      return 1;  // still running
    }
    if (r == target.pid) {
      if (WIFEXITED(wstatus)) {
        target.exit_code = WEXITSTATUS(wstatus);
      } else if (WIFSIGNALED(wstatus)) {
        target.exit_code = -WTERMSIG(wstatus);
      }
    }
    target.pid = -1;
    if (target.reader_thread.joinable()) {
      target.reader_thread.join();
    }
    return 0;
  }

  dddmr_coop_msgs::msg::ProcessTargetState targetState(Target & target) const
  {
    const bool running = (pollProcess(target) == 1);
    dddmr_coop_msgs::msg::ProcessTargetState st;
    st.target = target.name;
    st.running = running;
    st.pid = running ? static_cast<std::int32_t>(target.pid) : 0;
    st.last_exit_code = target.exit_code;
    st.active_map_path = target.map_path;
    st.active_planner = target.planner;
    st.detail = running ? "running" : "stopped";
    if (isDriverTarget(target.name) && drivers_.count(target.name) == 0) {
      st.detail = "driver not configured";
    }
    return st;
  }

  rcl_interfaces::msg::SetParametersResult checkTimeMode(
    const std::vector<rclcpp::Parameter> & parameters)
  {
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;
    if (changesTimeMode(*this, parameters)) {
      for (auto & [name, t] : targets_) {
        if (targetState(*t).running) {
          res.successful = false;
          res.reason = "请先停止此车的所有受管进程";
          return res;
        }
      }
    }
    return res;
  }

  fs::path selectMap(const std::string & requested, bool need_ground) const
  {
    const fs::path sel = expandUser(requested.empty() ? default_map_ : requested);
    const fs::path candidate = sel.is_absolute() ? sel : (map_root_ / sel);
    if (!fs::exists(candidate)) {
      throw std::invalid_argument("map directory does not exist: " + candidate.string());
    }
    const fs::path path = fs::canonical(candidate);
    if (!fs::is_directory(path) || !isPathUnder(path, map_root_)) {
      throw std::invalid_argument("map must be a directory under the configured map root");
    }
    const auto validate_file = [&path](const std::string & fname) {
        const fs::path fpath = path / fname;
        if (!fs::exists(fpath)) {
          return false;
        }
        const fs::path canon = fs::canonical(fpath);
        return isPathUnder(canon, path) && fs::is_regular_file(canon);
      };
    if (!validate_file("GlobalMap.pcd")) {
      throw std::invalid_argument("GlobalMap.pcd must exist within the selected map");
    }
    if (need_ground && !validate_file("GridMap.bin") && !validate_file("GroundMap.pcd")) {
      throw std::invalid_argument(
        "GridMap.bin or GroundMap.pcd must exist within the selected map");
    }
    return path;
  }

  struct LaunchSpec
  {
    std::vector<std::string> args;
    std::string map_path;
    std::string planner;
  };

  LaunchSpec buildCommand(
    const std::shared_ptr<dddmr_coop_msgs::srv::ProcessControl::Request> & req) const
  {
    const std::string & target = req->target;
    const std::string use_sim = std::string("use_sim:=") + (req->use_sim ? "true" : "false");
    const std::string fault_arg =
      std::string("enable_fault_injector:=") + (enable_fault_injector_ ? "true" : "false");
    if (target == "localization") {
      const fs::path path = selectMap(req->map_path, false);
      return {
        {"localizer", "hesai_localization.launch.py", "robot:=" + robot_,
         "map_path:=" + (path / "GlobalMap.pcd").string(), use_sim,
         fault_arg},
        path.string(), ""};
    }
    if (target == "navigation") {
      const fs::path path = selectMap(req->map_path, true);
      const std::string planner = req->planner.empty() ? "grid" : req->planner;
      if (planner != "grid") {
        throw std::invalid_argument("cooperative navigation requires the grid planner");
      }
      return {
        {"p2p_move_base", "p2p_move_base_navigation.launch.py", "robot:=" + robot_,
         "namespace:=" + robot_, "cooperative:=true", "planner:=" + planner,
         "map_path:=" + path.string(), use_sim, "use_rviz:=false"},
        path.string(), planner};
    }
    if (target == "mapping") {
      const std::string mode = req->planner.empty() ? "coop" : req->planner;
      const std::string online_grid =
        (mode == "standalone") ? "enable_online_grid:=true" : "enable_online_grid:=false";
      return {
        {"pgo", "hesai_mapping.launch.py", "robot:=" + robot_, "use_rviz:=false",
         online_grid, use_sim, fault_arg},
        "", mode};
    }
    if (target == "exploration") {
      const std::string mode = req->planner.empty() ? "coop" : req->planner;
      if (mode == "tare") {
        return {
          {"tare_exploration", "tare_exploration.launch.py", "robot:=" + robot_,
           "cooperative:=true", "use_rviz:=false", use_sim},
          "", "tare"};
      }
      if (mode == "coop" || mode == "coop_g3") {
        return {
          {"multilayer_exploration", "multilayer_exploration.launch.py", "robot:=" + robot_,
           "cooperative:=true", "global_frame:=map", "external_goal_assignment:=true",
           "use_rviz:=false", use_sim},
          "", "coop"};
      }
      if (mode == "coop_g2") {
        return {
          {"multilayer_exploration", "multilayer_exploration.launch.py", "robot:=" + robot_,
           "cooperative:=true", "global_frame:=map", "external_goal_assignment:=false",
           "use_rviz:=false", use_sim},
          "", "coop_g2"};
      }
      return {
        {"multilayer_exploration", "multilayer_exploration.launch.py", "robot:=" + robot_,
         "cooperative:=true", "use_rviz:=false", use_sim},
        "", "multilayer"};
    }
    auto it = drivers_.find(target);
    if (it == drivers_.end()) {
      throw std::invalid_argument("driver launch is not configured on this vehicle");
    }
    if (req->use_sim) {
      throw std::invalid_argument("hardware drivers cannot be started in simulation mode");
    }
    const auto & drv = it->second;
    std::vector<std::string> args = {drv.package, drv.launch_file};
    if (isRobotArgDriver(drv.package, drv.launch_file)) {
      for (const auto & a : drv.args) {
        if (a.rfind("robot:=", 0) != 0) {
          args.push_back(a);
        }
      }
      args.push_back("robot:=" + robot_);
    } else {
      args.insert(args.end(), drv.args.begin(), drv.args.end());
    }
    return {std::move(args), "", ""};
  }

  static void readPipeLines(Target * target, int read_fd)
  {
    std::string pending;
    char buf[4096];
    auto push_line = [target](std::string line) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
          line.pop_back();
        }
        if (line.size() > kMaxLineLength) {
          line = line.substr(line.size() - kMaxLineLength);
        }
        std::lock_guard<std::mutex> lock(target->log_mutex);
        if (target->logs.size() >= kMaxLogLines) {
          target->logs.pop_front();
        }
        target->logs.push_back(std::move(line));
      };

    while (true) {
      const ssize_t n = ::read(read_fd, buf, sizeof(buf));
      if (n <= 0) {
        if (n < 0 && errno == EINTR) {
          continue;
        }
        break;
      }
      pending.append(buf, static_cast<std::size_t>(n));
      std::size_t pos = 0;
      while ((pos = pending.find('\n')) != std::string::npos) {
        push_line(pending.substr(0, pos));
        pending.erase(0, pos + 1);
      }
      if (pending.size() > kMaxLineLength * 2) {
        push_line(pending);
        pending.clear();
      }
    }
    if (!pending.empty()) {
      push_line(std::move(pending));
    }
    ::close(read_fd);
  }

  static void stopTarget(Target & target)
  {
    if (target.pid <= 0) {
      if (target.reader_thread.joinable()) {
        target.reader_thread.join();
      }
      target.map_path.clear();
      target.planner.clear();
      return;
    }

    const pid_t pgid = target.pid;
    const std::array<std::pair<int, double>, 3> steps = {{
      {SIGINT, 2.0}, {SIGTERM, 0.7}, {SIGKILL, 0.4},
    }};
    for (const auto & [sig, timeout] : steps) {
      if (::killpg(pgid, sig) != 0 && errno == ESRCH) {
        break;
      }
      const double deadline = monoNowSec() + timeout;
      bool group_alive = true;
      while (monoNowSec() < deadline) {
        int wstatus = 0;
        if (target.pid > 0) {
          const pid_t r = ::waitpid(target.pid, &wstatus, WNOHANG);
          if (r == target.pid) {
            if (WIFEXITED(wstatus)) {target.exit_code = WEXITSTATUS(wstatus);}
            else if (WIFSIGNALED(wstatus)) {target.exit_code = -WTERMSIG(wstatus);}
            target.pid = -1;
          }
        }
        if (target.pid <= 0) {
          if (::killpg(pgid, 0) != 0 && errno == ESRCH) {
            group_alive = false;
            break;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      if (!group_alive) {
        break;
      }
    }

    if (target.pid > 0) {
      int wstatus = 0;
      const double deadline = monoNowSec() + 0.2;
      while (monoNowSec() < deadline) {
        const pid_t r = ::waitpid(target.pid, &wstatus, WNOHANG);
        if (r == target.pid) {
          if (WIFEXITED(wstatus)) {target.exit_code = WEXITSTATUS(wstatus);}
          else if (WIFSIGNALED(wstatus)) {target.exit_code = -WTERMSIG(wstatus);}
          target.pid = -1;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      if (target.pid > 0) {
        throw std::runtime_error("could not stop process group");
      }
    }

    if (target.reader_thread.joinable()) {
      target.reader_thread.join();
    }
    target.map_path.clear();
    target.planner.clear();
  }

  static void spawnTarget(Target & target, const LaunchSpec & spec)
  {
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
      throw std::runtime_error(std::string("pipe failed: ") + std::strerror(errno));
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
      ::close(pipefd[0]);
      ::close(pipefd[1]);
      throw std::runtime_error(std::string("fork failed: ") + std::strerror(errno));
    }
    if (pid == 0) {
      ::setsid();
      const int devnull = ::open("/dev/null", O_RDONLY);
      if (devnull >= 0) {
        ::dup2(devnull, STDIN_FILENO);
        ::close(devnull);
      }
      ::dup2(pipefd[1], STDOUT_FILENO);
      ::dup2(pipefd[1], STDERR_FILENO);
      ::close(pipefd[0]);
      ::close(pipefd[1]);

      std::vector<std::string> full_argv;
      full_argv.reserve(spec.args.size() + 2);
      full_argv.push_back("ros2");
      full_argv.push_back("launch");
      full_argv.insert(full_argv.end(), spec.args.begin(), spec.args.end());
      std::vector<char *> cargs;
      cargs.reserve(full_argv.size() + 1);
      for (auto & a : full_argv) {
        cargs.push_back(a.data());
      }
      cargs.push_back(nullptr);
      ::execvp("ros2", cargs.data());
      ::_exit(127);
    }
    ::close(pipefd[1]);
    target.pid = pid;
    target.map_path = spec.map_path;
    target.planner = spec.planner;
    target.reader_thread = std::thread(&ProcessAgent::readPipeLines, &target, pipefd[0]);
  }

  void onControl(
    const std::shared_ptr<dddmr_coop_msgs::srv::ProcessControl::Request> req,
    std::shared_ptr<dddmr_coop_msgs::srv::ProcessControl::Response> res)
  {
    auto it = targets_.find(req->target);
    if (it == targets_.end() ||
      (req->action != "start" && req->action != "stop" && req->action != "restart"))
    {
      res->ok = false;
      res->message = "invalid action or target";
      return;
    }
    Target & target = *it->second;
    try {
      LaunchSpec spec;
      if (req->action == "start" || req->action == "restart") {
        if (req->use_sim != get_parameter("use_sim_time").as_bool()) {
          throw std::invalid_argument("启动请求的时间模式与车端设置不同，请在 Web 重新应用时间模式");
        }
        if (req->action == "start" && targetState(target).running) {
          res->ok = true;
          res->message = "already running";
          res->state = targetState(target);
          return;
        }
        if (target.name == "mapping" || target.name == "exploration") {
          if (targetState(*targets_.at("localization")).running ||
            targetState(*targets_.at("navigation")).running)
          {
            throw std::invalid_argument("请先停止定位与导航，再启动建图或探索");
          }
        }
        if (target.name == "exploration" && !targetState(*targets_.at("mapping")).running) {
          throw std::invalid_argument("请先启动建图，再启动自主探索");
        }
        if (target.name == "localization" || target.name == "navigation") {
          if (targetState(*targets_.at("mapping")).running ||
            targetState(*targets_.at("exploration")).running)
          {
            throw std::invalid_argument("请先停止建图与探索，再启动定位或导航");
          }
        }
        spec = buildCommand(req);
      }

      if (req->action == "stop" && target.name == "mapping") {
        if (targetState(*targets_.at("exploration")).running) {
          stopTarget(*targets_.at("exploration"));
        }
      }
      stopTarget(target);

      if (req->action != "stop") {
        if (target.name == "chassis" && !spec.args.empty() && spec.args[0] == "hunter_base") {
          std::string port = "can0";
          for (std::size_t i = 2; i < spec.args.size(); ++i) {
            if (spec.args[i].rfind("port_name:=", 0) == 0) {
              port = spec.args[i].substr(std::strlen("port_name:="));
            }
          }
          if (port.rfind("can", 0) == 0) {
            ensureCanInterface(port, [&target](const std::string & line) {
              std::lock_guard<std::mutex> lock(target.log_mutex);
              if (target.logs.size() >= kMaxLogLines) {
                target.logs.pop_front();
              }
              target.logs.push_back(line);
            });
          }
        }
        spawnTarget(target, spec);
      }
      res->ok = true;
      res->message = req->action + " accepted";
    } catch (const std::exception & err) {
      res->ok = false;
      res->message = err.what();
    }
    res->state = targetState(target);
    publishStatus();
  }

  void onLogs(
    const std::shared_ptr<dddmr_coop_msgs::srv::GetProcessLogs::Request> req,
    std::shared_ptr<dddmr_coop_msgs::srv::GetProcessLogs::Response> res)
  {
    auto it = targets_.find(req->target);
    if (it == targets_.end()) {
      res->ok = false;
      res->message = "invalid target";
      return;
    }
    const std::size_t max_lines = std::clamp<std::size_t>(
      req->max_lines == 0 ? 100U : req->max_lines, 1U, kMaxLogLines);
    Target & target = *it->second;
    std::lock_guard<std::mutex> lock(target.log_mutex);
    const std::size_t n = target.logs.size();
    const std::size_t start = (n > max_lines) ? (n - max_lines) : 0;
    res->lines.assign(target.logs.begin() + static_cast<std::ptrdiff_t>(start), target.logs.end());
    res->ok = true;
  }

  void publishStatus()
  {
    dddmr_coop_msgs::msg::ProcessStatus msg;
    msg.stamp = get_clock()->now();
    msg.robot_id = robot_;
    msg.hostname = host_;
    msg.targets.reserve(kTargets.size());
    for (const char * cname : kTargets) {
      msg.targets.push_back(targetState(*targets_.at(cname)));
    }
    status_pub_->publish(msg);
  }

  std::string host_;
  fs::path map_root_;
  std::string default_map_;
  bool enable_fault_injector_{false};
  std::map<std::string, std::unique_ptr<Target>> targets_;
  std::map<std::string, DriverConfig> drivers_;

  rclcpp::Publisher<dddmr_coop_msgs::msg::ProcessStatus>::SharedPtr status_pub_;
  rclcpp::Service<dddmr_coop_msgs::srv::ProcessControl>::SharedPtr control_srv_;
  rclcpp::Service<dddmr_coop_msgs::srv::GetProcessLogs>::SharedPtr logs_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;
};

}  // namespace dddmr_coop

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<dddmr_coop::ProcessAgent>();
  rclcpp::spin(node);
  node->stopAllTargets();
  rclcpp::shutdown();
  return 0;
}
