//
// Native C++ TSP solver replacement for ARM64 builds (drop-in replacement for OR-Tools TSPSolver).
//

#ifndef VISUAL_COVERAGE_PLANNER_TSP_SOLVER_H
#define VISUAL_COVERAGE_PLANNER_TSP_SOLVER_H

#include <cmath>
#include <vector>

namespace tsp_solver_ns {
struct DataModel;
class TSPSolver;
}  // namespace tsp_solver_ns

struct tsp_solver_ns::DataModel {
  std::vector<std::vector<int>> distance_matrix;
  int num_vehicles = 1;
  int depot{0};
};

class tsp_solver_ns::TSPSolver {
private:
  DataModel data_;
  std::vector<int> tour_;
  long long objective_value_{0};
  int computation_time_ms_{0};

public:
  explicit TSPSolver(DataModel data);
  ~TSPSolver() = default;
  void Solve();
  void PrintSolution();
  int getComputationTime();
  void getSolutionNodeIndex(std::vector<int> &node_index, bool has_dummy);
  double getPathLength();
};

#endif  // VISUAL_COVERAGE_PLANNER_TSP_SOLVER_H
