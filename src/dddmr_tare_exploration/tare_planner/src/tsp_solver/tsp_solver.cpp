//
// Native C++ TSP solver (Nearest-Neighbor + 2-opt + Or-opt) for ARM64 builds.
//

#include "../../include/tsp_solver/tsp_solver.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace tsp_solver_ns {

TSPSolver::TSPSolver(DataModel data) : data_(std::move(data)) {}

void TSPSolver::Solve() {
  const auto t_start = std::chrono::steady_clock::now();
  tour_.clear();
  objective_value_ = 0;

  const int n = static_cast<int>(data_.distance_matrix.size());
  if (n <= 0) {
    return;
  }
  const int depot = std::clamp(data_.depot, 0, n - 1);
  if (n == 1) {
    tour_.push_back(depot);
    return;
  }
  if (n == 2) {
    const int other = (depot == 0) ? 1 : 0;
    tour_ = {depot, other};
    objective_value_ =
        static_cast<long long>(data_.distance_matrix[depot][other]) +
        static_cast<long long>(data_.distance_matrix[other][depot]);
    return;
  }

  auto dist = [&](int a, int b) -> long long {
    return static_cast<long long>(data_.distance_matrix[a][b]);
  };

  // Multi-start greedy nearest neighbor seeded from depot (try first-step
  // variations when n is moderate) + 2-opt + single-node Or-opt.
  auto improve_tour = [&](std::vector<int> &route) -> long long {
    const int m = static_cast<int>(route.size());
    bool improved = true;
    int iter = 0;
    while (improved && iter < 200) {
      improved = false;
      ++iter;
      // 2-opt over closed tour starting at route[0]
      for (int i = 0; i < m - 1; ++i) {
        const int a = route[i];
        const int b = route[i + 1];
        for (int j = i + 2; j < m; ++j) {
          const int c = route[j];
          const int d = route[(j + 1) % m];
          if (i == 0 && j == m - 1) {
            continue;
          }
          const long long delta =
              (dist(a, c) + dist(b, d)) - (dist(a, b) + dist(c, d));
          if (delta < 0) {
            std::reverse(route.begin() + i + 1, route.begin() + j + 1);
            improved = true;
          }
        }
      }
      // Or-opt (relocate 1 node)
      for (int i = 1; i < m; ++i) {
        const int prev = route[i - 1];
        const int curr = route[i];
        const int next = route[(i + 1) % m];
        const long long remove_gain =
            dist(prev, next) - (dist(prev, curr) + dist(curr, next));
        int best_pos = -1;
        long long best_delta = 0;
        for (int j = 0; j < m; ++j) {
          if (j == i || j == i - 1) {
            continue;
          }
          const int u = route[j];
          const int v = route[(j + 1) % m];
          const long long delta =
              remove_gain + dist(u, curr) + dist(curr, v) - dist(u, v);
          if (delta < best_delta) {
            best_delta = delta;
            best_pos = j;
          }
        }
        if (best_pos >= 0) {
          const int node = route[i];
          route.erase(route.begin() + i);
          if (best_pos > i) {
            --best_pos;
          }
          route.insert(route.begin() + best_pos + 1, node);
          improved = true;
          break;
        }
      }
    }
    long long total = 0;
    for (int i = 0; i < m; ++i) {
      total += dist(route[i], route[(i + 1) % m]);
    }
    return total;
  };

  auto build_nn = [&](int forced_second) {
    std::vector<int> route;
    route.reserve(n);
    std::vector<char> visited(n, 0);
    route.push_back(depot);
    visited[depot] = 1;
    int curr = depot;
    if (forced_second >= 0 && forced_second != depot) {
      route.push_back(forced_second);
      visited[forced_second] = 1;
      curr = forced_second;
    }
    while (static_cast<int>(route.size()) < n) {
      int best_next = -1;
      long long best_cost = std::numeric_limits<long long>::max();
      for (int cand = 0; cand < n; ++cand) {
        if (!visited[cand]) {
          const long long c = dist(curr, cand);
          if (c < best_cost) {
            best_cost = c;
            best_next = cand;
          }
        }
      }
      if (best_next < 0) {
        break;
      }
      visited[best_next] = 1;
      route.push_back(best_next);
      curr = best_next;
    }
    return route;
  };

  std::vector<int> best_route = build_nn(-1);
  long long best_cost = improve_tour(best_route);

  const int max_starts = std::min(n, 16);
  for (int k = 0; k < max_starts; ++k) {
    if (k == depot) {
      continue;
    }
    std::vector<int> cand = build_nn(k);
    const long long cost = improve_tour(cand);
    if (cost < best_cost) {
      best_cost = cost;
      best_route = std::move(cand);
    }
  }

  tour_ = std::move(best_route);
  objective_value_ = best_cost;
  const auto t_end = std::chrono::steady_clock::now();
  computation_time_ms_ = static_cast<int>(
      std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start)
          .count());
}

void TSPSolver::PrintSolution() {
  std::cout << "Objective: " << (objective_value_ / 10.0) << " meters"
            << std::endl;
  std::stringstream route;
  for (std::size_t i = 0; i < tour_.size(); ++i) {
    route << tour_[i] << " -> ";
  }
  if (!tour_.empty()) {
    route << tour_.front();
  }
  std::cout << "Route: " << route.str() << std::endl;
}

int TSPSolver::getComputationTime() { return computation_time_ms_; }

void TSPSolver::getSolutionNodeIndex(std::vector<int> &node_index,
                                     bool has_dummy) {
  node_index = tour_;
  if (has_dummy && node_index.size() > 1) {
    const int dummy_node_index =
        static_cast<int>(data_.distance_matrix.size()) - 1;
    if (node_index[1] == dummy_node_index) {
      node_index.erase(node_index.begin() + 1);
      node_index.push_back(node_index[0]);
      node_index.erase(node_index.begin());
      std::reverse(node_index.begin(), node_index.end());
    } else if (node_index.back() == dummy_node_index) {
      node_index.pop_back();
    } else {
      auto it = std::find(node_index.begin(), node_index.end(), dummy_node_index);
      if (it != node_index.end()) {
        node_index.erase(it);
      }
    }
  }
}

double TSPSolver::getPathLength() {
  return static_cast<double>(objective_value_) / 10.0;
}

}  // namespace tsp_solver_ns
