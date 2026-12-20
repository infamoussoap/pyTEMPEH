#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

constexpr double pi = 3.14159265358979323846264338327950288;

double open_unit(std::mt19937_64& rng) {
    return (static_cast<double>(rng() >> 12) + 0.5) * 0x1p-52;
}

double tree_angle(std::mt19937_64& rng) {
    double angle = std::asin(2.0 * open_unit(rng) - 1.0);
    if (rng() & 1) {
        angle += angle > 0 ? -pi : pi;
    }
    return angle;
}

double wrapped(double angle) {
    if (angle > pi) return angle - 2.0 * pi;
    if (angle < -pi) return angle + 2.0 * pi;
    return angle;
}

}  // namespace

extern "C" void draw_wilson(int n, int draws, const int* offsets,
                            const int* neighbors, const int* edges,
                            const double* cumulative, std::uint64_t seed,
                            double* phases, int* trees) {
    const int pin = n - 1;
    std::mt19937_64 rng(seed);
    std::vector<char> in_tree(n);
    std::vector<int> successor(n), edge(n), path;
    path.reserve(n);

    for (int i = 0; i < draws; ++i) {
        double* sample = phases + static_cast<std::size_t>(i) * pin;
        int* tree = trees ? trees + static_cast<std::size_t>(i) * pin : nullptr;
        std::fill(in_tree.begin(), in_tree.end(), false);
        in_tree[pin] = true;

        for (int start = 0; start < pin; ++start) {
            if (in_tree[start]) continue;
            int vertex = start;
            while (!in_tree[vertex]) {
                const int begin = offsets[vertex], end = offsets[vertex + 1];
                const double weight = cumulative[end - 1] * open_unit(rng);
                const double* selected = std::upper_bound(
                    cumulative + begin, cumulative + end, weight);
                const int j = std::min<int>(selected - cumulative, end - 1);
                successor[vertex] = neighbors[j];
                edge[vertex] = edges[j];
                vertex = successor[vertex];
            }

            // The last exits from the starting node trace the loop-erased path.
            path.clear();
            for (vertex = start; !in_tree[vertex]; vertex = successor[vertex]) {
                in_tree[vertex] = true;
                path.push_back(vertex);
            }
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                const int v = *it, next = successor[v];
                const double parent_phase = next == pin ? 0.0 : sample[next];
                sample[v] = wrapped(parent_phase + tree_angle(rng));
                if (tree) tree[v] = edge[v];
            }
        }
    }
}
