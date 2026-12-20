// Independent counting on a tree with one added edge of unit capacity.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr double pi = 3.14159265358979323846264338327950288;
constexpr double tau = 2 * pi;
constexpr double pad = 1e-12;

int level(double angle) {
    return static_cast<int>(std::floor(angle / tau));
}

int popcount(unsigned mask) {
    return __builtin_popcount(mask);
}

double asin_clip(double x) {
    return std::asin(std::clamp(x, -1.0, 1.0));
}

struct Cycle {
    int n;
    int bridge_count;
    int width;
    int shift;
    std::vector<int> edge;
    std::vector<int> sign;
    std::vector<int> bridge;
    std::vector<int> binomial;

    Cycle(int dimension, const int* orientation) : n(dimension) {
        for (int j = 0; j <= n; ++j) {
            if (orientation[j] != 0) {
                edge.push_back(j);
                sign.push_back(orientation[j]);
            } else {
                bridge.push_back(j);
            }
        }
        bridge_count = static_cast<int>(bridge.size());
        shift = static_cast<int>(edge.size()) / 2;
        width = 2 * shift + 1;
        binomial.assign(bridge_count + 1, 0);
        binomial[0] = 1;
        for (int i = 1; i <= bridge_count; ++i) {
            for (int j = i; j > 0; --j) {
                binomial[j] += binomial[j - 1];
            }
        }
    }

    int output_size() const {
        return 3 + 2 * width + n + 1;
    }
};

class Counter {
public:
    Counter(const Cycle& graph, int segments)
        : cycle(graph),
          m(static_cast<int>(cycle.edge.size())),
          branches(1u << m),
          left_phase(m),
          branch_phase(branches),
          old_level(branches),
          new_level(branches),
          base(m),
          by_index(m) {
        if (segments > 0) {
            fractions.resize(segments + 1);
            for (int i = 0; i <= segments; ++i) {
                fractions[i] = 0.5 * (1 - std::cos(pi * i / segments));
            }
        }
    }

    void count(const double* flows, int* out) {
        output = out;
        std::fill(output, output + cycle.output_size(), 0);
        std::fill(by_index.begin(), by_index.end(), 0);
        for (int j : cycle.bridge) {
            if (j == cycle.n || std::abs(flows[j]) >= 1.0) {
                return;
            }
        }
        output[0] = 1;
        for (int k = 0; k < m; ++k) {
            const int j = cycle.edge[k];
            base[k] = j == cycle.n ? 0.0 : cycle.sign[k] * flows[j];
        }
        const auto extrema = std::minmax_element(base.begin(), base.end());
        const double lo = -1 - *extrema.first;
        const double hi = 1 - *extrema.second;
        if (lo >= hi) {
            return;
        }

        if (fractions.empty()) {
            count_bounded(lo, hi);
        } else {
            count_grid(lo, hi);
        }

        int* full_index = output + 3 + 2 * cycle.width;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= cycle.bridge_count; ++j) {
                full_index[i + j] += by_index[i] * cycle.binomial[j];
            }
        }
    }

private:
    const Cycle& cycle;
    const int m;
    const unsigned branches;
    std::vector<double> fractions;
    std::vector<double> knots;
    std::vector<double> left_phase;
    std::vector<double> branch_phase;
    std::vector<int> old_level;
    std::vector<int> new_level;
    std::vector<double> base;
    std::vector<int> by_index;
    int* output;

    void record(int winding, unsigned mask, bool negative_slope) {
        if (std::abs(winding) > cycle.shift) {
            throw std::runtime_error("winding outside support");
        }
        const int index = popcount(mask) - int(negative_slope);
        if (index < 0 || index >= m) {
            throw std::runtime_error("cycle instability index outside support");
        }
        const int multiple = 1 << cycle.bridge_count;
        output[1] += multiple;
        output[3 + cycle.shift + winding] += multiple;
        ++by_index[index];
        if (index == 0) {
            ++output[2];
            ++output[3 + cycle.width + cycle.shift + winding];
        }
    }

    void levels_at(double x, std::vector<int>& levels) {
        double start = 0;
        for (int j = 0; j < m; ++j) {
            const double phase = asin_clip(x + base[j]);
            start += phase;
            left_phase[j] = pi - 2 * phase;
        }

        branch_phase[0] = start;
        levels[0] = level(start);
        for (unsigned mask = 1; mask < branches; ++mask) {
            const int j = __builtin_ctz(mask);
            const double angle = branch_phase[mask & (mask - 1)] + left_phase[j];
            branch_phase[mask] = angle;
            levels[mask] = level(angle);
        }
    }

    unsigned negative_edges(double x) {
        unsigned negative = 0;
        for (int j = 0; j < m; ++j) {
            if (x + base[j] < 0) {
                negative |= 1u << j;
            }
        }
        return negative;
    }

    void init_knots(double lo, double hi) {
        knots.clear();
        knots.push_back(lo);
        knots.push_back(hi);
        for (double flow : base) {
            if (-flow > lo && -flow < hi) {
                knots.push_back(-flow);
            }
        }
        for (double t : fractions) {
            if (t > 0 && t < 1) {
                knots.push_back(lo + t * (hi - lo));
            }
        }
        std::sort(knots.begin(), knots.end());
        knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
    }

    void count_grid(double lo, double hi) {
        init_knots(lo, hi);
        levels_at(knots[0], old_level);
        for (std::size_t i = 1; i < knots.size(); ++i) {
            levels_at(knots[i], new_level);
            const unsigned negative = negative_edges((knots[i - 1] + knots[i]) / 2);
            for (unsigned mask = 0; mask < branches; ++mask) {
                if (old_level[mask] == new_level[mask]) {
                    continue;
                }
                const int shift = popcount(mask & negative);
                const int low = std::min(old_level[mask], new_level[mask]) - shift;
                const int high = std::max(old_level[mask], new_level[mask]) - shift;
                for (int q = low + 1; q <= high; ++q) {
                    record(q, mask, old_level[mask] > new_level[mask]);
                }
            }
            old_level.swap(new_level);
        }
    }

    void count_bounded(double lo, double hi) {
        init_knots(lo, hi);
        for (std::size_t i = 1; i < knots.size(); ++i) {
            const double a = knots[i - 1];
            const double b = knots[i];
            const unsigned negative = negative_edges((a + b) / 2);
            for (unsigned mask = 0; mask < branches; ++mask) {
                visit(a, b, mask, popcount(mask & negative));
            }
        }
    }

    void visit(double a, double b, unsigned mask, int winding_shift) {
        double lower = 0, upper = 0, at_a = 0, at_b = 0;
        double dlow = 0, dhigh = 0;
        for (int j = 0; j < m; ++j) {
            const bool negate = (mask >> j) & 1;
            const double left = std::clamp(a + base[j], -1.0, 1.0);
            const double right = std::clamp(b + base[j], -1.0, 1.0);
            const double fa = negate ? pi - std::asin(left) : std::asin(left);
            const double fb = negate ? pi - std::asin(right) : std::asin(right);
            at_a += fa;
            at_b += fb;
            lower += std::min(fa, fb);
            upper += std::max(fa, fb);

            const double near = std::max(0.0, std::max(left, -right));
            const double far = std::max(std::abs(left), std::abs(right));
            const double small = 1 / std::sqrt(1 - near * near);
            const double large = 1 / std::sqrt(1 - far * far);
            dlow += negate ? -large : small;
            dhigh += negate ? -small : large;
        }

        if (level(lower - pad) == level(upper + pad)) {
            return;
        }
        if (dlow > pad || dhigh < -pad) {
            const int low = level(std::min(at_a, at_b));
            const int high = level(std::max(at_a, at_b));
            const bool negative_slope = dhigh < -pad;
            for (int q = low + 1; q <= high; ++q) {
                record(q - winding_shift, mask, negative_slope);
            }
            return;
        }

        const double midpoint = (a + b) / 2;
        if (b - a < pad || midpoint == a || midpoint == b) {
            throw std::runtime_error("branch and fold could not be separated");
        }
        visit(a, midpoint, mask, winding_shift);
        visit(midpoint, b, mask, winding_shift);
    }
};

} // namespace

extern "C" int cycle_counts(
    const double* samples, int rows, int dimension, const int* orientation,
    int segments, int* output
) {
    if (dimension < 2 || dimension > 22 || rows < 1 || segments < 0) {
        return -1;
    }
    const Cycle cycle(dimension, orientation);
    if (cycle.edge.size() < 3 || orientation[dimension] == 0) {
        return -1;
    }
    Counter counter(cycle, segments);
    for (int i = 0; i < rows; ++i) {
        try {
            counter.count(samples + i * dimension, output + i * cycle.output_size());
        } catch (const std::runtime_error&) {
            return i + 1;
        }
    }
    return 0;
}
