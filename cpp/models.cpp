#include "models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace mcmc {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

void simplex_coordinates(const Vec& chart, Vec& native, double& log_z0) {
    const double maximum = std::max(0.0, *std::max_element(chart.begin(),
                                                         chart.end()));
    double sum = std::exp(-maximum);
    for (std::size_t i = 0; i < chart.size(); ++i) {
        native[i] = std::exp(chart[i] - maximum);
        sum += native[i];
    }
    for (double& value : native) {
        value /= sum;
    }
    log_z0 = -maximum - std::log(sum);
}

class Bistable final : public Model {
public:
    Bistable(std::size_t d, double coupling, BistableTarget target)
        : Model(d, Domain::euclidean), coupling_(coupling),
          diagonal_offset_(1 - (d == 2 ? 1 : 2) * coupling), target_(target) {}

    Workspace workspace() const override {
        auto work = Model::workspace();
        if (target_ == BistableTarget::exact) {
            work.auxiliary.resize(3*dimension);
        }
        return work;
    }

    void residual_jacobian(const Vec& x, Workspace& work) const override {
        residual(x, work.residual);
        jacobian(x, work.jacobian);
    }

    Evaluation evaluate(const Vec& x, double inv_eps2, bool endpoint,
                        Workspace& work) const override {
        Vec& f = work.residual;
        residual(x, f);
        double energy = 0.0;
        for (std::size_t i = 0; i < dimension; ++i) {
            energy += f[i]*f[i];
            work.gradient[i] = inv_eps2 * (
                (diagonal_offset_ - 3*x[i]*x[i])*f[i] + coupling_*neighbors(f, i));
        }

        double correction = 0.0;
        if (target_ == BistableTarget::exact
            || (endpoint && target_ == BistableTarget::surrogate)) {
            if (dimension == 2) {
                const double a = diagonal_offset_ - 3*x[0]*x[0];
                const double b = diagonal_offset_ - 3*x[1]*x[1];
                const double det = a*b - coupling_*coupling_;
                correction = std::log(std::abs(det));
                if (target_ == BistableTarget::exact) {
                    work.gradient[0] += 6*x[0]*(b/det);
                    work.gradient[1] += 6*x[1]*(a/det);
                }
            } else {
                correction = cyclic_log_det(x, work);
            }
        }
        return {0.5*inv_eps2*energy, correction, 0.0};
    }

private:
    double neighbors(const Vec& x, std::size_t i) const {
        if (dimension == 2) {
            return x[1-i];
        }
        return x[i == 0 ? dimension-1 : i-1] + x[i+1 == dimension ? 0 : i+1];
    }

    void residual(const Vec& x, Vec& f) const {
        for (std::size_t i = 0; i < dimension; ++i) {
            f[i] = (diagonal_offset_ - x[i]*x[i])*x[i] + coupling_*neighbors(x, i);
        }
    }

    void jacobian(const Vec& x, Vec& matrix) const {
        std::fill(matrix.begin(), matrix.end(), 0.0);
        for (std::size_t i = 0; i < dimension; ++i) {
            matrix[i*dimension + i] = diagonal_offset_ - 3*x[i]*x[i];
            matrix[i*dimension + (i+1) % dimension] = coupling_;
            matrix[i*dimension + (i+dimension-1) % dimension] = coupling_;
        }
    }

    double pivoted_gradient(const Vec& x, Workspace& work) const {
        auto& lu = work.jacobian;
        auto& rhs = work.auxiliary;
        jacobian(x, lu);
        const auto n = dimension;
        std::vector<std::size_t> permutation(n);
        std::iota(permutation.begin(), permutation.end(), 0);
        double result = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            std::size_t row = k;
            for (std::size_t i = k+1; i < n; ++i) {
                if (std::abs(lu[i*n+k]) > std::abs(lu[row*n+k])) {
                    row = i;
                }
            }
            const double pivot = lu[row*n+k];
            if (pivot == 0 || !std::isfinite(pivot)) {
                const double invalid = std::numeric_limits<double>::quiet_NaN();
                std::fill(work.gradient.begin(), work.gradient.end(), invalid);
                return -infinity;
            }
            if (row != k) {
                std::swap_ranges(lu.begin()+k*n, lu.begin()+(k+1)*n,
                                 lu.begin()+row*n);
                std::swap(permutation[k], permutation[row]);
            }
            result += std::log(std::abs(pivot));
            for (std::size_t i = k+1; i < n; ++i) {
                const double fraction = (lu[i*n+k] /= pivot);
                for (std::size_t j = k+1; j < n; ++j) {
                    lu[i*n+j] -= fraction*lu[k*n+j];
                }
            }
        }

        for (std::size_t column = 0; column < n; ++column) {
            for (std::size_t i = 0; i < n; ++i) {
                rhs[i] = (permutation[i] == column ? 1.0 : 0.0);
                for (std::size_t j = 0; j < i; ++j) {
                    rhs[i] -= lu[i*n+j]*rhs[j];
                }
            }
            for (std::size_t i = n; i-- > column;) {
                for (std::size_t j = i+1; j < n; ++j) {
                    rhs[i] -= lu[i*n+j]*rhs[j];
                }
                rhs[i] /= lu[i*n+i];
            }
            work.gradient[column] += 6*x[column]*rhs[column];
        }
        return result;
    }

    void selected_gradient(const Vec& x, Workspace& work, double det,
                           double pivot, double last, double link) const {
        const auto n = dimension;
        double next_diagonal = last/det;
        const double last_diagonal = pivot/det;
        double cross = -link/det;
        work.gradient[n-1] += 6*x[n-1]*last_diagonal;
        work.gradient[n-2] += 6*x[n-2]*next_diagonal;

        // Reverse the two-neighbor Schur updates to recover only diag(J^-1).
        for (std::size_t i = n-2; i-- > 0;) {
            const double p = work.auxiliary[3*i];
            const double a = work.auxiliary[3*i+1];
            const double b = work.auxiliary[3*i+2];
            next_diagonal = 1/p + a*a*next_diagonal
                          + 2*a*b*cross + b*b*last_diagonal;
            cross = -a*cross - b*last_diagonal;
            work.gradient[i] += 6*x[i]*next_diagonal;
        }
    }

    double cyclic_log_det(const Vec& x, Workspace& work) const {
        const auto diagonal = [&](std::size_t i) {
            return diagonal_offset_ - 3*x[i]*x[i];
        };
        double pivot = diagonal(0), last = diagonal(dimension-1);
        double link = coupling_, log_det = 0.0;
        const bool exact = target_ == BistableTarget::exact;

        // Eliminating a site updates only the next site and the final site.
        // Use dense partial pivoting whenever a row exchange would be needed.
        for (std::size_t i = 0; i+2 < dimension; ++i) {
            if (pivot == 0 || std::abs(pivot) < std::max(std::abs(link), coupling_)
                || !std::isfinite(pivot)) {
                if (exact) {
                    return pivoted_gradient(x, work);
                }
                jacobian(x, work.jacobian);
                return log_abs_det(work.jacobian, dimension);
            }
            log_det += std::log(std::abs(pivot));
            const double next_link = i+3 == dimension ? coupling_ : 0.0;
            const double fraction = link/pivot;
            if (exact) {
                work.auxiliary[3*i] = pivot;
                work.auxiliary[3*i+1] = coupling_/pivot;
                work.auxiliary[3*i+2] = fraction;
            }
            last -= link*fraction;
            link = next_link - coupling_*fraction;
            pivot = diagonal(i+1) - coupling_*(coupling_/pivot);
        }
        if (exact) {
            const double det = std::fma(pivot, last, -link*link);
            if (det == 0 || !std::isfinite(det)) {
                return pivoted_gradient(x, work);
            }
            selected_gradient(x, work, det, pivot, last, link);
            return log_det + std::log(std::abs(det));
        }
        if (std::abs(pivot) >= std::abs(link) && pivot != 0.0) {
            last = std::fma(-link, link/pivot, last);
            return log_det + std::log(std::abs(pivot)) + std::log(std::abs(last));
        }
        if (link != 0.0) {
            last = std::fma(-last, pivot/link, link);
            return log_det + std::log(std::abs(link)) + std::log(std::abs(last));
        }
        return -infinity;
    }

    double coupling_, diagonal_offset_;
    BistableTarget target_;
};

struct Edge {
    std::size_t left, right;
    double weight;
};

struct CactusBlocks {
    std::vector<std::vector<std::size_t>> cycles;
    std::vector<std::size_t> bridges;
};

struct TriangleRing {
    std::vector<std::array<std::size_t, 3>> triangles;
    std::size_t chord = 0;
};

TriangleRing triangle_ring(const std::vector<Edge>& edges, std::size_t n) {
    const auto m = (n-1)/2;
    if (n != 2*m+1 || m < 2 || edges.size() != 3*m+1) {
        return {};
    }
    using Neighbor = std::pair<std::size_t, std::size_t>;
    std::vector<std::vector<Neighbor>> adjacency(n);
    for (std::size_t k = 0; k < edges.size(); ++k) {
        const auto& edge = edges[k];
        adjacency[edge.left].emplace_back(edge.right, k);
        adjacency[edge.right].emplace_back(edge.left, k);
    }

    TriangleRing ring;
    std::vector<bool> taken(edges.size(), false);
    std::vector<int> spine_degree(n, 0);
    for (std::size_t u = 0; u < n; ++u) {
        if (adjacency[u].size() != 2) {
            continue;
        }
        const auto [v, a] = adjacency[u][0];
        const auto w = adjacency[u][1].first, b = adjacency[u][1].second;
        if (v == w || adjacency[v].size() <= 2 || adjacency[w].size() <= 2) {
            return {};
        }
        const auto spine = std::find_if(adjacency[v].begin(), adjacency[v].end(),
            [&](const Neighbor& next) { return next.first == w; });
        if (spine == adjacency[v].end()) {
            return {};
        }
        const auto c = spine->second;
        if (taken[a] || taken[b] || taken[c]) {
            return {};
        }
        taken[a] = taken[b] = taken[c] = true;
        ++spine_degree[v];
        ++spine_degree[w];
        ring.triangles.push_back({a, b, c});
    }
    if (ring.triangles.size() != m) {
        return {};
    }
    ring.chord = std::find(taken.begin(), taken.end(), false) - taken.begin();
    ++spine_degree[edges[ring.chord].left];
    ++spine_degree[edges[ring.chord].right];
    for (std::size_t i = 0; i < n; ++i) {
        if (adjacency[i].size() > 2 && spine_degree[i] != 2) {
            return {};
        }
    }
    return ring;
}

CactusBlocks cactus_blocks(const std::vector<Edge>& graph, std::size_t n) {
    const auto m = graph.size();
    if (m < n || 2*m > 3*(n-1)) {
        return {};
    }
    std::vector<std::vector<std::size_t>> adjacent(n);
    for (std::size_t k = 0; k < m; ++k) {
        adjacent[graph[k].left].push_back(k);
        adjacent[graph[k].right].push_back(k);
    }

    std::vector<std::size_t> order{0}, depth(n, n), parent(n), link(n);
    std::vector<bool> in_tree(m, false), in_cycle(m, false);
    depth[0] = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto u = order[i];
        for (const auto k : adjacent[u]) {
            const auto& edge = graph[k];
            const auto v = edge.left == u ? edge.right : edge.left;
            if (depth[v] == n) {
                depth[v] = depth[u]+1;
                parent[v] = u;
                link[v] = k;
                in_tree[k] = true;
                order.push_back(v);
            }
        }
    }

    // Fundamental cycles are edge-disjoint exactly on a cactus.
    CactusBlocks blocks;
    for (std::size_t k = 0; k < m; ++k) {
        if (in_tree[k]) {
            continue;
        }
        std::size_t u = graph[k].left, v = graph[k].right;
        std::vector<std::size_t> cycle{k};
        in_cycle[k] = true;
        while (u != v) {
            if (depth[u] < depth[v]) {
                std::swap(u, v);
            }
            const auto step = link[u];
            if (in_cycle[step]) {
                return {};
            }
            cycle.push_back(step);
            in_cycle[step] = true;
            u = parent[u];
        }
        if (cycle.size() < 3) {
            return {};
        }
        blocks.cycles.push_back(std::move(cycle));
    }
    for (std::size_t k = 0; k < m; ++k) {
        if (!in_cycle[k]) {
            blocks.bridges.push_back(k);
        }
    }
    return blocks;
}

class Kuramoto final : public Model {
public:
    Kuramoto(Vec frequencies, std::vector<Edge> edges, bool full,
             std::vector<std::vector<int>> blocks, double penalty,
             bool complete)
        : Model(frequencies.size()-1, Domain::torus),
          frequencies_(std::move(frequencies)), edges_(std::move(edges)),
          full_(full), tree_(edges_.size() == dimension),
          cycle_blocks_(std::move(blocks)), penalty_(penalty),
          complete_(complete), cactus_(cactus_blocks(edges_, dimension+1)),
          ring_(triangle_ring(edges_, dimension+1)) {}

    Workspace workspace() const override {
        Workspace work = Model::workspace();
        const auto n = frequencies_.size();
        work.auxiliary.resize(std::max(n + edges_.size(), complete_ ? 4*n : n));
        return work;
    }

    void residual_jacobian(const Vec& x, Workspace& work) const override {
        balance(x, work);
        jacobian(work.auxiliary, work.jacobian);
        std::copy_n(work.auxiliary.begin(), dimension, work.residual.begin());
        if (full_) {
            // Orthogonal projection of the balanced full residual onto the
            // mean-zero subspace, expressed in a Helmert basis.
            double running = 0.0;
            Vec sums(dimension, 0.0);
            for (std::size_t i = 0; i < dimension; ++i) {
                running += work.auxiliary[i];
                const double scale = std::sqrt(double(i+1)*double(i+2));
                work.residual[i] = (running - (i+1)*work.auxiliary[i+1])/scale;
                for (std::size_t j = 0; j < dimension; ++j) {
                    sums[j] += work.jacobian[i*dimension+j];
                    const double next = (i+1 == dimension)
                        ? -sums[j] : work.jacobian[(i+1)*dimension+j];
                    work.jacobian[i*dimension+j] = (sums[j] - (i+1)*next)/scale;
                }
            }
        }
    }

    Evaluation evaluate(const Vec& x, double inv_eps2, bool endpoint,
                        Workspace& work) const override {
        if (complete_) {
            return evaluate_complete(x, inv_eps2, endpoint, work);
        }
        balance(x, work);
        const Vec& scratch = work.auxiliary;
        const std::size_t rows = dimension + (full_ ? 1 : 0);
        const double norm = std::inner_product(scratch.begin(),
            scratch.begin() + rows, scratch.begin(), 0.0);
        std::fill(work.gradient.begin(), work.gradient.end(), 0.0);
        double tree_det = 0.0;
        for (std::size_t k = 0; k < edges_.size(); ++k) {
            const auto& [i, j, weight] = edges_[k];
            const double a = i < rows ? scratch[i] : 0.0;
            const double b = j < rows ? scratch[j] : 0.0;
            const double stiffness = scratch[dimension+1+k];
            const double force = inv_eps2*stiffness*(a-b);
            if (i < dimension) {
                work.gradient[i] += force;
            }
            if (j < dimension) {
                work.gradient[j] -= force;
            }
            if (endpoint && tree_) {
                tree_det += std::log(std::abs(stiffness));
            }
        }

        double correction = 0.0;
        if (endpoint) {
            if (tree_) {
                correction = tree_det;
            } else if (!cactus_.cycles.empty()) {
                correction = cactus_logdet(scratch, work.jacobian);
            } else if (!ring_.triangles.empty()) {
                correction = ring_logdet(scratch, work.jacobian);
            } else {
                jacobian(scratch, work.jacobian);
                correction = log_abs_det(work.jacobian, dimension);
            }
            if (full_) {
                correction += 0.5*std::log(double(dimension+1));
            }
        }
        const double bias = endpoint && penalty_ > 0
            ? penalty_*cyclic_index(scratch) : 0.0;
        return {0.5*inv_eps2*norm, correction, 0.0, bias};
    }

private:
    double ring_logdet(const Vec& scratch, Vec& minor) const {
        const double* stiffness = scratch.data()+dimension+1;
        long double log_product = 0, resistance = 0;
        bool safe = true;
        for (const auto& edges : ring_.triangles) {
            const long double u = stiffness[edges[0]], v = stiffness[edges[1]],
                              w = stiffness[edges[2]];
            const long double scale = std::max({std::abs(u), std::abs(v),
                                                std::abs(w)});
            if (scale == 0) {
                safe = false;
                break;
            }
            const auto a = u/scale, b = v/scale, c = w/scale;
            const auto determinant = a*b+c*(a+b);
            if (std::abs(determinant) < 1e-9) {
                safe = false;
                break;
            }
            log_product += std::log(std::abs(determinant))+2*std::log(scale);
            resistance += ((a+b)/determinant)/scale;
        }

        // The closing chord updates only the sum of local terminal phases.
        const auto change = stiffness[ring_.chord]*resistance;
        const auto factor = 1+change;
        if (safe && std::isfinite(factor)
            && std::abs(factor) > 1e-9*(1+std::abs(change))) {
            return log_product+std::log(std::abs(factor));
        }
        jacobian(scratch, minor);
        return log_abs_det(minor, dimension);
    }

    double cactus_logdet(const Vec& scratch, Vec& minor) const {
        const double* stiffness = scratch.data()+dimension+1;
        double result = 0.0;
        for (const auto k : cactus_.bridges) {
            result += std::log(std::abs(stiffness[k]));
        }
        for (const auto& cycle : cactus_.cycles) {
            double minimum = infinity, log_product = 0.0;
            int zeros = 0;
            for (const auto k : cycle) {
                const double magnitude = std::abs(stiffness[k]);
                if (magnitude == 0) {
                    ++zeros;
                } else {
                    minimum = std::min(minimum, magnitude);
                    log_product += std::log(magnitude);
                }
            }
            if (zeros > 1) {
                return -infinity;
            }
            if (zeros == 1) {
                result += log_product;
                continue;
            }

            // Cycle tree sums omit one edge. Scale the reciprocal sum by
            // the smallest weight before checking for signed cancellation.
            long double sum = 0, magnitude = 0;
            for (const auto k : cycle) {
                const long double term = static_cast<long double>(minimum)
                                         / stiffness[k];
                sum += term;
                magnitude += std::abs(term);
            }
            if (std::abs(sum) <= 1e-9*magnitude) {
                jacobian(scratch, minor);
                return log_abs_det(minor, dimension);
            }
            result += log_product-std::log(minimum)+std::log(std::abs(sum));
        }
        return result;
    }

    Evaluation evaluate_complete(const Vec& x, double inv_eps2, bool endpoint,
                                 Workspace& work) const {
        const std::size_t n = dimension+1;
        const double k = edges_.front().weight;
        double* c = work.auxiliary.data();
        double* s = c+n;
        double* f = s+n;
        double* diagonal = f+n;
        double C = 1.0, S = 0.0;
        c[dimension] = 1.0;
        s[dimension] = 0.0;
        for (std::size_t i = 0; i < dimension; ++i) {
            c[i] = std::cos(x[i]);
            s[i] = std::sin(x[i]);
            C += c[i];
            S += s[i];
        }

        double norm = 0.0, dot_c = 0.0, dot_s = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            diagonal[i] = k*(c[i]*C+s[i]*S);
            f[i] = frequencies_[i] - k*(s[i]*C-c[i]*S);
            if (!full_ && i == dimension) {
                f[i] = 0;
            }
            norm += f[i]*f[i];
            dot_c += c[i]*f[i];
            dot_s += s[i]*f[i];
        }
        for (std::size_t i = 0; i < dimension; ++i) {
            work.gradient[i] = inv_eps2*(-diagonal[i]*f[i]
                                         +k*(c[i]*dot_c+s[i]*dot_s));
        }
        if (!endpoint) {
            return {0.5*inv_eps2*norm, 0.0, 0.0};
        }

        double correction = complete_logdet(c, s, diagonal, k, work);
        if (full_) {
            correction += 0.5*std::log(double(n));
        }
        return {0.5*inv_eps2*norm, correction, 0.0};
    }

    double complete_logdet(const double* c, const double* s,
                           const double* diagonal, double k, Workspace& work) const {
        double a = 1, b = 0, d = 1, log_diagonal = 0.0;
        const double pivot_floor = 1e-7*k*(dimension+1);
        bool use_rank_two = true;
        for (std::size_t i = 0; i < dimension; ++i) {
            if (std::abs(diagonal[i]) < pivot_floor) {
                use_rank_two = false;
                break;
            }
            const double inverse = k/diagonal[i];
            a -= inverse*c[i]*c[i];
            b -= inverse*c[i]*s[i];
            d -= inverse*s[i]*s[i];
            log_diagonal += std::log(std::abs(diagonal[i]));
        }
        if (use_rank_two) {
            const double factor = std::fma(a, d, -b*b);
            if (std::abs(factor) > 1e-7*(1+std::abs(a*d)+b*b)) {
                return log_diagonal+std::log(std::abs(factor));
            }
        }

        // Near a small diagonal or cancellation, pivot the original minor
        // instead of amplifying error by dividing by small polar factors.
        for (std::size_t i = 0; i < dimension; ++i) {
            for (std::size_t j = 0; j < dimension; ++j) {
                work.jacobian[i*dimension+j] = -k*(c[i]*c[j]+s[i]*s[j]);
            }
            work.jacobian[i*dimension+i] += diagonal[i];
        }
        return log_abs_det(work.jacobian, dimension);
    }

    int cyclic_index(const Vec& scratch) const {
        int index = 0;
        for (const auto& block : cycle_blocks_) {
            int negative = 0;
            bool zero = false;
            long double inverse_sum = 0;
            for (int k : block) {
                const double stiffness = -scratch[dimension+1+k];
                negative += stiffness < 0;
                if (stiffness == 0) {
                    zero = true;
                } else {
                    inverse_sum += 1.0L/stiffness;
                }
            }
            // Restrict the diagonal edge form to the cycle's cut space.
            // With one zero edge the remaining edges form a spanning tree.
            index += negative - (!zero && inverse_sum < 0);
        }
        return index;
    }

    void balance(const Vec& x, Workspace& work) const {
        Vec& scratch = work.auxiliary;
        std::copy(frequencies_.begin(), frequencies_.end(), scratch.begin());
        for (std::size_t k = 0; k < edges_.size(); ++k) {
            const auto& [i, j, weight] = edges_[k];
            const double delta = (i < dimension ? x[i] : 0.0)
                               - (j < dimension ? x[j] : 0.0);
            const double flow = weight*std::sin(delta);
            scratch[i] -= flow;
            scratch[j] += flow;
            scratch[dimension+1+k] = -weight*std::cos(delta);
        }
    }

    void jacobian(const Vec& scratch, Vec& matrix) const {
        std::fill(matrix.begin(), matrix.end(), 0.0);
        for (std::size_t k = 0; k < edges_.size(); ++k) {
            const auto& [i, j, weight] = edges_[k];
            const double stiffness = scratch[dimension+1+k];
            if (i < dimension) {
                matrix[i*dimension+i] += stiffness;
            }
            if (j < dimension) {
                matrix[j*dimension+j] += stiffness;
            }
            if (i < dimension && j < dimension) {
                matrix[i*dimension+j] -= stiffness;
                matrix[j*dimension+i] -= stiffness;
            }
        }
    }

    Vec frequencies_;
    std::vector<Edge> edges_;
    bool full_, tree_;
    std::vector<std::vector<int>> cycle_blocks_;
    double penalty_;
    bool complete_;
    CactusBlocks cactus_;
    TriangleRing ring_;
};

class CoherenceWindow final : public Model {
public:
    CoherenceWindow(std::shared_ptr<Model> base, Vec centres,
                    double stiffness, std::size_t gate, bool guide,
                    bool fixed_window)
        : Model(base->dimension, base->domain), base_(std::move(base)),
          centres_(std::move(centres)), stiffness_(stiffness), gate_(gate),
          guide_(guide), fixed_window_(fixed_window) {}

    Workspace workspace() const override { return base_->workspace(); }

    void residual_jacobian(const Vec& x, Workspace& work) const override {
        base_->residual_jacobian(x, work);
    }

    bool weighted_torus_anchor() const override { return fixed_window_; }

    double torus_anchor_log_weight(const Vec& x) const override {
        auto [re, im] = order_sum(x);
        double slope;
        return -penalty(std::hypot(re, im)/(dimension+1), slope);
    }

    Evaluation evaluate(const Vec& x, double inv_eps2, bool endpoint,
                        Workspace& work) const override {
        auto evaluation = base_->evaluate(x, inv_eps2, endpoint, work);
        if (!endpoint && !guide_) {
            return evaluation;
        }

        auto [re, im] = order_sum(x);
        const double modulus = std::hypot(re, im);
        double slope;
        const double cost = penalty(modulus/(dimension+1), slope);
        if (endpoint) {
            if (fixed_window_) {
                evaluation.log_volume -= cost;
            } else {
                evaluation.bias += cost;
            }
        }
        if (guide_ && modulus > 0) {
            const double scale = slope/((dimension+1)*modulus);
            for (std::size_t i = 0; i < dimension; ++i) {
                work.gradient[i] += scale*(im*std::cos(x[i])-re*std::sin(x[i]));
            }
        }
        return evaluation;
    }

private:
    static std::pair<double, double> order_sum(const Vec& x) {
        double re = 1.0, im = 0.0;
        for (double theta : x) {
            re += std::cos(theta);
            im += std::sin(theta);
        }
        return {re, im};
    }

    double penalty(double radius, double& slope) const {
        const auto logit = [&](double centre) {
            const double displacement = radius-centre;
            return -stiffness_*displacement*displacement;
        };
        double maximum = -infinity;
        for (double centre : centres_) {
            maximum = std::max(maximum, logit(centre));
        }
        double sum = 0.0, weighted_centre = 0.0;
        for (double centre : centres_) {
            const double weight = std::exp(logit(centre)-maximum);
            sum += weight;
            weighted_centre += weight*centre;
        }
        slope = 2*stiffness_*(weighted_centre/sum-centres_[gate_]);
        return maximum-logit(centres_[gate_])+std::log(sum);
    }

    std::shared_ptr<Model> base_;
    Vec centres_;
    double stiffness_;
    std::size_t gate_;
    bool guide_, fixed_window_;
};

class TreeChart final : public Model {
public:
    TreeChart(std::shared_ptr<Model> base, const std::vector<int>& parents)
        : Model(base->dimension, base->domain), base_(std::move(base)),
          parents_(parents.begin(), parents.end()) {
        if (parents_.size() != dimension) {
            throw std::invalid_argument("Supply one parent per unpinned node");
        }
        std::vector<std::vector<std::size_t>> children(dimension+1);
        for (std::size_t i = 0; i < dimension; ++i) {
            if (parents_[i] > dimension || parents_[i] == i) {
                throw std::invalid_argument("Invalid torus tree parent");
            }
            children[parents_[i]].push_back(i);
        }
        std::vector<std::size_t> order{dimension};
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto& row = children[order[i]];
            order.insert(order.end(), row.begin(), row.end());
        }
        if (order.size() != dimension+1) {
            throw std::invalid_argument("Torus tree must reach the pinned node");
        }
        order_.assign(order.begin()+1, order.end());
    }

    Workspace workspace() const override {
        auto work = base_->workspace();
        work.chart.resize(dimension);
        return work;
    }

    void residual_jacobian(const Vec& z, Workspace& work) const override {
        const auto& x = absolute_phases(z, work.chart);
        base_->residual_jacobian(x, work);
        for (std::size_t row = 0; row < dimension; ++row) {
            add_descendants(work.jacobian.data()+row*dimension);
        }
    }

    Evaluation evaluate(const Vec& z, double inv_eps2, bool endpoint,
                        Workspace& work) const override {
        const auto& x = absolute_phases(z, work.chart);
        auto result = base_->evaluate(x, inv_eps2, endpoint, work);
        add_descendants(work.gradient.data());
        return result;
    }

private:
    const Vec& absolute_phases(const Vec& z, Vec& x) const {
        for (const auto i : order_) {
            const auto p = parents_[i];
            const double total = z[i]+(p == dimension ? 0.0 : x[p]);
            x[i] = std::remainder(total, 2*pi);
        }
        return x;
    }

    void add_descendants(double* values) const {
        for (auto node = order_.rbegin(); node != order_.rend(); ++node) {
            const auto p = parents_[*node];
            if (p != dimension) {
                values[p] += values[*node];
            }
        }
    }

    std::shared_ptr<Model> base_;
    std::vector<std::size_t> parents_, order_;
};

struct Power {
    std::size_t axis, degree;
};

struct Monomial {
    std::vector<Power> powers;
    std::vector<std::pair<std::size_t, double>> coefficients;
};

struct GrowthElimination {
    struct Step {
        std::size_t axis;
        std::vector<std::size_t> neighbors;
    };

    GrowthElimination() = default;

    GrowthElimination(const std::vector<bool>& pattern, std::size_t d) {
        const auto count = std::size_t(std::count(pattern.begin(), pattern.end(), true));
        if (d < 96 || count > d*d/5) {
            return;
        }
        std::vector<bool> edges(d*d, false), remaining(d, true);
        std::vector<std::size_t> degrees(d, 0);
        for (std::size_t i = 0; i < d; ++i) {
            for (std::size_t j = i+1; j < d; ++j) {
                if (pattern[i*d+j] || pattern[j*d+i]) {
                    edges[i*d+j] = edges[j*d+i] = true;
                    ++degrees[i];
                    ++degrees[j];
                }
            }
        }

        for (std::size_t k = 0; k < d; ++k) {
            std::size_t axis = d;
            for (std::size_t i = 0; i < d; ++i) {
                if (remaining[i] && (axis == d || degrees[i] < degrees[axis])) {
                    axis = i;
                }
            }
            remaining[axis] = false;
            steps.push_back({axis, {}});
            auto& neighbors = steps.back().neighbors;
            for (std::size_t j = 0; j < d; ++j) {
                if (remaining[j] && edges[axis*d+j]) {
                    neighbors.push_back(j);
                    --degrees[j];
                }
            }
            // Symmetrizing the pattern gives a fill envelope even when the
            // values of the growth Jacobian are not symmetric.
            for (const auto i : neighbors) {
                for (const auto j : neighbors) {
                    if (i < j && !edges[i*d+j]) {
                        edges[i*d+j] = edges[j*d+i] = true;
                        ++degrees[i];
                        ++degrees[j];
                    }
                }
            }
        }
    }

    double logdet(Vec& matrix, std::size_t d, Vec& remainder) const {
        if (steps.empty()) {
            return log_abs_det(matrix, d);
        }
        double result = 0.0;
        for (std::size_t k = 0; k < d; ++k) {
            const auto& step = steps[k];
            const auto axis = step.axis;
            const auto pivot = matrix[axis*d+axis];
            double column_max = 0.0;
            for (const auto row : step.neighbors) {
                column_max = std::max(column_max, std::abs(matrix[row*d+axis]));
            }
            if (pivot == 0 || !std::isfinite(pivot)
                || std::abs(pivot) < 0.2*column_max) {
                // Keep the completed sparse factors and pivot the active Schur
                // complement. This also handles exactly singular Jacobians.
                const auto n = d-k;
                remainder.resize(n*n);
                for (std::size_t i = 0; i < n; ++i) {
                    const auto row = steps[k+i].axis;
                    for (std::size_t j = 0; j < n; ++j) {
                        remainder[i*n+j] = matrix[row*d+steps[k+j].axis];
                    }
                }
                return result+log_abs_det(remainder, n);
            }
            result += std::log(std::abs(pivot));
            for (const auto row : step.neighbors) {
                const double multiplier = matrix[row*d+axis]/pivot;
                if (multiplier != 0.0) {
                    for (const auto column : step.neighbors) {
                        matrix[row*d+column] -= multiplier*matrix[axis*d+column];
                    }
                }
            }
        }
        return result;
    }

    std::vector<Step> steps;
};

class Ecology final : public Model {
public:
    Ecology(std::size_t d, const std::vector<std::vector<int>>& exponents,
            const Vec& coefficients, EcologyResidual residual,
            double index_penalty, double contrast_penalty)
        : Model(d, Domain::simplex), residual_kind_(residual),
          total_degree_(std::accumulate(exponents.front().begin(),
                                        exponents.front().end(), 0LL)),
          index_penalty_(index_penalty), contrast_penalty_(contrast_penalty),
          growth_columns_(d) {
        std::vector<bool> active(d*d, false);
        for (std::size_t term = 0; term < exponents.size(); ++term) {
            Monomial monomial;
            for (std::size_t axis = 0; axis <= d; ++axis) {
                const int degree = exponents[term][axis];
                if (degree > 0) {
                    monomial.powers.push_back({axis, std::size_t(degree)});
                    degree_ = std::max(degree_, std::size_t(degree));
                }
            }
            for (std::size_t row = 0; row < d; ++row) {
                const double coefficient = coefficients[term*d+row];
                if (coefficient != 0) {
                    monomial.coefficients.emplace_back(row, coefficient);
                    for (const auto& power : monomial.powers) {
                        if (power.axis > 0) {
                            active[row*d+power.axis-1] = true;
                        }
                    }
                }
            }
            if (!monomial.coefficients.empty()) {
                terms_.push_back(std::move(monomial));
            }
        }
        for (std::size_t i = 0; i < d; ++i) {
            for (std::size_t j = 0; j < d; ++j) {
                if (active[i*d+j]) {
                    growth_columns_[i].push_back(j);
                }
            }
        }
        if (residual_kind_ == EcologyResidual::growth) {
            growth_elimination_ = GrowthElimination(active, d);
        }
    }

    Workspace workspace() const override {
        Workspace work = Model::workspace();
        work.auxiliary.resize(dimension+1);
        work.powers.resize((dimension+1)*(degree_+1));
        work.prefix.resize(dimension+2);
        work.chart.resize(dimension);
        return work;
    }

    void residual_jacobian(const Vec& z, Workspace& work) const override {
        const double z0 = 1 - std::accumulate(z.begin(), z.end(), 0.0);
        polynomial(z, z0, work);
        if (residual_kind_ != EcologyResidual::homogeneous) {
            if (residual_kind_ == EcologyResidual::growth && z0 <= 0) {
                throw std::invalid_argument("Growth residuals need positive z0");
            }
            const double log_z0 = residual_kind_ == EcologyResidual::growth
                                  ? std::log(z0) : 0.0;
            const double scale = std::exp(adjust_scale(z, z0, log_z0, work));
            for (double& value : work.residual) {
                value *= scale;
            }
            for (double& value : work.jacobian) {
                value *= scale;
            }
        }
    }

    Evaluation evaluate(const Vec& chart, double inv_eps2, bool endpoint,
                        Workspace& work) const override {
        double log_z0;
        simplex_coordinates(chart, work.native, log_z0);
        const double z0 = std::exp(log_z0);
        const double log_volume = (dimension+1)*log_z0
                                + std::accumulate(chart.begin(), chart.end(), 0.0);
        if (residual_kind_ == EcologyResidual::growth) {
            return growth_evaluation(chart, log_z0, log_volume, inv_eps2,
                                     endpoint, work);
        }
        polynomial(work.native, z0, work);

        double log_scale = 0.0, scale = 1.0;
        Vec& gradient = work.gradient;
        std::fill(gradient.begin(), gradient.end(), 0.0);
        if (residual_kind_ != EcologyResidual::homogeneous) {
            log_scale = adjust_scale(work.native, z0, log_z0, work);
            scale = std::exp(log_scale);
            for (double& value : work.residual) {
                value *= scale;
            }
        }

        const Vec& f = work.residual;
        const double norm = std::inner_product(f.begin(), f.end(), f.begin(), 0.0);
        if (!std::isfinite(0.5*inv_eps2*norm)) {
            return {infinity, 0.0, log_volume};
        }

        for (std::size_t i = 0; i < dimension; ++i) {
            for (std::size_t j = 0; j < dimension; ++j) {
                gradient[j] += work.jacobian[i*dimension+j]*f[i];
            }
        }

        const double dot = std::inner_product(gradient.begin(), gradient.end(),
                                               work.native.begin(), 0.0);
        for (std::size_t j = 0; j < dimension; ++j) {
            gradient[j] = scale*(inv_eps2*work.native[j]*(gradient[j]-dot));
        }
        const double correction = endpoint ? dimension*log_scale
                                             + log_abs_det(work.jacobian, dimension)
                                           : 0.0;
        return {0.5*inv_eps2*norm, correction, log_volume};
    }

private:
    Evaluation growth_evaluation(const Vec& chart, double log_z0,
                                 double log_volume, double inv_eps2,
                                 bool endpoint, Workspace& work) const {
        Vec& x = work.chart;
        Vec& gradient = work.gradient;
        std::fill(gradient.begin(), gradient.end(), 0.0);
        std::transform(chart.begin(), chart.end(), x.begin(),
                       [](double value) { return std::exp(value); });
        polynomial(x, 1.0, work, false);
        const Vec& f = work.residual;
        const double norm = std::inner_product(f.begin(), f.end(), f.begin(), 0.0);
        const double energy = 0.5*inv_eps2*norm;
        if (!std::isfinite(energy)) {
            return {infinity, 0.0, log_volume};
        }

        for (std::size_t i = 0; i < dimension; ++i) {
            for (const auto j : growth_columns_[i]) {
                gradient[j] += work.jacobian[i*dimension+j]*f[i];
            }
        }
        for (std::size_t j = 0; j < dimension; ++j) {
            gradient[j] *= inv_eps2*x[j];
        }
        if (!endpoint) {
            return {energy, 0.0, log_volume};
        }

        double bias = 0.0;
        if (index_penalty_ > 0) {
            for (std::size_t i = 0; i < dimension; ++i) {
                if (work.jacobian[i*dimension+i] > 0) {
                    bias += index_penalty_;
                }
            }
        }
        if (contrast_penalty_ != 0) {
            for (std::size_t i = 0; i < dimension; i += 2) {
                if (std::abs(x[i]-x[i+1]) < 1.0/std::sqrt(3.0)) {
                    bias += contrast_penalty_;
                }
            }
        }

        // Transform the sparse abundance determinant to free simplex volume.
        const double logdet = growth_elimination_.logdet(work.jacobian, dimension,
                                                         work.determinant_scratch)
                            - (dimension+1)*log_z0;
        return {energy, logdet, log_volume, bias};
    }

    double adjust_scale(const Vec& z, double z0, double log_z0,
                        Workspace& work) const {
        double log_scale;
        if (residual_kind_ == EcologyResidual::growth) {
            log_scale = -total_degree_*log_z0;
            std::fill(work.chart.begin(), work.chart.end(), total_degree_/z0);
        } else {
            const double norm2 = std::inner_product(z.begin(), z.end(), z.begin(),
                                                    z0*z0);
            log_scale = -0.5*total_degree_*std::log(norm2);
            for (std::size_t j = 0; j < dimension; ++j) {
                work.chart[j] = -total_degree_*(z[j]-z0)/norm2;
            }
        }
        for (std::size_t i = 0; i < dimension; ++i) {
            for (std::size_t j = 0; j < dimension; ++j) {
                work.jacobian[i*dimension+j] += work.residual[i]*work.chart[j];
            }
        }
        return log_scale;
    }

    void polynomial(const Vec& point, double first, Workspace& work,
                    bool free_simplex = true) const {
        const std::size_t width = degree_+1;
        for (std::size_t j = 0; j <= dimension; ++j) {
            const double value = j == 0 ? first : point[j-1];
            work.powers[j*width] = 1.0;
            for (std::size_t k = 1; k <= degree_; ++k) {
                work.powers[j*width+k] = value*work.powers[j*width+k-1];
            }
        }

        std::fill(work.residual.begin(), work.residual.end(), 0.0);
        std::fill(work.jacobian.begin(), work.jacobian.end(), 0.0);
        std::fill(work.auxiliary.begin(), work.auxiliary.end(), 0.0);
        for (const Monomial& term : terms_) {
            const auto& powers = term.powers;
            work.prefix[0] = 1.0;
            for (std::size_t j = 0; j < powers.size(); ++j) {
                const auto [axis, degree] = powers[j];
                work.prefix[j+1] = work.prefix[j]*work.powers[axis*width+degree];
            }
            for (const auto& [row, coefficient] : term.coefficients) {
                work.residual[row] += coefficient*work.prefix[powers.size()];
            }

            // A product excluding the differentiated factor remains valid at
            // the simplex boundary, where division by a coordinate would fail.
            double suffix = 1.0;
            for (std::size_t j = powers.size(); j-- > 0;) {
                const auto [axis, degree] = powers[j];
                const double derivative = degree*work.prefix[j]*suffix
                                        * work.powers[axis*width+degree-1];
                suffix *= work.powers[axis*width+degree];
                for (const auto& [row, coefficient] : term.coefficients) {
                    if (axis == 0) {
                        if (free_simplex) {
                            work.auxiliary[row] += coefficient*derivative;
                        }
                    } else {
                        work.jacobian[row*dimension+axis-1] += coefficient*derivative;
                    }
                }
            }
        }
        if (free_simplex) {
            for (std::size_t i = 0; i < dimension; ++i) {
                for (std::size_t j = 0; j < dimension; ++j) {
                    work.jacobian[i*dimension+j] -= work.auxiliary[i];
                }
            }
        }
    }

    std::size_t degree_ = 0;
    std::vector<Monomial> terms_;
    EcologyResidual residual_kind_;
    double total_degree_;
    double index_penalty_;
    double contrast_penalty_;
    std::vector<std::vector<std::size_t>> growth_columns_;
    GrowthElimination growth_elimination_;
};

struct GaussianPair {
    double x0, x1, l00, l10, l11, log_weight;
};

class SimplexMixture final : public Model {
public:
    SimplexMixture(std::shared_ptr<Model> base, const Vec& means,
                   const Vec& factors, const Vec& weights)
        : Model(base->dimension, Domain::simplex), base_(std::move(base)),
          components_(weights.size()), weights_(weights) {
        const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
        for (std::size_t i = 0; i < dimension*components_/2; ++i) {
            const double l00 = factors[4*i], l11 = factors[4*i+3];
            terms_.push_back({means[2*i], means[2*i+1], l00, factors[4*i+2], l11,
                              std::log(weights[i%components_]/sum)
                              -std::log(2*pi)-std::log(l00)-std::log(l11)});
        }
    }

    Workspace workspace() const override { return base_->workspace(); }

    void residual_jacobian(const Vec& z, Workspace& work) const override {
        base_->residual_jacobian(z, work);
    }

    bool shaped_simplex_anchor() const override { return true; }
    std::size_t reference_blocks() const override { return dimension/2; }

    void reference_chart(Rng& rng, Vec& chart) const override {
        std::discrete_distribution<std::size_t> choose(weights_.begin(),
                                                          weights_.end());
        std::normal_distribution<double> normal;
        for (std::size_t j = 0; j < dimension; j += 2) {
            draw_chart_pair(j, choose(rng), normal, rng, chart);
        }
    }

    void reference_block(Rng& rng, std::size_t block, Vec& chart) const override {
        std::discrete_distribution<std::size_t> choose(weights_.begin(),
                                                      weights_.end());
        std::normal_distribution<double> normal;
        draw_chart_pair(2*block, choose(rng), normal, rng, chart);
    }

    void add_reference_force(const Vec& chart, const Vec&,
                             Vec& force) const override {
        log_density(chart, force, -1.0);
    }

    Evaluation evaluate(const Vec& chart, double inv_eps2, bool endpoint,
                        Workspace& work) const override {
        auto result = base_->evaluate(chart, inv_eps2, endpoint, work);
        const double log_r = log_density(chart, work.gradient, 1.0);
        for (std::size_t j = 0; j < dimension; ++j) {
            work.gradient[j] += (dimension+1)*work.native[j]-1.0;
        }
        // Keep the cold density, including its simplex-to-chart volume,
        // and use the normalized Gaussian mixture as the common base.
        result.residual_energy += log_r-result.log_volume;
        result.log_volume = log_r;
        return result;
    }

private:
    void draw_chart_pair(std::size_t j, std::size_t component,
                         std::normal_distribution<double>& normal, Rng& rng,
                         Vec& chart) const {
        const auto& g = terms_[j/2*components_+component];
        const double a = normal(rng), b = normal(rng);
        chart[j] = g.x0+g.l00*a;
        chart[j+1] = g.x1+g.l10*a+g.l11*b;
    }

    double log_density(const Vec& chart, Vec& gradient, double sign) const {
        double log_r = 0.0;
        for (std::size_t j = 0; j < dimension; j += 2) {
            double top = -infinity, sum = 0.0, dx = 0.0, dy = 0.0;
            for (std::size_t k = 0; k < components_; ++k) {
                const auto& g = terms_[j/2*components_+k];
                const double a = (chart[j]-g.x0)/g.l00;
                const double b = (chart[j+1]-g.x1-g.l10*a)/g.l11;
                const double ell = g.log_weight-0.5*(a*a+b*b);
                if (ell > top) {
                    const double scale = std::exp(top-ell);
                    sum *= scale;
                    dx *= scale;
                    dy *= scale;
                    top = ell;
                }
                const double weight = std::exp(ell-top);
                sum += weight;
                dx += weight*(-a+g.l10*b/g.l11)/g.l00;
                dy -= weight*b/g.l11;
            }
            log_r += top+std::log(sum);
            gradient[j] += sign*dx/sum;
            gradient[j+1] += sign*dy/sum;
        }
        return log_r;
    }

    std::shared_ptr<Model> base_;
    std::size_t components_;
    Vec weights_;
    std::vector<GaussianPair> terms_;
};

}  // namespace

double uniform_open(Rng& rng) {
    // Use 52 bits so the half-unit offset stays strictly inside (0, 1).
    return (static_cast<double>(rng() >> 12) + 0.5)*0x1p-52;
}

double log_abs_det(Vec& matrix, std::size_t n) {
    double result = 0.0;
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        for (std::size_t row = col+1; row < n; ++row) {
            if (std::abs(matrix[row*n+col]) > std::abs(matrix[pivot*n+col])) {
                pivot = row;
            }
        }
        const double value = matrix[pivot*n+col];
        if (value == 0.0) {
            return -infinity;
        }
        if (!std::isfinite(value)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        result += std::log(std::abs(value));
        if (pivot != col) {
            std::swap_ranges(matrix.begin()+col*n+col, matrix.begin()+(col+1)*n,
                             matrix.begin()+pivot*n+col);
        }
        for (std::size_t row = col+1; row < n; ++row) {
            const double multiplier = matrix[row*n+col]/value;
            if (multiplier != 0.0) {
                for (std::size_t j = col+1; j < n; ++j) {
                    matrix[row*n+j] -= multiplier*matrix[col*n+j];
                }
            }
        }
    }
    return result;
}

Model::Model(std::size_t d, Domain geometry) : dimension(d), domain(geometry) {}

Workspace Model::workspace() const {
    Workspace work;
    work.native.resize(dimension);
    work.residual.resize(dimension);
    work.jacobian.resize(dimension*dimension);
    work.gradient.resize(dimension);
    return work;
}

void Model::uniform_chart(Rng& rng, Vec& chart) const {
    if (domain == Domain::simplex) {
        const double ref = std::log(-std::log(uniform_open(rng)));
        for (double& coordinate : chart) {
            coordinate = std::log(-std::log(uniform_open(rng))) - ref;
        }
    } else if (domain == Domain::torus) {
        for (double& coordinate : chart) {
            coordinate = pi*(2*uniform_open(rng)-1);
        }
    } else {
        throw std::logic_error("Euclidean space has no uniform reference");
    }
}

void Model::reference_chart(Rng& rng, Vec& chart) const {
    uniform_chart(rng, chart);
}

void Model::reference_block(Rng&, std::size_t, Vec&) const {
    throw std::logic_error("This reference has no independent blocks");
}

void Model::add_reference_force(const Vec&, const Vec& native, Vec& force) const {
    for (std::size_t i = 0; i < dimension; ++i) {
        force[i] += (dimension+1)*native[i]-1.0;
    }
}

std::shared_ptr<Model> bistable_model(std::size_t d, double coupling,
                                      BistableTarget target) {
    if (d < 2 || !std::isfinite(coupling) || coupling < 0) {
        throw std::invalid_argument("Use dimension >= 2 and finite nonnegative coupling");
    }
    return std::make_shared<Bistable>(d, coupling, target);
}

std::shared_ptr<Model> kuramoto_model(
    const Vec& frequencies, const std::vector<std::vector<int>>& edges,
    const Vec& weights, bool orthonormal_residual) {
    return kuramoto_cycle_tilt(frequencies, edges, weights, orthonormal_residual,
                               {}, 0.0);
}

std::shared_ptr<Model> kuramoto_cycle_tilt(
    const Vec& frequencies, const std::vector<std::vector<int>>& edges,
    const Vec& weights, bool orthonormal_residual,
    const std::vector<std::vector<int>>& cycle_blocks, double penalty) {
    const std::size_t n = frequencies.size();
    if (n < 2 || edges.size() != weights.size()) {
        throw std::invalid_argument("Supply frequencies and one weight per edge");
    }
    double sum = 0.0, magnitude = 0.0;
    for (double frequency : frequencies) {
        if (!std::isfinite(frequency)) {
            throw std::invalid_argument("Frequencies must be finite");
        }
        sum += frequency;
        magnitude += std::abs(frequency);
    }
    if (!std::isfinite(magnitude) || std::abs(sum) > 1e-12*std::max(1.0, magnitude)) {
        throw std::invalid_argument("Use centered frequencies");
    }

    std::vector<Edge> graph;
    std::vector<std::vector<std::size_t>> adjacency(n);
    for (std::size_t k = 0; k < edges.size(); ++k) {
        const auto& pair = edges[k];
        if (pair.size() != 2 || pair[0] < 0 || pair[1] < 0
            || std::size_t(pair[0]) >= n || std::size_t(pair[1]) >= n
            || pair[0] == pair[1] || !std::isfinite(weights[k]) || weights[k] <= 0) {
            throw std::invalid_argument("Each edge needs distinct nodes and a positive weight");
        }
        const auto i = std::size_t(pair[0]), j = std::size_t(pair[1]);
        graph.push_back({i, j, weights[k]});
        adjacency[i].push_back(j);
        adjacency[j].push_back(i);
    }

    std::vector<bool> visited(n, false);
    std::vector<std::size_t> queue{0};
    visited[0] = true;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        for (std::size_t node : adjacency[queue[i]]) {
            if (!visited[node]) {
                visited[node] = true;
                queue.push_back(node);
            }
        }
    }
    if (queue.size() != n) {
        throw std::invalid_argument("Kuramoto graph must be connected");
    }
    if (!std::isfinite(penalty) || penalty < 0) {
        throw std::invalid_argument("Use a nonnegative finite stability penalty");
    }
    if (penalty > 0) {
        if (cycle_blocks.empty() || cycle_blocks.size() != graph.size()-(n-1)) {
            throw std::invalid_argument("Supply all cycle blocks for a cactus");
        }
        std::vector<bool> used(graph.size(), false);
        for (const auto& block : cycle_blocks) {
            std::vector<std::vector<std::size_t>> cycle(n);
            if (block.size() < 3) {
                throw std::invalid_argument("A cactus block must be a simple cycle");
            }
            for (int k : block) {
                if (k < 0 || std::size_t(k) >= graph.size() || used[k]) {
                    throw std::invalid_argument("Cycle-edge indices must be distinct");
                }
                used[k] = true;
                const auto& edge = graph[k];
                cycle[edge.left].push_back(edge.right);
                cycle[edge.right].push_back(edge.left);
            }
            const auto start = graph[block.front()].left;
            std::vector<bool> reached(n, false);
            std::vector<std::size_t> path{start};
            reached[start] = true;
            for (std::size_t i = 0; i < path.size(); ++i) {
                if (cycle[path[i]].size() != 2) {
                    throw std::invalid_argument("A cactus block must be a simple cycle");
                }
                for (const std::size_t j : cycle[path[i]]) {
                    if (!reached[j]) {
                        reached[j] = true;
                        path.push_back(j);
                    }
                }
            }
            if (path.size() != block.size()) {
                throw std::invalid_argument("A cactus block must be a simple cycle");
            }
        }
    }
    Vec centered = frequencies;
    for (double& value : centered) {
        value -= sum/n;
    }
    bool complete = penalty == 0 && graph.size() == n*(n-1)/2
        && std::all_of(weights.begin(), weights.end(),
                       [&](double w) { return w == weights.front(); });
    if (complete) {
        for (auto& neighbours : adjacency) {
            std::sort(neighbours.begin(), neighbours.end());
            if (neighbours.size() != n-1 ||
                std::adjacent_find(neighbours.begin(), neighbours.end())
                != neighbours.end()) {
                complete = false;
                break;
            }
        }
    }
    return std::make_shared<Kuramoto>(std::move(centered), std::move(graph),
                                      orthonormal_residual, cycle_blocks, penalty,
                                      complete);
}

std::shared_ptr<Model> ecology_model(
    std::size_t d, const std::vector<std::vector<int>>& exponents,
    const Vec& coefficients, EcologyResidual residual, double index_penalty,
    double contrast_penalty) {
    if (d == 0 || exponents.empty() || coefficients.size()/d != exponents.size()
        || coefficients.size() % d != 0
        || !std::all_of(coefficients.begin(), coefficients.end(),
                        [](double x) { return std::isfinite(x); })) {
        throw std::invalid_argument("Supply a finite coefficient vector per term");
    }
    if (!std::isfinite(index_penalty) || index_penalty < 0
        || (index_penalty != 0 && residual != EcologyResidual::growth)) {
        throw std::invalid_argument("Index tilts require true growth residuals and "
                                    "a finite nonnegative penalty");
    }
    if (!std::isfinite(contrast_penalty)
        || (contrast_penalty != 0 && (index_penalty > 0 || d % 2
                                      || residual != EcologyResidual::growth))) {
        throw std::invalid_argument("Contrast tilts require paired growth coordinates");
    }
    long long degree = -1;
    for (std::size_t term = 0; term < exponents.size(); ++term) {
        const auto& power = exponents[term];
        const long long total = std::accumulate(power.begin(), power.end(), 0LL);
        if (power.size() != d+1 || total < 1 || (degree >= 0 && total != degree)
            || std::any_of(power.begin(), power.end(), [](int p) { return p < 0; })) {
            throw std::invalid_argument("Supply nonnegative homogeneous exponents");
        }
        if (index_penalty > 0) {
            for (std::size_t i = 0; i < d; ++i) {
                if (coefficients[term*d+i] != 0
                    && static_cast<long long>(power[0])+power[i+1] != total) {
                    throw std::invalid_argument("Index tilts require separable growth");
                }
            }
        }
        degree = total;
    }
    return std::make_shared<Ecology>(d, exponents, coefficients, residual,
                                     index_penalty, contrast_penalty);
}

std::shared_ptr<Model> simplex_mixture_anchor(
    std::shared_ptr<Model> base, const Vec& means, const Vec& factors,
    const Vec& weights) {
    auto finite = [](const Vec& v) {
        return std::all_of(v.begin(), v.end(),
                           [](double x) { return std::isfinite(x); });
    };
    if (!base || base->domain != Domain::simplex || base->dimension % 2
        || base->shaped_simplex_anchor() || weights.empty()
        || means.size() != base->dimension*weights.size()
        || factors.size() != 2*means.size()
        || !finite(means) || !finite(factors) || !finite(weights)
        || *std::min_element(weights.begin(), weights.end()) <= 0
        || !std::isfinite(std::accumulate(weights.begin(), weights.end(), 0.0))) {
        throw std::invalid_argument("Use a valid pair mixture and simplex model");
    }
    for (std::size_t i = 0; i < factors.size(); i += 4) {
        if (factors[i] <= 0 || factors[i+1] != 0 || factors[i+3] <= 0) {
            throw std::invalid_argument("Mixture factors must be Cholesky matrices");
        }
    }
    return std::make_shared<SimplexMixture>(std::move(base), means, factors,
                                            weights);
}

std::shared_ptr<Model> coherence_window_model(
    std::shared_ptr<Model> base, Vec centres, double stiffness, std::size_t gate,
    bool guide, bool fixed_window) {
    if (!base || base->domain != Domain::torus || base->weighted_torus_anchor()
        || gate >= centres.size()
        || !std::isfinite(stiffness) || stiffness <= 0
        || std::any_of(centres.begin(), centres.end(), [](double centre) {
                return !std::isfinite(centre) || centre < 0 || centre > 1;
            })) {
        throw std::invalid_argument("Use a torus model and valid coherence windows");
    }
    return std::make_shared<CoherenceWindow>(std::move(base), std::move(centres),
                                              stiffness, gate, guide, fixed_window);
}

std::shared_ptr<Model> torus_tree_chart(std::shared_ptr<Model> base,
                                       const std::vector<int>& parents) {
    if (!dynamic_cast<const Kuramoto*>(base.get())) {
        throw std::invalid_argument("Tree charts require a pinned Kuramoto model");
    }
    return std::make_shared<TreeChart>(std::move(base), parents);
}

}  // namespace mcmc
