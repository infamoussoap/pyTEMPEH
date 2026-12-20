#pragma once

#include <cstddef>
#include <memory>
#include <random>
#include <vector>

namespace mcmc {

using Vec = std::vector<double>;
using Rng = std::mt19937_64;
inline constexpr double pi = 3.14159265358979323846;

enum class Domain { euclidean, torus, simplex };
enum class EcologyResidual { homogeneous, spherical, growth };
enum class BistableTarget { surrogate, exact, residual };

struct Workspace {
    Vec native, residual, jacobian, gradient, auxiliary, powers, prefix, chart;
    Vec determinant_scratch;
};

struct Evaluation {
    double residual_energy;
    double log_abs_det;
    double log_volume;
    double bias = 0.0;

    double energy() const { return residual_energy - log_abs_det + bias; }
};

class Model {
public:
    Model(std::size_t dimension, Domain domain);
    virtual ~Model() = default;

    const std::size_t dimension;
    const Domain domain;

    virtual Workspace workspace() const;
    virtual void residual_jacobian(const Vec& x, Workspace& work) const = 0;
    virtual Evaluation evaluate(const Vec& chart, double inv_eps2, bool endpoint,
                                Workspace& work) const = 0;
    void uniform_chart(Rng& rng, Vec& chart) const;
    virtual void reference_chart(Rng& rng, Vec& chart) const;
    virtual void add_reference_force(const Vec& chart, const Vec& native,
                                     Vec& force) const;
    virtual bool shaped_simplex_anchor() const { return false; }
    virtual std::size_t reference_blocks() const { return 0; }
    virtual void reference_block(Rng& rng, std::size_t block, Vec& chart) const;
    virtual bool weighted_torus_anchor() const { return false; }
    virtual double torus_anchor_log_weight(const Vec&) const { return 0.0; }

};

std::shared_ptr<Model> bistable_model(std::size_t dimension, double coupling,
                                     BistableTarget target);
std::shared_ptr<Model> kuramoto_model(
    const Vec& frequencies, const std::vector<std::vector<int>>& edges,
    const Vec& weights, bool orthonormal_residual);
std::shared_ptr<Model> kuramoto_cycle_tilt(
    const Vec& frequencies, const std::vector<std::vector<int>>& edges,
    const Vec& weights, bool orthonormal_residual,
    const std::vector<std::vector<int>>& cycle_blocks, double penalty);
std::shared_ptr<Model> coherence_window_model(
    std::shared_ptr<Model> base, Vec centres, double stiffness, std::size_t gate,
    bool guide = false, bool fixed_window = false);
std::shared_ptr<Model> torus_tree_chart(std::shared_ptr<Model> base,
                                       const std::vector<int>& parents);
std::shared_ptr<Model> ecology_model(
    std::size_t dimension, const std::vector<std::vector<int>>& exponents,
    const Vec& coefficients, EcologyResidual residual, double index_penalty,
    double contrast_penalty);
std::shared_ptr<Model> simplex_mixture_anchor(
    std::shared_ptr<Model> base, const Vec& means, const Vec& factors,
    const Vec& weights);

double uniform_open(Rng& rng);
double log_abs_det(Vec& matrix, std::size_t n);

}  // namespace mcmc
