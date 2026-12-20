#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mcmc {
namespace {

constexpr double first_kick = (3.0-1.7320508075688772935)/6.0;

std::uint64_t ensemble_seed(std::uint64_t seed, std::size_t ensemble) {
    // SplitMix64 finalization gives a stable stream key for each ensemble.
    auto x = seed + 0x9e3779b97f4a7c15ULL*(ensemble+1);
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

bool finite(const Vec& x) {
    return std::all_of(x.begin(), x.end(), [](double y) { return std::isfinite(y); });
}

Vec identity(std::size_t d) {
    Vec matrix(d*d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        matrix[i*d+i] = 1.0;
    }
    return matrix;
}

Vec cholesky(const Vec& matrix, std::size_t d) {
    Vec factor(d*d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double value = matrix[i*d+j];
            for (std::size_t k = 0; k < j; ++k) {
                value -= factor[i*d+k]*factor[j*d+k];
            }
            if (i == j) {
                if (!(value > 0.0) || !std::isfinite(value)) {
                    throw std::runtime_error("Preconditioner is not positive definite");
                }
                factor[i*d+j] = std::sqrt(value);
            } else {
                factor[i*d+j] = value/factor[j*d+j];
            }
        }
    }
    return factor;
}

struct Replica {
    Vec x, momentum, gradient, native;
    Evaluation evaluation{};
    std::size_t label;

    Replica(std::size_t dimension, std::size_t label, bool simplex)
        : x(dimension), momentum(dimension), gradient(dimension),
          native(simplex ? dimension : 0), label(label) {}
};

class PositionMoments {
public:
    PositionMoments(std::size_t k, std::size_t d, std::size_t block,
                    bool circular)
        : k_(k), d_(d), block_(block), circular_(circular),
          mean_(k*d), other_(k*d),
          cross_(circular ? 0 : k*d*d) {}

    void observe(const std::vector<Replica>& replicas) {
        ++n_;
        for (std::size_t k = 0; k < k_; ++k) {
            const Vec& x = replicas[k].x;
            double* mean = mean_.data()+k*d_;
            double* delta = other_.data()+k*d_;
            if (circular_) {
                for (std::size_t j = 0; j < d_; ++j) {
                    mean[j] += std::cos(x[j]);
                    delta[j] += std::sin(x[j]);
                }
            } else {
                for (std::size_t j = 0; j < d_; ++j) {
                    delta[j] = x[j]-mean[j];
                    mean[j] += delta[j]/n_;
                }
                double* cov = cross_.data()+k*d_*d_;
                for (std::size_t i = 0; i < d_; ++i) {
                    const std::size_t first = i-i%block_;
                    for (std::size_t j = first; j <= i; ++j) {
                        cov[i*d_+j] += delta[i]*delta[j]*(1.0-1.0/n_);
                    }
                }
            }
        }
    }

    Vec pooled(const Vec& beta) const {
        Vec covariance(d_*d_, 0.0);
        const auto active = k_ - (beta.back() == 0 ? 1 : 0);
        for (std::size_t k = 0; k < active; ++k) {
            if (circular_) {
                for (std::size_t j = 0; j < d_; ++j) {
                    const double r = std::hypot(mean_[k*d_+j], other_[k*d_+j])/n_;
                    const double var = std::clamp(-2*std::log(r), 0.0, pi*pi/3);
                    covariance[j*d_+j] += beta[k]*var/active;
                }
            } else {
                for (std::size_t i = 0; i < covariance.size(); ++i) {
                    covariance[i] += beta[k]*cross_[k*d_*d_+i]/((n_-1)*active);
                }
            }
        }
        for (std::size_t i = 0; i < d_; ++i) {
            covariance[i*d_+i] += 0.001;
            for (std::size_t j = 0; j < i; ++j) {
                covariance[j*d_+i] = covariance[i*d_+j];
            }
        }
        return covariance;
    }

private:
    std::size_t k_, d_, block_;
    bool circular_;
    int n_ = 0;
    Vec mean_, other_, cross_;
};

class Ensemble {
public:
    Ensemble(const Model& model, const Config& settings, const Vec& beta,
             const double* starts, std::size_t index)
        : model_(model), config_(settings), d_(model.dimension), k_(beta.size()),
          block_(settings.metric_block ? settings.metric_block : d_),
          simplex_(model.domain == Domain::simplex),
          torus_(model.domain == Domain::torus),
          weighted_anchor_(model.weighted_torus_anchor()),
          inv_eps2_(1/(settings.epsilon*settings.epsilon)),
          noise_(std::sqrt(1-settings.momentum_retention*settings.momentum_retention)),
          rng_(ensemble_seed(settings.seed, index)), workspace_(model.workspace()),
          beta_(beta), step_(k_), probability_(k_), covariance_(identity(d_)),
          factor_(covariance_), force_(d_), proposal_(d_, 0, simplex_),
          trip_state_(k_, 0),
          ladder_shift_(beta.back() == 0 ? beta[k_-2] : 0) {
        replicas_.reserve(k_);
        for (std::size_t k = 0; k < k_; ++k) {
            auto& r = replicas_.emplace_back(d_, k, simplex_);
            if (beta_[k] == 0) {
                model_.reference_chart(rng_, r.x);
                if (weighted_anchor_) {
                    redraw_hot(r.x);
                }
            } else {
                std::copy_n(starts+k*d_, d_, r.x.begin());
            }

            r.evaluation = model_.evaluate(r.x, inv_eps2_, true, workspace_);
            if (beta_[k] > 0 && (!std::isfinite(r.evaluation.energy())
                                 || !finite(workspace_.gradient))) {
                throw std::invalid_argument("Positive-temperature starts need finite energy");
            }
            r.gradient = workspace_.gradient;
            if (simplex_) {
                r.native = workspace_.native;
            }
            for (double& value : r.momentum) {
                value = normal_(rng_);
            }
            step_[k] = beta_[k] > 0 ? 0.5*config_.epsilon/std::sqrt(beta_[k]) : 0.0;
        }
    }

    template<class Publish>
    Output run(const std::atomic<bool>& canceled, Publish publish) {
        Snapshot snapshot(k_);
        snapshot.phase = Phase::warmup;
        publish(snapshot);
        for (int w = 0; w < config_.windows; ++w) {
            const int length = w == config_.windows-1 ? config_.calibration
                                                       : config_.window;
            const bool tune_metric = w < config_.windows-2;
            std::optional<PositionMoments> positions;
            if (tune_metric) {
                positions.emplace(k_, d_, block_, torus_);
            }
            Counters counters(k_);
            Vec log_step(k_, 0.0), average(k_, 0.0);
            const auto active = k_ - (beta_.back() == 0 ? 1 : 0);
            for (std::size_t k = 0; k < active; ++k) {
                log_step[k] = std::log(step_[k]);
            }

            for (int i = 0; i < length && !canceled; ++i) {
                sweep(counters, false);
                if (positions) {
                    positions->observe(replicas_);
                }

                const double gain = 2/std::pow(i+10.0, 0.6);
                for (std::size_t k = 0; k < active; ++k) {
                    const double change = gain*(probability_[k]-config_.acceptance_target);
                    log_step[k] = std::clamp(log_step[k]+change, -20.0, 5.0);
                    step_[k] = std::exp(log_step[k]);
                    if (i >= length/2) {
                        average[k] += log_step[k];
                    }
                }
                if (++snapshot.warmup % 32 == 0) {
                    publish(snapshot);
                }
            }
            if (canceled) {
                return Output(k_);
            }

            for (std::size_t k = 0; k < active; ++k) {
                step_[k] = std::exp(average[k]/(length-length/2));
            }
            if (positions) {
                const Vec target = positions->pooled(beta_);
                const double gain = 1/std::sqrt(w+2.0);
                for (std::size_t i = 0; i < covariance_.size(); ++i) {
                    covariance_[i] += gain*(target[i]-covariance_[i]);
                }
                factor_ = cholesky(covariance_, d_);
                adapt_ladder(counters, gain);
            }
            publish(snapshot);
        }

        Counters settling(k_);
        for (int i = 0; i < config_.settle && !canceled; ++i) {
            sweep(settling, false);
            if (++snapshot.warmup % 32 == 0) {
                publish(snapshot);
            }
        }
        if (canceled) {
            return Output(k_);
        }

        Output output(k_);
        const auto retained = std::size_t((config_.draws-1)/config_.save_stride+1);
        output.positions.resize(retained*d_);
        output.energies.resize(retained*k_);
        if (config_.save_rung_positions) {
            output.rung_positions.resize(retained*k_*d_);
        }
        snapshot.phase = Phase::sampling;
        publish(snapshot);
        visit_endpoints(snapshot.counts);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < config_.draws && !canceled; ++i) {
            sweep(snapshot.counts, true);
            if (i % config_.save_stride == 0) {
                const auto row = std::size_t(i/config_.save_stride);
                const auto& cold = replicas_[0];
                const Vec& x = simplex_ ? cold.native : cold.x;
                std::copy(x.begin(), x.end(), output.positions.begin()+row*d_);
                for (std::size_t k = 0; k < k_; ++k) {
                    const auto& r = replicas_[k];
                    output.energies[row*k_+k] = r.evaluation.energy();
                    if (config_.save_rung_positions) {
                        const Vec& y = simplex_ ? r.native : r.x;
                        const auto offset = (row*k_+k)*d_;
                        std::copy(y.begin(), y.end(),
                                  output.rung_positions.begin()+offset);
                    }
                }
            }
            if (++snapshot.draws % 32 == 0) {
                publish(snapshot);
            }
        }
        if (canceled) {
            return Output(k_);
        }
        output.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now()-start).count();
        output.beta = std::move(beta_);
        output.step = std::move(step_);
        output.factor = std::move(factor_);
        output.counts = snapshot.counts;
        snapshot.phase = Phase::complete;
        publish(snapshot);
        return output;
    }

private:
    void adapt_ladder(const Counters& counters, double gain) {
        Vec gaps(k_-1), rates(k_-1);
        double total_rate = 0.0;
        for (std::size_t i = 0; i+1 < k_; ++i) {
            gaps[i] = std::log((beta_[i]+ladder_shift_)
                              /(beta_[i+1]+ladder_shift_));
            rates[i] = (counters.swaps_accepted[i]+0.5)
                     / (counters.swaps_proposed[i]+1.0);
            total_rate += rates[i];
        }
        const double width = std::accumulate(gaps.begin(), gaps.end(), 0.0);
        double new_width = 0.0;
        for (std::size_t i = 0; i+1 < k_; ++i) {
            gaps[i] *= std::exp(gain*(rates[i]-total_rate/(k_-1)));
            new_width += gaps[i];
        }

        double position = std::log(beta_.front()+ladder_shift_);
        for (std::size_t i = 1; i+1 < k_; ++i) {
            position -= gaps[i-1]*width/new_width;
            beta_[i] = std::exp(position)-ladder_shift_;
        }
    }

    void kick(Replica& r, const Vec& x, const Vec& gradient, double beta,
              double h) {
        if (torus_) {
            for (std::size_t i = 0; i < d_; ++i) {
                r.momentum[i] -= h*beta*factor_[i*d_+i]*gradient[i];
            }
            return;
        }
        for (std::size_t i = 0; i < d_; ++i) {
            force_[i] = beta*gradient[i];
        }
        if (simplex_) {
            model_.add_reference_force(r.x, x, force_);
        }
        for (std::size_t i = 0; i < d_; ++i) {
            double force = 0.0;
            const std::size_t end = std::min(d_, i-i%block_+block_);
            for (std::size_t j = i; j < end; ++j) {
                force += factor_[j*d_+i]*force_[j];
            }
            r.momentum[i] -= h*force;
        }
    }

    void drift(Replica& r, double h) const {
        if (torus_) {
            for (std::size_t i = 0; i < d_; ++i) {
                const double x = r.x[i] + h*factor_[i*d_+i]*r.momentum[i];
                r.x[i] = std::remainder(x, 2*pi);
            }
            return;
        }
        for (std::size_t i = 0; i < d_; ++i) {
            double velocity = 0.0;
            const std::size_t first = i-i%block_;
            for (std::size_t j = first; j <= i; ++j) {
                velocity += factor_[i*d_+j]*r.momentum[j];
            }
            r.x[i] += h*velocity;
        }
    }

    void redraw_hot(Vec& x) {
        if (!weighted_anchor_) {
            model_.reference_chart(rng_, x);
            return;
        }
        // Capped rejection is a mixture of an exact draw and holding the
        // present state. The mixture probabilities do not depend on x.
        for (int attempt = 0; attempt < 1024; ++attempt) {
            model_.uniform_chart(rng_, proposal_.x);
            const double limit = model_.torus_anchor_log_weight(proposal_.x);
            if (std::log(uniform_open(rng_)) < limit) {
                x.swap(proposal_.x);
                break;
            }
        }
    }

    void local(std::size_t k, Counters& counts) {
        auto& current = replicas_[k];
        if (beta_[k] == 0) {
            if (weighted_anchor_ && since_swap_ != 0) {
                return;
            }
            redraw_hot(current.x);
            current.evaluation = model_.evaluate(current.x, inv_eps2_, true,
                                                 workspace_);
            current.gradient = workspace_.gradient;
            if (simplex_) {
                current.native = workspace_.native;
            }
            for (double& p : current.momentum) {
                p = normal_(rng_);
            }
            return;
        }

        const double h = step_[k], beta = beta_[k];
        proposal_.x = current.x;
        proposal_.momentum = current.momentum;
        proposal_.label = current.label;
        kick(proposal_, current.native, current.gradient, beta, h*first_kick);
        drift(proposal_, h/2);
        model_.evaluate(proposal_.x, inv_eps2_, false, workspace_);
        kick(proposal_, workspace_.native, workspace_.gradient, beta,
             h*(1-2*first_kick));
        drift(proposal_, h/2);
        proposal_.evaluation = model_.evaluate(proposal_.x, inv_eps2_, true,
                                               workspace_);
        proposal_.gradient = workspace_.gradient;
        if (simplex_) {
            proposal_.native = workspace_.native;
        }
        kick(proposal_, proposal_.native, proposal_.gradient, beta, h*first_kick);

        const auto& old = current.evaluation;
        const auto& next = proposal_.evaluation;
        double delta = beta*(next.energy()-old.energy()) + old.log_volume
                     - next.log_volume;
        for (std::size_t j = 0; j < d_; ++j) {
            const double a = proposal_.momentum[j], b = current.momentum[j];
            delta += 0.5*(a-b)*(a+b);
        }

        ++counts.proposed[k];
        const bool valid = std::isfinite(delta) && finite(proposal_.gradient);
        probability_[k] = valid ? std::exp(std::min(0.0, -delta)) : 0.0;
        counts.invalid[k] += !valid;
        if (uniform_open(rng_) < probability_[k]) {
            std::swap(current, proposal_);
            ++counts.accepted[k];
        } else {
            for (double& p : current.momentum) {
                p = -p;
            }
        }
        for (double& p : current.momentum) {
            p = config_.momentum_retention*p + noise_*normal_(rng_);
        }
    }

    void visit_endpoints(Counters& counts) {
        auto& cold = trip_state_[replicas_.front().label];
        counts.round_trips += cold == 2;
        cold = 1;
        auto& hot = trip_state_[replicas_.back().label];
        if (hot == 1) {
            hot = 2;
        }
    }

    void anchor_jump(std::size_t k, Counters& counts) {
        auto& current = replicas_[k];
        auto choose = std::uniform_int_distribution<std::size_t>(
            0, model_.reference_blocks()-1);
        proposal_.x = current.x;
        model_.reference_block(rng_, choose(rng_), proposal_.x);
        const auto next = model_.evaluate(proposal_.x, inv_eps2_, true, workspace_);
        const double ratio = beta_[k]*(current.evaluation.energy()-next.energy());
        ++counts.jumps_proposed[k];
        // Updating a block from its independent base cancels the base density.
        if (std::isfinite(next.energy()) && finite(workspace_.gradient)
            && std::log(uniform_open(rng_)) < ratio) {
            current.x.swap(proposal_.x);
            current.evaluation = next;
            current.gradient = workspace_.gradient;
            current.native = workspace_.native;
            ++counts.jumps_accepted[k];
        }
    }

    void sweep(Counters& counts, bool track_trips) {
        for (std::size_t k = 0; k < k_; ++k) {
            local(k, counts);
        }

        if (config_.anchor_jump_interval
            && ++since_jump_ == config_.anchor_jump_interval) {
            since_jump_ = 0;
            for (std::size_t k = 0; k < k_ && beta_[k] > 0; ++k) {
                anchor_jump(k, counts);
            }
        }

        if (++since_swap_ < config_.swap_interval) {
            return;
        }
        for (std::size_t i = parity_; i+1 < k_; i += 2) {
            const double ratio = (beta_[i]-beta_[i+1])
                *(replicas_[i].evaluation.energy()-replicas_[i+1].evaluation.energy());
            ++counts.swaps_proposed[i];
            if (std::log(uniform_open(rng_)) < ratio) {
                ++counts.swaps_accepted[i];
                std::swap(replicas_[i], replicas_[i+1]);
            }
        }
        if (track_trips) {
            visit_endpoints(counts);
        }
        parity_ ^= 1;
        since_swap_ = 0;
    }

    const Model& model_;
    const Config& config_;
    std::size_t d_, k_, block_;
    bool simplex_, torus_, weighted_anchor_;
    double inv_eps2_, noise_;
    Rng rng_;
    std::normal_distribution<double> normal_{0.0, 1.0};
    Workspace workspace_;
    Vec beta_, step_, probability_, covariance_, factor_, force_;
    Replica proposal_;
    std::vector<Replica> replicas_;
    std::vector<int> trip_state_;
    double ladder_shift_;
    int since_swap_ = 0, parity_ = 0, since_jump_ = 0;
};

}  // namespace

Counters::Counters(std::size_t k)
    : proposed(k), accepted(k), invalid(k), swaps_proposed(k-1),
      swaps_accepted(k-1), jumps_proposed(k), jumps_accepted(k) {}

Run::Run(std::shared_ptr<Model> model, Config settings, Vec beta, Vec starts,
         std::size_t n)
    : config(settings), dimension(model->dimension), replicas(beta.size()),
      ensembles(n), model_(std::move(model)), beta_(std::move(beta)),
      starts_(std::move(starts)) {
    if (replicas < 2 || ensembles < 1 || config.workers < 1 || config.draws < 1
        || config.swap_interval < 1 || config.save_stride < 1
        || config.windows < 0 || config.window < 2
        || config.anchor_jump_interval < 0
        || config.metric_block < 0
        || (config.anchor_jump_interval > 0 && model_->reference_blocks() == 0)
        || config.calibration < 2 || config.settle < 0
        || !std::isfinite(1/(config.epsilon*config.epsilon))
        || !(1/(config.epsilon*config.epsilon) > 0) || !(config.epsilon > 0)
        || !(0 < config.acceptance_target && config.acceptance_target < 1)
        || !(0 <= config.momentum_retention && config.momentum_retention < 1)
        || (config.windows > 0
            && std::int64_t(config.windows-1)*config.window
               + config.calibration + config.settle > std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Invalid ensemble or warmup configuration");
    }
    if (!finite(beta_) || beta_.front() != 1.0 || beta_.back() < 0
        || (beta_.back() == 0 && model_->domain == Domain::euclidean)
        || std::adjacent_find(beta_.begin(), beta_.end(), std::less_equal<>())
           != beta_.end()) {
        throw std::invalid_argument("Inverse temperatures must decrease from 1");
    }
    if (starts_.size() != ensembles*replicas*dimension || !finite(starts_)) {
        throw std::invalid_argument("Provide one finite start per ensemble and rung");
    }
    snapshots_.reserve(ensembles);
    for (std::size_t i = 0; i < ensembles; ++i) {
        snapshots_.emplace_back(replicas);
    }
}

int Run::warmup_sweeps() const {
    return config.settle + (config.windows > 0
          ? (config.windows-1)*config.window + config.calibration : 0);
}

std::vector<Output> Run::execute() {
    if (started_.exchange(true)) {
        throw std::logic_error("A sampler run can only be started once");
    }
    std::vector<Output> outputs;
    outputs.reserve(ensembles);
    for (std::size_t i = 0; i < ensembles; ++i) {
        outputs.emplace_back(replicas);
    }

    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    const auto worker = [&]() {
        try {
            for (std::size_t i; !canceled_ && (i = next++) < ensembles;) {
                const double* start = starts_.data()+i*replicas*dimension;
                Ensemble chain(*model_, config, beta_, start, i);
                outputs[i] = chain.run(canceled_, [&](const Snapshot& snapshot) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    snapshots_[i] = snapshot;
                });
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error) {
                error = std::current_exception();
            }
            canceled_ = true;
        }
    };

    std::vector<std::thread> pool;
    const auto workers = std::min(std::size_t(config.workers), ensembles);
    pool.reserve(workers);
    try {
        for (std::size_t k = 0; k < workers; ++k) {
            pool.emplace_back(worker);
        }
    } catch (...) {
        canceled_ = true;
        for (auto& thread : pool) {
            thread.join();
        }
        throw;
    }
    for (auto& thread : pool) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
    if (canceled_) {
        throw std::runtime_error("Sampling canceled");
    }
    return outputs;
}

std::vector<Snapshot> Run::progress() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshots_;
}

void Run::cancel() noexcept {
    canceled_ = true;
}

}  // namespace mcmc
