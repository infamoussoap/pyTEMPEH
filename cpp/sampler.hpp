#pragma once

#include "models.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>

namespace mcmc {

struct Config {
    int draws = 20000;
    int workers = 1;
    int save_stride = 1;
    bool save_rung_positions = false;
    int swap_interval = 10;
    int anchor_jump_interval = 0;
    int metric_block = 0;
    int windows = 8;
    int window = 600;
    int calibration = 3600;
    int settle = 1200;
    double epsilon = 0.05;
    double acceptance_target = 0.90;
    double momentum_retention = 0.846481724890614;
    std::uint64_t seed = 4159;
};

struct Counters {
    std::vector<std::uint64_t> proposed, accepted, invalid;
    std::vector<std::uint64_t> swaps_proposed, swaps_accepted;
    std::vector<std::uint64_t> jumps_proposed, jumps_accepted;
    std::uint64_t round_trips = 0;

    explicit Counters(std::size_t replicas);
};

enum class Phase { queued, warmup, sampling, complete };

struct Snapshot {
    Phase phase = Phase::queued;
    int warmup = 0;
    int draws = 0;
    Counters counts;

    explicit Snapshot(std::size_t replicas) : counts(replicas) {}
};

struct Output {
    Vec positions, energies, rung_positions, beta, step, factor;
    Counters counts;
    double seconds = 0.0;

    explicit Output(std::size_t replicas) : counts(replicas) {}
};

class Run {
public:
    Run(std::shared_ptr<Model> model, Config config, Vec beta, Vec starts,
        std::size_t ensembles);
    std::vector<Output> execute();
    std::vector<Snapshot> progress() const;
    void cancel() noexcept;
    int warmup_sweeps() const;

    const Config config;
    const std::size_t dimension, replicas, ensembles;

private:
    std::shared_ptr<Model> model_;
    Vec beta_, starts_;
    std::atomic<bool> canceled_{false}, started_{false};
    mutable std::mutex mutex_;
    std::vector<Snapshot> snapshots_;
};

}  // namespace mcmc
