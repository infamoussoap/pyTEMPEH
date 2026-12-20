#include "sampler.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <memory>

namespace py = pybind11;
using namespace mcmc;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

py::array numbers(Vec values, std::vector<py::ssize_t> shape) {
    auto data = std::make_unique<Vec>(std::move(values));
    py::capsule owner(data.get(), [](void* p) { delete static_cast<Vec*>(p); });
    auto* pointer = data.release()->data();
    return py::array_t<double>(shape, pointer, owner);
}

py::dict counts(const Counters& value) {
    using namespace py::literals;
    return py::dict("proposed"_a=value.proposed, "accepted"_a=value.accepted,
        "invalid"_a=value.invalid, "swaps_proposed"_a=value.swaps_proposed,
        "swaps_accepted"_a=value.swaps_accepted, "round_trips"_a=value.round_trips,
        "jumps_proposed"_a=value.jumps_proposed, "jumps_accepted"_a=value.jumps_accepted);
}

Vec vector(const Array& input) {
    return Vec(input.data(), input.data()+input.size());
}

void check_position(const Model& model, const Array& input) {
    if (input.ndim() != 1 || std::size_t(input.size()) != model.dimension
        || !std::all_of(input.data(), input.data()+input.size(),
                        [](double v) { return std::isfinite(v); })) {
        throw py::value_error("Provide one finite coordinate per model dimension");
    }
}

double inverse_variance(double epsilon) {
    const double value = 1/(epsilon*epsilon);
    if (!(epsilon > 0) || !std::isfinite(value) || !(value > 0)) {
        throw py::value_error("Use a finite positive residual scale");
    }
    return value;
}

py::tuple evaluate_batch(const Model& model, const Array& points, double eps) {
    const auto d = py::ssize_t(model.dimension);
    if (points.ndim() != 2 || points.shape(1) != d) {
        throw py::value_error("Supply a matrix of model coordinates");
    }
    const auto n = points.shape(0);
    const auto variance = inverse_variance(eps);
    const auto* input = points.data();
    if (points.size() && !std::all_of(input, input+points.size(),
                                      [](double x) { return std::isfinite(x); })) {
        throw py::value_error("Model coordinates must be finite");
    }
    Vec residual(n), gradient(n*d), determinant(n), volume(n), chart(d);
    auto work = model.workspace();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            std::copy_n(input+i*d, d, chart.begin());
            std::fill(work.gradient.begin(), work.gradient.end(), 0.0);
            const auto result = model.evaluate(chart, variance, true, work);
            residual[i] = result.residual_energy;
            determinant[i] = result.log_abs_det;
            volume[i] = result.log_volume;
            std::copy_n(work.gradient.begin(), d, gradient.begin()+i*d);
        }
    }
    return py::make_tuple(numbers(std::move(residual), {n}),
                          numbers(std::move(gradient), {n, d}),
                          numbers(std::move(determinant), {n}),
                          numbers(std::move(volume), {n}));
}

py::list execute(Run& run) {
    std::vector<Output> result;
    {
        py::gil_scoped_release release;
        result = run.execute();
    }

    using namespace py::literals;
    const auto d = py::ssize_t(run.dimension), k = py::ssize_t(run.replicas);
    const auto n = py::ssize_t((run.config.draws-1)/run.config.save_stride+1);
    py::list output;
    for (auto& row : result) {
        py::dict record(
            "positions"_a=numbers(std::move(row.positions), {n, d}),
            "energies"_a=numbers(std::move(row.energies), {n, k}),
            "beta"_a=numbers(std::move(row.beta), {k}),
            "step"_a=numbers(std::move(row.step), {k}),
            "factor"_a=numbers(std::move(row.factor), {d, d}),
            "counts"_a=counts(row.counts), "seconds"_a=row.seconds);
        if (run.config.save_rung_positions) {
            record["rung_positions"] = numbers(std::move(row.rung_positions),
                                                {n, k, d});
        }
        output.append(std::move(record));
    }
    return output;
}

}  // namespace

PYBIND11_MODULE(_native, module) {
    py::class_<Model, std::shared_ptr<Model>>(module, "Model")
        .def_readonly("dimension", &Model::dimension)
        .def_property_readonly("domain", [](const Model& model) {
            if (model.domain == Domain::simplex) {
                return "simplex";
            }
            return model.domain == Domain::torus ? "torus" : "euclidean";
        })
        .def("residual_jacobian", [](const Model& model, const Array& x) {
            check_position(model, x);
            auto work = model.workspace();
            model.residual_jacobian(vector(x), work);
            const auto n = py::ssize_t(model.dimension);
            return py::make_tuple(numbers(std::move(work.residual), {n}),
                                  numbers(std::move(work.jacobian), {n, n}));
        })
        .def("evaluate", [](const Model& model, const Array& chart, double eps) {
            check_position(model, chart);
            const double inv_eps2 = inverse_variance(eps);
            auto work = model.workspace();
            const auto result = model.evaluate(vector(chart), inv_eps2, true, work);
            return py::make_tuple(result.residual_energy,
                numbers(std::move(work.gradient), {py::ssize_t(model.dimension)}),
                result.log_abs_det, result.log_volume);
        })
        .def("evaluate_batch", &evaluate_batch, py::arg("points"),
             py::arg("epsilon"))
        .def("target_energy", [](const Model& model, const Array& chart, double eps) {
            check_position(model, chart);
            const double inv_eps2 = inverse_variance(eps);
            auto work = model.workspace();
            return model.evaluate(vector(chart), inv_eps2, true, work).energy();
        });

    module.def("bistable", [](std::size_t d, double coupling,
                             const std::string& target) {
        if (target == "surrogate") {
            return bistable_model(d, coupling, BistableTarget::surrogate);
        }
        if (target == "exact") {
            return bistable_model(d, coupling, BistableTarget::exact);
        }
        if (target == "residual") {
            return bistable_model(d, coupling, BistableTarget::residual);
        }
        throw py::value_error("Use surrogate, exact, or residual");
    }, py::arg("d"), py::arg("coupling"), py::arg("target")="surrogate");
    module.def("kuramoto", &kuramoto_model);
    module.def("kuramoto_cycle_tilt", &kuramoto_cycle_tilt);
    module.def("torus_tree_chart", &torus_tree_chart);
    module.def("coherence_window", &coherence_window_model, py::arg("base"),
               py::arg("centres"), py::arg("stiffness"), py::arg("gate"),
               py::arg("guide")=false, py::arg("fixed_window")=false);
    module.def("ecology", [](const IntArray& exponents, const Array& coefficients,
                             const std::string& residual, double index_penalty,
                             double contrast_penalty) {
        if (exponents.ndim() != 2 || coefficients.ndim() != 2
            || exponents.shape(0) != coefficients.shape(0)
            || exponents.shape(1) != coefficients.shape(1)+1) {
            throw py::value_error("Use shape (terms, d+1) and (terms, d)");
        }
        std::vector<std::vector<int>> powers;
        powers.reserve(exponents.shape(0));
        for (py::ssize_t i = 0; i < exponents.shape(0); ++i) {
            const int* row = exponents.data(i);
            powers.emplace_back(row, row+exponents.shape(1));
        }
        EcologyResidual kind;
        if (residual == "homogeneous") {
            kind = EcologyResidual::homogeneous;
        } else if (residual == "spherical") {
            kind = EcologyResidual::spherical;
        } else if (residual == "growth") {
            kind = EcologyResidual::growth;
        } else {
            throw py::value_error("Use homogeneous, spherical, or growth residuals");
        }
        return ecology_model(coefficients.shape(1), powers, vector(coefficients),
                             kind, index_penalty, contrast_penalty);
    }, py::arg("exponents"), py::arg("coefficients"),
       py::arg("residual")="homogeneous", py::arg("index_penalty")=0.0,
       py::arg("contrast_penalty")=0.0);

    module.def("simplex_mixture_anchor", [](
        std::shared_ptr<Model> base, const Array& means, const Array& factors,
        const Array& weights) {
        if (means.ndim() != 3 || means.shape(2) != 2
            || factors.ndim() != 4 || factors.shape(2) != 2
            || factors.shape(3) != 2 || factors.shape(0) != means.shape(0)
            || factors.shape(1) != means.shape(1)
            || weights.ndim() != 1 || weights.size() != means.shape(1)) {
            throw py::value_error("Supply paired Gaussian means and factors");
        }
        return simplex_mixture_anchor(std::move(base), vector(means),
                                       vector(factors), vector(weights));
    });

    py::class_<Config>(module, "Config")
        .def(py::init<>())
        .def_readwrite("draws", &Config::draws)
        .def_readwrite("workers", &Config::workers)
        .def_readwrite("save_stride", &Config::save_stride)
        .def_readwrite("save_rung_positions", &Config::save_rung_positions)
        .def_readwrite("swap_interval", &Config::swap_interval)
        .def_readwrite("anchor_jump_interval", &Config::anchor_jump_interval)
        .def_readwrite("metric_block", &Config::metric_block)
        .def_readwrite("windows", &Config::windows)
        .def_readwrite("window", &Config::window)
        .def_readwrite("calibration", &Config::calibration)
        .def_readwrite("settle", &Config::settle)
        .def_readwrite("epsilon", &Config::epsilon)
        .def_readwrite("acceptance_target", &Config::acceptance_target)
        .def_readwrite("momentum_retention", &Config::momentum_retention)
        .def_readwrite("seed", &Config::seed);

    py::class_<Run>(module, "Run")
        .def(py::init([](std::shared_ptr<Model> model, Config config,
                        const Array& beta, const Array& starts) {
            if (!model || beta.ndim() != 1 || starts.ndim() != 3
                || starts.shape(1) != beta.shape(0)
                || std::size_t(starts.shape(2)) != model->dimension) {
                throw py::value_error("Start shape must be (ensembles, rungs, d)");
            }
            return std::make_unique<Run>(std::move(model), config, vector(beta),
                                         vector(starts), starts.shape(0));
        }))
        .def("execute", &execute)
        .def("cancel", &Run::cancel)
        .def_property_readonly("warmup_sweeps", &Run::warmup_sweeps)
        .def("progress", [](const Run& run) {
            using namespace py::literals;
            py::list snapshots;
            for (const auto& snapshot : run.progress()) {
                snapshots.append(py::dict("phase"_a=static_cast<int>(snapshot.phase),
                    "warmup"_a=snapshot.warmup, "draws"_a=snapshot.draws,
                    "counts"_a=counts(snapshot.counts)));
            }
            return snapshots;
        });
}
