#include <pybind11/pybind11.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <barrier>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif
#if defined(__linux__)
#include <link.h>
#include <sched.h>
#endif
#if defined(KOKKOS_ENABLE_OPENMP)
#include <omp.h>
#endif

#include "tools_kokkos.hpp"
#include "device_backend.hpp"
#include "device_environment.hpp"
#include "dispersion_parameter_provenance.hpp"
#include "dispersion_parameters.hpp"
#include "host_blocked_gemm.hpp"
#include "host_dense_kernels.hpp"
#include "host_worker_blas.hpp"
#include "neighbor_graph_kokkos.hpp"
#include "cpu_domain_plan.hpp"
#include "openmp_build_metadata.hpp"
#include "openmp_runtime_identity.hpp"
#include "cblas.hpp"

namespace py = pybind11;

namespace {

std::string canonical_path(const std::string& path)
{
    if (path.empty())
        return {};
    std::error_code error;
    const auto canonical = std::filesystem::canonical(path, error);
    return error ? path : canonical.string();
}



struct OpenMPWorkerRecord {
    int thread_id = -1;
    int current_cpu = -1;
    std::vector<int> affinity;
};

std::vector<int> current_affinity()
{
    std::vector<int> result;
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
        for (int cpu=0; cpu<CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &mask))
                result.push_back(cpu);
#endif
    return result;
}

py::dict openmp_worker_sentinel_dict()
{
    py::dict result;
    result["schema"] = "symmetrix.openmp-worker-sentinel";
    result["version"] = 1;
    result["enabled"] = symmetrix::build::openmp_enabled;
#if defined(__linux__)
    result["cpu_observation_supported"] = true;
#else
    result["cpu_observation_supported"] = false;
#endif
    py::list workers;
#if defined(KOKKOS_ENABLE_OPENMP)
    const int capacity = omp_get_max_threads();
    std::vector<OpenMPWorkerRecord> records(capacity);
    int actual_team_size = 0;
#pragma omp parallel
    {
        const int thread_id = omp_get_thread_num();
#pragma omp single
        actual_team_size = omp_get_num_threads();
        records[thread_id].thread_id = thread_id;
#if defined(__linux__)
        records[thread_id].current_cpu = sched_getcpu();
#endif
        records[thread_id].affinity = current_affinity();
    }
    std::set<int> current_cpus;
    for (int index=0; index<actual_team_size; ++index) {
        const auto& record = records[index];
        py::dict worker;
        worker["thread_id"] = record.thread_id;
        worker["current_cpu"] = record.current_cpu;
        worker["affinity"] = record.affinity;
        workers.append(std::move(worker));
        if (record.current_cpu >= 0)
            current_cpus.insert(record.current_cpu);
    }
    result["requested_capacity"] = capacity;
    result["actual_team_size"] = actual_team_size;
    result["unique_current_cpus"] = std::vector<int>(
        current_cpus.begin(), current_cpus.end());
#else
    result["requested_capacity"] = py::none();
    result["actual_team_size"] = 0;
    result["unique_current_cpus"] = py::list();
#endif
    result["workers"] = std::move(workers);
    return result;
}

py::dict host_blas_runtime_info_dict()
{
    py::dict result;
    result["environment_policy"] = std::string(
        symmetrix::host_worker_blas_requested_policy());
    result["selected_backend"] = std::string(
        symmetrix::host_worker_blas_selected_backend());
    result["dense_environment_policy"] = std::string(
        symmetrix::host_dense_backend_requested_policy());
    result["dense_selected_backend"] = std::string(
        symmetrix::host_dense_backend_selected_backend());
    // The staged foundation GEMM policy the blocked-kernel knob requests, and
    // whether the worker rule selects it at the initialized host execution
    // space's concurrency (the double-precision walk never requests a blocked
    // selection regardless of this flag). The worker count is only known once
    // Kokkos is initialized, so nothing is guessed before that.
    result["foundation_gemm_blocked_policy"] = std::string(
        symmetrix::host_blocked_gemm_requested_policy());
    if constexpr (std::is_same_v<
            Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>) {
        if (Kokkos::is_initialized())
            result["foundation_gemm_blocked_selected"] =
                symmetrix::host_blocked_gemm_selected(
                    Kokkos::DefaultExecutionSpace().concurrency());
        else
            result["foundation_gemm_blocked_selected"] = py::none();
    } else {
        result["foundation_gemm_blocked_selected"] = py::none();
    }
#if defined(__unix__) || defined(__APPLE__)
    const auto library_path = symmetrix_blas_cblas_library_path();
    if (library_path.empty())
        result["library_path"] = py::none();
    else
        result["library_path"] = canonical_path(library_path);
    result["provider"] = symmetrix_blas_provider();
    result["threading"] = symmetrix_blas_threading_layer();
    const auto threading_library = symmetrix_blas_threading_library_path();
    if (threading_library.empty())
        result["threading_library_path"] = py::none();
    else
        result["threading_library_path"] = canonical_path(threading_library);
    const auto runtime_path = symmetrix_process_openmp_runtime_path();
    if (runtime_path.empty())
        result["openmp_runtime_path"] = py::none();
    else
        result["openmp_runtime_path"] = canonical_path(runtime_path);
    result["openmp_runtime_compatible"] =
        symmetrix_blas_openmp_runtime_compatible();
    const char* config = symmetrix_blas_openblas_config();
    if (config != nullptr)
        result["openblas_config"] = config;
    else
        result["openblas_config"] = py::none();
    const int parallel = symmetrix_blas_parallel_mode();
    if (parallel >= 0) {
        result["openblas_parallel"] = parallel;
        result["openblas_openmp_enabled"] = parallel == 2;
    } else {
        result["openblas_parallel"] = py::none();
        result["openblas_openmp_enabled"] = py::none();
    }
#if defined(KOKKOS_ENABLE_OPENMP)
    if (parallel == 2)
        result["openblas_openmp_runtime_compatible"] =
            symmetrix_blas_openmp_runtime_compatible();
    else
        result["openblas_openmp_runtime_compatible"] = py::none();
#else
    result["openblas_openmp_runtime_compatible"] = py::none();
#endif
    const int openblas_threads = symmetrix_blas_get_num_threads();
    if (openblas_threads > 0)
        result["openblas_threads"] = openblas_threads;
    else
        result["openblas_threads"] = py::none();
#else
    result["library_path"] = py::none();
    result["provider"] = "unknown";
    result["threading"] = "unknown";
    result["threading_library_path"] = py::none();
    result["openmp_runtime_path"] = py::none();
    result["openmp_runtime_compatible"] = py::none();
    result["openblas_config"] = py::none();
    result["openblas_parallel"] = py::none();
    result["openblas_threads"] = py::none();
    result["openblas_openmp_enabled"] = py::none();
    result["openblas_openmp_runtime_compatible"] = py::none();
#endif
    return result;
}

void warn_non_openmp_openblas()
{
#if defined(__unix__) || defined(__APPLE__)
    static bool warned = false;
    if (warned)
        return;
    const char* config = symmetrix_blas_openblas_config();
    const int parallel = symmetrix_blas_parallel_mode();
    if (config == nullptr || std::string(config).find("OpenBLAS") == std::string::npos)
        return;
    if (parallel == 2)
        return;
    int kokkos_threads = 1;
#if defined(KOKKOS_ENABLE_OPENMP)
    if (Kokkos::is_initialized())
        kokkos_threads = Kokkos::DefaultExecutionSpace().concurrency();
    else
        kokkos_threads = omp_get_max_threads();
#endif
    std::cerr << "WARNING: Symmetrix loaded a non-OpenMP OpenBLAS build";
    if (parallel == 1 && kokkos_threads > 1)
        std::cerr << " for a multithreaded CPU Kokkos job; host GEMMs are "
            "forced to one BLAS thread, which is inefficient";
    else if (parallel == 1)
        std::cerr << "; host GEMMs are forced to one BLAS thread";
    else if (kokkos_threads > 1)
        std::cerr << " for a multithreaded CPU Kokkos job; threading mode "
            "could not be identified";
    else
        std::cerr << "; OpenBLAS threading mode could not be identified";
    std::cerr << ". Prefer an OpenMP-enabled OpenBLAS build." << std::endl;
    warned = true;
#endif
}

py::dict dispersion_parameter_summary(
    const std::string& method,
    const std::string& damping,
    const std::string& functional)
{
    const symmetrix::dispersion::DampingParameters* parameters = nullptr;
    py::dict table_shapes;
    int supported_atomic_number = 0;
    if (method == "d2" && damping == "zero") {
        parameters = &symmetrix::dispersion::lookup_d2_parameters(functional).parameters;
        supported_atomic_number = symmetrix::dispersion::d2_max_atomic_number;
        table_shapes["r0"] = std::vector<int>{87, 87};
        table_shapes["c6"] = std::vector<int>{87, 87};
    } else if (method == "d3") {
        parameters = &symmetrix::dispersion::lookup_d3_parameters(
            damping, functional).parameters;
        supported_atomic_number = symmetrix::dispersion::d3_max_atomic_number;
        table_shapes["c6"] = std::vector<int>{95, 95, 5, 5, 3};
        table_shapes["r0"] = std::vector<int>{95, 95};
        table_shapes["rcov"] = std::vector<int>{95};
        table_shapes["r2r4"] = std::vector<int>{95};
    } else {
        throw std::invalid_argument(
            "unsupported dispersion parameter combination: method="+method
            +", damping="+damping+", functional="+functional);
    }

    py::dict scalar_parameters;
    scalar_parameters["s6"] = parameters->s6;
    scalar_parameters["rs6"] = parameters->rs6;
    scalar_parameters["s18"] = parameters->s18;
    if (method == "d3")
        scalar_parameters["rs18"] = parameters->rs18;
    scalar_parameters["alp"] = parameters->alp;

    py::dict source_hashes;
    for (const auto& entry : symmetrix::dispersion::provenance::source_hashes)
        source_hashes[py::str(std::string(entry.path))] =
            py::str(std::string(entry.sha256));

    py::dict generator;
    generator["name"] =
        std::string(symmetrix::dispersion::provenance::generator_name);
    generator["schema"] =
        std::string(symmetrix::dispersion::provenance::generator_schema);
    generator["version"] =
        std::string(symmetrix::dispersion::provenance::generator_version);

    py::dict conversion_constants;
    for (const auto& entry : symmetrix::dispersion::provenance::conversion_constants) {
        py::dict constant;
        constant["value"] = entry.value;
        constant["units"] = std::string(entry.units);
        conversion_constants[py::str(std::string(entry.name))] = std::move(constant);
    }

    py::dict kernel_constants;
    kernel_constants["bohr_to_angstrom"] =
        symmetrix::dispersion::bohr_to_angstrom;

    py::dict result;
    result["schema"] = std::string(symmetrix::dispersion::provenance::schema);
    result["upstream_version"] =
        std::string(symmetrix::dispersion::provenance::upstream_version);
    result["upstream_tag"] =
        std::string(symmetrix::dispersion::provenance::upstream_tag);
    result["upstream_commit"] =
        std::string(symmetrix::dispersion::provenance::upstream_commit);
    result["license"] =
        std::string(symmetrix::dispersion::provenance::license);
    result["attribution"] =
        std::string(symmetrix::dispersion::provenance::attribution);
    result["source_hashes"] = std::move(source_hashes);
    result["generator"] = std::move(generator);
    result["conversion_constants"] = std::move(conversion_constants);
    result["kernel_constants"] = std::move(kernel_constants);
    result["supported_atomic_number"] = supported_atomic_number;
    result["table_shapes"] = std::move(table_shapes);
    result["parameters"] = std::move(scalar_parameters);
    return result;
}

py::dict concurrent_host_blas_stress(
    const int worker_count, const int iterations, const int size)
{
    if (worker_count <= 0 || iterations <= 0 || size <= 0)
        throw std::invalid_argument(
            "worker_count, iterations, and size must be positive");
    const std::size_t matrix_size = static_cast<std::size_t>(size)*size;
    struct WorkerData {
        std::vector<double> a;
        std::vector<double> b;
        std::vector<double> actual;
        std::vector<double> expected;
    };
    std::vector<WorkerData> data(worker_count);
    for (int worker=0; worker<worker_count; ++worker) {
        auto& item = data[worker];
        item.a.resize(matrix_size);
        item.b.resize(matrix_size);
        item.actual.resize(matrix_size);
        item.expected.resize(matrix_size);
        for (std::size_t index=0; index<matrix_size; ++index) {
            item.a[index] = std::sin(
                static_cast<double>((worker+1)*(index+1))*0.013);
            item.b[index] = std::cos(
                static_cast<double>((worker+3)*(index+1))*0.017);
        }
        for (int row=0; row<size; ++row)
            for (int column=0; column<size; ++column) {
                double value = 0.0;
                for (int inner=0; inner<size; ++inner)
                    value += item.a[static_cast<std::size_t>(row)*size+inner]
                        *item.b[static_cast<std::size_t>(inner)*size+column];
                item.expected[static_cast<std::size_t>(row)*size+column] = value;
            }
    }
    std::barrier start(worker_count);
    std::vector<std::thread> threads;
    threads.reserve(worker_count);
    for (int worker=0; worker<worker_count; ++worker)
        threads.emplace_back([&,worker] {
            start.arrive_and_wait();
            auto& item = data[worker];
            for (int iteration=0; iteration<iterations; ++iteration)
                symmetrix_blas_gemm<double>(
                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    size, size, size, 1.0,
                    item.a.data(), size, item.b.data(), size,
                    0.0, item.actual.data(), size);
        });
    for (auto& thread : threads)
        thread.join();
    double max_abs_error = 0.0;
    bool finite = true;
    for (const auto& item : data)
        for (std::size_t index=0; index<matrix_size; ++index) {
            finite = finite && std::isfinite(item.actual[index]);
            max_abs_error = std::max(
                max_abs_error,
                std::abs(item.actual[index]-item.expected[index]));
        }
    py::dict result;
    result["workers"] = worker_count;
    result["iterations"] = iterations;
    result["matrix_size"] = size;
    result["finite"] = finite;
    result["max_abs_error"] = max_abs_error;
    result["blas"] = host_blas_runtime_info_dict();
    return result;
}

bool is_openmp_runtime(const std::string& path)
{
    auto filename = std::filesystem::path(path).filename().string();
    std::transform(filename.begin(), filename.end(), filename.begin(),
        [] (const unsigned char value) { return std::tolower(value); });
    const auto starts_with = [&filename] (const std::string& prefix) {
        return filename.rfind(prefix, 0) == 0;
    };
    return starts_with("libgomp")
        || (starts_with("libomp") && !starts_with("libomptarget"))
        || starts_with("libiomp")
        || starts_with("vcomp");
}



using symmetrix::runtime::OpenMPRuntimeSnapshot;

#if defined(__linux__)
int collect_openmp_library(
    dl_phdr_info* info, std::size_t, void* raw_libraries)
{
    if (info == nullptr || info->dlpi_name == nullptr || info->dlpi_name[0] == '\0')
        return 0;
    const std::string path = canonical_path(info->dlpi_name);
    if (is_openmp_runtime(path))
        static_cast<std::set<std::string>*>(raw_libraries)->insert(path);
    return 0;
}
#endif

OpenMPRuntimeSnapshot openmp_runtime_snapshot()
{
    OpenMPRuntimeSnapshot result;
#if defined(KOKKOS_ENABLE_OPENMP) && (defined(__unix__) || defined(__APPLE__))
    Dl_info symbol_info{};
    if (dladdr(reinterpret_cast<const void*>(&omp_get_max_threads),
            &symbol_info) != 0
        && symbol_info.dli_fname != nullptr)
        result.loaded_runtime_path = canonical_path(symbol_info.dli_fname);
#endif
#if defined(__linux__)
    std::set<std::string> libraries;
    dl_iterate_phdr(collect_openmp_library, &libraries);
    result.loaded_openmp_libraries.assign(libraries.begin(), libraries.end());
#elif defined(KOKKOS_ENABLE_OPENMP)
    if (!result.loaded_runtime_path.empty())
        result.loaded_openmp_libraries.push_back(result.loaded_runtime_path);
#endif
    return result;
}

std::vector<std::string> native_openmp_runtime_issues(
    const OpenMPRuntimeSnapshot& snapshot)
{
    return symmetrix::runtime::openmp_runtime_issues(
        snapshot, symmetrix::build::openmp_enabled,
        canonical_path(symmetrix::build::expected_openmp_runtime_path),
        symmetrix::build::expected_openmp_runtime_sha256);
}

void preflight_openmp_runtime()
{
    const char* raw_policy = std::getenv("SYMMETRIX_OPENMP_RUNTIME_CHECK");
    if (raw_policy == nullptr || raw_policy[0] == '\0')
        return;
    std::string policy(raw_policy);
    std::transform(policy.begin(), policy.end(), policy.begin(),
        [] (const unsigned char value) { return std::tolower(value); });
    if (policy == "0" || policy == "off" || policy == "false")
        return;
    if (policy != "warn" && policy != "strict")
        throw std::invalid_argument(
            "SYMMETRIX_OPENMP_RUNTIME_CHECK must be 'off', 'warn', or 'strict'.");
    const auto issues = native_openmp_runtime_issues(openmp_runtime_snapshot());
    if (issues.empty())
        return;
    std::string message = "Symmetrix OpenMP runtime preflight failed:";
    for (const auto& issue : issues)
        message += "\n- "+issue;
    message += "\nRun 'symmetrix doctor --json' before evaluation.";
    if (policy == "strict")
        throw std::runtime_error(message);
    std::cerr << "WARNING: " << message << std::endl;
}

py::dict openmp_runtime_info_dict()
{
    const auto snapshot = openmp_runtime_snapshot();
    py::dict result;
    result["schema"] = "symmetrix.openmp-runtime-info";
    result["version"] = 1;
    result["enabled"] = symmetrix::build::openmp_enabled;
#if defined(_OPENMP)
    result["compiled_openmp"] = _OPENMP;
#else
    result["compiled_openmp"] = py::none();
#endif
    result["cmake_openmp_version"] = symmetrix::build::openmp_version;
    result["compiler_id"] = symmetrix::build::cxx_compiler_id;
    result["compiler_version"] = symmetrix::build::cxx_compiler_version;
    result["compiler_path"] = symmetrix::build::cxx_compiler_path;
    result["host_arch"] = symmetrix::build::host_arch;
    result["expected_runtime_path"] =
        symmetrix::build::expected_openmp_runtime_path;
    result["expected_runtime_sha256"] =
        symmetrix::build::expected_openmp_runtime_sha256;
    result["loaded_runtime_path"] = snapshot.loaded_runtime_path;
    result["loaded_openmp_libraries"] = snapshot.loaded_openmp_libraries;
    result["kokkos_execution_space"] = Kokkos::DefaultExecutionSpace::name();
    result["kokkos_initialized"] = Kokkos::is_initialized();
#if defined(KOKKOS_ENABLE_OPENMP)
    result["omp_max_threads"] = omp_get_max_threads();
    result["omp_max_active_levels"] = omp_get_max_active_levels();
#else
    result["omp_max_threads"] = py::none();
    result["omp_max_active_levels"] = py::none();
#endif
    if (Kokkos::is_initialized())
        result["kokkos_concurrency"] =
            Kokkos::DefaultExecutionSpace().concurrency();
    else
        result["kokkos_concurrency"] = py::none();
    result["native_preflight_issues"] =
        native_openmp_runtime_issues(snapshot);
    result["worker_sentinel"] = openmp_worker_sentinel_dict();
    result["host_blas"] = host_blas_runtime_info_dict();
    return result;
}

} // namespace

void bind_tools_kokkos(py::module_ &m)
{
    m.def("_init_kokkos", [] {
        preflight_openmp_runtime();
        _init_kokkos();
        warn_non_openmp_openblas();
    }, "Initialize Kokkos after the optional OpenMP runtime preflight.");
    m.def("_finalize_kokkos", &_finalize_kokkos, "TODO");
    m.def("_kokkos_is_initialized", &_kokkos_is_initialized, "TODO");
    m.def("_kokkos_live_object_count", &_kokkos_live_object_count,
        "Return the number of live Symmetrix Kokkos evaluator objects.");
    m.def(
        "_kokkos_default_execution_space",
        &_kokkos_default_execution_space,
        "Return the Kokkos default execution-space name.");
    m.def(
        "_openmp_runtime_info",
        &openmp_runtime_info_dict,
        "Report compiled and actually loaded OpenMP runtime provenance.");
    m.def(
        "_concurrent_host_blas_stress",
        &concurrent_host_blas_stress,
        py::arg("workers") = 8,
        py::arg("iterations") = 100,
        py::arg("size") = 32,
        "Stress concurrent host CBLAS calls using independent buffers.");
    m.def(
        "_execution_device_execution_environment",
        &execution_device_environment_dict,
        "Return normalized host/CUDA/HIP execution metadata.");
    m.def(
        "_dispersion_parameter_summary",
        &dispersion_parameter_summary,
        py::arg("method"), py::arg("damping"), py::arg("functional"),
        "Return private dispersion parameter metadata for qualification tests.");
    m.def(
        "_kokkos_device_sentinel", &kokkos_device_sentinel,
        "Launch and validate a sentinel kernel on the default execution space.");
    m.def(
        "_team_scratch_admission_for_testing",
        [] (const std::size_t value_count, const std::size_t value_size) {
            return admitted_team_scratch_bytes<>(
                "team-scratch-test", value_count, value_size);
        },
        "Exercise the native per-team scratch admission contract.");
    m.def(
        "_normalize_hip_agent_target",
        [] (const std::string& target) {
            const auto normalized = normalize_hip_agent_target(target);
            py::dict result;
            result["raw_agent_target"] = normalized.raw;
            result["architecture"] = normalized.base_isa;
            result["target_features"] = normalized.features;
            return result;
        });
    m.def(
        "_kokkos_spherical_harmonics_reference",
        &kokkos_spherical_harmonics_reference,
        "Run the portable spherical-harmonic kernel for qualification tests.");
    using Plan = symmetrix::execution::CpuDomainPlan;
    using Indices = py::array_t<int, py::array::c_style>;
    const auto read_indices = [](const Indices& a) {
        return std::span<const int>(a.data(), a.size());
    };
    py::class_<Plan>(m, "_CpuDomainPlan")
        .def(py::init([read_indices](int size, Indices owners, Indices offsets,
                                     Indices sources) {
            const auto ids = read_indices(owners);
            const auto csr = read_indices(offsets);
            const auto src = read_indices(sources);
            py::gil_scoped_release release;
            return Plan(size, ids, csr, src);
        }), py::arg("size"), py::arg("owners").noconvert(),
            py::arg("offsets").noconvert(), py::arg("sources").noconvert())
        .def("metadata", [](const Plan& plan, std::size_t rank) {
            const auto& part = plan.rank(rank);
            const auto copy = [](const std::vector<int>& v) {
                return py::array_t<int>(static_cast<py::ssize_t>(v.size()), v.data());
            };
            py::dict data;
            data["local"] = copy(part.local);
            data["incoming"] = copy(part.incoming);
            data["outgoing"] = copy(part.outgoing);
            data["supply"] = copy(part.supply);
            return py::make_tuple(part.owned, part.edges, data);
        })
        .def("write_edges", [read_indices](const Plan& plan, std::size_t rank,
                Indices sources, Indices shifts, Indices receivers,
                Indices local_sources, Indices local_shifts) {
            const auto src = read_indices(sources);
            const auto images = read_indices(shifts);
            const auto writable = [](Indices& a) {
                return std::span<int>(a.mutable_data(), a.size());
            };
            const auto dst = writable(receivers);
            const auto rows = writable(local_sources);
            const auto offsets = writable(local_shifts);
            py::gil_scoped_release release;
            plan.write_edges(rank, src, images, dst, rows, offsets);
        }, py::arg("rank"), py::arg("sources").noconvert(),
           py::arg("shifts").noconvert(), py::arg("receivers").noconvert(),
           py::arg("local_sources").noconvert(), py::arg("local_shifts").noconvert());

    m.def(
        "_kokkos_periodic_neighbor_graph",
        [] (
            py::array_t<double,py::array::c_style|py::array::forcecast> positions,
            py::array_t<double,py::array::c_style|py::array::forcecast> cell,
            py::array_t<double,py::array::c_style|py::array::forcecast> inverse_cell,
            const double cutoff, const bool topology_only) {
            symmetrix::execution::KokkosNeighborGraphOutputFactory allocate;
            if (topology_only) {
                allocate = [](auto& graph) {
                    graph.sources = decltype(graph.sources)(
                        Kokkos::view_alloc(Kokkos::WithoutInitializing,
                            "Distributed neighbor sources"), graph.num_edges);
                    graph.shifts = decltype(graph.shifts)(
                        Kokkos::view_alloc(Kokkos::WithoutInitializing,
                            "Distributed neighbor shifts"), graph.num_edges);
                };
            }
            const std::span<const double> xyz(positions.data(), positions.size());
            const std::span<const double> lattice(cell.data(), cell.size());
            const std::span<const double> inverse(inverse_cell.data(), inverse_cell.size());
            symmetrix::execution::KokkosNeighborGraph graph;
            {
                py::gil_scoped_release release;
                graph = symmetrix::execution::build_periodic_neighbor_graph_kokkos(
                    xyz, lattice, inverse, cutoff, true, allocate);
            }
            const auto host_num_neigh = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), graph.num_neigh);
            const auto host_offsets = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), graph.receiver_offsets);
            const auto host_sources = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), graph.sources);
            const auto host_shifts = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), graph.shifts);
            py::array_t<int> num_neigh(graph.num_nodes);
            py::array_t<int> offsets(graph.num_nodes+1);
            py::array_t<int> sources(graph.num_edges);
            py::array_t<int> shifts(
                std::vector<py::ssize_t>{
                    static_cast<py::ssize_t>(graph.num_edges), 3});
            std::copy(
                host_num_neigh.data(),
                host_num_neigh.data()+graph.num_nodes,
                num_neigh.mutable_data());
            std::copy(
                host_offsets.data(),
                host_offsets.data()+graph.num_nodes+1,
                offsets.mutable_data());
            std::copy(
                host_sources.data(),
                host_sources.data()+graph.num_edges,
                sources.mutable_data());
            const std::size_t coordinate_count =
                std::size_t(3)*graph.num_edges;
            std::copy(
                host_shifts.data(), host_shifts.data()+coordinate_count,
                shifts.mutable_data());
            py::dict result;
            result["num_neigh"] = std::move(num_neigh);
            result["receiver_offsets"] = std::move(offsets);
            result["sources"] = std::move(sources);
            result["shifts"] = std::move(shifts);
            if (!topology_only) {
                const auto host_fractional_xyz = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(), graph.fractional_xyz);
                py::array_t<double> fractional_xyz(
                    std::vector<py::ssize_t>{
                        static_cast<py::ssize_t>(graph.num_edges), 3});
                std::copy(
                    host_fractional_xyz.data(),
                    host_fractional_xyz.data()+coordinate_count,
                    fractional_xyz.mutable_data());
                result["fractional_xyz"] = std::move(fractional_xyz);
            }
            return result;
        },
        py::arg("positions"), py::arg("cell"), py::arg("inverse_cell"),
        py::arg("cutoff"), py::arg("topology_only") = false,
        "Build a fully periodic Kokkos graph, optionally omitting edge geometry.");
}
