// C++ port of the state-free R0 operator generators (M4 Task 5).
//
// Section-by-section mirror of symmetrix/jit_operator_codegen.py:
//   _validate_scalar_source_r0   -> r0_detail::validate_scalar_source
//   jit_r0_device_metadata       -> r0_device_metadata
//   r0_device_artifact_id        -> r0_device_artifact_id
//   _r0_prefix                   -> r0_detail::prefix
//   _r0_kernels                  -> r0_detail::kernels
//   render_jit_r0_device_module  -> render_r0_device_module
// The string literal is codegen::c_string, the include text is
// codegen::rtc_include_text, and the direct-harmonic-gradient helper is the
// shared R1 kernel port (r1_detail::direct_harmonic_gradient_helper, M4
// Task 3) — the same Python helper the R0 renderer calls. The numeric
// extents and identities come from jit_r0_identity.hpp, the header the native
// loader uses, so the rendered identity cannot drift from the loaded one.
//
// Every template below is transcribed verbatim from the Python source; the
// emitted text is byte-identical on identical inputs (pinned by
// test_cpp_jit_operator_r0.py). The kernel bodies are emitted from the Python
// raw string split at the single SYMMETRIX_R0_HARMONIC_COUNT substitution, so
// the only rendered variation is that number.

#include "jit_codegen_core.hpp"
#include "jit_codegen_operator_r0.hpp"
#include "jit_codegen_r1_kernels.hpp"
#include "jit_generation_version.hpp"
#include "jit_r0_identity.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace symmetrix::codegen {
namespace r0_detail {

// Python: the R0 generators' metadata/contract field accessors. They mirror
// the M0 port's helpers; R0 raises its own message prefix so a malformed
// metadata object names its family.
long long int_field(const nlohmann::json& object, const char* key)
{
    const auto found = object.find(key);
    if (found == object.end() || !found->is_number_integer())
        throw std::invalid_argument(
            std::string("R0 codegen requires an integer ") + key);
    return found->get<long long>();
}

std::string text_field(const nlohmann::json& object, const char* key)
{
    const auto found = object.find(key);
    if (found == object.end() || !found->is_string())
        throw std::invalid_argument(
            std::string("R0 codegen requires a string ") + key);
    return found->get<std::string>();
}

std::string number(long long value)
{
    return std::to_string(value);
}

// Python: str.removeprefix("sha256:")[:16].
std::string fingerprint_tail(const std::string& fingerprint)
{
    constexpr std::string_view prefix = "sha256:";
    std::string body = fingerprint;
    if (body.size() >= prefix.size()
        && body.compare(0, prefix.size(), prefix) == 0)
        body = body.substr(prefix.size());
    return body.size() > 16 ? body.substr(0, 16) : body;
}

// Python: the five-key dict equality in _validate_scalar_source_r0, including
// the int/float numeric equivalence dict equality implies (JSON number
// comparison agrees, so 1.0 == 1 here as it does there).
bool term_is_identity(const nlohmann::json& term, long long component)
{
    if (!term.is_object() || term.size() != 5)
        return false;
    for (const char* key : {"row", "lme", "lm1", "lm2", "coefficient"})
        if (!term.contains(key))
            return false;
    return term.at("row") == component && term.at("lme") == component
        && term.at("lm1") == component && term.at("lm2") == 0
        && term.at("coefficient") == 1.0;
}

// jit_operator_codegen._validate_scalar_source_r0 without the
// normalize_standard_r0_contract step (the caller normalizes: contract
// machinery stays Python-side, as in the M0 port). Returns the contract it
// was handed.
const nlohmann::json& validate_scalar_source(const nlohmann::json& contract)
{
    const long long edge_l_max =
        contract.at("edge_harmonics").at("l_max").get<long long>();
    const long long channels = contract.at("channels").get<long long>();
    if (contract.at("source_harmonics").at("l_max").get<long long>() != 0)
        throw std::invalid_argument(
            "R0 device modules require scalar source harmonics");
    nlohmann::json expected_paths = nlohmann::json::array();
    nlohmann::json expected_groups = nlohmann::json::array();
    for (long long l_value = 0; l_value <= edge_l_max; ++l_value) {
        expected_paths.push_back(
            {{"index", l_value},
             {"output_l", l_value},
             {"edge_l", l_value},
             {"source_l", 0},
             {"connection_mode", "uvu"},
             {"has_weight", true},
             {"path_shape", nlohmann::json::array({channels, 1})}});
        expected_groups.push_back(
            {{"l", l_value},
             {"components", 2 * l_value + 1},
             {"path_indices", nlohmann::json::array({l_value})}});
    }
    if (contract.at("paths") != expected_paths)
        throw std::invalid_argument(
            "R0 device modules require one scalar-source uvu path per angular "
            "order");
    if (contract.at("groups") != expected_groups)
        throw std::invalid_argument(
            "R0 device module output groups are not dense by angular order");
    const long long harmonic_count = (edge_l_max + 1) * (edge_l_max + 1);
    const auto& terms = contract.at("sparse_coupling").at("terms");
    bool identity = terms.size() == static_cast<std::size_t>(harmonic_count);
    for (long long component = 0; identity && component < harmonic_count;
         ++component)
        identity = term_is_identity(terms.at(component), component);
    if (!identity)
        throw std::invalid_argument(
            "R0 device module sparse coupling is not scalar identity");
    return contract;
}

std::string prefix(
    const nlohmann::json& metadata, const std::string& abi_include)
{
    const std::string scalar =
        text_field(metadata, "precision") == "float32" ? "float" : "double";
    const bool coordinates_are_unit =
        text_field(metadata, "geometry_mode") == "compact-unit-f32";
    const bool density_scaling =
        text_field(metadata, "density_mode") == "inverse-density";
    std::string out;
    out += "// Generated Symmetrix state-free R0 operator module.\n";
    out += abi_include;
    out += "\n";
    out += "using Spline = SymmetrixJitR0SplineV1;\n";
    out += "using R0Args = SymmetrixJitR0ArgsV1;\n";
    out += "using R0PreparedArgs = SymmetrixJitR0PreparedArgsV2;\n";
    out += "using Scalar = ";
    out += scalar;
    out += ";\n";
    out += "constexpr int channel_count = ";
    out += number(int_field(metadata, "channels"));
    out += ";\n";
    out += "constexpr int edge_l_max = ";
    out += number(int_field(metadata, "edge_l_max"));
    out += ";\n";
    out += "constexpr int harmonic_count = ";
    out += number(int_field(metadata, "harmonic_count"));
    out += ";\n";
    out += "constexpr int channel_tile = ";
    out += number(int_field(metadata, "channel_tile"));
    out += ";\n";
    out += "constexpr bool compact_geometry = ";
    out += (coordinates_are_unit ? "true" : "false");
    out += ";\n";
    out += "constexpr bool density_scaling = ";
    out += (density_scaling ? "true" : "false");
    out += ";\n";
    out += "extern \"C\" __device__ __constant__ unsigned int symmetrix_operator_abi_version_v1 = ";
    out += number(int_field(metadata, "abi_version"));
    out += "u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int symmetrix_operator_kind_v1 = 2u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int symmetrix_operator_scalar_kind_v1 = ";
    out += number(int_field(metadata, "scalar_kind"));
    out += "u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int symmetrix_operator_scalar_size_v1 = ";
    out += number(int_field(metadata, "scalar_size"));
    out += "u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int symmetrix_operator_capabilities_v1 = ";
    out += number(int_field(metadata, "capabilities"));
    out += "u;\n";
    out += "extern \"C\" __device__ __constant__ int symmetrix_operator_input_components_v1 = ";
    out += number(int_field(metadata, "input_components"));
    out += ";\n";
    out += "extern \"C\" __device__ __constant__ int symmetrix_operator_output_components_v1 = ";
    out += number(int_field(metadata, "output_components"));
    out += ";\n";
    out += "extern \"C\" __device__ __constant__ int symmetrix_operator_correlation_v1 = 1;\n";
    out += "extern \"C\" __device__ __constant__ int symmetrix_operator_term_count_v1 = ";
    out += number(int_field(metadata, "term_count"));
    out += ";\n";
    out += "extern \"C\" __device__ __constant__ int symmetrix_operator_threads_v1 = ";
    out += number(int_field(metadata, "threads_per_block"));
    out += ";\n";
    out += "extern \"C\" __device__ __constant__ char symmetrix_operator_artifact_id_v1[] = ";
    out += c_string(text_field(metadata, "artifact_id"));
    out += ";\n";
    out += "extern \"C\" __device__ __constant__ char symmetrix_operator_structure_fingerprint_v1[] = ";
    out += c_string(text_field(metadata, "structure_fingerprint"));
    out += ";\n";
    out += "extern \"C\" __device__ __constant__ char symmetrix_operator_target_v1[] = ";
    out += c_string(text_field(metadata, "target"));
    out += ";\n";
    out += "\n";
    out += "__device__ __forceinline__ Scalar radial_spline(\n";
    out += "    const Spline spline, int edge_type, int function, double radius,\n";
    out += "    Scalar* derivative) {\n";
    out += "    const Scalar* coefficients = static_cast<const Scalar*>(spline.coefficients);\n";
    out += "    int interval = static_cast<int>(floor((radius-spline.x0)/spline.h));\n";
    out += "    Scalar x = static_cast<Scalar>(radius-spline.x0-spline.h*interval);\n";
    out += "    if (interval < 0) { interval = 0; x = Scalar(0); }\n";
    out += "    else if (interval >= static_cast<int>(spline.intervals)) {\n";
    out += "        interval = static_cast<int>(spline.intervals)-1;\n";
    out += "        x = static_cast<Scalar>(spline.h);\n";
    out += "    }\n";
    out += "    const std::size_t base =\n";
    out += "        ((static_cast<std::size_t>(edge_type)*spline.intervals+interval)*4)\n";
    out += "        *spline.functions+function;\n";
    out += "    const Scalar c0 = coefficients[base];\n";
    out += "    const Scalar c1 = coefficients[base+spline.functions];\n";
    out += "    const Scalar c2 = coefficients[base+2*spline.functions];\n";
    out += "    const Scalar c3 = coefficients[base+3*spline.functions];\n";
    out += "    *derivative = c1+Scalar(2)*c2*x+Scalar(3)*c3*x*x;\n";
    out += "    return c0+c1*x+c2*x*x+c3*x*x*x;\n";
    out += "}\n";
    out += "\n";
    out += "__device__ __forceinline__ bool edge_is_active(\n";
    out += "    double cutoff, double radius) {\n";
    out += "    return radius < cutoff;\n";
    out += "}\n";
    out += "\n";
    out += "__device__ __forceinline__ double density_spline(\n";
    out += "    const Spline spline, int edge_type, double radius, double* derivative) {\n";
    out += "    const double* coefficients = static_cast<const double*>(spline.coefficients);\n";
    out += "    int interval = static_cast<int>(floor((radius-spline.x0)/spline.h));\n";
    out += "    double x = radius-spline.x0-spline.h*interval;\n";
    out += "    if (interval < 0) { interval = 0; x = 0.0; }\n";
    out += "    else if (interval >= static_cast<int>(spline.intervals)) {\n";
    out += "        interval = static_cast<int>(spline.intervals)-1;\n";
    out += "        x = spline.h;\n";
    out += "    }\n";
    out += "    const std::size_t base =\n";
    out += "        ((static_cast<std::size_t>(edge_type)*spline.intervals+interval)*4)\n";
    out += "        *spline.functions;\n";
    out += "    const double c0 = coefficients[base];\n";
    out += "    const double c1 = coefficients[base+spline.functions];\n";
    out += "    const double c2 = coefficients[base+2*spline.functions];\n";
    out += "    const double c3 = coefficients[base+3*spline.functions];\n";
    out += "    *derivative = c1+2.0*c2*x+3.0*c3*x*x;\n";
    out += "    return c0+c1*x+c2*x*x+c3*x*x*x;\n";
    out += "}\n";
    out += "\n";
    out += "template <class Args>\n";
    out += "__device__ __forceinline__ double direction(\n";
    out += "    const Args args, long long edge, int axis) {\n";
    out += "    if constexpr (compact_geometry)\n";
    out += "        return static_cast<double>(\n";
    out += "            static_cast<const float*>(args.coordinates)[3*edge+axis]);\n";
    out += "    return static_cast<const double*>(args.coordinates)[3*edge+axis]\n";
    out += "        /args.radius[edge];\n";
    out += "}\n";
    return out;
}

std::string kernels(long long harmonic_count)
{
    std::string out;
    out += R"R0KM(
extern "C" __global__ __launch_bounds__(256)
void symmetrix_r0_density_prepare_v1(R0Args args) {
    const long long stride = static_cast<long long>(blockDim.x)*gridDim.x;
    for (long long node = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
         node < args.num_nodes; node += stride) {
        const int receiver_type = args.type_to_active[args.node_types[node]];
        const int begin = args.first_neigh[node];
        double density = 0.0;
        for (int local=0; local<args.num_neigh[node]; ++local) {
            const int edge = begin+local;
            if (!edge_is_active(args.cutoff, args.radius[edge])) continue;
            const int neighbor_type = args.type_to_active[args.neigh_types[edge]];
            const int lo = receiver_type <= neighbor_type
                ? receiver_type : neighbor_type;
            const int hi = receiver_type <= neighbor_type
                ? neighbor_type : receiver_type;
            const int edge_type =
                lo*(2*args.active_type_count-lo-1)/2+hi;
            double unused;
            density += density_spline(
                args.density, edge_type, args.radius[edge], &unused);
        }
        args.density_state[node] = 1.0/(1.0+density);
    }
}

extern "C" __global__ __launch_bounds__(256)
void symmetrix_r0_forward_v1(R0Args args) {
    const Scalar* harmonics = static_cast<const Scalar*>(args.harmonics);
    Scalar* output = static_cast<Scalar*>(args.output);
    const long long owners = args.num_nodes*harmonic_count*channel_count;
    const long long stride = static_cast<long long>(blockDim.x)*gridDim.x;
    for (long long owner = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
         owner < owners; owner += stride) {
        const int channel = static_cast<int>(owner%channel_count);
        const long long node_lm = owner/channel_count;
        const int lm = static_cast<int>(node_lm%harmonic_count);
        const long long node = node_lm/harmonic_count;
        int l = 0;
        while ((l+1)*(l+1) <= lm) ++l;
        const int receiver_type = args.type_to_active[args.node_types[node]];
        const int begin = args.first_neigh[node];
        Scalar sum = Scalar(0);
        for (int local=0; local<args.num_neigh[node]; ++local) {
            const int edge = begin+local;
            if (!edge_is_active(args.cutoff, args.radius[edge])) continue;
            const int neighbor_type = args.type_to_active[args.neigh_types[edge]];
            const int edge_type = receiver_type*args.active_type_count+neighbor_type;
            Scalar unused;
            const Scalar radial = radial_spline(
                args.radial, edge_type, l*channel_count+channel,
                args.radius[edge], &unused);
            sum += radial*harmonics[static_cast<long long>(edge)*harmonic_count+lm];
        }
        if (density_scaling && args.apply_density_scale)
            sum *= static_cast<Scalar>(args.density_state[node]);
        output[owner] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256)
void symmetrix_r0_reverse_prepare_v1(R0Args args) {
    Scalar* output = static_cast<Scalar*>(args.output);
    Scalar* output_adjoint = static_cast<Scalar*>(args.output_adjoint);
    const long long values = static_cast<long long>(harmonic_count)*channel_count;
    const long long stride = static_cast<long long>(blockDim.x)*gridDim.x;
    for (long long node = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
         node < args.num_nodes; node += stride) {
        double dot = args.use_precomputed_scale_adjoint
            ? args.precomputed_scale_adjoint[node] : 0.0;
        const long long base = node*values;
        if (!args.use_precomputed_scale_adjoint)
            for (long long value=0; value<values; ++value)
                dot += static_cast<double>(output[base+value])
                    *static_cast<double>(output_adjoint[base+value]);
        const double inverse = args.density_state[node];
        for (long long value=0; value<values; ++value)
            output_adjoint[base+value] *= static_cast<Scalar>(inverse);
        args.density_state[node] = dot*inverse;
    }
}

extern "C" __global__ __launch_bounds__(256)
void symmetrix_r0_coordinate_reverse_v1(R0Args args) {
    const Scalar* harmonics = static_cast<const Scalar*>(args.harmonics);
    const Scalar* gradients =
        static_cast<const Scalar*>(args.harmonic_gradients);
    const Scalar* output_adjoint =
        static_cast<const Scalar*>(args.output_adjoint);
    const long long stride = static_cast<long long>(blockDim.x)*gridDim.x;
    for (long long edge = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
         edge < args.num_edges; edge += stride) {
        if (!edge_is_active(args.cutoff, args.radius[edge])) continue;
        const long long node =
            static_cast<long long>(args.edge_receivers[edge])-args.receiver_base;
        const int receiver_type = args.type_to_active[args.node_types[node]];
        const int neighbor_type = args.type_to_active[args.neigh_types[edge]];
        const int edge_type = receiver_type*args.active_type_count+neighbor_type;
        const long long coordinate_offset = 3*edge;
        const Scalar* edge_gradients = gradients;
        Scalar direct_gradients[3*)R0KM";
    out += number(harmonic_count);
    out += R"R0KM(];
        if (edge_gradients == nullptr) {
            direct_harmonic_gradients(
                args.coordinates,
                compact_geometry ? sizeof(float) : sizeof(double),
                compact_geometry, coordinate_offset,
                args.radius[edge], direct_gradients);
            edge_gradients = direct_gradients;
        } else {
            edge_gradients += coordinate_offset*harmonic_count;
        }
        double force[3] = {0.0, 0.0, 0.0};
        for (int l=0; l<=edge_l_max; ++l) {
            const int lm_begin = l*l;
            const int lm_end = (l+1)*(l+1);
            for (int channel_begin=0; channel_begin<channel_count;
                 channel_begin+=channel_tile) {
              for (int channel=channel_begin;
                   channel<channel_begin+channel_tile; ++channel) {
                Scalar radial_derivative;
                const Scalar radial = radial_spline(
                    args.radial, edge_type, l*channel_count+channel,
                    args.radius[edge], &radial_derivative);
                for (int lm=lm_begin; lm<lm_end; ++lm) {
                    const Scalar adjoint = output_adjoint[
                        (node*harmonic_count+lm)*channel_count+channel];
                    const double radial_scale = static_cast<double>(
                        adjoint*radial_derivative
                        *harmonics[edge*harmonic_count+lm]);
                    const double angular_scale =
                        static_cast<double>(adjoint*radial);
                    for (int axis=0; axis<3; ++axis)
                        force[axis] += radial_scale*direction(args,edge,axis)
                            +angular_scale*static_cast<double>(
                                edge_gradients[axis*harmonic_count+lm]);
                }
              }
            }
        }
        for (int axis=0; axis<3; ++axis)
            args.directed_forces[3*edge+axis] -= force[axis];
        if (density_scaling && args.apply_density_scale) {
            const int lo = receiver_type <= neighbor_type
                ? receiver_type : neighbor_type;
            const int hi = receiver_type <= neighbor_type
                ? neighbor_type : receiver_type;
            const int density_type =
                lo*(2*args.active_type_count-lo-1)/2+hi;
            double density_derivative;
            (void)density_spline(
                args.density, density_type, args.radius[edge],
                &density_derivative);
            const double contribution =
                args.density_state[node]*density_derivative;
            for (int axis=0; axis<3; ++axis)
                args.directed_forces[3*edge+axis] +=
                    contribution*direction(args,edge,axis);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void symmetrix_r0_forward_prepared_v2(R0PreparedArgs args) {
    const Scalar* harmonics = static_cast<const Scalar*>(args.harmonics);
    Scalar* output = static_cast<Scalar*>(args.output);
    __shared__ Scalar accum[harmonic_count*channel_count];
    __shared__ Scalar staged_harmonics[32*harmonic_count];
    __shared__ Scalar staged_x[32];
    __shared__ int staged_intervals[32];
    __shared__ unsigned char staged_active[32];
    const long long receiver_count = args.num_nodes;
    for (long long node=static_cast<long long>(blockIdx.x);
         node<receiver_count; node+=gridDim.x) {
        for (int flat=threadIdx.x; flat<harmonic_count*channel_count;
             flat+=blockDim.x)
            accum[flat] = Scalar(0);
        __syncthreads();
        const long long receiver = node+args.receiver_base;
        const long long segment_base = receiver*(args.active_type_count+1);
        for (int neighbor_type=0;
             neighbor_type<args.active_type_count; ++neighbor_type) {
            const int segment_begin = args.receiver_type_offsets[
                segment_base+neighbor_type];
            const int segment_end = args.receiver_type_offsets[
                segment_base+neighbor_type+1];
            for (int tile_begin=segment_begin;
                 tile_begin<segment_end; tile_begin+=32) {
                const int tile_edges = min(32, segment_end-tile_begin);
                for (int flat=threadIdx.x; flat<32*harmonic_count;
                     flat+=blockDim.x) {
                    const int staged_edge = flat/harmonic_count;
                    const int lm = flat%harmonic_count;
                    if (staged_edge < tile_edges) {
                        const int edge = args.ordered_edges[
                            tile_begin+staged_edge];
                        staged_harmonics[staged_edge*harmonic_count+lm] =
                            harmonics[static_cast<long long>(edge)
                                *harmonic_count+lm];
                    }
                }
                for (int staged_edge=threadIdx.x; staged_edge<32;
                     staged_edge+=blockDim.x) {
                    if (staged_edge < tile_edges) {
                        const int edge = args.ordered_edges[
                            tile_begin+staged_edge];
                        staged_active[staged_edge] = edge_is_active(
                            args.cutoff, args.radius[edge]);
                        int interval = static_cast<int>(floor(
                            (args.radius[edge]-args.radial.x0)
                                /args.radial.h));
                        Scalar x = static_cast<Scalar>(
                            args.radius[edge]-args.radial.x0
                                -args.radial.h*interval);
                        if (interval < 0) {
                            interval = 0;
                            x = Scalar(0);
                        } else if (interval >= static_cast<int>(
                                args.radial.intervals)) {
                            interval = static_cast<int>(args.radial.intervals)-1;
                            x = static_cast<Scalar>(args.radial.h);
                        }
                        staged_intervals[staged_edge] = interval;
                        staged_x[staged_edge] = x;
                    } else {
                        staged_active[staged_edge] = 0;
                    }
                }
                __syncthreads();
                for (int flat=threadIdx.x;
                     flat<harmonic_count*channel_count; flat+=blockDim.x) {
                    const int lm = flat/channel_count;
                    const int channel = flat%channel_count;
                    int l = 0;
                    while ((l+1)*(l+1) <= lm) ++l;
                    Scalar sum = Scalar(0);
                    for (int staged_edge=0; staged_edge<tile_edges;
                         ++staged_edge) {
                        if (!staged_active[staged_edge]) continue;
                        const int edge = args.ordered_edges[
                            tile_begin+staged_edge];
                        Scalar unused;
                        const Scalar radial = radial_spline(
                            args.radial, args.ordered_pair_ids[edge],
                            l*channel_count+channel,
                            args.radius[edge], &unused);
                        sum += radial*staged_harmonics[
                            staged_edge*harmonic_count+lm];
                    }
                    accum[flat] += sum;
                }
                __syncthreads();
            }
        }
        for (int flat=threadIdx.x; flat<harmonic_count*channel_count;
             flat+=blockDim.x) {
            const Scalar scale = density_scaling && args.apply_density_scale
                ? static_cast<Scalar>(args.density_state[node]) : Scalar(1);
            output[(node*harmonic_count*channel_count)+flat] =
                accum[flat]*scale;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256)
void symmetrix_r0_coordinate_reverse_prepared_v2(R0PreparedArgs args) {
    const Scalar* harmonics = static_cast<const Scalar*>(args.harmonics);
    const Scalar* gradients = static_cast<const Scalar*>(args.harmonic_gradients);
    const Scalar* output_adjoint =
        static_cast<const Scalar*>(args.output_adjoint);
    __shared__ Scalar staged_harmonics[32*harmonic_count];
    __shared__ Scalar staged_x[32];
    __shared__ int staged_intervals[32];
    __shared__ unsigned char staged_active[32];
    __shared__ Scalar staged_gradients[32*3*harmonic_count];
    __shared__ Scalar staged_direction[32*3];
    const long long segment_count =
        args.num_nodes*static_cast<long long>(args.active_type_count);
    for (long long segment=static_cast<long long>(blockIdx.x);
         segment<segment_count; segment+=gridDim.x) {
        const long long node = segment/args.active_type_count;
        const int neighbor_type = static_cast<int>(
            segment%args.active_type_count);
        const long long segment_base =
            node*(args.active_type_count+1);
        const int segment_begin = args.receiver_type_offsets[
            segment_base+neighbor_type];
        const int segment_end = args.receiver_type_offsets[
            segment_base+neighbor_type+1];
        Scalar adjoint[harmonic_count];
        const int channel = threadIdx.x;
        if (channel < channel_count)
            for (int lm=0; lm<harmonic_count; ++lm)
                adjoint[lm] = output_adjoint[
                    (node*harmonic_count+lm)*channel_count+channel];
        const int edge_type = segment_begin == segment_end ? 0
            : args.ordered_pair_ids[args.ordered_edges[segment_begin]];
        for (int tile_begin=segment_begin;
             tile_begin<segment_end; tile_begin+=32) {
            const int tile_edges = min(32, segment_end-tile_begin);
            if (threadIdx.x < 32) {
                const int staged_edge = threadIdx.x;
                if (staged_edge < tile_edges) {
                    const long long edge = args.ordered_edges[
                        tile_begin+staged_edge];
                    staged_active[staged_edge] = edge_is_active(
                        args.cutoff, args.radius[edge]);
                    int interval = static_cast<int>(floor(
                        (args.radius[edge]-args.radial.x0)/args.radial.h));
                    Scalar x = static_cast<Scalar>(
                        args.radius[edge]-args.radial.x0
                        -args.radial.h*interval);
                    if (interval < 0) {
                        interval = 0;
                        x = Scalar(0);
                    } else if (interval >= static_cast<int>(args.radial.intervals)) {
                        interval = static_cast<int>(args.radial.intervals)-1;
                        x = static_cast<Scalar>(args.radial.h);
                    }
                    staged_intervals[staged_edge] = interval;
                    staged_x[staged_edge] = x;
                    const double x_over_r = direction(args, edge, 0);
                    const double y_over_r = direction(args, edge, 1);
                    const double z_over_r = direction(args, edge, 2);
                    staged_direction[3*staged_edge] =
                        static_cast<Scalar>(x_over_r);
                    staged_direction[3*staged_edge+1] =
                        static_cast<Scalar>(y_over_r);
                    staged_direction[3*staged_edge+2] =
                        static_cast<Scalar>(z_over_r);
                    Scalar direct_gradients[3*)R0KM";
    out += number(harmonic_count);
    out += R"R0KM(];
                    if (gradients == nullptr) {
                        direct_harmonic_gradients(
                            args.coordinates,
                            compact_geometry ? sizeof(float) : sizeof(double),
                            compact_geometry, 3*edge,
                            args.radius[edge], direct_gradients);
                        for (int flat=0; flat<3*harmonic_count; ++flat)
                            staged_gradients[
                                staged_edge*3*harmonic_count+flat] =
                                direct_gradients[flat];
                    } else {
                        for (int flat=0; flat<3*harmonic_count; ++flat)
                            staged_gradients[
                                staged_edge*3*harmonic_count+flat] =
                                gradients[3*edge*harmonic_count+flat];
                    }
                } else {
                    staged_active[staged_edge] = 0;
                }
            }
            for (int flat=threadIdx.x; flat<32*harmonic_count;
                 flat+=blockDim.x) {
                const int staged_edge = flat/harmonic_count;
                const int lm = flat%harmonic_count;
                if (staged_edge < tile_edges) {
                    const long long edge = args.ordered_edges[
                        tile_begin+staged_edge];
                    staged_harmonics[staged_edge*harmonic_count+lm] =
                        harmonics[edge*harmonic_count+lm];
                }
            }
            __syncthreads();
            if (channel < channel_count) {
                for (int staged_edge=0;
                     staged_edge<tile_edges; ++staged_edge) {
                    if (!staged_active[staged_edge]) continue;
                    const long long edge = args.ordered_edges[
                        tile_begin+staged_edge];
                    const Scalar x = staged_x[staged_edge];
                    const Scalar xx = x*x;
                    const Scalar xxx = xx*x;
                    const int interval = staged_intervals[staged_edge];
                    const Scalar x_over_r = staged_direction[3*staged_edge];
                    const Scalar y_over_r = staged_direction[3*staged_edge+1];
                    const Scalar z_over_r = staged_direction[3*staged_edge+2];
                    double force_x = 0.0;
                    double force_y = 0.0;
                    double force_z = 0.0;
                    for (int l=0; l<=edge_l_max; ++l) {
                        const int lm_begin = l*l;
                        const int lm_end = (l+1)*(l+1);
                        const int function = l*channel_count+channel;
                        const Scalar* radial_coefficients =
                            static_cast<const Scalar*>(
                                args.radial.coefficients);
                        const long long coefficient_base =
                            ((static_cast<long long>(edge_type)
                                *args.radial.intervals+interval)*4)
                            *args.radial.functions+function;
                        const Scalar c0 = radial_coefficients[
                            coefficient_base];
                        const Scalar c1 = radial_coefficients[
                            coefficient_base+args.radial.functions];
                        const Scalar c2 = radial_coefficients[
                            coefficient_base+2*args.radial.functions];
                        const Scalar c3 = radial_coefficients[
                            coefficient_base+3*args.radial.functions];
                        const Scalar radial = c0+c1*x+c2*xx+c3*xxx;
                        const Scalar radial_derivative = c1
                            +Scalar(2)*c2*x+Scalar(3)*c3*xx;
                        for (int lm=lm_begin; lm<lm_end; ++lm) {
                            const Scalar value = radial;
                            const Scalar adj = adjoint[lm];
                            const double radial_scale = static_cast<double>(
                                adj*radial_derivative
                                *staged_harmonics[
                                    staged_edge*harmonic_count+lm]);
                            const double angular_scale = static_cast<double>(
                                adj*value);
                            const Scalar* edge_gradients = staged_gradients
                                +staged_edge*3*harmonic_count;
                            force_x += radial_scale*static_cast<double>(x_over_r)
                                +angular_scale*static_cast<double>(edge_gradients[lm]);
                            force_y += radial_scale*static_cast<double>(y_over_r)
                                +angular_scale*static_cast<double>(
                                    edge_gradients[harmonic_count+lm]);
                            force_z += radial_scale*static_cast<double>(z_over_r)
                                +angular_scale*static_cast<double>(
                                    edge_gradients[2*harmonic_count+lm]);
                        }
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    const unsigned long long mask = 0xffffffffffffffffull;
#else
                    const unsigned mask = 0xffffffffu;
#endif
                    for (int offset=16; offset>0; offset/=2) {
                        force_x += __shfl_down_sync(mask, force_x, offset, 32);
                        force_y += __shfl_down_sync(mask, force_y, offset, 32);
                        force_z += __shfl_down_sync(mask, force_z, offset, 32);
                    }
                    if (channel%32 == 0) {
                        atomicAdd(args.directed_forces+3*edge, -force_x);
                        atomicAdd(args.directed_forces+3*edge+1, -force_y);
                        atomicAdd(args.directed_forces+3*edge+2, -force_z);
                    }
                    if (channel == 0 && density_scaling
                            && args.apply_density_scale) {
                        const int receiver_type = args.type_to_active[
                            args.node_types[node]];
                        const int lo = receiver_type <= neighbor_type
                            ? receiver_type : neighbor_type;
                        const int hi = receiver_type <= neighbor_type
                            ? neighbor_type : receiver_type;
                        const int density_type =
                            lo*(2*args.active_type_count-lo-1)/2+hi;
                        double density_derivative;
                        (void)density_spline(
                            args.density, density_type, args.radius[edge],
                            &density_derivative);
                        const double contribution =
                            args.density_state[node]*density_derivative;
                        atomicAdd(args.directed_forces+3*edge,
                            contribution*static_cast<double>(x_over_r));
                        atomicAdd(args.directed_forces+3*edge+1,
                            contribution*static_cast<double>(y_over_r));
                        atomicAdd(args.directed_forces+3*edge+2,
                            contribution*static_cast<double>(z_over_r));
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
    }
}
)R0KM";
    return out;
}

} // namespace r0_detail

nlohmann::json r0_device_metadata(
    const nlohmann::json& normalized_contract, const R0OperatorOptions& options)
{
    using namespace symmetrix::execution;
    const nlohmann::json& normalized =
        r0_detail::validate_scalar_source(normalized_contract);
    const long long channels = normalized.at("channels").get<long long>();
    if (channels != jit_r0_omat0_channels)
        throw std::invalid_argument(
            "OMAT-0 R0 JIT requires exactly "
            + r0_detail::number(jit_r0_omat0_channels) + " channels");
    const long long edge_l_max =
        normalized.at("edge_harmonics").at("l_max").get<long long>();
    if (edge_l_max != jit_r0_omat0_edge_l_max)
        throw std::invalid_argument(
            "OMAT-0 R0 JIT requires edge l_max="
            + r0_detail::number(jit_r0_omat0_edge_l_max));
    if (options.precision != "float32" && options.precision != "float64")
        throw std::invalid_argument(
            "R0 device precision must be 'float32' or 'float64'");
    if (options.target.empty())
        throw std::invalid_argument("R0 device target must not be empty");
    if (options.geometry_mode != "raw-f64"
        && options.geometry_mode != "compact-unit-f32")
        throw std::invalid_argument(
            "R0 geometry mode must be one of ('raw-f64', "
            "'compact-unit-f32')");
    if (options.density_mode != "unscaled"
        && options.density_mode != "inverse-density")
        throw std::invalid_argument(
            "R0 density mode must be one of ('unscaled', "
            "'inverse-density')");
    if (options.prepared_schedule != jit_r0_legacy_schedule_identity
        && options.prepared_schedule != jit_r0_prepared_schedule_identity)
        throw std::invalid_argument(
            "R0 prepared schedule must be one of "
            "('receiver-csr-ordered-pair-v1', "
            "'receiver-csr-ordered-pair-v2')");
    if (options.channel_tile != jit_r0_omat0_channel_tile)
        throw std::invalid_argument(
            "OMAT-0 R0 JIT requires channel_tile="
            + r0_detail::number(jit_r0_omat0_channel_tile));

    const long long harmonic_count = (edge_l_max + 1) * (edge_l_max + 1);
    const bool float32 = options.precision == "float32";
    const std::string structure =
        normalized.at("structure_fingerprint").get<std::string>();
    return {
        {"schema", "symmetrix.jit.operator-module/1"},
        {"operator", "R0"},
        {"abi_version", 5},
        {"artifact_id",
         options.artifact_id.empty()
             ? r0_device_artifact_id(structure, options)
             : options.artifact_id},
        {"structure_fingerprint", structure},
        {"precision", options.precision},
        {"scalar_kind", float32 ? 1 : 2},
        {"scalar_size", float32 ? 4 : 8},
        {"target", options.target},
        {"channels", channels},
        {"edge_l_max", edge_l_max},
        {"harmonic_count", harmonic_count},
        {"channel_tile", options.channel_tile},
        {"geometry_mode", options.geometry_mode},
        {"density_mode", options.density_mode},
        {"prepared_schedule", options.prepared_schedule},
        {"static_path_identity", std::string(jit_r0_path_identity)},
        {"path_identity", normalized.at("paths")},
        {"group_identity", normalized.at("groups")},
        {"contraction_identity", normalized.at("sparse_coupling")},
        {"input_components", harmonic_count},
        {"output_components", harmonic_count},
        {"correlation", 1},
        {"term_count",
         static_cast<long long>(
             normalized.at("sparse_coupling").at("terms").size())},
        {"threads_per_block", 256},
        {"capabilities",
         options.prepared_schedule == jit_r0_prepared_schedule_identity
             ? r0_capabilities_v2
             : r0_capabilities_v1},
        {"contract", normalized},
    };
}

std::string r0_device_artifact_id(
    const std::string& structure_fingerprint, const R0OperatorOptions& options)
{
    using namespace symmetrix::execution;
    if (options.channel_tile != jit_r0_omat0_channel_tile)
        throw std::invalid_argument(
            "OMAT-0 R0 JIT requires channel_tile="
            + r0_detail::number(jit_r0_omat0_channel_tile));
    if (options.prepared_schedule != jit_r0_legacy_schedule_identity
        && options.prepared_schedule != jit_r0_prepared_schedule_identity)
        throw std::invalid_argument(
            "R0 prepared schedule must be one of "
            "('receiver-csr-ordered-pair-v1', "
            "'receiver-csr-ordered-pair-v2')");
    const std::string suffix = options.precision == "float32" ? "f32" : "f64";
    return "jit-r0-gen" + std::to_string(jit_generation_version) + "-" + suffix
        + "-" + r0_detail::fingerprint_tail(structure_fingerprint) + "-c"
        + r0_detail::number(jit_r0_omat0_channels) + "-l"
        + r0_detail::number(jit_r0_omat0_edge_l_max) + "-h"
        + r0_detail::number(jit_r0_omat0_harmonic_count) + "-ct"
        + r0_detail::number(jit_r0_omat0_channel_tile) + "-"
        + std::string(jit_r0_path_identity) + "-" + options.geometry_mode + "-"
        + options.density_mode + "-" + options.prepared_schedule + "-"
        + options.target;
}

R0Artifact render_r0_device_module(
    const nlohmann::json& normalized_contract, const R0OperatorOptions& options,
    const std::string& abi_header)
{
    nlohmann::json metadata = r0_device_metadata(normalized_contract, options);
    const long long harmonic_count =
        r0_detail::int_field(metadata, "input_components");
    std::string source =
        r0_detail::prefix(metadata, rtc_include_text(abi_header));
    source += r1_detail::direct_harmonic_gradient_helper(
        "__device__ __forceinline__", harmonic_count, "int");
    source += "\n\n";
    source += r0_detail::kernels(harmonic_count);
    return R0Artifact{std::move(source), std::move(metadata)};
}

} // namespace symmetrix::codegen
