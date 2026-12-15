// C++ port of the state-free M0 operator generators (M4 Task 4).
//
// Section-by-section mirror of symmetrix/jit_operator_codegen.py:
//   jit_m0_device_metadata      -> m0_device_metadata
//   _m0_prefix                  -> m0_detail::device_prefix
//   _render_m0_chunked          -> m0_detail::render_chunked
//   _render_m0_table            -> m0_detail::render_table
//   _m0_kernels                 -> m0_detail::kernels
//   render_jit_m0_device_module -> render_m0_device_module
//   jit_m0_host_metadata        -> m0_host_metadata
//   render_jit_m0_host_plugin   -> render_m0_host_plugin
// _m0_terms (the shared term list) lives in jit_codegen_core.cpp (M4 Task 1)
// and is consumed here; _string_literal is jit_codegen_core.c_string.
//
// Every template below is transcribed verbatim from the Python source; the
// emitted text is byte-identical on identical inputs (pinned by
// test_cpp_jit_operator_m0.py). The identity construction mirrors the native
// loader in mace_kokkos_runtime.cpp so the same artifact resolves on both
// sides.

#include "jit_codegen_core.hpp"
#include "jit_codegen_operator_m0.hpp"
#include "jit_generation_version.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace symmetrix::codegen {
namespace m0_detail {

long long int_field(const nlohmann::json& object, const char* key)
{
    const auto found = object.find(key);
    if (found == object.end() || !found->is_number_integer())
        throw std::invalid_argument(
            std::string("M0 codegen requires an integer ") + key);
    return found->get<long long>();
}

std::string text_field(const nlohmann::json& object, const char* key)
{
    const auto found = object.find(key);
    if (found == object.end() || !found->is_string())
        throw std::invalid_argument(
            std::string("M0 codegen requires a string ") + key);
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

struct M0Term {
    long long output;
    std::vector<long long> components;
};

// jit_operator_codegen._m0_terms (ported once in jit_codegen_core.cpp,
// M4 Task 1) reshaped into the renderer's (output, components) pairs.
std::vector<M0Term> terms(const nlohmann::json& contract)
{
    std::vector<M0Term> result;
    for (const auto& entry : m0_terms(contract)) {
        M0Term term{entry.at(0).get<long long>(), {}};
        for (const auto& value : entry.at(1))
            term.components.push_back(value.get<long long>());
        result.push_back(std::move(term));
    }
    return result;
}

// jit_operator_codegen._product.
std::string device_product(const std::vector<long long>& components)
{
    std::string out = "(";
    for (std::size_t index = 0; index < components.size(); ++index) {
        if (index)
            out += "*";
        out += "x[" + number(components[index]) + "]";
    }
    return out + ")";
}

// Python Counter(components).items(): first-appearance order with counts.
std::vector<std::pair<long long, long long>> multiplicities(
    const std::vector<long long>& components)
{
    std::vector<std::pair<long long, long long>> counts;
    for (const auto component : components) {
        bool seen = false;
        for (auto& entry : counts)
            if (entry.first == component) {
                ++entry.second;
                seen = true;
                break;
            }
        if (!seen)
            counts.emplace_back(component, 1);
    }
    return counts;
}

// Python: `remaining = list(components); remaining.remove(component)`.
std::vector<long long> without_first(
    const std::vector<long long>& components, long long removed)
{
    std::vector<long long> remaining;
    bool dropped = false;
    for (const auto component : components) {
        if (!dropped && component == removed) {
            dropped = true;
            continue;
        }
        remaining.push_back(component);
    }
    return remaining;
}

std::string join_lines(const std::vector<std::string>& lines)
{
    std::string out;
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (index)
            out += "\n";
        out += lines[index];
    }
    return out;
}

std::vector<std::vector<M0Term>> chunks(const std::vector<M0Term>& all_terms)
{
    std::vector<std::vector<M0Term>> result;
    for (std::size_t start = 0; start < all_terms.size(); start += 32) {
        const std::size_t stop = std::min(start + 32, all_terms.size());
        result.emplace_back(all_terms.begin() + start, all_terms.begin() + stop);
    }
    return result;
}

// jit_operator_codegen._m0_prefix.
std::string device_prefix(
    const nlohmann::json& metadata, const std::string& abi_include)
{
    const std::string scalar =
        text_field(metadata, "precision") == "float32" ? "float" : "double";
    std::string out = "// Generated Symmetrix state-free M0 operator module.\n";
    out += abi_include;
    out += "\n";
    out += "using M0Args = SymmetrixJitM0ArgsV1;\n";
    out += "using Scalar = " + scalar + ";\n";
    out += "constexpr int input_components = "
        + number(int_field(metadata, "input_components")) + ";\n";
    out += "constexpr int output_components = "
        + number(int_field(metadata, "output_components")) + ";\n";
    out += "constexpr int correlation = "
        + number(int_field(metadata, "correlation")) + ";\n";
    out += "constexpr int term_count = " + number(int_field(metadata, "term_count"))
        + ";\n";
    out += "constexpr int channel_count = "
        + number(int_field(metadata.at("contract"), "channels")) + ";\n";
    out += "extern \"C\" __device__ __constant__ unsigned int "
        "symmetrix_operator_abi_version_v1 = 1u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int "
        "symmetrix_operator_kind_v1 = 1u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int "
        "symmetrix_operator_scalar_kind_v1 = "
        + number(int_field(metadata, "scalar_kind")) + "u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int "
        "symmetrix_operator_scalar_size_v1 = "
        + number(int_field(metadata, "scalar_size")) + "u;\n";
    out += "extern \"C\" __device__ __constant__ unsigned int "
        "symmetrix_operator_capabilities_v1 = "
        + number(int_field(metadata, "capabilities")) + "u;\n";
    out += "extern \"C\" __device__ __constant__ int "
        "symmetrix_operator_input_components_v1 = input_components;\n";
    out += "extern \"C\" __device__ __constant__ int "
        "symmetrix_operator_output_components_v1 = output_components;\n";
    out += "extern \"C\" __device__ __constant__ int "
        "symmetrix_operator_correlation_v1 = correlation;\n";
    out += "extern \"C\" __device__ __constant__ int "
        "symmetrix_operator_term_count_v1 = term_count;\n";
    out += "extern \"C\" __device__ __constant__ int "
        "symmetrix_operator_threads_v1 = "
        + number(int_field(metadata, "threads_per_block")) + ";\n";
    out += "extern \"C\" __device__ __constant__ char "
        "symmetrix_operator_artifact_id_v1[] = "
        + c_string(text_field(metadata, "artifact_id")) + ";\n";
    out += "extern \"C\" __device__ __constant__ char "
        "symmetrix_operator_structure_fingerprint_v1[] = "
        + c_string(text_field(metadata, "structure_fingerprint")) + ";\n";
    out += "extern \"C\" __device__ __constant__ char "
        "symmetrix_operator_target_v1[] = "
        + c_string(text_field(metadata, "target")) + ";\n";
    return out;
}

// jit_operator_codegen._m0_kernels.
std::string kernels(
    const std::string& forward_body, const std::string& reverse_body)
{
    return "\n"
           "extern \"C\" __global__ __launch_bounds__(256)\n"
           "void symmetrix_m0_forward_v1(M0Args args) {\n"
           "    const Scalar* input = static_cast<const Scalar*>(args.input);\n"
           "    const Scalar* packed_weights = static_cast<const "
           "Scalar*>(args.weights);\n"
           "    Scalar* output_values = static_cast<Scalar*>(args.output);\n"
           "    const long long stride = static_cast<long "
           "long>(blockDim.x)*gridDim.x;\n"
           "    const long long owners = args.num_nodes*channel_count;\n"
           "    for (long long owner = static_cast<long "
           "long>(blockIdx.x)*blockDim.x+threadIdx.x;\n"
           "         owner < owners; owner += stride) {\n"
           "        const long long node = owner/channel_count;\n"
           "        const int channel = static_cast<int>(owner%channel_count);\n"
           "        const int type = args.node_types[node];\n"
           "        Scalar x[input_components];\n"
           "        Scalar out[output_components] = {};\n"
           "        for (int component=0; component<input_components; "
           "++component)\n"
           "            x[component] = "
           "input[(node*input_components+component)*channel_count+channel];\n"
           "        const Scalar* weights = packed_weights\n"
           "            +(static_cast<long long>(type)*term_count)*channel_count+"
           "channel;\n"
        + forward_body
        + "\n"
          "        for (int component=0; component<output_components; "
          "++component)\n"
          "            output_values[(node*output_components+component)*"
          "channel_count+channel]\n"
          "                = out[component];\n"
          "    }\n"
          "}\n"
          "extern \"C\" __global__ __launch_bounds__(256)\n"
          "void symmetrix_m0_reverse_v1(M0Args args) {\n"
          "    const Scalar* input = static_cast<const Scalar*>(args.input);\n"
          "    const Scalar* packed_weights = static_cast<const "
          "Scalar*>(args.weights);\n"
          "    const Scalar* output_adjoint =\n"
          "        static_cast<const Scalar*>(args.output_adjoint);\n"
          "    Scalar* input_adjoint = static_cast<Scalar*>(args.input_adjoint);\n"
          "    const long long stride = static_cast<long "
          "long>(blockDim.x)*gridDim.x;\n"
          "    const long long owners = args.num_nodes*channel_count;\n"
          "    for (long long owner = static_cast<long "
          "long>(blockIdx.x)*blockDim.x+threadIdx.x;\n"
          "         owner < owners; owner += stride) {\n"
          "        const long long node = owner/channel_count;\n"
          "        const int channel = static_cast<int>(owner%channel_count);\n"
          "        const int type = args.node_types[node];\n"
          "        Scalar x[input_components];\n"
          "        Scalar adj[output_components];\n"
          "        Scalar grad[input_components] = {};\n"
          "        for (int component=0; component<input_components; "
          "++component)\n"
          "            x[component] = "
          "input[(node*input_components+component)*channel_count+channel];\n"
          "        for (int component=0; component<output_components; "
          "++component)\n"
          "            adj[component] = output_adjoint[\n"
          "                (node*output_components+component)*channel_count+"
          "channel];\n"
          "        const Scalar* weights = packed_weights\n"
          "            +(static_cast<long long>(type)*term_count)*channel_count+"
          "channel;\n"
        + reverse_body
        + "\n"
          "        double scale = 0.0;\n"
          "        for (int component=0; component<input_components; "
          "++component) {\n"
          "            input_adjoint[(node*input_components+component)*"
          "channel_count+channel]\n"
          "                = grad[component];\n"
          "            scale += static_cast<double>(x[component])\n"
          "                *static_cast<double>(grad[component]);\n"
          "        }\n"
          "        if (args.capture_input_scale_adjoint)\n"
          "            atomicAdd(args.input_scale_adjoint+node, scale);\n"
          "    }\n"
          "}\n";
}

// jit_operator_codegen._render_m0_chunked.
std::string render_chunked(const nlohmann::json& metadata)
{
    const auto all_terms = terms(metadata.at("contract"));
    const auto groups = chunks(all_terms);
    std::vector<std::string> forward_helpers;
    std::vector<std::string> reverse_helpers;
    long long term_offset = 0;
    for (std::size_t chunk_index = 0; chunk_index < groups.size(); ++chunk_index) {
        std::vector<std::string> forward;
        std::vector<std::string> reverse;
        for (std::size_t local_term = 0; local_term < groups[chunk_index].size();
             ++local_term) {
            const auto& term = groups[chunk_index][local_term];
            const long long index = term_offset + static_cast<long long>(local_term);
            forward.push_back(
                "    out[" + number(term.output) + "] += weights["
                + number(index) + "*channels]*" + device_product(term.components)
                + ";");
            reverse.push_back(
                "    const Scalar scale_" + number(index) + " = adj["
                + number(term.output) + "]*weights[" + number(index)
                + "*channels];");
            for (const auto& [component, multiplicity] :
                 multiplicities(term.components)) {
                const auto remaining = without_first(term.components, component);
                std::string factor = remaining.empty()
                    ? std::string("Scalar(1)")
                    : device_product(remaining);
                if (multiplicity != 1)
                    factor = "(Scalar(" + number(multiplicity) + ")*" + factor + ")";
                reverse.push_back(
                    "    grad[" + number(component) + "] += scale_" + number(index)
                    + "*" + factor + ";");
            }
        }
        forward_helpers.push_back(
            "__device__ __forceinline__ void m0_fwd_"
            + number(static_cast<long long>(chunk_index))
            + "(const Scalar* x, const Scalar* weights, int channels, Scalar* "
              "out) {\n"
            + join_lines(forward) + "\n}");
        reverse_helpers.push_back(
            "__device__ __forceinline__ void m0_rev_"
            + number(static_cast<long long>(chunk_index))
            + "(const Scalar* x, const Scalar* weights, int channels, const "
              "Scalar* adj, Scalar* grad) {\n"
            + join_lines(reverse) + "\n}");
        term_offset += static_cast<long long>(groups[chunk_index].size());
    }
    std::vector<std::string> forward_calls;
    std::vector<std::string> reverse_calls;
    for (std::size_t index = 0; index < groups.size(); ++index) {
        forward_calls.push_back(
            "        m0_fwd_" + number(static_cast<long long>(index))
            + "(x, weights, channel_count, out);");
        reverse_calls.push_back(
            "        m0_rev_" + number(static_cast<long long>(index))
            + "(x, weights, channel_count, adj, grad);");
    }
    std::vector<std::string> blocks = forward_helpers;
    blocks.insert(blocks.end(), reverse_helpers.begin(), reverse_helpers.end());
    return join_lines(blocks)
        + kernels(join_lines(forward_calls), join_lines(reverse_calls));
}

// jit_operator_codegen._render_m0_table.
std::string render_table(const nlohmann::json& metadata)
{
    const auto all_terms = terms(metadata.at("contract"));
    const long long correlation = int_field(metadata, "correlation");
    std::vector<long long> offsets{0};
    for (const auto& group : metadata.at("contract").at("monomial_groups"))
        offsets.push_back(offsets.back() + int_field(group, "term_count"));
    std::vector<std::string> outputs;
    std::vector<std::string> degrees;
    std::vector<std::string> components;
    for (const auto& term : all_terms) {
        outputs.push_back(number(term.output));
        degrees.push_back(number(static_cast<long long>(term.components.size())));
        for (const auto component : term.components)
            components.push_back(number(component));
        for (long long pad = static_cast<long long>(term.components.size());
             pad < correlation; ++pad)
            components.push_back("-1");
    }
    std::vector<std::string> offset_values;
    for (const auto offset : offsets)
        offset_values.push_back(number(offset));
    std::vector<std::string> joined;
    for (const auto& values : {outputs, degrees, components, offset_values}) {
        std::string text;
        for (std::size_t index = 0; index < values.size(); ++index) {
            if (index)
                text += ",";
            text += values[index];
        }
        joined.push_back(text);
    }
    const std::string tables = "\n"
        "__device__ __constant__ int m0_term_outputs[term_count] = {"
        + joined[0]
        + "};\n"
          "__device__ __constant__ int m0_term_degrees[term_count] = {"
        + joined[1]
        + "};\n"
          "__device__ __constant__ int m0_term_components[term_count*correlation] = {"
        + joined[2]
        + "};\n"
          "__device__ __constant__ int m0_output_offsets[output_components+1] = {"
        + joined[3] + "};\n";
    const std::string forward =
        "\n"
        "        for (int output=0; output<output_components; ++output) {\n"
        "            for (int term=m0_output_offsets[output];\n"
        "                 term<m0_output_offsets[output+1]; ++term) {\n"
        "                Scalar product = Scalar(1);\n"
        "                for (int degree=0; degree<m0_term_degrees[term]; "
        "++degree)\n"
        "                    product *= "
        "x[m0_term_components[term*correlation+degree]];\n"
        "                out[output] += weights[term*args.channels]*product;\n"
        "            }\n"
        "        }";
    const std::string reverse =
        "\n"
        "        for (int term=0; term<term_count; ++term) {\n"
        "            const Scalar scale = adj[m0_term_outputs[term]]\n"
        "                *weights[term*args.channels];\n"
        "            for (int factor=0; factor<m0_term_degrees[term]; ++factor) {\n"
        "                Scalar product = scale;\n"
        "                for (int other=0; other<m0_term_degrees[term]; "
        "++other)\n"
        "                    if (other != factor)\n"
        "                        product *= "
        "x[m0_term_components[term*correlation+other]];\n"
        "                grad[m0_term_components[term*correlation+factor]] += "
        "product;\n"
        "            }\n"
        "        }";
    return tables + kernels(forward, reverse);
}

// The host plugin's chunked helpers (jit_operator_codegen.render_jit_m0_host_plugin).
struct HostChunks {
    std::string helpers;
    std::string forward_calls;
    std::string reverse_calls;
};

HostChunks host_chunks(const std::vector<M0Term>& all_terms)
{
    const auto groups = chunks(all_terms);
    std::vector<std::string> forward_helpers;
    std::vector<std::string> reverse_helpers;
    long long term_offset = 0;
    for (std::size_t chunk_index = 0; chunk_index < groups.size(); ++chunk_index) {
        std::vector<std::string> forward;
        std::vector<std::string> reverse;
        for (std::size_t local_term = 0; local_term < groups[chunk_index].size();
             ++local_term) {
            const auto& term = groups[chunk_index][local_term];
            const long long index = term_offset + static_cast<long long>(local_term);
            std::string vector_product;
            for (std::size_t position = 0; position < term.components.size();
                 ++position) {
                if (position)
                    vector_product += "*";
                vector_product += "x[" + number(term.components[position])
                    + "][lane]";
            }
            forward.push_back(
                "#if defined(__clang__)\n"
                "#pragma clang loop vectorize(enable)\n"
                "#elif defined(__GNUC__)\n"
                "#pragma GCC ivdep\n"
                "#endif\n"
                "    for (int lane=0; lane<active_channels; ++lane)\n"
                "        out[" + number(term.output) + "][lane] += weights["
                + number(index) + "*channels+lane]*" + vector_product + ";");
            for (const auto& [component, multiplicity] :
                 multiplicities(term.components)) {
                const auto remaining = without_first(term.components, component);
                std::string factor;
                if (remaining.empty()) {
                    factor = "Scalar(1)";
                } else {
                    for (std::size_t position = 0; position < remaining.size();
                         ++position) {
                        if (position)
                            factor += "*";
                        factor += "x[" + number(remaining[position]) + "][lane]";
                    }
                }
                if (multiplicity != 1)
                    factor = "(Scalar(" + number(multiplicity) + ")*" + factor + ")";
                reverse.push_back(
                    "#if defined(__clang__)\n"
                    "#pragma clang loop vectorize(enable)\n"
                    "#elif defined(__GNUC__)\n"
                    "#pragma GCC ivdep\n"
                    "#endif\n"
                    "    for (int lane=0; lane<active_channels; ++lane) {\n"
                    "        const Scalar scale = adj[" + number(term.output)
                    + "][lane]*weights[" + number(index) + "*channels+lane];\n"
                    "        grad[" + number(component) + "][lane] += scale*"
                    + factor + ";\n"
                    "    }");
            }
        }
        forward_helpers.push_back(
            "SYMMETRIX_M0_ALWAYS_INLINE void m0_fwd_"
            + number(static_cast<long long>(chunk_index))
            + "(const Scalar (&x)[input_components][host_channel_tile], const "
              "Scalar* weights, int channels, int active_channels, Scalar "
              "(&out)[output_components][host_channel_tile]) {\n"
            + join_lines(forward) + "\n}");
        reverse_helpers.push_back(
            "SYMMETRIX_M0_ALWAYS_INLINE void m0_rev_"
            + number(static_cast<long long>(chunk_index))
            + "(const Scalar (&x)[input_components][host_channel_tile], const "
              "Scalar* weights, int channels, int active_channels, const Scalar "
              "(&adj)[output_components][host_channel_tile], Scalar "
              "(&grad)[input_components][host_channel_tile]) {\n"
            + join_lines(reverse) + "\n}");
        term_offset += static_cast<long long>(groups[chunk_index].size());
    }
    std::vector<std::string> forward_calls;
    std::vector<std::string> reverse_calls;
    for (std::size_t index = 0; index < groups.size(); ++index) {
        forward_calls.push_back(
            "    m0_fwd_" + number(static_cast<long long>(index))
            + "(x, weights, channels, active_channels, out);");
        reverse_calls.push_back(
            "    m0_rev_" + number(static_cast<long long>(index))
            + "(x, weights, channels, active_channels, adj, grad);");
    }
    std::vector<std::string> blocks = forward_helpers;
    blocks.insert(blocks.end(), reverse_helpers.begin(), reverse_helpers.end());
    return HostChunks{
        join_lines(blocks),
        join_lines(forward_calls),
        join_lines(reverse_calls),
    };
}

} // namespace m0_detail

nlohmann::json m0_device_metadata(
    const nlohmann::json& normalized_contract, const M0OperatorOptions& options)
{
    const std::string& precision = options.precision;
    if (precision != "float32" && precision != "float64")
        throw std::invalid_argument(
            "M0 device precision must be 'float32' or 'float64'");
    if (options.schedule != "chunk32" && options.schedule != "table")
        throw std::invalid_argument(
            "M0 device schedule must be 'chunk32' or 'table'");
    const long long correlation = m0_detail::int_field(
        normalized_contract, "correlation");
    if (correlation > 4)
        throw std::invalid_argument(
            "M0 generated modules currently support correlation no greater "
            "than four");
    if (options.target.empty())
        throw std::invalid_argument("M0 device target must not be empty");

    const bool float32 = precision == "float32";
    const std::string suffix = float32 ? "f32" : "f64";
    const std::string structure =
        m0_detail::text_field(normalized_contract, "structure_fingerprint");
    long long term_count = 0;
    for (const auto& group :
         normalized_contract.at("monomial_groups"))
        term_count += m0_detail::int_field(group, "term_count");
    const long long channels =
        m0_detail::int_field(normalized_contract, "channels");
    return {
        {"schema", "symmetrix.jit.operator-module/1"},
        {"operator", "M0"},
        {"abi_version", 1},
        {"artifact_id",
         "jit-m0-gen" + std::to_string(jit_generation_version) + "-" + suffix
             + "-" + m0_detail::fingerprint_tail(structure) + "-c"
             + std::to_string(channels) + "-" + options.schedule + "-"
             + options.target},
        {"structure_fingerprint", structure},
        {"precision", precision},
        {"scalar_kind", float32 ? 1 : 2},
        {"scalar_size", float32 ? 4 : 8},
        {"target", options.target},
        {"schedule", options.schedule},
        {"input_components",
         m0_detail::int_field(normalized_contract, "input_components")},
        {"output_components",
         m0_detail::int_field(normalized_contract, "output_components")},
        {"correlation", correlation},
        {"term_count", term_count},
        {"threads_per_block", 256},
        {"capabilities", 0x1F},
        {"contract", normalized_contract},
    };
}

nlohmann::json m0_host_metadata(
    const nlohmann::json& normalized_contract, const std::string& precision,
    const std::string& schedule)
{
    nlohmann::json metadata = m0_device_metadata(
        normalized_contract, M0OperatorOptions{precision, "host", schedule});
    const std::string structure =
        m0_detail::text_field(metadata, "structure_fingerprint");
    const std::string suffix = precision == "float32" ? "f32" : "f64";
    metadata["schema"] = "symmetrix.jit.m0-host-plugin/1";
    metadata["abi"] = "symmetrix.jit.m0-host-plugin/1";
    metadata["artifact_id"] =
        "jit-m0-host-gen" + std::to_string(jit_generation_version) + "-"
        + suffix + "-" + m0_detail::fingerprint_tail(structure) + "-c"
        + std::to_string(
              m0_detail::int_field(metadata.at("contract"), "channels"))
        + "-" + schedule;
    metadata["capabilities"] = 0x1F;
    return metadata;
}

M0Artifact render_m0_device_module(
    const nlohmann::json& normalized_contract, const M0OperatorOptions& options,
    const std::string& abi_header)
{
    M0Artifact artifact;
    artifact.metadata = m0_device_metadata(normalized_contract, options);
    artifact.source = m0_detail::device_prefix(
                          artifact.metadata, rtc_include_text(abi_header))
        + (options.schedule == "chunk32"
               ? m0_detail::render_chunked(artifact.metadata)
               : m0_detail::render_table(artifact.metadata));
    return artifact;
}

M0Artifact render_m0_host_plugin(
    const nlohmann::json& normalized_contract, const std::string& precision,
    const std::string& schedule, const std::string& abi_header)
{
    if (schedule != "chunk32")
        throw std::invalid_argument(
            "M0 host plugins currently require the chunk32 schedule");
    M0Artifact artifact;
    artifact.metadata = m0_host_metadata(normalized_contract, precision, schedule);
    const auto& metadata = artifact.metadata;
    const auto chunks =
        m0_detail::host_chunks(m0_detail::terms(metadata.at("contract")));
    const std::string scalar = precision == "float32" ? "float" : "double";
    std::string out =
        "// Generated Symmetrix state-free host M0 plugin.\n"
        "#include <atomic>\n"
        "#include <cstdint>\n"
        "#include <cstddef>\n"
        "#include <type_traits>\n"
        "\n";
    out += abi_header;
    out += "\n\n";
    out += "using Scalar = " + scalar + ";\n";
    out += "constexpr int input_components = "
        + m0_detail::number(
              m0_detail::int_field(metadata, "input_components"))
        + ";\n";
    out += "constexpr int output_components = "
        + m0_detail::number(
              m0_detail::int_field(metadata, "output_components"))
        + ";\n";
    out += "constexpr int channels = "
        + m0_detail::number(
              m0_detail::int_field(metadata.at("contract"), "channels"))
        + ";\n";
    out += "constexpr int term_count = "
        + m0_detail::number(m0_detail::int_field(metadata, "term_count")) + ";\n";
    out += "#if defined(__AVX512F__)\n"
           "constexpr int host_vector_width = std::is_same_v<Scalar,float> ? 16 "
           ": 8;\n"
           "#elif defined(__AVX2__)\n"
           "constexpr int host_vector_width = std::is_same_v<Scalar,float> ? 8 "
           ": 4;\n"
           "#else\n"
           "constexpr int host_vector_width = 1;\n"
           "#endif\n"
           "constexpr int host_channel_tile = channels >= host_vector_width ? "
           "host_vector_width\n"
           "    : channels >= 8 ? 8 : channels >= 4 ? 4 : channels >= 2 ? 2 : 1;\n"
           "constexpr std::uint32_t host_capabilities = host_channel_tile > 1\n"
           "    ? ";
    out += m0_detail::number(m0_detail::int_field(metadata, "capabilities"));
    out += "u\n"
           "    : (SYMMETRIX_JIT_M0_HOST_FORWARD_OWNER_V1\n"
           "        |SYMMETRIX_JIT_M0_HOST_REVERSE_OWNER_V1\n"
           "        |SYMMETRIX_JIT_M0_HOST_ALIAS_SAFE_V1\n"
           "        |SYMMETRIX_JIT_M0_HOST_SCALE_ADJOINT_V1);\n"
           "constexpr std::uint32_t descriptor_channel_tile = "
           "host_channel_tile > 1\n"
           "    ? static_cast<std::uint32_t>(host_channel_tile) : 0u;\n"
           "#if defined(__clang__) || defined(__GNUC__)\n"
           "#define SYMMETRIX_M0_ALWAYS_INLINE inline "
           "__attribute__((always_inline))\n"
           "#else\n"
           "#define SYMMETRIX_M0_ALWAYS_INLINE inline\n"
           "#endif\n"
           "\n";
    out += chunks.helpers;
    out += "\n"
           "\n"
           "extern \"C\" void m0_forward_owner(\n"
           "    const SymmetrixJitM0HostArgsV1* args, std::int64_t owner) {\n"
           "    const auto* input = static_cast<const Scalar*>(args->input);\n"
           "    const auto* packed_weights = static_cast<const "
           "Scalar*>(args->weights);\n"
           "    auto* output = static_cast<Scalar*>(args->output);\n"
           "    const std::int64_t node = "
           "owner/((channels+host_channel_tile-1)/host_channel_tile);\n"
           "    const int channel = static_cast<int>(\n"
           "        owner%((channels+host_channel_tile-1)/host_channel_tile))*"
           "host_channel_tile;\n"
           "    const int active_channels = channel+host_channel_tile <= channels\n"
           "        ? host_channel_tile : channels-channel;\n"
           "    const int type = args->node_types[node];\n"
           "    Scalar x[input_components][host_channel_tile];\n"
           "    Scalar out[output_components][host_channel_tile] = {};\n"
           "    for (int component=0; component<input_components; ++component)\n"
           "        for (int lane=0; lane<active_channels; ++lane)\n"
           "            x[component][lane] = input[\n"
           "                "
           "(node*input_components+component)*channels+channel+lane];\n"
           "    const Scalar* weights = packed_weights\n"
           "        +(static_cast<std::int64_t>(type)*term_count)*channels+"
           "channel;\n";
    out += chunks.forward_calls;
    out += "\n"
           "    for (int component=0; component<output_components; ++component)\n"
           "        for (int lane=0; lane<active_channels; ++lane)\n"
           "            output[(node*output_components+component)*channels+"
           "channel+lane] =\n"
           "                out[component][lane];\n"
           "}\n"
           "\n"
           "extern \"C\" void m0_reverse_owner(\n"
           "    const SymmetrixJitM0HostArgsV1* args, std::int64_t owner) {\n"
           "    const auto* input = static_cast<const Scalar*>(args->input);\n"
           "    const auto* packed_weights = static_cast<const "
           "Scalar*>(args->weights);\n"
           "    const auto* output_adjoint =\n"
           "        static_cast<const Scalar*>(args->output_adjoint);\n"
           "    auto* input_adjoint = static_cast<Scalar*>(args->input_adjoint);\n"
           "    const std::int64_t node = "
           "owner/((channels+host_channel_tile-1)/host_channel_tile);\n"
           "    const int channel = static_cast<int>(\n"
           "        owner%((channels+host_channel_tile-1)/host_channel_tile))*"
           "host_channel_tile;\n"
           "    const int active_channels = channel+host_channel_tile <= channels\n"
           "        ? host_channel_tile : channels-channel;\n"
           "    const int type = args->node_types[node];\n"
           "    Scalar x[input_components][host_channel_tile];\n"
           "    Scalar adj[output_components][host_channel_tile];\n"
           "    Scalar grad[input_components][host_channel_tile] = {};\n"
           "    for (int component=0; component<input_components; ++component)\n"
           "        for (int lane=0; lane<active_channels; ++lane)\n"
           "            x[component][lane] = input[\n"
           "                "
           "(node*input_components+component)*channels+channel+lane];\n"
           "    for (int component=0; component<output_components; ++component)\n"
           "        for (int lane=0; lane<active_channels; ++lane)\n"
           "            adj[component][lane] = output_adjoint[\n"
           "                "
           "(node*output_components+component)*channels+channel+lane];\n"
           "    const Scalar* weights = packed_weights\n"
           "        +(static_cast<std::int64_t>(type)*term_count)*channels+"
           "channel;\n";
    out += chunks.reverse_calls;
    out += "\n"
           "    double scale = 0.0;\n"
           "    for (int component=0; component<input_components; ++component)\n"
           "        for (int lane=0; lane<active_channels; ++lane) {\n"
           "            "
           "input_adjoint[(node*input_components+component)*channels+channel+"
           "lane]\n"
           "                = grad[component][lane];\n"
           "            scale += static_cast<double>(x[component][lane])\n"
           "                *static_cast<double>(grad[component][lane]);\n"
           "        }\n"
           "    if (args->capture_input_scale_adjoint)\n"
           "        std::atomic_ref<double>(args->input_scale_adjoint[node])\n"
           "            .fetch_add(scale, std::memory_order_relaxed);\n"
           "}\n"
           "\n"
           "extern \"C\" const SymmetrixJitM0HostPluginV1*\n"
           "symmetrix_jit_m0_host_plugin_query_v1() {\n"
           "    static const SymmetrixJitM0HostPluginV1 descriptor = {\n"
           "        SYMMETRIX_JIT_M0_HOST_PLUGIN_ABI_VERSION_V1,\n"
           "        sizeof(SymmetrixJitM0HostPluginV1), sizeof(void*),\n"
           "        SYMMETRIX_JIT_M0_HOST_PLUGIN_BYTE_ORDER_V1,\n"
           "        ";
    out += m0_detail::number(m0_detail::int_field(metadata, "scalar_kind"));
    out += "u,\n"
           "        ";
    out += m0_detail::number(m0_detail::int_field(metadata, "scalar_size"));
    out += "u, host_capabilities,\n"
           "        channels, input_components, output_components,\n"
           "        ";
    out += m0_detail::number(m0_detail::int_field(metadata, "correlation"));
    out += ", term_count, descriptor_channel_tile,\n"
           "        ";
    out += c_string(m0_detail::text_field(metadata, "abi"));
    out += ",\n"
           "        ";
    out += c_string(m0_detail::text_field(metadata, "artifact_id"));
    out += ",\n"
           "        ";
    out += c_string(m0_detail::text_field(metadata, "structure_fingerprint"));
    out += ",\n"
           "        &m0_forward_owner, &m0_reverse_owner\n"
           "    };\n"
           "    return &descriptor;\n"
           "}\n";
    artifact.source = std::move(out);
    return artifact;
}

} // namespace symmetrix::codegen
