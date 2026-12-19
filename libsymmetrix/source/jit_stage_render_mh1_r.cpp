// MH1 radial (`r`) stage renderer bodies (M2 Task 4): r0_forward, r1_forward,
// r0_reverse, and r1_reverse.
//
// These are the C++ emitters for the per-layer projected radial spline the
// MH1 monolith executes as its spline_r programs. The whole-module path
// renders the same math today by composing the shared R1 emitters in Python
// (`mh1_jit_codegen.py` projection rows plus the `str.replace` renaming of the
// standard R1 owner/kernel emitters); this renderer composes the same
// primitives in C++ — the spline packet helpers, the direct harmonic
// gradients, the projected radial forward owner, and the fused reverse kernel
// — with MH1 addressing (spline_r owners, ir_mul packed node linears, the
// `_mh1_spline_r_path_rows` projection). The whole-module path keeps its
// Python reuse untouched; only the stage artifact path renders from here.
//
// Faithfulness rules (mirroring the M1 C++ R1 port):
//   - every coefficient literal is COMPUTED text from the projected contract
//     (never transcribed), formatted round-trip-precise;
//   - the emitted statement order inside an accumulator matches the Python
//     emitters exactly, so the float32 accumulation sequence per
//     (node, channel) is the monolith's;
//   - the forward body has no atomics: one device block per receiver owns its
//     channel lanes, the Host owner writes one channel block of
//     `mh1_radial_channel_block` lanes, and the channel-0 owner accumulates
//     density in the same CSR edge order the monolith uses;
//   - the reverse is the fused 64-thread kernel (per-channel force lanes,
//     warp-shuffle subgroup reduction into two block partials, thread 0 adds
//     the density-adjoint force) and the host target walks the identical
//     per-owner schedule in independent channel lanes, folding each lane into
//     the scalar directed force in ascending channel order — bit-identical
//     input adjoints, forces differing only by the warp-reduction order (the
//     Ruling-5 class).
//
// Host-side code only: no Kokkos headers. The device source compiles under
// NVRTC; the host source compiles as a plain C++ shared library. The exported
// stage entry points sit at global scope with C linkage; every helper lives in
// the anonymous namespace.

#include "jit_stage_render_common.hpp"
#include "jit_stage_render_mh1_r.hpp"

#include "mh1_pipeline_sequence.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace symmetrix::render {
namespace {

// The reduction width is 32 even when HIP partitions a 64-lane wave into
// two groups. The mask must include both groups participating in the shuffle.
const char* radial_shuffle_mask(std::string_view target)
{
    return is_gfx_target(target) ? "0xffffffffffffffffull" : "0xffffffffu";
}

// ---------------------------------------------------------------------------
// Contract extraction: the projection rows of one UVU interaction
// (mh1_jit_codegen._mh1_spline_r_path_rows + _interaction_extents).
// ---------------------------------------------------------------------------

struct Mh1RadialTerm {
    int lme;
    double coefficient;
};

struct Mh1RadialRow {
    int row;
    int path;
    int lm1;
    int lm2;
    std::vector<Mh1RadialTerm> terms;
};

struct Mh1RadialPath {
    int index;
    int weight_offset;
    // Rows keyed by (b, a) in first-appearance order, exactly like the Python
    // projection: row = {path, lm1 = edge offset + b, lm2 = source
    // offset/channels + a, terms = {lme = output offset/channels + c,
    // coefficient = path_weight * term coefficient}}.
    std::vector<Mh1RadialRow> rows;
};

// One ir_mul component (`offset/channels + m` of a channel-tied block) placed
// in the l-major node layout every staged node tensor uses:
// `N*prefix + (node*rows + m)*width + within + channel`. Products are emitted
// in 64 bits.
struct Mh1RadialLmajorSlot {
    long long prefix = 0;
    long long rows = 0;
    long long width = 0;
    long long m = 0;
    long long within = 0;
};

struct Mh1RadialProgram {
    bool mask_halo_address = false;
    long long channels = 0;
    long long edge_harmonics = 0;
    long long source_harmonics = 0;
    long long output_components = 0;
    long long density_function = 0;
    // True when every channel-tied output component is produced by at least
    // one path term, so the all-ones `output_mask` factor is exactly 1. The
    // forward and reverse bodies then omit its load and multiply.
    bool output_mask_identity = false;
    std::vector<Mh1RadialPath> paths;
    // Indexed by the ir_mul component index (`lm2` / `lme`).
    std::vector<Mh1RadialLmajorSlot> source_slots;
    std::vector<Mh1RadialLmajorSlot> output_slots;
};

struct Mh1RadialBlock {
    long long offset = 0;
    long long multiplicity = 0;
    long long components = 0;
    long long l = 0;
};

const nlohmann::json& mh1_member(const nlohmann::json& parent, const char* key)
{
    const auto entry = parent.find(key);
    if (entry == parent.end())
        reject(std::string("MH1 radial contract is missing '") + key + "'");
    return *entry;
}

long long mh1_int(const nlohmann::json& parent, const char* key)
{
    const nlohmann::json& value = mh1_member(parent, key);
    if (!value.is_number_integer() && !value.is_number_unsigned())
        reject(
            std::string("MH1 radial contract field '") + key
            + "' must be an integer");
    return value.get<long long>();
}

double mh1_number(const nlohmann::json& parent, const char* key)
{
    const nlohmann::json& value = mh1_member(parent, key);
    if (!value.is_number())
        reject(
            std::string("MH1 radial contract field '") + key
            + "' must be numeric");
    const double number = value.get<double>();
    if (!std::isfinite(number))
        reject(
            std::string("MH1 radial contract field '") + key
            + "' must be finite");
    return number;
}

// Scalar({value!r}) in the Python emission — round-trip-precise text.
std::string mh1_scalar_literal(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string("Scalar(") + buffer + ")";
}

// The l-major slots of one channel-tied tensor, indexed by its ir_mul
// component index. `blocks` is keyed by node-major offset; they must tile
// [0, dimension) and keep same-l blocks contiguous and ascending, which is the
// grouping the h stage's level tables use for the same irreps.
std::vector<Mh1RadialLmajorSlot> mh1_radial_lmajor_slots(
    const std::map<long long, Mh1RadialBlock>& blocks, long long dimension,
    long long channels, const char* role)
{
    struct Level {
        long long l = 0;
        long long prefix = 0;
        long long width = 0;
    };
    std::vector<Level> levels;
    std::vector<long long> level_of;
    std::vector<long long> within_of;
    long long expected = 0;
    for (const auto& entry : blocks) {
        const Mh1RadialBlock& block = entry.second;
        if (block.offset != expected)
            reject(std::string("MH1 radial ") + role
                + " blocks must tile the tensor contiguously; expected offset "
                + std::to_string(expected) + ", got "
                + std::to_string(block.offset));
        if (levels.empty() || levels.back().l != block.l) {
            if (!levels.empty() && block.l < levels.back().l)
                reject(std::string("MH1 radial ") + role
                    + " l-major blocks are not ascending in l");
            levels.push_back({block.l, block.offset, 0});
        }
        level_of.push_back(static_cast<long long>(levels.size()) - 1);
        within_of.push_back(levels.back().width);
        levels.back().width += block.multiplicity;
        expected += block.multiplicity * block.components;
    }
    if (expected != dimension)
        reject(std::string("MH1 radial ") + role + " blocks cover "
            + std::to_string(expected) + " of " + std::to_string(dimension)
            + " elements");
    std::vector<Mh1RadialLmajorSlot> slots(
        static_cast<std::size_t>(dimension / channels));
    std::size_t index = 0;
    for (const auto& entry : blocks) {
        const Mh1RadialBlock& block = entry.second;
        const Level& level = levels[static_cast<std::size_t>(level_of[index])];
        for (long long m = 0; m < block.components; ++m) {
            Mh1RadialLmajorSlot& slot = slots[static_cast<std::size_t>(
                block.offset / channels + m)];
            slot.prefix = level.prefix;
            slot.rows = block.components;
            slot.width = level.width;
            slot.m = m;
            slot.within = within_of[index];
        }
        ++index;
    }
    return slots;
}

// `N*prefix + (node*rows + m)*width + within + channel` with 64-bit products.
std::string mh1_radial_lmajor_index(const Mh1RadialLmajorSlot& slot,
    const std::string& node, const std::string& nodes,
    const std::string& channel)
{
    std::string text = "(";
    if (slot.prefix != 0)
        text += "static_cast<std::size_t>(" + nodes + ") * "
            + std::to_string(slot.prefix) + " + ";
    text += "(static_cast<std::size_t>(" + node + ") * "
        + std::to_string(slot.rows) + " + " + std::to_string(slot.m) + ") * "
        + std::to_string(slot.width);
    if (slot.within != 0)
        text += " + " + std::to_string(slot.within);
    return text + " + " + channel + ")";
}

// The owned projection is level-major, but remote rows arrive packed
// contiguously after it. Use the same address for reads and reverse adds.
std::string mh1_radial_source_index(const Mh1RadialProgram& program,
    const Mh1RadialLmajorSlot& slot, const std::string& node,
    const std::string& nodes, const std::string& channel)
{
    const auto local = mh1_radial_lmajor_index(slot, node, nodes, channel);
    const auto width = program.source_harmonics * program.channels;
    if (slot.rows * slot.width == width)
        return local;
    const auto halo = "static_cast<std::size_t>(" + node + ") * "
        + std::to_string(width) + " + "
        + std::to_string(slot.prefix + slot.m * slot.width + slot.within);
    if (program.mask_halo_address)
        return "(mh1_radial_source_base(" + node + " >= " + nodes + ", "
            + mh1_radial_lmajor_index(slot, node, nodes, "0") + ", "
            + halo + ") + " + channel + ")";
    return "(" + node + " < " + nodes + " ? " + local
        + " : " + halo + " + " + channel + ")";
}

Mh1RadialProgram mh1_radial_program(const nlohmann::json& model)
{
    const auto interaction_entry = model.find("interaction");
    if (interaction_entry == model.end() || !interaction_entry->is_object())
        reject(
            "MH1 radial render requires a projected contract payload with an "
            "'interaction' descriptor");
    const nlohmann::json& interaction = *interaction_entry;
    const nlohmann::json& dimensions = mh1_member(interaction, "dimensions");
    const long long channels = mh1_int(dimensions, "channels");
    const long long input_1 = mh1_int(dimensions, "input_1");
    const long long input_2 = mh1_int(dimensions, "input_2");
    const long long output = mh1_int(dimensions, "output");
    const long long weight_size = mh1_int(dimensions, "weight");
    if (channels > 1024)
        reject("MH1 radial forward channels must not exceed 1024, got "
            + std::to_string(channels));
    if (channels <= 0 || input_1 % channels != 0 || output % channels != 0)
        reject(
            "MH1 radial contract dimensions must be channel-tied: channels "
            + std::to_string(channels) + ", input_1 " + std::to_string(input_1)
            + ", output " + std::to_string(output));
    if (weight_size <= 0)
        reject(
            "MH1 radial contract weight extent must be positive, got "
            + std::to_string(weight_size));
    const nlohmann::json& paths_value = mh1_member(interaction, "paths");
    if (!paths_value.is_array() || paths_value.empty())
        reject("MH1 radial contract must define tensor-product paths");

    Mh1RadialProgram program;
    program.channels = channels;
    program.edge_harmonics = input_2;
    program.source_harmonics = input_1 / channels;
    program.output_components = output / channels;
    program.density_function = weight_size;
    long long next_row = 0;
    std::map<long long, Mh1RadialBlock> source_blocks;
    std::map<long long, Mh1RadialBlock> output_blocks;
    for (std::size_t path_index = 0; path_index < paths_value.size();
         ++path_index) {
        const nlohmann::json& path = paths_value[path_index];
        if (!path.is_object())
            reject(
                "MH1 radial contract path " + std::to_string(path_index)
                + " is not an object");
        const nlohmann::json& source = mh1_member(path, "input_1");
        const nlohmann::json& edge = mh1_member(path, "input_2");
        const nlohmann::json& output_block = mh1_member(path, "output");
        const long long source_multiplicity = mh1_int(source, "multiplicity");
        const long long output_multiplicity =
            mh1_int(output_block, "multiplicity");
        const long long edge_multiplicity = mh1_int(edge, "multiplicity");
        if (source_multiplicity != channels || output_multiplicity != channels)
            reject(
                "MH1 radial render requires tied UVU channels: path "
                + std::to_string(path_index) + " source multiplicity "
                + std::to_string(source_multiplicity) + ", output multiplicity "
                + std::to_string(output_multiplicity) + ", channels "
                + std::to_string(channels));
        if (edge_multiplicity != 1)
            reject(
                "MH1 radial edge irreps must have multiplicity one, path "
                + std::to_string(path_index) + " has "
                + std::to_string(edge_multiplicity));
        const long long source_offset = mh1_int(source, "offset");
        const long long edge_offset = mh1_int(edge, "offset");
        const long long output_offset = mh1_int(output_block, "offset");
        if (source_offset % channels != 0 || output_offset % channels != 0)
            reject(
                "MH1 radial source/output offsets must align to tied UVU "
                "channels: path " + std::to_string(path_index)
                + " source offset " + std::to_string(source_offset)
                + ", output offset " + std::to_string(output_offset));
        const auto record_block = [&](std::map<long long, Mh1RadialBlock>& set,
                                      const nlohmann::json& value,
                                      const char* role) {
            Mh1RadialBlock block;
            block.offset = mh1_int(value, "offset");
            block.multiplicity = mh1_int(value, "multiplicity");
            block.components = mh1_int(value, "components");
            block.l = mh1_int(value, "l");
            if (block.l < 0 || block.components != 2 * block.l + 1)
                reject(std::string("MH1 radial ") + role + " block at offset "
                    + std::to_string(block.offset)
                    + " must have components == 2*l+1 for the l-major layout");
            const auto existing = set.find(block.offset);
            if (existing == set.end())
                set.emplace(block.offset, block);
            else if (existing->second.multiplicity != block.multiplicity
                || existing->second.components != block.components
                || existing->second.l != block.l)
                reject(std::string("MH1 radial ") + role
                    + " paths disagree on the block at offset "
                    + std::to_string(block.offset));
        };
        record_block(source_blocks, source, "source");
        record_block(output_blocks, output_block, "output");
        Mh1RadialPath radial_path;
        radial_path.index = mh1_int(path, "index");
        radial_path.weight_offset =
            static_cast<int>(mh1_int(path, "weight_offset"));
        std::map<std::pair<long long, long long>, std::size_t> rows_by_key;
        const nlohmann::json& wigner = mh1_member(path, "sparse_wigner");
        const nlohmann::json& terms = mh1_member(wigner, "terms");
        if (!terms.is_array())
            reject(
                "MH1 radial contract path " + std::to_string(path_index)
                + " must carry sparse Wigner terms");
        const double path_weight = mh1_number(path, "path_weight");
        for (std::size_t term_index = 0; term_index < terms.size();
             ++term_index) {
            const nlohmann::json& term = terms[term_index];
            if (!term.is_object())
                reject(
                    "MH1 radial contract path " + std::to_string(path_index)
                    + " term " + std::to_string(term_index)
                    + " is not an object");
            const long long b = mh1_int(term, "b");
            const long long a = mh1_int(term, "a");
            const long long c = mh1_int(term, "c");
            const double coefficient = mh1_number(term, "coefficient");
            const auto existing = rows_by_key.find(std::make_pair(b, a));
            std::size_t slot;
            if (existing != rows_by_key.end()) {
                slot = existing->second;
            } else {
                Mh1RadialRow row;
                row.row = static_cast<int>(next_row);
                row.path = radial_path.index;
                row.lm1 = static_cast<int>(edge_offset + b);
                row.lm2 = static_cast<int>(source_offset / channels + a);
                radial_path.rows.push_back(row);
                slot = radial_path.rows.size() - 1;
                rows_by_key.emplace(std::make_pair(b, a), slot);
                ++next_row;
            }
            radial_path.rows[slot].terms.push_back(
                {static_cast<int>(output_offset / channels + c),
                 path_weight * coefficient});
        }
        if (radial_path.rows.empty())
            reject(
                "MH1 radial contract path " + std::to_string(path_index)
                + " projected to no rows");
        program.paths.push_back(std::move(radial_path));
    }
    std::vector<bool> covered(
        static_cast<std::size_t>(program.output_components), false);
    for (const Mh1RadialPath& path : program.paths)
        for (const Mh1RadialRow& row : path.rows)
            for (const Mh1RadialTerm& term : row.terms) {
                if (term.lme < 0 || term.lme >= program.output_components)
                    reject(
                        "MH1 radial term output component "
                        + std::to_string(term.lme)
                        + " is outside the channel-tied output components 0-"
                        + std::to_string(program.output_components - 1));
                covered[static_cast<std::size_t>(term.lme)] = true;
            }
    program.output_mask_identity =
        std::all_of(covered.begin(), covered.end(), [](bool value) {
            return value;
        });
    program.source_slots = mh1_radial_lmajor_slots(
        source_blocks, input_1, channels, "source");
    program.output_slots = mh1_radial_lmajor_slots(
        output_blocks, output, channels, "output");
    return program;
}

// ---------------------------------------------------------------------------
// Emitted helpers: spline packet evaluation and direct harmonic gradients
// (ports of jit_codegen._render_gpu_spline_helpers and
// _render_direct_harmonic_gradient_helper, CUDA coordinate form — double
// spline-point decoding, float polynomial evaluation).
// ---------------------------------------------------------------------------

std::string mh1_spline_helpers_source(const std::string& qualifier)
{
    std::ostringstream text;
    text << "#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)\n"
         << "using PointScalar = Scalar;\n"
         << "#else\n"
         << "using PointScalar = double;\n"
         << "#endif\n\n"
         << "struct EvaluationPoint {\n"
         << "    std::int32_t interval;\n"
         << "    PointScalar x;\n"
         << "    PointScalar xx;\n"
         << "    PointScalar xxx;\n"
         << "};\n"
         << "\n"
         << qualifier
         << "EvaluationPoint evaluation_point_inv_h(\n"
            "    const SymmetrixMh1RadialSplineV1& radial, double radius,\n"
            "    Scalar inv_h)\n"
            "{\n"
            "#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)\n"
            "    if constexpr (sizeof(Scalar) == 4) {\n"
            "        const float r = static_cast<float>(radius);\n"
            "        const float x0 = static_cast<float>(radial.x0);\n"
            "        const float h = static_cast<float>(radial.h);\n"
            "        std::int32_t interval = static_cast<std::int32_t>(\n"
            "            floorf((r - x0) * static_cast<float>(inv_h)));\n"
            "        float dx = (r - x0) - h * static_cast<float>(interval);\n"
            "        if (interval < 0) {\n"
            "            interval = 0;\n"
            "            dx = 0.0f;\n"
            "        } else if (interval >= static_cast<std::int32_t>(radial.intervals)) {\n"
            "            interval = static_cast<std::int32_t>(radial.intervals) - 1;\n"
            "            dx = h;\n"
            "        }\n"
            "        const Scalar x = static_cast<Scalar>(dx);\n"
            "        const Scalar xx = x * x;\n"
            "        return {interval, x, xx, xx * x};\n"
            "    } else {\n"
            "        std::int32_t interval = static_cast<std::int32_t>(\n"
            "            floor((radius - radial.x0) * static_cast<double>(inv_h)));\n"
            "        double dx = radius - radial.x0 - radial.h * interval;\n"
            "        if (interval < 0) {\n"
            "            interval = 0;\n"
            "            dx = 0.0;\n"
            "        } else if (interval >= static_cast<std::int32_t>(radial.intervals)) {\n"
            "            interval = static_cast<std::int32_t>(radial.intervals) - 1;\n"
            "            dx = radial.h;\n"
            "        }\n"
            "        const Scalar x = static_cast<Scalar>(dx);\n"
            "        const Scalar xx = x * x;\n"
            "        return {interval, x, xx, xx * x};\n"
            "    }\n"
            "#else\n"
            "    (void)inv_h;\n"
            "    std::int32_t interval = static_cast<std::int32_t>(\n"
            "        floor((radius - radial.x0) / radial.h));\n"
            "    double x = radius - radial.x0 - radial.h * interval;\n"
            "    if (interval < 0) {\n"
            "        interval = 0;\n"
            "        x = 0.0;\n"
            "    } else if (interval >= static_cast<std::int32_t>(radial.intervals)) {\n"
            "        interval = static_cast<std::int32_t>(radial.intervals) - 1;\n"
            "        x = radial.h;\n"
            "    }\n"
            "    const double xx = x * x;\n"
            "    return {interval, x, xx, xx * x};\n"
            "#endif\n"
            "}\n"
            "\n"
         << qualifier
         << "EvaluationPoint evaluation_point(\n"
            "    const SymmetrixMh1RadialSplineV1& radial, double radius)\n"
            "{\n"
            "    return evaluation_point_inv_h(\n"
            "        radial, radius, Scalar(1) / static_cast<Scalar>(radial.h));\n"
            "}\n"
            "\n"
         << qualifier
         << "std::size_t radial_index(\n"
            "    const SymmetrixMh1RadialSplineV1& radial,\n"
            "    std::int32_t edge_type,\n"
            "    std::int32_t interval,\n"
            "    std::int32_t coefficient,\n"
            "    std::int32_t function)\n"
            "{\n"
            "    return (((static_cast<std::size_t>(edge_type) * radial.intervals + interval)\n"
            "        * 4u + coefficient) * radial.functions + function);\n"
            "}\n"
            "\n"
         << qualifier
         << "Scalar evaluate_radial(\n"
            "    const SymmetrixMh1RadialSplineV1& radial,\n"
            "    std::int32_t edge_type,\n"
            "    const EvaluationPoint& point,\n"
            "    std::int32_t function)\n"
            "{\n"
            "    const Scalar c0 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 0, function)];\n"
            "    const Scalar c1 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 1, function)];\n"
            "    const Scalar c2 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 2, function)];\n"
            "    const Scalar c3 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 3, function)];\n"
            "    return c0 + c1 * static_cast<Scalar>(point.x)\n"
            "        + c2 * static_cast<Scalar>(point.xx)\n"
            "        + c3 * static_cast<Scalar>(point.xxx);\n"
            "}\n"
            "\n"
         << qualifier
         << "void evaluate_radial(\n"
            "    const SymmetrixMh1RadialSplineV1& radial,\n"
            "    std::int32_t edge_type,\n"
            "    const EvaluationPoint& point,\n"
            "    std::int32_t function,\n"
            "    Scalar& value,\n"
            "    Scalar& derivative)\n"
            "{\n"
            "    const Scalar c0 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 0, function)];\n"
            "    const Scalar c1 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 1, function)];\n"
            "    const Scalar c2 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 2, function)];\n"
            "    const Scalar c3 = static_cast<const Scalar*>(radial.coefficients)[radial_index(radial, edge_type, point.interval, 3, function)];\n"
            "    value = c0 + c1 * static_cast<Scalar>(point.x)\n"
            "        + c2 * static_cast<Scalar>(point.xx)\n"
            "        + c3 * static_cast<Scalar>(point.xxx);\n"
            "    derivative = c1 + c2 * static_cast<Scalar>(PointScalar(2) * point.x)\n"
            "        + c3 * static_cast<Scalar>(PointScalar(3) * point.xx);\n"
            "}\n";
    return text.str();
}

std::string mh1_harmonic_gradients_source(
    const std::string& qualifier, long long edge_harmonics)
{
    if (edge_harmonics != 1 && edge_harmonics != 4
        && edge_harmonics != 9 && edge_harmonics != 16)
        reject(
            "MH1 radial direct harmonic gradients require an l_max from 0 "
            "through 3 (edge harmonics 1, 4, 9, or 16), got "
            + std::to_string(edge_harmonics));
    // The upstream precontracted spherical-harmonic gradient recurrence:
    // the same constant table the Python emitter writes for every degree it
    // accepts (the values are upstream constants, not model data), with the
    // output loop bounds the only degree-dependent text.
    const long long twice = 2 * edge_harmonics;
    return qualifier
         + "void direct_harmonic_gradients(\n"
           "    const void* coordinates,\n"
           "    unsigned int coordinate_scalar_size,\n"
           "    unsigned int coordinates_are_unit,\n"
           "    std::size_t coordinate_offset,\n"
           "    double radius,\n"
           "    Scalar* gradients)\n"
           "{\n"
           "    Scalar ux;\n"
           "    Scalar uy;\n"
           "    Scalar uz;\n"
           "    if (coordinates_are_unit != 0) {\n"
           "        if (coordinate_scalar_size == sizeof(float)) {\n"
           "            const auto* values = static_cast<const float*>(coordinates);\n"
           "            ux = static_cast<Scalar>(values[coordinate_offset]);\n"
           "            uy = static_cast<Scalar>(values[coordinate_offset + 1]);\n"
           "            uz = static_cast<Scalar>(values[coordinate_offset + 2]);\n"
           "        } else {\n"
           "            const auto* values = static_cast<const double*>(coordinates);\n"
           "            ux = static_cast<Scalar>(values[coordinate_offset]);\n"
           "            uy = static_cast<Scalar>(values[coordinate_offset + 1]);\n"
           "            uz = static_cast<Scalar>(values[coordinate_offset + 2]);\n"
           "        }\n"
           "    } else {\n"
           "        const auto* values = static_cast<const double*>(coordinates);\n"
           "        const Scalar inverse_radius = Scalar(1)/static_cast<Scalar>(radius);\n"
           "        ux = static_cast<Scalar>(values[coordinate_offset])*inverse_radius;\n"
           "        uy = static_cast<Scalar>(values[coordinate_offset + 1])*inverse_radius;\n"
           "        uz = static_cast<Scalar>(values[coordinate_offset + 2])*inverse_radius;\n"
           "    }\n"
           "#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)\n"
           "    const Scalar norm2 = ux*ux + uy*uy + uz*uz;\n"
           "    Scalar inverse_norm;\n"
           "    if constexpr (sizeof(Scalar) == 4) {\n"
           "        inverse_norm = static_cast<Scalar>(rsqrtf(static_cast<float>(norm2)));\n"
           "    } else {\n"
           "        inverse_norm = Scalar(1)/sqrt(static_cast<double>(norm2));\n"
           "    }\n"
           "#else\n"
           "    const Scalar inverse_norm = Scalar(1)/sqrt(ux*ux + uy*uy + uz*uz);\n"
           "#endif\n"
           "    const Scalar x = uz*inverse_norm;\n"
           "    const Scalar y = ux*inverse_norm;\n"
           "    const Scalar z = uy*inverse_norm;\n"
           "    const Scalar x2 = x*x;\n"
           "    const Scalar y2 = y*y;\n"
           "    const Scalar z2 = z*z;\n"
           "    Scalar sph[16];\n"
           "    Scalar dx[16];\n"
           "    Scalar dy[16];\n"
           "    Scalar dz[16];\n"
           "    sph[0] = Scalar(0.282094791773878);\n"
           "    sph[1] = Scalar(0.48860251190292)*y;\n"
           "    sph[2] = Scalar(0.48860251190292)*z;\n"
           "    sph[3] = Scalar(0.48860251190292)*x;\n"
           "    const Scalar l2_tmp = Scalar(2.23606797749979)*x;\n"
           "    sph[4] = l2_tmp*sph[1];\n"
           "    sph[7] = l2_tmp*sph[2];\n"
           "    sph[5] = Scalar(2.23606797749979)*z*sph[1];\n"
           "    sph[6] = -Scalar(0.315391565252520)*(x2+y2-Scalar(2)*z2);\n"
           "    sph[8] = Scalar(0.54627421529604)*(x2-y2);\n"
           "    sph[9] = -Scalar(0.59004358992664)*y*(y2-Scalar(3)*x2);\n"
           "    sph[10] = Scalar(2.64575131106459)*z*sph[4];\n"
           "    const Scalar l3_tmp =\n"
           "        -Scalar(0.457045799464466)*(x2+y2-Scalar(4)*z2);\n"
           "    sph[11] = y*l3_tmp;\n"
           "    sph[13] = x*l3_tmp;\n"
           "    sph[12] = -Scalar(1.49270533036046)*z\n"
           "        *(z2-Scalar(2.37799637856361)*sph[6]);\n"
           "    sph[14] = Scalar(1.44530572132028)*z*(x2-y2);\n"
           "    sph[15] = Scalar(0.59004358992664)*x*(x2-Scalar(3)*y2);\n"
           "    dx[0] = dy[0] = dz[0] = Scalar(0);\n"
           "    dx[1] = dx[2] = Scalar(0);\n"
           "    dx[3] = Scalar(0.48860251190292);\n"
           "    dy[1] = Scalar(0.48860251190292);\n"
           "    dy[2] = dy[3] = Scalar(0);\n"
           "    dz[1] = Scalar(0);\n"
           "    dz[2] = Scalar(0.48860251190292);\n"
           "    dz[3] = Scalar(0);\n"
           "    dx[4] = Scalar(2.23606797749979)*sph[1];\n"
           "    dx[5] = Scalar(0);\n"
           "    dx[6] = -Scalar(1.29099444873581)*sph[3];\n"
           "    dx[7] = Scalar(2.23606797749979)*sph[2];\n"
           "    dx[8] = Scalar(2.23606797749979)*sph[3];\n"
           "    dy[4] = -Scalar(1.73205080756888)*dx[6];\n"
           "    dy[5] = dx[7];\n"
           "    dy[6] = -Scalar(0.577350269189626)*dx[4];\n"
           "    dy[7] = Scalar(0);\n"
           "    dy[8] = -dx[4];\n"
           "    dz[4] = dz[8] = Scalar(0);\n"
           "    dz[5] = dx[4];\n"
           "    dz[6] = Scalar(1.15470053837925)*dx[7];\n"
           "    dz[7] = dy[4];\n"
           "    dx[9] = Scalar(3.24037034920393)*sph[4];\n"
           "    dx[10] = Scalar(2.64575131106459)*sph[5];\n"
           "    dx[11] = -Scalar(0.83666002653408)*sph[4];\n"
           "    dx[12] = -Scalar(2.04939015319192)*sph[7];\n"
           "    dx[13] = Scalar(0.91409159892893)\n"
           "        *(y2-z2+Scalar(4.75599275712721)*sph[6]);\n"
           "    dx[14] = Scalar(2.64575131106459)*sph[7];\n"
           "    dx[15] = Scalar(3.24037034920393)*sph[8];\n"
           "    dy[9] = dx[15];\n"
           "    dy[10] = dx[14];\n"
           "    dy[11] = -Scalar(0.91409159892893)\n"
           "        *(y2-z2-Scalar(1.58533091904240)*sph[6]);\n"
           "    dy[12] = -Scalar(2.04939015319192)*sph[5];\n"
           "    dy[13] = -Scalar(0.83666002653408)*sph[4];\n"
           "    dy[14] = -dx[10];\n"
           "    dy[15] = -dx[9];\n"
           "    dz[9] = Scalar(0);\n"
           "    dz[10] = Scalar(2.64575131106459)*sph[4];\n"
           "    dz[11] = Scalar(3.34664010613630)*sph[5];\n"
           "    dz[12] = Scalar(3.54964786985977)*sph[6];\n"
           "    dz[13] = Scalar(3.34664010613630)*sph[7];\n"
           "    dz[14] = Scalar(2.64575131106459)*sph[8];\n"
           "    dz[15] = Scalar(0);\n"
           "    const Scalar scale = Scalar(3.5449077018110318)\n"
           "        *inverse_norm/static_cast<Scalar>(radius);\n"
           "    for (std::int32_t lm = 0; lm < " + std::to_string(edge_harmonics)
         + "; ++lm) {\n"
           "        const Scalar radial = dx[lm]*x + dy[lm]*y + dz[lm]*z;\n"
           "        const Scalar gx = (dx[lm]-x*radial)*scale;\n"
           "        const Scalar gy = (dy[lm]-y*radial)*scale;\n"
           "        const Scalar gz = (dz[lm]-z*radial)*scale;\n"
           "        gradients[lm] = gy;\n"
           "        gradients[" + std::to_string(edge_harmonics)
         + "+lm] = gz;\n"
           "        gradients[" + std::to_string(2 * edge_harmonics)
         + "+lm] = gx;\n"
           "    }\n"
           "}\n";
}

std::string mh1_forward_receiver_source(
    const Mh1RadialProgram& program, const std::string& qualifier)
{
    const auto channels = program.channels;
    std::vector<int> harmonics;
    for (const Mh1RadialPath& path : program.paths)
        for (const Mh1RadialRow& row : path.rows) {
            if (std::find(harmonics.begin(), harmonics.end(), row.lm1)
                == harmonics.end())
                harmonics.push_back(row.lm1);
        }

    std::string harmonic_fields;
    std::string harmonic_stores;
    for (int lm1 : harmonics) {
        harmonic_fields += "    Scalar harmonic_" + std::to_string(lm1) + ";\n";
        harmonic_stores += "    state.harmonic_" + std::to_string(lm1)
            + " = static_cast<const Scalar*>(args->harmonics_values)[state.edge_offset + "
            + std::to_string(lm1) + "];\n";
    }

    std::string declarations;
    std::string totals;
    std::string folds;
    std::string stores;
    for (long long lme = 0; lme < program.output_components; ++lme) {
        const std::string index = std::to_string(lme);
        declarations += "        Scalar value_" + index + " = Scalar(0);\n";
        totals += "    Scalar total_" + index + " = Scalar(0);\n";
        folds += "        if (block == 0) total_" + index + " = value_" + index
            + ";\n        else total_" + index + " = total_" + index
            + " + value_" + index + ";\n";
        stores += "        output[" + mh1_radial_lmajor_index(
                program.output_slots[static_cast<std::size_t>(lme)],
                "receiver", "args->num_nodes", "channel")
            + "] = total_" + index + ";\n";
    }

    std::string blocks;
    for (std::size_t path_index = 0; path_index < program.paths.size();
         ++path_index) {
        const Mh1RadialPath& path = program.paths[path_index];
        blocks += "            const Scalar radial_" + std::to_string(path_index)
            + " = evaluate_radial(args->radial, state.edge_type, point, "
            + std::to_string(path.weight_offset) + " + channel);\n";
        for (const Mh1RadialRow& row : path.rows) {
            blocks += "            const Scalar product_" + std::to_string(row.row)
                + " = radial_" + std::to_string(path_index) + "\n"
                + "                * state.harmonic_" + std::to_string(row.lm1) + "\n"
                + "                * static_cast<const Scalar*>(args->neighbor_features)["
                + mh1_radial_source_index(program,
                    program.source_slots[static_cast<std::size_t>(row.lm2)],
                    "state.source", "args->num_nodes", "channel")
                + "];\n";
            for (const Mh1RadialTerm& term : row.terms) {
                const std::string mask =
                    program.output_mask_identity
                    ? std::string()
                    : "\n                * static_cast<const Scalar*>(args->output_mask)["
                        + std::to_string(term.lme) + " * "
                        + std::to_string(channels) + " + channel]";
                blocks += "            value_" + std::to_string(term.lme)
                    + " += " + mh1_scalar_literal(term.coefficient) + "\n"
                    + "                * product_" + std::to_string(row.row)
                    + mask + ";\n";
            }
        }
    }

    std::ostringstream text;
    text << "constexpr std::int32_t mh1_radial_forward_threads = "
         << 32 * ((channels + 31) / 32) << ";\n"
            "constexpr std::int32_t mh1_radial_edge_tile = 64;\n\n"
            "struct __align__(16) Mh1RadialForwardEdge {\n"
         << harmonic_fields
         << "    Scalar x;\n    Scalar xx;\n    Scalar xxx;\n"
            "    std::size_t edge_offset;\n"
            "    std::int32_t edge;\n"
            "    std::int32_t source;\n"
            "    std::int32_t edge_type;\n"
            "    std::int32_t interval;\n"
            "};\n\n"
         << qualifier << "void mh1_radial_stage_forward(\n"
            "    const SymmetrixMh1RadialForwardArgsV1* args,\n"
            "    const std::int32_t receiver_type, const std::int64_t edge,\n"
            "    const Scalar inv_h, Mh1RadialForwardEdge& state)\n"
            "{\n"
            "    state.edge = static_cast<std::int32_t>(edge);\n"
            "    state.source = args->neigh_indices[edge];\n"
            "    state.edge_offset = static_cast<std::size_t>(edge) * "
         << program.edge_harmonics << ";\n"
         << "    state.edge_type = args->neigh_types[edge]\n"
            "        * static_cast<std::int32_t>(args->active_type_count) + receiver_type;\n"
            "    const EvaluationPoint point = evaluation_point_inv_h(args->radial, args->radius[edge], inv_h);\n"
            "    state.interval = point.interval;\n"
            "    state.x = static_cast<Scalar>(point.x);\n    state.xx = static_cast<Scalar>(point.xx);\n    state.xxx = static_cast<Scalar>(point.xxx);\n"
         << harmonic_stores << "}\n\n"
         << qualifier << "void mh1_radial_forward_receiver(\n"
            "    const SymmetrixMh1RadialForwardArgsV1* args,\n"
            "    const std::int32_t receiver, const std::int32_t channel,\n"
            "    const bool active, Mh1RadialForwardEdge* tile, Scalar* output)\n"
            "{\n"
         << totals
         << "    Scalar density_total = Scalar(0);\n"
            "    const std::int32_t receiver_type = args->node_types[receiver];\n"
            "    const Scalar inv_h = Scalar(1) / static_cast<Scalar>(args->radial.h);\n"
            "    const std::int64_t edge_begin = args->first_neigh[receiver];\n"
            "    const std::int64_t edge_end = edge_begin + args->num_neigh[receiver];\n"
            "    const std::int64_t edge_block_size = args->edge_block_size == 0\n"
            "        ? args->num_edges : static_cast<std::int64_t>(args->edge_block_size);\n"
            "    if (edge_end > edge_begin && edge_block_size > 0) {\n"
            "    const std::int64_t first_block = edge_begin / edge_block_size;\n"
            "    const std::int64_t last_block = (edge_end - 1) / edge_block_size;\n"
            "    for (std::int64_t block = first_block; block <= last_block; ++block) {\n"
         << declarations
         << "        Scalar density = Scalar(0);\n"
            "        const std::int64_t clipped_begin = edge_begin > block * edge_block_size\n"
            "            ? edge_begin : block * edge_block_size;\n"
            "        const std::int64_t clipped_end = edge_end < (block + 1) * edge_block_size\n"
            "            ? edge_end : (block + 1) * edge_block_size;\n"
            "        for (std::int64_t tile_begin = clipped_begin;\n"
            "             tile_begin < clipped_end; tile_begin += mh1_radial_edge_tile) {\n"
            "            const std::int32_t count = static_cast<std::int32_t>(\n"
            "                clipped_end - tile_begin < mh1_radial_edge_tile\n"
            "                    ? clipped_end - tile_begin : mh1_radial_edge_tile);\n"
            "            for (std::int32_t slot = static_cast<std::int32_t>(threadIdx.x);\n"
            "                 slot < count; slot += static_cast<std::int32_t>(blockDim.x))\n"
            "                mh1_radial_stage_forward(args, receiver_type, tile_begin + slot, inv_h, tile[slot]);\n"
            "            __syncthreads();\n"
            "            if (active) {\n"
            "            for (std::int32_t slot = 0; slot < count; ++slot) {\n"
            "                const Mh1RadialForwardEdge& state = tile[slot];\n"
            "                const PointScalar sx_pt = static_cast<PointScalar>(state.x);\n"
            "                const PointScalar xx = sx_pt * sx_pt;\n"
            "                const EvaluationPoint point = {\n"
            "                    state.interval, sx_pt, xx, xx * sx_pt};\n"
            "                if (channel == 0) density += evaluate_radial(\n"
            "                    args->radial, state.edge_type, point, "
         << program.density_function << ");\n"
         << blocks
         << "            }\n            }\n"
            "            __syncthreads();\n"
            "        }\n"
         << folds
         << "        if (channel == 0) {\n"
            "            if (block == 0) density_total = density;\n"
            "            else density_total = density_total + density;\n"
            "        }\n"
            "    }\n    }\n"
            "    if (active) {\n"
         << stores
         << "        if (channel == 0)\n"
            "            static_cast<Scalar*>(args->node_density)[receiver] += density_total;\n"
            "    }\n"
            "}\n";
    return text.str();
}

// ---------------------------------------------------------------------------
// Host channel-block forward owner: the same per-(receiver, channel) math and
// the same ascending per-channel edge/block/path/row/term order, with the
// channel-invariant per-edge state (source, offsets, types, spline point, and
// edge harmonics) hoisted out of a `mh1_radial_channel_block`-lane loop. Every
// lane keeps an independent accumulator, so the emitted float32 association
// per channel is the monolith's; the density sum stays channel 0's and is
// written once per receiver. The channel-0 lane block still owns the density
// and only intersecting 1024-edge blocks are visited.
// ---------------------------------------------------------------------------

std::string mh1_forward_owner_host_source(const Mh1RadialProgram& program)
{
    const auto channels = program.channels;
    const auto edge_harmonics = program.edge_harmonics;
    const auto source_harmonics = program.source_harmonics;
    const auto output_components = program.output_components;

    std::string totals;
    std::string zero_totals;
    std::string values;
    std::string zero_values;
    std::string accumulations;
    std::string stores;
    for (long long lme = 0; lme < output_components; ++lme) {
        const std::string index = std::to_string(lme);
        totals += "    Scalar total_" + index + "[mh1_radial_channel_block];\n";
        zero_totals += "        total_" + index + "[lane] = Scalar(0);\n";
        values += "        Scalar value_" + index
            + "[mh1_radial_channel_block];\n";
        zero_values += "            value_" + index + "[lane] = Scalar(0);\n";
        accumulations += "            if (block_begin == 0) total_" + index
            + "[lane] = value_" + index + "[lane];\n"
              "            else total_"
            + index + "[lane] = total_" + index + "[lane] + value_" + index
            + "[lane];\n";
        stores += "        output[" + mh1_radial_lmajor_index(
                program.output_slots[static_cast<std::size_t>(lme)],
                "receiver", "args->num_nodes", "(channel_begin + lane)")
            + "] = total_" + index + "[lane];\n";
    }
    totals += "    Scalar density_total = Scalar(0);\n";

    // One declaration per distinct edge harmonic, in first-appearance order;
    // the load is channel-invariant, so every lane and path reuses it.
    std::string harmonic_declarations;
    {
        std::vector<int> harmonics;
        for (const Mh1RadialPath& path : program.paths)
            for (const Mh1RadialRow& row : path.rows) {
                bool found = false;
                for (int existing : harmonics)
                    if (existing == row.lm1) {
                        found = true;
                        break;
                    }
                if (!found) harmonics.push_back(row.lm1);
            }
        for (int lm1 : harmonics)
            harmonic_declarations += "        const Scalar harmonic_value_"
                + std::to_string(lm1) + " =\n"
                  "            static_cast<const Scalar*>(args->harmonics_values)[edge_offset + "
                + std::to_string(lm1) + "];\n";
    }

    // Choose the owner or halo address once per edge. A conditional
    // inside the SIMD loop changes contraction of the FP32 arithmetic
    // even for purely local graphs with no remote sources.
    std::string source_bases;
    std::vector<bool> declared(static_cast<std::size_t>(source_harmonics));
    std::string blocks;
    for (std::size_t path_index = 0; path_index < program.paths.size();
         ++path_index) {
        const Mh1RadialPath& path = program.paths[path_index];
        std::string statements =
            "                const Scalar radial_" + std::to_string(path_index)
            + " = evaluate_radial(\n"
              "                    args->radial, edge_type, point, "
            + std::to_string(path.weight_offset) + " + channel);\n";
        for (const Mh1RadialRow& row : path.rows) {
            const auto lm = static_cast<std::size_t>(row.lm2);
            const auto base = "source_base_" + std::to_string(lm);
            if (!declared[lm]) {
                declared[lm] = true;
                source_bases += "        const std::size_t " + base + " = "
                    + mh1_radial_source_index(program, program.source_slots[lm],
                        "source", "args->num_nodes", "0") + ";\n";
            }
            statements += "                const Scalar product_"
                + std::to_string(row.row) + " = radial_"
                + std::to_string(path_index) + "\n"
                          + "                    * harmonic_value_"
                + std::to_string(row.lm1) + "\n"
                          + "                    * static_cast<const Scalar*>(args->neighbor_features)["
                + base + " + channel];\n";
            for (const Mh1RadialTerm& term : row.terms) {
                const std::string mask =
                    program.output_mask_identity
                    ? std::string()
                    : "\n                    * static_cast<const Scalar*>(args->output_mask)["
                        + std::to_string(term.lme) + " * "
                        + std::to_string(channels) + " + channel]";
                statements += "                value_" + std::to_string(term.lme)
                    + "[lane] += " + mh1_scalar_literal(term.coefficient) + "\n"
                              "                    * product_"
                    + std::to_string(row.row) + mask + ";\n";
            }
        }
        blocks += statements;
    }

    const std::string density_update =
        "\n            if (channel_begin == 0)\n"
        "                density += evaluate_radial(\n"
        "                    args->radial, edge_type, point, "
        + std::to_string(program.density_function) + ");";
    const std::string density_store =
        "\n    if (channel_begin == 0) static_cast<Scalar*>(args->node_density)[receiver] += density_total;";

    std::ostringstream text;
    text << "void mh1_radial_forward_owner_block(\n"
         << "    const SymmetrixMh1RadialForwardArgsV1* args,\n"
         << "    std::int32_t receiver,\n"
         << "    std::int32_t channel_begin,\n"
         << "    std::int32_t lane_count,\n"
         << "    Scalar* output)\n"
         << "{\n"
         << totals
         << "    for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
         << zero_totals
         << "    }\n"
         << "    const std::int32_t receiver_type =\n"
            "        args->node_types[receiver];\n"
         << "    const std::int64_t edge_begin = args->first_neigh[receiver];\n"
            "    const std::int64_t edge_end = edge_begin + args->num_neigh[receiver];\n"
            "    const std::int64_t edge_block_size = args->edge_block_size == 0\n"
            "        ? args->num_edges\n"
            "        : static_cast<std::int64_t>(args->edge_block_size);\n"
            "    if (edge_end > edge_begin && edge_block_size > 0) {\n"
            "    const std::int64_t first_block = edge_begin / edge_block_size;\n"
            "    const std::int64_t last_block = (edge_end - 1) / edge_block_size;\n"
            "    for (std::int64_t block = first_block;\n"
            "         block <= last_block; ++block) {\n"
         << "        const std::int64_t block_begin = block * edge_block_size;\n"
            "        const std::int64_t block_end = (block + 1) * edge_block_size;\n"
            "        const std::int64_t clipped_begin =\n"
            "            edge_begin > block_begin ? edge_begin : block_begin;\n"
            "        const std::int64_t clipped_end =\n"
            "            edge_end < block_end ? edge_end : block_end;\n"
            "        MH1_RADIAL_BLOCK_VISIT();\n"
         << values
         << "        Scalar density = Scalar(0);\n"
         << "        for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
         << zero_values
         << "        }\n"
         << "        for (std::int64_t edge = clipped_begin;\n"
            "             edge < clipped_end; ++edge) {\n"
            "        const std::int32_t source = args->neigh_indices[edge];\n"
         << source_bases
         << "        const std::size_t edge_offset =\n"
            "            static_cast<std::size_t>(edge) * "
         << edge_harmonics << ";\n"
         << "        const std::int32_t source_type = args->neigh_types[edge];\n"
         << "        const std::int32_t edge_type =\n"
            "            source_type * static_cast<std::int32_t>(args->active_type_count)\n"
            "            + receiver_type;\n"
         << "        const EvaluationPoint point = evaluation_point(\n"
            "            args->radial, args->radius[edge]);\n"
         << "        MH1_RADIAL_EDGE_SETUP();\n"
         << harmonic_declarations
         << density_update << "\n"
         << "        for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
            "            const std::int32_t channel = channel_begin + lane;\n"
            "            MH1_RADIAL_CHANNEL_LANE();\n"
         << blocks << "        }\n"
         << "        }\n"
         << "        for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
         << accumulations
         << "        }\n"
         << "        if (channel_begin == 0) {\n"
            "            if (block_begin == 0) density_total = density;\n"
            "            else density_total = density_total + density;\n"
            "        }\n"
            "    }\n    }\n"
         << "    for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
         << stores
         << "    }\n"
         << density_store << "\n"
         << "}\n";
    return text.str();
}

// ---------------------------------------------------------------------------
// M4.1 layer-0 factored forward. The runtime spline table is the Task-1
// [source][receiver][interval][coefficient][NB+1] basis. One receiver owner
// writes contiguous Phi0_l[(node*(2l+1)+m)*K0 + source*NB + column] rows;
// column NB is consumed only for density. There is deliberately no source
// feature, output-mask, or message access on this route. All active-set sizes
// (T, NB, K0) come from the launch/table structs, never rendered literals.
//
// A thread owns Phi0 columns (`source*NB + function`) and keeps the column's
// whole edge-harmonic accumulator block in registers, so one staged-edge pass
// evaluates each matching (edge, function) spline once and reuses it across
// every harmonic instead of rescanning the receiver CSR per harmonic. The
// device target stages the receiver's edges in `mh1_radial_edge_tile` batches
// (the legacy forward's cooperative pattern: decode the spline point and load
// the normalized harmonics once per edge, then synchronize); the Host target
// reads one edge at a time, because a Host owner walks every column serially.
// ---------------------------------------------------------------------------

std::string mh1_factored_r0_forward_staging_source(
    const Mh1RadialProgram& program, const std::string& qualifier)
{
    const auto edge_harmonics = program.edge_harmonics;
    std::string harmonic_loads;
    for (long long lm = 0; lm < edge_harmonics; ++lm)
        harmonic_loads += "    state.harmonic[" + std::to_string(lm)
            + "] = harmonics[" + std::to_string(lm) + "];\n";
    std::ostringstream text;
    text << "struct __align__(16) Mh1FactoredR0ForwardEdge {\n"
            "    Scalar harmonic["
         << edge_harmonics
         << "];\n"
            "    Scalar x;\n"
            "    std::int32_t interval;\n"
            "    std::int32_t source_type;\n"
            "};\n"
            "\n"
         << qualifier
         << "void mh1_factored_r0_forward_stage(\n"
            "    const SymmetrixMh1RadialForwardArgsV1* args,\n"
            "    const std::int64_t edge, const Scalar inv_h,\n"
            "    Mh1FactoredR0ForwardEdge& state)\n"
            "{\n"
            "    state.source_type = args->neigh_types[edge];\n"
            "    const EvaluationPoint point = evaluation_point_inv_h(\n"
            "        args->radial, args->radius[edge], inv_h);\n"
            "    state.interval = point.interval;\n"
            "    state.x = static_cast<Scalar>(point.x);\n"
            "    const Scalar* const harmonics =\n"
            "        static_cast<const Scalar*>(args->harmonics_values)\n"
            "        + static_cast<std::size_t>(edge) * "
         << edge_harmonics << ";\n" << harmonic_loads << "}\n";
    return text.str();
}

// The SM120 factored r0 forward follows upstream `k_Phi0`: one warp owns one
// receiver, `blockDim.x/32` receivers per block, and `grid.y` selects the
// source type from Task 1a's pair-type segmentation. A lane owns the basis
// columns `lane + 32*c` of its warp's receiver; the prepared basis width is
// padded to a multiple of 32 and rejected above 96, so at most three. Every
// harmonic accumulator of those columns stays in registers, and the warp
// stages 32 of the receiver's type-range edges at a time in its own shared
// slot with `__syncwarp` only. The Phi0 store index and the per-block density
// fold keep the pre-change arithmetic.
//
// The 32-lane staging and the per-warp shared slot are CUDA-warp shaped: a
// wave64 gfx target puts two receivers in one wavefront, where the no-argument
// `__syncwarp` is a whole-wavefront barrier. HIP refuses factored launches,
// but hipRTC compiles both entries together and requires a 64-bit mask.
std::string mh1_factored_r0_forward_device_source(
    const Mh1RadialProgram& program, const std::string& qualifier,
    std::string_view shuffle_mask)
{
    const long long edge_harmonics = program.edge_harmonics;
    const long long level_count = static_cast<long long>(
        std::llround(std::sqrt(static_cast<double>(edge_harmonics))));
    if (level_count * level_count != edge_harmonics)
        reject("MH1 factored r0 requires square edge-harmonic extent");

    std::string accumulate;
    for (long long lm = 0; lm < edge_harmonics; ++lm)
        accumulate += "                    acc[c][" + std::to_string(lm)
            + "] += radial * s_h[" + std::to_string(lm) + "];\n";
    const std::string zero_accumulators = "                acc[c][lm] = Scalar(0);\n";

    std::string stores = "            std::size_t level_offset = 0;\n";
    for (long long level = 0; level < level_count; ++level) {
        const long long rows = 2 * level + 1;
        if (level > 0)
            stores += "            level_offset += static_cast<std::size_t>(\n"
                      "                args->num_nodes) * "
                + std::to_string(2 * level - 1) + " * k0;\n";
        for (long long m = 0; m < rows; ++m)
            stores += "            output[level_offset\n"
                      "                + (static_cast<std::size_t>(receiver) * "
                + std::to_string(rows) + " + " + std::to_string(m) + ") * k0\n"
                      "                + column] = acc[c]["
                + std::to_string(level * level + m) + "];\n";
    }

    std::ostringstream text;
    text << mh1_factored_r0_forward_staging_source(program, qualifier)
         << "\n"
         << "constexpr std::int32_t mh1_factored_r0_forward_threads = "
         << mh1_pipeline::mh1_factored_r0_forward_max_threads << ";\n"
            "constexpr std::int32_t mh1_factored_r0_forward_warps =\n"
            "    mh1_factored_r0_forward_threads / 32;\n"
            "constexpr std::int32_t mh1_factored_r0_forward_stage_edges = 32;\n"
            "constexpr std::int32_t mh1_factored_r0_forward_basis_blocks =\n"
            "    (96 + 31) / 32;\n"
            "\n"
         << qualifier << "void mh1_factored_r0_forward_receiver(\n"
            "    const SymmetrixMh1RadialForwardArgsV1* args,\n"
            "    const std::int32_t receiver, const std::int32_t lane,\n"
            "    Scalar* output)\n"
            "{\n"
            "    __shared__ Mh1FactoredR0ForwardEdge stage[mh1_factored_r0_forward_warps][mh1_factored_r0_forward_stage_edges];\n"
            "    const std::int32_t warp =\n"
            "        static_cast<std::int32_t>(threadIdx.x) >> 5;\n"
            "    const std::int32_t active_type_count =\n"
            "        static_cast<std::int32_t>(args->active_type_count);\n"
            "    const std::int32_t basis_width =\n"
            "        static_cast<std::int32_t>(args->radial.functions) - 1;\n"
            "    const std::int32_t k0 = active_type_count * basis_width;\n"
            "    const std::int32_t receiver_type = args->node_types[receiver];\n"
            "    const std::int32_t stride = active_type_count + 1;\n"
            "    const Scalar inv_h = Scalar(1) / static_cast<Scalar>(args->radial.h);\n"
            "    for (std::int32_t source_type =\n"
            "             static_cast<std::int32_t>(blockIdx.y);\n"
            "         source_type < active_type_count;\n"
            "         source_type += static_cast<std::int32_t>(gridDim.y)) {\n"
            "        Scalar acc[mh1_factored_r0_forward_basis_blocks]["
         << edge_harmonics
         << "];\n"
            "        for (std::int32_t c = 0; c < mh1_factored_r0_forward_basis_blocks; ++c)\n"
            "            for (std::int32_t lm = 0; lm < "
         << edge_harmonics
         << "; ++lm)\n"
         << zero_accumulators
         << "        Scalar density_type = Scalar(0);\n"
            "        const std::int32_t edge_type =\n"
            "            source_type * active_type_count + receiver_type;\n"
            "        const std::int64_t type_begin = args->type_offsets[\n"
            "            static_cast<std::int64_t>(receiver) * stride + source_type];\n"
            "        const std::int64_t type_end = args->type_offsets[\n"
            "            static_cast<std::int64_t>(receiver) * stride + source_type + 1];\n"
            "        for (std::int64_t slot_begin = type_begin;\n"
            "             slot_begin < type_end;\n"
            "             slot_begin += mh1_factored_r0_forward_stage_edges) {\n"
            "            const std::int32_t count = static_cast<std::int32_t>(\n"
            "                type_end - slot_begin < mh1_factored_r0_forward_stage_edges\n"
            "                    ? type_end - slot_begin : mh1_factored_r0_forward_stage_edges);\n"
            "            __syncwarp();\n"
            "            if (slot_begin + lane < type_end)\n"
            "                mh1_factored_r0_forward_stage(\n"
            "                    args, args->type_edges[slot_begin + lane], inv_h,\n"
            "                    stage[warp][lane]);\n"
            "            __syncwarp();\n"
            "            if (lane < count) {\n"
            "                const Mh1FactoredR0ForwardEdge& ds = stage[warp][lane];\n"
            "                const Scalar dxx = ds.x * ds.x;\n"
            "                const EvaluationPoint dpt = {ds.interval, ds.x, dxx, dxx * ds.x};\n"
            "                density_type += evaluate_radial(\n"
            "                    args->radial, edge_type, dpt, basis_width);\n"
            "            }\n"
            "            for (std::int32_t offset = 0; offset < count; ++offset) {\n"
            "                const Mh1FactoredR0ForwardEdge& state = stage[warp][offset];\n"
            "                const Scalar sx = state.x;\n"
            "                const std::size_t fn_stride = args->radial.functions;\n"
            "                const Scalar* const blk =\n"
            "                    static_cast<const Scalar*>(args->radial.coefficients)\n"
            "                    + (static_cast<std::size_t>(edge_type) * args->radial.intervals\n"
            "                        + state.interval) * 4u * fn_stride;\n"
            "                Scalar s_h[" << edge_harmonics << "];\n"
            "                for (std::int32_t lm = 0; lm < " << edge_harmonics << "; ++lm)\n"
            "                    s_h[lm] = state.harmonic[lm];\n"
            "                for (std::int32_t c = 0; c < mh1_factored_r0_forward_basis_blocks; ++c) {\n"
            "                    const std::int32_t column = lane + 32 * c;\n"
            "                    if (column >= basis_width) continue;\n"
            "                    const Scalar radial = blk[column]\n"
            "                        + sx * (blk[fn_stride + column]\n"
            "                            + sx * (blk[2u * fn_stride + column]\n"
            "                                + sx * blk[3u * fn_stride + column]));\n"
         << accumulate
         << "                }\n"
            "            }\n"
            "        }\n"
            "        for (std::int32_t offset = 16; offset > 0; offset >>= 1)\n"
            "            density_type += __shfl_down_sync(" << shuffle_mask
         << ", density_type, offset, 32);\n"
            "        if (lane == 0)\n"
            "            atomicAdd(static_cast<Scalar*>(args->node_density) + receiver, density_type);\n"
            "        for (std::int32_t c = 0; c < mh1_factored_r0_forward_basis_blocks; ++c) {\n"
            "            if (lane + 32 * c >= basis_width) continue;\n"
            "            const std::int32_t column =\n"
            "                source_type * basis_width + lane + 32 * c;\n"
         << stores
         << "        }\n"
            "    }\n"
            "}\n";
    return text.str();
}

// The Host factored r0 forward keeps the pre-change per-column order; it is
// the lockstep reference and walks the receiver's edges serially.
std::string mh1_factored_r0_forward_owner_source(
    const Mh1RadialProgram& program, const std::string& qualifier, bool device,
    std::string_view shuffle_mask)
{
    if (device)
        return mh1_factored_r0_forward_device_source(
            program, qualifier, shuffle_mask);
    const long long edge_harmonics = program.edge_harmonics;
    const long long level_count = static_cast<long long>(
        std::llround(std::sqrt(static_cast<double>(edge_harmonics))));
    if (level_count * level_count != edge_harmonics)
        reject("MH1 factored r0 requires square edge-harmonic extent");

    std::string zero_accumulators;
    std::string accumulate_host;
    for (long long lm = 0; lm < edge_harmonics; ++lm) {
        zero_accumulators += "        acc[" + std::to_string(lm)
            + "] = Scalar(0);\n";
        accumulate_host += "                acc[" + std::to_string(lm)
            + "] += harmonics[" + std::to_string(lm) + "] * radial;\n";
    }

    // Each output keeps one register accumulator over the whole harmonic
    // block. The level cursor is the running `num_nodes * (2*l+1) * k0` slice
    // offset of the Phi0_l layout, so the emitted stores keep their address
    // order.
    std::string stores = "            std::size_t level_offset = 0;\n";
    for (long long level = 0; level < level_count; ++level) {
        const long long rows = 2 * level + 1;
        if (level > 0)
            stores += "            level_offset += static_cast<std::size_t>(\n"
                      "                args->num_nodes) * "
                + std::to_string(2 * level - 1) + " * k0;\n";
        for (long long m = 0; m < rows; ++m)
            stores += "            output[level_offset\n"
                      "                + (static_cast<std::size_t>(receiver) * "
                + std::to_string(rows) + " + " + std::to_string(m) + ") * k0\n"
                      "                + column] = acc["
                + std::to_string(level * level + m) + "];\n";
    }

    // A thread owns its columns one at a time, so the pass count is uniform
    // across the block and every emitted barrier stays block-wide. `k0` can
    // exceed the launched width for a wide active set; the extra passes then
    // stage the receiver's edges again rather than dropping columns.
    std::string passes =
        "    const std::int32_t column_passes =\n"
        "        (k0 + column_stride - 1) / column_stride;\n"
        "    for (std::int32_t pass = 0; pass < column_passes; ++pass) {\n"
        "        const std::int32_t column =\n"
        "            column_begin + pass * column_stride;\n"
        "        const bool owned = column < k0;\n"
        "        const std::int32_t source_type =\n"
        "            owned ? column / basis_width : 0;\n"
        "        const std::int32_t function =\n"
        "            owned ? column % basis_width : 0;\n"
        "        const std::int32_t edge_type =\n"
        "            source_type * active_type_count + receiver_type;\n"
        "        Scalar acc["
        + std::to_string(edge_harmonics) + "];\n" + zero_accumulators;

    std::string accumulation =
        "        if (owned) {\n"
        "            for (std::int64_t edge = edge_begin; edge < edge_end; ++edge) {\n"
        "                if (args->neigh_types[edge] != source_type) continue;\n"
        "                const EvaluationPoint point = evaluation_point(\n"
        "                    args->radial, args->radius[edge]);\n"
        "                const Scalar radial = evaluate_radial(\n"
        "                    args->radial, edge_type, point, function);\n"
        "                const Scalar* const harmonics =\n"
        "                    static_cast<const Scalar*>(args->harmonics_values)\n"
        "                    + static_cast<std::size_t>(edge) * "
        + std::to_string(edge_harmonics) + ";\n" + accumulate_host
        + "            }\n"
          "        }\n";

    std::ostringstream text;
    text << qualifier << "void mh1_factored_r0_forward_receiver(\n"
            "    const SymmetrixMh1RadialForwardArgsV1* args,\n"
            "    const std::int32_t receiver, const std::int32_t column_begin,\n"
            "    const std::int32_t column_stride, Scalar* output)\n"
            "{\n"
            "    const std::int32_t active_type_count =\n"
            "        static_cast<std::int32_t>(args->active_type_count);\n"
            "    const std::int32_t basis_width =\n"
            "        static_cast<std::int32_t>(args->radial.functions) - 1;\n"
            "    const std::int32_t k0 = active_type_count * basis_width;\n"
            "    const std::int32_t receiver_type = args->node_types[receiver];\n"
            "    const Scalar inv_h = Scalar(1) / static_cast<Scalar>(args->radial.h);\n"
            "    const std::int64_t edge_begin = args->first_neigh[receiver];\n"
            "    const std::int64_t edge_end = edge_begin + args->num_neigh[receiver];\n"
         << passes
         << accumulation
         << "        if (owned) {\n"
         << stores
         << "        }\n"
            "    }\n"
            "    if (column_begin == 0) {\n"
            "        Scalar density_total = Scalar(0);\n"
            "        const std::int64_t edge_block_size = args->edge_block_size == 0\n"
            "            ? args->num_edges : static_cast<std::int64_t>(args->edge_block_size);\n"
            "        if (edge_end > edge_begin && edge_block_size > 0) {\n"
            "            const std::int64_t first_block = edge_begin / edge_block_size;\n"
            "            const std::int64_t last_block = (edge_end - 1) / edge_block_size;\n"
            "            for (std::int64_t block = first_block;\n"
            "                 block <= last_block; ++block) {\n"
            "                Scalar density = Scalar(0);\n"
            "                const std::int64_t clipped_begin = edge_begin > block * edge_block_size\n"
            "                    ? edge_begin : block * edge_block_size;\n"
            "                const std::int64_t clipped_end = edge_end < (block + 1) * edge_block_size\n"
            "                    ? edge_end : (block + 1) * edge_block_size;\n"
            "                for (std::int64_t edge = clipped_begin;\n"
            "                     edge < clipped_end; ++edge) {\n"
            "                    const std::int32_t edge_type = args->neigh_types[edge]\n"
            "                        * active_type_count + receiver_type;\n"
            "                    const EvaluationPoint point = evaluation_point(\n"
            "                        args->radial, args->radius[edge]);\n"
            "                    density += evaluate_radial(args->radial, edge_type, point,\n"
            "                        static_cast<std::int32_t>(args->radial.functions) - 1);\n"
            "                }\n"
            "                if (block == first_block) density_total = density;\n"
            "                else density_total = density_total + density;\n"
            "            }\n"
            "        }\n"
            "        static_cast<Scalar*>(args->node_density)[receiver] += density_total;\n"
            "    }\n"
            "}\n";
    return text.str();
}

// ---------------------------------------------------------------------------
// Reverse: the harmonic bands (port of _render_r1_fused_reverse_kernel's
// render_harmonic_bands), shared textually by the device kernel and the host
// walker. Bands group the paths whose (lm1 -> rows) signatures coincide so
// each angular force basis is applied once; band order follows first path
// appearance, exactly like the Python emitter's dict order.
// ---------------------------------------------------------------------------

struct Mh1BandPath {
    std::size_t path_index;
    // (lm1, rows) in the path's row order — the Python emitter's dict order.
    std::vector<std::pair<int, std::vector<const Mh1RadialRow*>>> rows_by_lm1;
};

struct Mh1Band {
    std::vector<int> signature_lm1;
    std::vector<Mh1BandPath> paths;
    std::vector<int> output_components;
};

// The M4 factored reverse: one thread owns a Phi0 column (`source*NB +
// function`) and keeps that column's whole receiver-adjoint block in
// registers, so each (edge, function) spline value and derivative is evaluated
// once and reused across every harmonic instead of once per harmonic. The edge
// state (normalized harmonics, normalized harmonic gradients, unit direction,
// spline point, density force) comes from the staged tile, so the harmonic
// gradient recurrence runs once per edge instead of once per thread. The
// density spline is the trailing basis function; it is edge-local and enters
// the force through the column-0 owner only. The device kernel reduces the
// column partials with the family's warp-shuffle / per-warp-partial /
// ascending-warp-fold sequence and writes each edge from one thread; the Host
// entry walks the same column ownership serially.
std::string mh1_factored_r0_reverse_source(
    const Mh1RadialProgram& program, const std::string& qualifier, bool device,
    std::string_view shuffle_mask)
{
    const long long edge_harmonics = program.edge_harmonics;
    const long long level_count = static_cast<long long>(
        std::llround(std::sqrt(static_cast<double>(edge_harmonics))));
    if (level_count * level_count != edge_harmonics)
        reject("MH1 factored r0 reverse requires square edge-harmonic extent");

    std::string adjoints;
    std::string column_work;
    for (long long level = 0; level < level_count; ++level) {
        const long long rows = 2 * level + 1;
        std::string node_term;
        if (level * level != 0)
            node_term = "static_cast<std::size_t>(source_args.num_nodes) * "
                + std::to_string(level * level) + " + ";
        for (long long m = 0; m < rows; ++m) {
            const long long lm = level * level + m;
            adjoints += "    adjoint_lm[" + std::to_string(lm) + "] = adjoint[\n"
                "        (" + node_term + "static_cast<std::size_t>(receiver) * "
                + std::to_string(rows) + " + " + std::to_string(m)
                + ") * k0 + column];\n";
            column_work += "    {\n"
                "    const Scalar a = adjoint_lm[" + std::to_string(lm) + "];\n"
                "    const Scalar radial = a * state.harmonic["
                + std::to_string(lm) + "] * derivative;\n"
                "    force_x += radial * state.x_over_r;\n"
                "    force_y += radial * state.y_over_r;\n"
                "    force_z += radial * state.z_over_r;\n"
                "    const Scalar angular = a * value;\n"
                "    force_x += angular * state.gradient["
                + std::to_string(lm) + "];\n"
                "    force_y += angular * state.gradient["
                + std::to_string(edge_harmonics + lm) + "];\n"
                "    force_z += angular * state.gradient["
                + std::to_string(2 * edge_harmonics + lm) + "];\n"
                "    }\n";
        }
    }

    std::ostringstream text;
    text << qualifier << "void mh1_factored_r0_reverse_adjoints(\n"
            "    const SymmetrixMh1RadialSourceArgsV1& source_args,\n"
            "    const std::int32_t receiver, const std::int32_t column,\n"
            "    Scalar* adjoint_lm)\n"
            "{\n"
            "    const Scalar* const adjoint =\n"
            "        static_cast<const Scalar*>(source_args.output_adjoint);\n"
            "    const std::int32_t k0 =\n"
            "        static_cast<std::int32_t>(source_args.active_type_count)\n"
            "        * (static_cast<std::int32_t>(source_args.radial.functions) - 1);\n"
         << adjoints
         << "}\n\n"
         << qualifier << "void mh1_factored_r0_reverse_column(\n"
            "    const SymmetrixMh1RadialSourceArgsV1& source_args,\n"
            "    const SymmetrixMh1RadialEdgeArgsV1& edge_args,\n"
            "    const std::int32_t column, const Scalar* adjoint_lm,\n"
            "    const Mh1RadialReverseEdge& state,\n"
            "    Scalar& force_x, Scalar& force_y, Scalar& force_z)\n"
            "{\n"
            "    force_x = Scalar(0);\n"
            "    force_y = Scalar(0);\n"
            "    force_z = Scalar(0);\n"
            "    const std::int32_t nb =\n"
            "        static_cast<std::int32_t>(source_args.radial.functions) - 1;\n"
            "    const PointScalar xx = state.x * state.x;\n"
            "    const EvaluationPoint point = {\n"
            "        state.interval, state.x, xx, xx * state.x};\n"
            "    Scalar value = Scalar(0);\n"
            "    Scalar derivative = Scalar(0);\n"
            "    evaluate_radial(\n"
            "        edge_args.radial, state.edge_type, point, column % nb,\n"
            "        value, derivative);\n"
         << column_work
         << "}\n\n"
         // The factored table's density spline is its trailing column
         // (`functions - 1`, i.e. `NB`), which is what the pre-M4-repair body
         // evaluated. The staged `state.density_force` is the legacy table's
         // rendered `density_function` index and belongs to the legacy device
         // kernel only: in the factored table that index can land in the
         // zero-padded basis columns (NB > weight_count), which silently zeroed
         // the density force. Evaluate the trailing column per edge instead,
         // once, exactly as the old factored body did.
         << qualifier << "void mh1_factored_r0_reverse_density(\n"
            "    const SymmetrixMh1RadialSourceArgsV1& source_args,\n"
            "    const SymmetrixMh1RadialEdgeArgsV1& edge_args,\n"
            "    const std::int32_t receiver, const Mh1RadialReverseEdge& state,\n"
            "    Scalar& force_x, Scalar& force_y, Scalar& force_z)\n"
            "{\n"
            "    const std::int32_t nb =\n"
            "        static_cast<std::int32_t>(source_args.radial.functions) - 1;\n"
            "    const PointScalar xx = state.x * state.x;\n"
            "    const EvaluationPoint point = {\n"
            "        state.interval, state.x, xx, xx * state.x};\n"
            "    Scalar value = Scalar(0);\n"
            "    Scalar derivative = Scalar(0);\n"
            "    evaluate_radial(\n"
            "        edge_args.radial, state.edge_type, point, nb, value, derivative);\n"
            "    const Scalar density_force = derivative\n"
            "        * static_cast<const Scalar*>(source_args.node_density_adjoint)[receiver];\n"
            "    force_x += density_force * state.x_over_r;\n"
            "    force_y += density_force * state.y_over_r;\n"
            "    force_z += density_force * state.z_over_r;\n"
            "}\n";
    if (device) {
        text << "\n"
                "// Upstream `k_Phi0_reverse`'s `2*NB` two-group launch: group 0\n"
                "// and group 1 stripe the type's staged edges (`e += 2`), and\n"
                "// every thread owns one basis column `f`. The declared bound is\n"
                "// the largest projected basis (2*128); the launcher passes the\n"
                "// exact `2*ceil32(NB)` width and `grid.y = active_type_count`.\n"
                "constexpr std::int32_t mh1_factored_r0_reverse_threads = 256;\n"
                "constexpr std::int32_t mh1_factored_r0_reverse_stage_edges = 32;\n"
                "\n"
                "// Upstream `warp_add3`: each warp aggregates its 32 basis-column\n"
                "// partials, then one lane adds the 3-vector to the edge. The\n"
                "// destination is our directed-force buffer (double) and the\n"
                "// sign is the same `-=` the staged body used. The shuffle mask\n"
                "// is the target's: 64-bit on a wave64 gfx target, where a\n"
                "// 32-bit literal would exclude the upper half of the wavefront.\n"
                "static __device__ __forceinline__ void\n"
                "mh1_factored_r0_reverse_add_force(\n"
                "    double* destination, Scalar force_x, Scalar force_y,\n"
                "    Scalar force_z)\n"
                "{\n"
                "    for (std::int32_t offset = 16; offset > 0; offset /= 2) {\n";
            text << "        force_x += __shfl_down_sync(" << shuffle_mask
                 << ", force_x, offset, 32);\n"
                    "        force_y += __shfl_down_sync(" << shuffle_mask
                 << ", force_y, offset, 32);\n"
                    "        force_z += __shfl_down_sync(" << shuffle_mask
                 << ", force_z, offset, 32);\n"
                    "    }\n"
                    "    if ((static_cast<std::int32_t>(threadIdx.x) & 31) == 0) {\n"
                    "        atomicAdd(destination, -static_cast<double>(force_x));\n"
                    "        atomicAdd(destination + 1, -static_cast<double>(force_y));\n"
                    "        atomicAdd(destination + 2, -static_cast<double>(force_z));\n"
                    "    }\n"
                    "}\n";
        // Compact factored r0 reverse staging + upstream build_T harmonic
        // gradient projection: eliminates gradient[48] (192 B/edge) from
        // shared memory and direct_harmonic_gradients() per edge by
        // precontracting the 35 spherical-harmonic derivative terms into
        // Tg[3][mp_count] once per (receiver, source_type, f).
        const auto sh_norm = [](int lm) -> double {
            if (lm == 0) return 0.28209479177387814;
            if (lm < 4) return 0.4886025119029199;
            if (lm == 4 || lm == 5 || lm == 7) return 1.0925484305920792;
            if (lm == 6) return 0.31539156525252;
            if (lm == 8) return 0.5462742152960396;
            if (lm == 9 || lm == 15) return 0.5900435899266435;
            if (lm == 10) return 2.8906114426405543;
            if (lm == 11 || lm == 13) return 0.4570457994644657;
            if (lm == 12) return 0.3731763325901154;
            return 1.4453057213202771;
        };
        struct R0GradTerm { int lm, d, mp, c; };
        static constexpr R0GradTerm r0_grad_terms[35] = {
            {1, 1, 0, 1}, {2, 2, 0, 1}, {3, 0, 0, 1}, {4, 0, 1, 1},
            {4, 1, 3, 1}, {5, 1, 2, 1}, {5, 2, 1, 1}, {6, 0, 3, -2},
            {6, 1, 1, -2}, {6, 2, 2, 4}, {7, 0, 2, 1}, {7, 2, 3, 1},
            {8, 0, 3, 2}, {8, 1, 1, -2}, {9, 0, 4, 6}, {9, 1, 8, 3},
            {10, 0, 5, 1}, {10, 1, 7, 1}, {10, 2, 4, 1}, {11, 0, 4, -2},
            {11, 1, 6, 2}, {11, 1, 8, 1}, {11, 2, 5, 8}, {12, 0, 7, -6},
            {12, 1, 5, -6}, {12, 2, 6, 3}, {13, 0, 6, 2}, {13, 0, 8, -1},
            {13, 1, 4, -2}, {13, 2, 7, 8}, {14, 0, 7, 2}, {14, 1, 5, -2},
            {14, 2, 8, 1}, {15, 0, 8, 3}, {15, 1, 4, -6},
        };
        const long long mp_count = level_count > 1
            ? (level_count - 1) * (level_count - 1) : 1;
        text << "\nstruct __align__(16) Mh1FactoredR0ReverseEdge {\n"
                "    Scalar x;\n"
                "    Scalar inv_r;\n"
                "    Scalar harmonic[" << edge_harmonics << "];\n"
                "    Scalar y_unit[" << edge_harmonics << "];\n"
                "    Scalar x_over_r;\n"
                "    Scalar y_over_r;\n"
                "    Scalar z_over_r;\n"
                "    std::int32_t edge;\n"
                "    std::int32_t edge_type;\n"
                "    std::int32_t interval;\n"
                "};\n\n"
             << qualifier << "void mh1_factored_r0_stage_reverse(\n"
                "    const SymmetrixMh1RadialSourceArgsV1& source_args,\n"
                "    const SymmetrixMh1RadialEdgeArgsV1& edge_args,\n"
                "    const std::int32_t receiver_type,\n"
                "    const std::int32_t edge, Mh1FactoredR0ReverseEdge& state,\n"
                "    const Scalar inv_h)\n"
                "{\n"
                "    state.edge = edge;\n"
                "    state.edge_type = source_args.neigh_types[edge]\n"
                "        * static_cast<std::int32_t>(source_args.active_type_count)\n"
                "        + receiver_type;\n"
                "    const double radius = source_args.radius[edge];\n"
                "    const EvaluationPoint point = evaluation_point_inv_h(\n"
                "        source_args.radial, radius, inv_h);\n"
                "    state.interval = point.interval;\n"
                "    state.x = static_cast<Scalar>(point.x);\n"
                "    state.inv_r = Scalar(1) / static_cast<Scalar>(radius);\n"
                "    const std::size_t coordinate_offset =\n"
                "        static_cast<std::size_t>(3) * edge;\n"
                "    if (edge_args.coordinates_are_unit != 0) {\n"
                "        if (edge_args.coordinate_scalar_size == sizeof(float)) {\n"
                "            const float* u = static_cast<const float*>(edge_args.xyz);\n"
                "            state.x_over_r = static_cast<Scalar>(u[coordinate_offset]);\n"
                "            state.y_over_r = static_cast<Scalar>(u[coordinate_offset + 1]);\n"
                "            state.z_over_r = static_cast<Scalar>(u[coordinate_offset + 2]);\n"
                "        } else {\n"
                "            const double* u = static_cast<const double*>(edge_args.xyz);\n"
                "            state.x_over_r = static_cast<Scalar>(u[coordinate_offset]);\n"
                "            state.y_over_r = static_cast<Scalar>(u[coordinate_offset + 1]);\n"
                "            state.z_over_r = static_cast<Scalar>(u[coordinate_offset + 2]);\n"
                "        }\n"
                "    } else {\n"
                "        const double* c = static_cast<const double*>(edge_args.xyz);\n"
                "        state.x_over_r = static_cast<Scalar>(c[coordinate_offset]) * state.inv_r;\n"
                "        state.y_over_r = static_cast<Scalar>(c[coordinate_offset + 1]) * state.inv_r;\n"
                "        state.z_over_r = static_cast<Scalar>(c[coordinate_offset + 2]) * state.inv_r;\n"
                "    }\n"
                "    const Scalar* harmonics_values =\n"
                "        static_cast<const Scalar*>(edge_args.harmonics_values);\n"
                "    const std::size_t edge_offset =\n"
                "        static_cast<std::size_t>(edge) * " << edge_harmonics << ";\n"
                "    for (std::int32_t lm = 0; lm < " << edge_harmonics << "; ++lm)\n"
                "        state.harmonic[lm] = harmonics_values[edge_offset + lm];\n"
                "    const Scalar norm2 = state.x_over_r * state.x_over_r\n"
                "        + state.y_over_r * state.y_over_r + state.z_over_r * state.z_over_r;\n"
                "    Scalar inv_norm;\n"
                "    if constexpr (sizeof(Scalar) == 4) {\n"
                "#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)\n"
                "        inv_norm = static_cast<Scalar>(rsqrtf(static_cast<float>(norm2)));\n"
                "#else\n"
                "        inv_norm = static_cast<Scalar>(1.0f / sqrtf(static_cast<float>(norm2)));\n"
                "#endif\n"
                "    } else {\n"
                "        inv_norm = Scalar(1) / sqrt(static_cast<double>(norm2));\n"
                "    }\n"
                "    const Scalar sx_u = state.z_over_r * inv_norm;\n"
                "    const Scalar sy_u = state.x_over_r * inv_norm;\n"
                "    const Scalar sz_u = state.y_over_r * inv_norm;\n"
                "    const Scalar x2 = sx_u * sx_u;\n"
                "    const Scalar y2 = sy_u * sy_u;\n"
                "    const Scalar z2 = sz_u * sz_u;\n"
                "    Scalar sph[16];\n"
                "    sph[0] = Scalar(0.28209479177387814);\n"
                "    sph[1] = Scalar(0.4886025119029199) * sy_u;\n"
                "    sph[2] = Scalar(0.4886025119029199) * sz_u;\n"
                "    sph[3] = Scalar(0.4886025119029199) * sx_u;\n"
                "    const Scalar l2_tmp = Scalar(2.23606797749979) * sx_u;\n"
                "    sph[4] = l2_tmp * sph[1];\n"
                "    sph[5] = Scalar(2.23606797749979) * sz_u * sph[1];\n"
                "    sph[6] = -Scalar(0.31539156525252005) * (x2 + y2 - Scalar(2) * z2);\n"
                "    sph[7] = l2_tmp * sph[2];\n"
                "    sph[8] = Scalar(0.5462742152960396) * (x2 - y2);\n"
                "    sph[9] = -Scalar(0.5900435899266435) * sy_u * (y2 - Scalar(3) * x2);\n"
                "    sph[10] = Scalar(2.6457513110645907) * sz_u * sph[4];\n"
                "    const Scalar l3_tmp = -Scalar(0.4570457994644657) * (x2 + y2 - Scalar(4) * z2);\n"
                "    sph[11] = sy_u * l3_tmp;\n"
                "    sph[12] = -Scalar(1.4927053303604616) * sz_u * (z2 - Scalar(2.377996378563606) * sph[6]);\n"
                "    sph[13] = sx_u * l3_tmp;\n"
                "    sph[14] = Scalar(1.4453057213202771) * sz_u * (x2 - y2);\n"
                "    sph[15] = Scalar(0.5900435899266435) * sx_u * (x2 - Scalar(3) * y2);\n"
                "    for (std::int32_t lm = 0; lm < " << edge_harmonics << "; ++lm)\n"
                "        state.y_unit[lm] = Scalar(3.5449077018110318) * sph[lm];\n"
                "}\n\n"
             << qualifier << "void mh1_factored_r0_build_T(\n"
                "    const Scalar* adjoint_lm, Scalar Tg[3][" << mp_count << "])\n"
                "{\n"
                "    for (std::int32_t d = 0; d < 3; ++d)\n"
                "        for (std::int32_t mp = 0; mp < " << mp_count << "; ++mp)\n"
                "            Tg[d][mp] = Scalar(0);\n";
        if (level_count > 1) {
            for (const R0GradTerm& gt : r0_grad_terms) {
                if (gt.lm >= edge_harmonics)
                    continue;
                const double coeff = static_cast<double>(gt.c)
                    * (sh_norm(gt.lm) / sh_norm(gt.mp));
                std::ostringstream fmt;
                fmt.precision(17);
                fmt << coeff;
                text << "    Tg[" << gt.d << "][" << gt.mp << "] += Scalar("
                     << fmt.str() << ") * adjoint_lm[" << gt.lm << "];\n";
            }
        }
        text << "}\n\n"
             << qualifier << "void mh1_factored_r0_reverse_column(\n"
                "    const SymmetrixMh1RadialSourceArgsV1& source_args,\n"
                "    const SymmetrixMh1RadialEdgeArgsV1& edge_args,\n"
                "    const std::int32_t column, const Scalar* adjoint_lm,\n"
                "    const Scalar Tg[3][" << mp_count << "],\n"
                "    const Mh1FactoredR0ReverseEdge& state,\n"
                "    Scalar& force_x, Scalar& force_y, Scalar& force_z)\n"
                "{\n"
                "    const std::int32_t nb =\n"
                "        static_cast<std::int32_t>(source_args.radial.functions) - 1;\n"
                "    const std::int32_t col = column % nb;\n"
                "    const std::size_t fn_stride = edge_args.radial.functions;\n"
                "    const Scalar* const blk =\n"
                "        static_cast<const Scalar*>(edge_args.radial.coefficients)\n"
                "        + (static_cast<std::size_t>(state.edge_type) * edge_args.radial.intervals\n"
                "            + state.interval) * 4u * fn_stride;\n"
                "    const Scalar sx = state.x;\n"
                "    const Scalar c0 = blk[col];\n"
                "    const Scalar c1 = blk[fn_stride + col];\n"
                "    const Scalar c2 = blk[2u * fn_stride + col];\n"
                "    const Scalar c3 = blk[3u * fn_stride + col];\n"
                "    const Scalar value = c0 + sx * (c1 + sx * (c2 + sx * c3));\n"
                "    const Scalar derivative = c1 + sx * (Scalar(2) * c2 + Scalar(3) * sx * c3);\n"
                "    if (edge_args.harmonics_gradients == nullptr) {\n";
        text << "        Scalar v_all = Scalar(0);\n";
        for (long long lm = 0; lm < edge_harmonics; ++lm)
            text << "        v_all += adjoint_lm[" << lm << "] * state.harmonic[" << lm << "];\n";
        text << "        Scalar v_deg = Scalar(0);\n";
        for (long long level = 1; level < level_count; ++level) {
            text << "        Scalar yl" << level << " = Scalar(0);\n";
            for (long long lm = level * level; lm < (level + 1) * (level + 1); ++lm)
                text << "        yl" << level << " += adjoint_lm[" << lm
                     << "] * state.y_unit[" << lm << "];\n";
            text << "        v_deg += Scalar(" << level << ") * yl" << level << ";\n";
        }
        text << "        const Scalar val_inv_r = value * state.inv_r;\n"
                "        const Scalar dr = derivative * v_all - val_inv_r * v_deg;\n";
        if (level_count > 1) {
            text << "        Scalar g0 = Scalar(0), g1 = Scalar(0), g2 = Scalar(0);\n";
            for (long long mp = 0; mp < mp_count; ++mp) {
                text << "        { const Scalar y = state.y_unit[" << mp << "];\n"
                        "          g0 += Tg[0][" << mp << "] * y;\n"
                        "          g1 += Tg[1][" << mp << "] * y;\n"
                        "          g2 += Tg[2][" << mp << "] * y; }\n";
            }
            text << "        force_x = dr * state.x_over_r + val_inv_r * g1;\n"
                    "        force_y = dr * state.y_over_r + val_inv_r * g2;\n"
                    "        force_z = dr * state.z_over_r + val_inv_r * g0;\n";
        } else {
            text << "        force_x = dr * state.x_over_r;\n"
                    "        force_y = dr * state.y_over_r;\n"
                    "        force_z = dr * state.z_over_r;\n";
        }
        text << "    } else {\n"
                "        const Scalar* hg = static_cast<const Scalar*>(edge_args.harmonics_gradients)\n"
                "            + static_cast<std::size_t>(state.edge) * " << (3 * edge_harmonics) << ";\n"
                "        Scalar rad_sum = Scalar(0);\n"
                "        Scalar ax = Scalar(0), ay = Scalar(0), az = Scalar(0);\n"
                "        for (std::int32_t lm = 0; lm < " << edge_harmonics << "; ++lm) {\n"
                "            const Scalar a = adjoint_lm[lm];\n"
                "            rad_sum += a * state.harmonic[lm];\n"
                "            ax += a * hg[lm];\n"
                "            ay += a * hg[" << edge_harmonics << " + lm];\n"
                "            az += a * hg[" << (2 * edge_harmonics) << " + lm];\n"
                "        }\n"
                "        const Scalar rad = rad_sum * derivative;\n"
                "        force_x = rad * state.x_over_r + ax * value;\n"
                "        force_y = rad * state.y_over_r + ay * value;\n"
                "        force_z = rad * state.z_over_r + az * value;\n"
                "    }\n"
                "}\n\n"
             << qualifier << "void mh1_factored_r0_reverse_density(\n"
                "    const SymmetrixMh1RadialSourceArgsV1& source_args,\n"
                "    const SymmetrixMh1RadialEdgeArgsV1& edge_args,\n"
                "    const std::int32_t receiver, const Mh1FactoredR0ReverseEdge& state,\n"
                "    Scalar& force_x, Scalar& force_y, Scalar& force_z)\n"
                "{\n"
                "    const std::int32_t nb =\n"
                "        static_cast<std::int32_t>(source_args.radial.functions) - 1;\n"
                "    const Scalar xx = state.x * state.x;\n"
                "    const EvaluationPoint point = {\n"
                "        state.interval, state.x, xx, xx * state.x};\n"
                "    Scalar value = Scalar(0);\n"
                "    Scalar derivative = Scalar(0);\n"
                "    evaluate_radial(\n"
                "        edge_args.radial, state.edge_type, point, nb, value, derivative);\n"
                "    const Scalar density_force = derivative\n"
                "        * static_cast<const Scalar*>(source_args.node_density_adjoint)[receiver];\n"
                "    force_x += density_force * state.x_over_r;\n"
                "    force_y += density_force * state.y_over_r;\n"
                "    force_z += density_force * state.z_over_r;\n"
                "}\n";
    }
    return text.str();
}

std::vector<Mh1Band> mh1_reverse_bands(const Mh1RadialProgram& program)
{
    std::vector<Mh1Band> bands;
    for (std::size_t path_index = 0; path_index < program.paths.size();
         ++path_index) {
        const Mh1RadialPath& path = program.paths[path_index];
        std::vector<std::pair<int, std::vector<const Mh1RadialRow*>>>
            rows_by_lm1;
        for (const Mh1RadialRow& row : path.rows) {
            bool found = false;
            for (auto& entry : rows_by_lm1) {
                if (entry.first == row.lm1) {
                    entry.second.push_back(&row);
                    found = true;
                    break;
                }
            }
            if (!found)
                rows_by_lm1.push_back(
                    {row.lm1, std::vector<const Mh1RadialRow*>{&row}});
        }
        std::vector<int> signature;
        signature.reserve(rows_by_lm1.size());
        for (const auto& entry : rows_by_lm1) signature.push_back(entry.first);
        std::size_t slot = bands.size();
        for (std::size_t existing = 0; existing < bands.size(); ++existing) {
            if (bands[existing].signature_lm1 == signature) {
                slot = existing;
                break;
            }
        }
        if (slot == bands.size()) bands.emplace_back();
        bands[slot].signature_lm1 = std::move(signature);
        bands[slot].paths.push_back({path_index, std::move(rows_by_lm1)});
    }
    for (auto& band : bands) {
        std::map<int, bool> components;
        for (const Mh1BandPath& band_path : band.paths)
            for (const auto& entry : band_path.rows_by_lm1)
                for (const Mh1RadialRow* row : entry.second)
                    for (const Mh1RadialTerm& term : row->terms)
                        components[term.lme] = true;
        for (const auto& component : components)
            band.output_components.push_back(component.first);
    }
    return bands;
}

// The device receiver-owned band body for one staged edge and this thread's
// channel. The receiver's masked output adjoints are hoisted into
// `output_adjoint_<lme>` registers by the caller, the edge harmonics come
// from the staged `state`, and each source row accumulates into
// `source_acc_<lm2>`, which the caller scatters into the source adjoint.
std::string mh1_render_bands(
    const Mh1RadialProgram& program, const std::vector<Mh1Band>& bands,
    std::string_view neighbor_nodes = "edge_args.num_nodes")
{
    const auto edge_harmonics = program.edge_harmonics;
    std::string text;
    for (std::size_t band_index = 0; band_index < bands.size(); ++band_index) {
        const Mh1Band& band = bands[band_index];
        const std::string b = std::to_string(band_index);
        text += "                {\n";
        text += "                Scalar radial_force_" + b + " = Scalar(0);\n";
        for (int lm1 : band.signature_lm1)
            text += "                Scalar angular_force_" + b + "_"
                  + std::to_string(lm1) + " = Scalar(0);\n";
        for (const Mh1BandPath& band_path : band.paths) {
            const std::string p = std::to_string(band_path.path_index);
            text += "                {\n";
            text += "                Scalar radial_value_" + p
                  + " = Scalar(0);\n";
            text += "                Scalar radial_derivative_" + p
                  + " = Scalar(0);\n";
            text += "                evaluate_radial(\n"
                    "                    edge_args.radial, edge_type, point, "
                  + std::to_string(
                        program.paths[band_path.path_index].weight_offset)
                  + " + channel,\n"
                    "                    radial_value_" + p
                  + ", radial_derivative_" + p + ");\n";
            for (const auto& entry : band_path.rows_by_lm1) {
                const int lm1 = entry.first;
                const std::string h = std::to_string(lm1);
                text += "                {\n";
                text += "                const Scalar harmonic_value_" + p
                      + "_" + h + " = state.harmonic[" + h + "];\n";
                text += "                Scalar weighted_" + p + "_" + h
                      + " = Scalar(0);\n";
                for (const Mh1RadialRow* row : entry.second) {
                    const std::string r = std::to_string(row->row);
                    std::string row_adjoint;
                    for (std::size_t term_index = 0;
                         term_index < row->terms.size(); ++term_index) {
                        const Mh1RadialTerm& term = row->terms[term_index];
                        if (term_index > 0)
                            row_adjoint += "\n                        + ";
                        row_adjoint += mh1_scalar_literal(term.coefficient)
                            + " * output_adjoint_"
                            + std::to_string(term.lme);
                    }
                    text += "                {\n";
                    text += "                const Scalar row_adjoint_" + r
                          + " =\n"
                          + "                    " + row_adjoint + ";\n";
                    text += "                source_acc_"
                          + std::to_string(row->lm2) + " +=\n"
                            "                    radial_value_" + p + "\n"
                            "                    * harmonic_value_" + p + "_"
                          + h + "\n"
                            "                    * row_adjoint_" + r + ";\n";
                    text += "                weighted_" + p + "_" + h
                          + " +=\n"
                            "                    static_cast<const Scalar*>(edge_args.neighbor_features)["
                          + mh1_radial_source_index(program,
                              program.source_slots[static_cast<std::size_t>(row->lm2)],
                              "source", std::string(neighbor_nodes), "channel")
                          + "]\n"
                            "                    * row_adjoint_" + r + ";\n";
                    text += "                }\n";
                }
                text += "                radial_force_" + b + " +=\n"
                      + "                    radial_derivative_" + p + "\n"
                      + "                    * weighted_" + p + "_" + h + "\n"
                      + "                    * harmonic_value_" + p + "_" + h
                      + ";\n";
                text += "                angular_force_" + b + "_" + h
                      + " +=\n"
                      + "                    radial_value_" + p + "\n"
                      + "                    * weighted_" + p + "_" + h
                      + ";\n";
                text += "                }\n";
            }
            text += "                }\n";
        }
        text += "                local_force_x += radial_force_" + b
              + " * x_over_r;\n";
        text += "                local_force_y += radial_force_" + b
              + " * y_over_r;\n";
        text += "                local_force_z += radial_force_" + b
              + " * z_over_r;\n";
        for (int lm1 : band.signature_lm1) {
            const std::string h = std::to_string(lm1);
            text += "                local_force_x += angular_force_" + b + "_"
                  + h + "\n"
                    "                    * edge_gradients[" + h + "];\n";
            text += "                local_force_y += angular_force_" + b + "_"
                  + h + "\n"
                    "                    * edge_gradients["
                  + std::to_string(edge_harmonics) + " + " + h + "];\n";
            text += "                local_force_z += angular_force_" + b + "_"
                  + h + "\n"
                    "                    * edge_gradients["
                  + std::to_string(2 * edge_harmonics) + " + " + h + "];\n";
        }
        text += "                }\n";
    }
    return text;
}

// The Host lane-blocked band body: the same band/path/lm1/row/term order and
// the same per-channel expressions, with the radial force and angular force
// accumulators held per lane and the channel-invariant edge harmonics hoisted
// to the edge scope by the caller. `channel` and `lane` are the caller's; the
// per-band state is read through `[lane]`, so no lane is reduced horizontally.
std::string mh1_render_bands_blocked(
    const Mh1RadialProgram& program, const std::vector<Mh1Band>& bands,
    std::string_view receiver_node = "receiver",
    std::string_view receiver_nodes = "source_args.num_nodes",
    std::string_view neighbor_nodes = "edge_args.num_nodes")
{
    const auto channels = program.channels;
    const auto output_components = program.output_components;
    (void)output_components;
    std::string text;
    for (std::size_t band_index = 0; band_index < bands.size(); ++band_index) {
        const Mh1Band& band = bands[band_index];
        const std::string b = std::to_string(band_index);
        text += "                {\n";
        for (int lme : band.output_components) {
            text += "                const Scalar output_adjoint_" + b + "_"
                  + std::to_string(lme) + " =\n"
                    "                    output_adjoint_ptr["
                  + mh1_radial_lmajor_index(
                      program.output_slots[static_cast<std::size_t>(lme)],
                      std::string(receiver_node), std::string(receiver_nodes),
                      "channel")
                  + "]";
            if (!program.output_mask_identity)
                text += "\n                    * output_mask_ptr["
                      + std::to_string(lme) + " * " + std::to_string(channels)
                      + " + channel]";
            text += ";\n";
        }
        for (const Mh1BandPath& band_path : band.paths) {
            const std::string p = std::to_string(band_path.path_index);
            text += "                {\n";
            text += "                Scalar radial_value_" + p
                  + " = Scalar(0);\n";
            text += "                Scalar radial_derivative_" + p
                  + " = Scalar(0);\n";
            text += "                evaluate_radial(\n"
                    "                    edge_args.radial, edge_type, point, "
                  + std::to_string(
                        program.paths[band_path.path_index].weight_offset)
                  + " + channel,\n"
                    "                    radial_value_" + p
                  + ", radial_derivative_" + p + ");\n";
            for (const auto& entry : band_path.rows_by_lm1) {
                const int lm1 = entry.first;
                const std::string h = std::to_string(lm1);
                text += "                {\n";
                text += "                Scalar weighted_" + p + "_" + h
                      + " = Scalar(0);\n";
                for (const Mh1RadialRow* row : entry.second) {
                    const std::string r = std::to_string(row->row);
                    std::string row_adjoint;
                    for (std::size_t term_index = 0;
                         term_index < row->terms.size(); ++term_index) {
                        const Mh1RadialTerm& term = row->terms[term_index];
                        if (term_index > 0)
                            row_adjoint += "\n                        + ";
                        row_adjoint += mh1_scalar_literal(term.coefficient)
                            + " * output_adjoint_" + b + "_"
                            + std::to_string(term.lme);
                    }
                    text += "                {\n";
                    text += "                const Scalar row_adjoint_" + r
                          + " =\n"
                          + "                    " + row_adjoint + ";\n";
                    text += "                source_acc_"
                          + std::to_string(row->lm2) + "[lane] +=\n"
                            "                    radial_value_" + p + "\n"
                            "                    * harmonic_value_" + p + "_"
                          + h + "\n"
                            "                    * row_adjoint_" + r + ";\n";
                    text += "                weighted_" + p + "_" + h
                          + " +=\n"
                            "                    neighbor_features_ptr["
                          + mh1_radial_source_index(program,
                              program.source_slots[static_cast<std::size_t>(row->lm2)],
                              "source", std::string(neighbor_nodes), "channel")
                          + "]\n"
                            "                    * row_adjoint_" + r + ";\n";
                    text += "                }\n";
                }
                text += "                radial_force_" + b + "[lane] +=\n"
                      + "                    radial_derivative_" + p + "\n"
                      + "                    * weighted_" + p + "_" + h + "\n"
                      + "                    * harmonic_value_" + p + "_" + h
                      + ";\n";
                text += "                angular_force_" + b + "_" + h
                      + "[lane] +=\n"
                      + "                    radial_value_" + p + "\n"
                      + "                    * weighted_" + p + "_" + h
                      + ";\n";
                text += "                }\n";
            }
            text += "                }\n";
        }
        text += "                }\n";
    }
    return text;
}

// The Host per-edge reverse body inside the receiver loop: geometry decode,
// harmonic gradients, the channel band work in
// `mh1_radial_channel_block`-lane blocks with per-lane band accumulators, the
// density-adjoint force, and the directed-force store. The Host traversal is
// receiver-owned exactly like the device kernel (descriptor 3): the caller
// declares `receiver` and `edge`, and the source rows are accumulated
// directly (ordinary additions; the host is serial with respect to shared
// source rows). References the names the caller declares: source_args,
// edge_args, harmonics_values, harmonics_gradients, source_adjoint, receiver,
// edge.
std::string mh1_reverse_edge_body(
    const Mh1RadialProgram& program, const std::vector<Mh1Band>& bands,
    std::string_view receiver_node = "receiver",
    std::string_view receiver_nodes = "source_args.num_nodes",
    std::string_view neighbor_nodes = "edge_args.num_nodes")
{
    const auto channels = program.channels;
    const auto edge_harmonics = program.edge_harmonics;

    std::string text;
    text += "        {\n";
    text += "        const std::int32_t source =\n"
            "            source_args.neigh_indices[edge];\n";
    text += "        const std::int32_t receiver_type =\n"
            "            source_args.node_types[receiver];\n";
    text += "        const std::int32_t source_type_value =\n"
            "            source_args.neigh_types[edge];\n";
    text += "        const std::int32_t edge_type =\n"
            "            source_type_value\n"
            "            * static_cast<std::int32_t>(source_args.active_type_count)\n"
            "            + receiver_type;\n";
    text += "        const EvaluationPoint point = evaluation_point(\n"
            "            source_args.radial, source_args.radius[edge]);\n";
    text += "        const std::size_t coordinate_offset =\n"
            "            static_cast<std::size_t>(3) * edge;\n";
    text += "        const std::size_t edge_offset =\n"
            "            static_cast<std::size_t>(edge) * "
          + std::to_string(edge_harmonics) + ";\n";
    text += "        const std::size_t gradient_offset =\n"
            "            static_cast<std::size_t>(3) * edge_offset;\n";
    for (int axis = 0; axis < 3; ++axis) {
        const char* name = axis == 0 ? "x" : axis == 1 ? "y" : "z";
        const std::string index =
            axis == 0 ? "" : axis == 1 ? " + 1" : " + 2";
        text += std::string("        const Scalar ") + name
            + "_over_r = edge_args.coordinates_are_unit != 0\n"
              "            ? static_cast<const float*>(edge_args.xyz)[coordinate_offset"
              + index + "]\n"
              "            : static_cast<Scalar>(reinterpret_cast<const double*>(edge_args.xyz)[coordinate_offset"
              + index + "]\n"
              "                / source_args.radius[edge]);\n";
    }
    text += "        const Scalar* edge_gradients;\n";
    text += "        Scalar direct_gradients[3 * "
          + std::to_string(edge_harmonics) + "];\n"
          "        if (harmonics_gradients == nullptr) {\n"
          "            direct_harmonic_gradients(\n"
          "                edge_args.xyz, edge_args.coordinate_scalar_size,\n"
          "                edge_args.coordinates_are_unit, coordinate_offset,\n"
          "                source_args.radius[edge], direct_gradients);\n"
          "            edge_gradients = direct_gradients;\n"
          "        } else {\n"
          "            edge_gradients = harmonics_gradients + gradient_offset;\n"
          "        }\n";
    text += "        Scalar local_force_x = Scalar(0);\n"
            "        Scalar local_force_y = Scalar(0);\n"
            "        Scalar local_force_z = Scalar(0);\n";
    // The edge harmonics are channel-invariant, so load them once per edge,
    // then run the per-channel band math in channel blocks with independent
    // per-lane radial/angular force accumulators. The scalar directed-force
    // fold below adds the lanes in ascending channel order, so the emitted
    // accumulation sequence is the scalar one.
    for (std::size_t band_index = 0; band_index < bands.size(); ++band_index) {
        for (const Mh1BandPath& band_path : bands[band_index].paths) {
            const std::string p = std::to_string(band_path.path_index);
            for (const auto& entry : band_path.rows_by_lm1) {
                const std::string h = std::to_string(entry.first);
                text += "        const Scalar harmonic_value_" + p + "_" + h
                      + " =\n"
                        "            harmonics_values[edge_offset + "
                      + h + "];\n";
            }
        }
    }
    std::vector<bool> used_lm2(
        static_cast<std::size_t>(program.source_harmonics), false);
    for (const Mh1Band& band : bands)
        for (const Mh1BandPath& band_path : band.paths)
            for (const auto& entry : band_path.rows_by_lm1)
                for (const Mh1RadialRow* row : entry.second)
                    used_lm2[static_cast<std::size_t>(row->lm2)] = true;

    text += "        const Scalar* const __restrict__ output_adjoint_ptr =\n"
            "            static_cast<const Scalar*>(source_args.output_adjoint);\n"
            "        const Scalar* const __restrict__ neighbor_features_ptr =\n"
            "            static_cast<const Scalar*>(edge_args.neighbor_features);\n";
    if (!program.output_mask_identity)
        text += "        const Scalar* const __restrict__ output_mask_ptr =\n"
                "            static_cast<const Scalar*>(source_args.output_mask);\n";
    text += "        MH1_RADIAL_EDGE_SETUP();\n";
    text += "        for (std::int32_t channel_block = 0; channel_block < "
          + std::to_string(channels) + ";\n"
          "             channel_block += mh1_radial_channel_block) {\n";
    text += "            const std::int32_t remaining = "
          + std::to_string(channels) + " - channel_block;\n"
          "            const std::int32_t lane_count =\n"
          "                remaining < mh1_radial_channel_block\n"
          "                    ? remaining : mh1_radial_channel_block;\n";
    std::string zero_lanes;
    for (std::size_t lm2 = 0; lm2 < used_lm2.size(); ++lm2) {
        if (!used_lm2[lm2])
            continue;
        text += "            Scalar source_acc_" + std::to_string(lm2)
              + "[mh1_radial_channel_block];\n";
    }
    text += "            for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
            "                const std::int32_t channel = channel_block + lane;\n";
    for (std::size_t lm2 = 0; lm2 < used_lm2.size(); ++lm2) {
        if (!used_lm2[lm2])
            continue;
        text += "                source_acc_" + std::to_string(lm2)
              + "[lane] = source_adjoint["
              + mh1_radial_source_index(program,
                  program.source_slots[lm2], "source",
                  std::string(receiver_nodes), "channel")
              + "];\n";
    }
    text += "            }\n";
    for (std::size_t band_index = 0; band_index < bands.size(); ++band_index) {
        const std::string b = std::to_string(band_index);
        text += "            Scalar radial_force_" + b
              + "[mh1_radial_channel_block];\n";
        zero_lanes += "                radial_force_" + b
            + "[lane] = Scalar(0);\n";
        for (int lm1 : bands[band_index].signature_lm1) {
            const std::string h = std::to_string(lm1);
            text += "            Scalar angular_force_" + b + "_" + h
                  + "[mh1_radial_channel_block];\n";
            zero_lanes += "                angular_force_" + b + "_" + h
                + "[lane] = Scalar(0);\n";
        }
    }
    text += "            for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n";
    text += zero_lanes;
    text += "            }\n";
    text += "            MH1_RADIAL_LANE_BLOCK();\n";
    text += "            for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
            "                const std::int32_t channel = channel_block + lane;\n"
            "                MH1_RADIAL_CHANNEL_LANE();\n";
    text += mh1_render_bands_blocked(program, bands, receiver_node,
        receiver_nodes, neighbor_nodes);
    text += "            }\n";
    text += "            for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n"
            "                const std::int32_t channel = channel_block + lane;\n";
    for (std::size_t lm2 = 0; lm2 < used_lm2.size(); ++lm2) {
        if (!used_lm2[lm2])
            continue;
        text += "                source_adjoint["
              + mh1_radial_source_index(program,
                  program.source_slots[lm2], "source",
                  std::string(receiver_nodes), "channel")
              + "] = source_acc_" + std::to_string(lm2) + "[lane];\n";
    }
    text += "            }\n";
    text += "            for (std::int32_t lane = 0; lane < lane_count; ++lane) {\n";
    for (std::size_t band_index = 0; band_index < bands.size(); ++band_index) {
        const Mh1Band& band = bands[band_index];
        const std::string b = std::to_string(band_index);
        text += "                local_force_x += radial_force_" + b
              + "[lane] * x_over_r;\n";
        text += "                local_force_y += radial_force_" + b
              + "[lane] * y_over_r;\n";
        text += "                local_force_z += radial_force_" + b
              + "[lane] * z_over_r;\n";
        for (int lm1 : band.signature_lm1) {
            const std::string h = std::to_string(lm1);
            text += "                local_force_x += angular_force_" + b
                  + "_" + h + "[lane]\n"
                    "                    * edge_gradients[" + h + "];\n";
            text += "                local_force_y += angular_force_" + b
                  + "_" + h + "[lane]\n"
                    "                    * edge_gradients["
                  + std::to_string(edge_harmonics) + " + " + h + "];\n";
            text += "                local_force_z += angular_force_" + b
                  + "_" + h + "[lane]\n"
                    "                    * edge_gradients["
                  + std::to_string(2 * edge_harmonics) + " + " + h + "];\n";
        }
    }
    text += "            }\n";
    text += "        }\n";
    // The density function is a spline of the distance alone, so its adjoint
    // force contribution is edge-local.
    text += "        {\n";
    text += "            Scalar density_value = Scalar(0);\n"
            "            Scalar density_derivative = Scalar(0);\n"
            "            evaluate_radial(\n"
            "                edge_args.radial, edge_type, point, "
          + std::to_string(program.density_function) + ",\n"
          + "                density_value, density_derivative);\n"
            "            const Scalar density_force = density_derivative\n"
            "                * static_cast<const Scalar*>(source_args.node_density_adjoint)[receiver];\n"
            "            local_force_x += density_force * x_over_r;\n"
            "            local_force_y += density_force * y_over_r;\n"
            "            local_force_z += density_force * z_over_r;\n"
            "        }\n";
    text += "        edge_args.directed_forces[coordinate_offset] -=\n"
            "            static_cast<double>(local_force_x);\n"
            "        edge_args.directed_forces[coordinate_offset + 1] -=\n"
            "            static_cast<double>(local_force_y);\n"
            "        edge_args.directed_forces[coordinate_offset + 2] -=\n"
            "            static_cast<double>(local_force_z);\n";
    text += "        }\n";
    return text;
}

// Task 6: the host-only receiver-sliced twin of the legacy radial reverse
// entry. It is emitted BESIDE the untiled entry (R15), so the untiled artifact
// text is unchanged. The caller has already offset `node_types`,
// `node_density_adjoint`, `receiver_offsets`, `type_offsets` and `type_counts`
// to the tile's first receiver and set `num_nodes` to the tile row count; the
// resident l-major tensors (`output_adjoint`, `source_adjoint`,
// `neighbor_features`) keep their full-N base and are addressed through the
// `tile_first` row and `tile_node_stride` prefix stride. `neighbor_features`
// is source-indexed and shared across tiles, so it is never offset (R10).
std::string mh1_reverse_host_tile_source(
    const Mh1RadialProgram& program, const std::vector<Mh1Band>& bands,
    const std::string& stage)
{
    std::ostringstream text;
    text << "extern \"C\" void symmetrix_mh1_" << stage << "_tile(\n"
            "    const SymmetrixMh1RadialSourceArgsV1* source_args_ptr,\n"
            "    const SymmetrixMh1RadialEdgeArgsV1* edge_args_ptr)\n"
            "{\n"
            "    const SymmetrixMh1RadialSourceArgsV1& source_args = *source_args_ptr;\n"
            "    const SymmetrixMh1RadialEdgeArgsV1& edge_args = *edge_args_ptr;\n"
            "    Scalar* source_adjoint = static_cast<Scalar*>(source_args.source_adjoint);\n"
            "    const Scalar* harmonics_values =\n"
            "        static_cast<const Scalar*>(edge_args.harmonics_values);\n"
            "    const Scalar* harmonics_gradients =\n"
            "        static_cast<const Scalar*>(edge_args.harmonics_gradients);\n"
            "    for (std::int32_t receiver = 0;\n"
            "         receiver < static_cast<std::int32_t>(source_args.num_nodes);\n"
            "         ++receiver) {\n"
            "        const std::int32_t edge_begin = source_args.receiver_offsets[receiver];\n"
            "        const std::int32_t edge_end = source_args.receiver_offsets[receiver + 1];\n"
            "        for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {\n"
         << mh1_reverse_edge_body(program, bands,
                "receiver + source_args.tile_first",
                "source_args.tile_node_stride",
                "source_args.tile_node_stride")
         << "        }\n"
            "    }\n"
            "}\n\n";
    return text.str();
}

// Staged reverse edge state, shared by the legacy device kernel and the
// factored r0 route on both targets (upstream `k_Phi1_reverse` shape): one
// block per receiver, the receiver's edges staged in shared chunks (spline
// point, unit vector, harmonics, harmonic gradients, density force). Source
// rows are shared across receiver blocks, so the legacy device kernel adds
// each edge's source contribution atomically. Each edge's directed force is
// owned by its receiver block: the channels are warp-reduced into per-warp
// shared partials and folded in ascending warp order, so the force arithmetic
// is fixed and repeats bit for bit. The factored route stages one edge per
// thread, so the normalized harmonic gradients and the unit direction are
// computed once per edge instead of once per thread; its Host entry consumes
// the same state serially. `__align__` is a CUDA spelling and is emitted for
// the device target only.
std::string mh1_reverse_edge_state_source(
    const Mh1RadialProgram& program, const std::string& qualifier, bool device,
    std::int32_t fp32_chunk_base)
{
    const auto channels = program.channels;
    const auto edge_harmonics = program.edge_harmonics;
    const auto threads = 32 * ((channels + 31) / 32);
    std::ostringstream text;
    text << "constexpr std::int32_t mh1_radial_reverse_threads = " << threads
         << ";\n"
            "constexpr std::int32_t mh1_radial_reverse_warps =\n"
            "    mh1_radial_reverse_threads / 32;\n"
            "// Upstream `rev_blocks * 4 / sizeof(real)` register budget.\n"
            "constexpr std::int32_t mh1_radial_reverse_budget =\n"
            "    (mh1_radial_reverse_threads < 512\n"
            "        ? 512 / mh1_radial_reverse_threads : 1)\n"
            "    * 4 / static_cast<std::int32_t>(sizeof(Scalar));\n"
            "constexpr std::int32_t mh1_radial_reverse_min_blocks =\n"
            "    mh1_radial_reverse_budget > 0 ? mh1_radial_reverse_budget : 1;\n\n"
            "struct "
         << (device ? "__align__(16) " : "")
         << "Mh1RadialReverseEdge {\n"
            "    PointScalar x;\n"
            "    Scalar harmonic["
         << edge_harmonics
         << "];\n"
            "    Scalar gradient["
         << 3 * edge_harmonics
         << "];\n"
            "    Scalar x_over_r;\n    Scalar y_over_r;\n    Scalar z_over_r;\n"
            "    Scalar density_force;\n"
            "    std::int32_t source;\n"
            "    std::int32_t edge_type;\n"
            "    std::int32_t interval;\n"
            "};\n\n"
            "// Staged tile: 64 FP32 edges for r1_reverse (measured 23,552-byte\n"
            "// shared footprint at the qualified 128-channel shape), 128 FP32\n"
            "// for the R0 routes, and 64 FP64; capped so the staged edges plus\n"
            "// the per-warp force partials fit 48 KiB static shared.\n"
            "constexpr std::int32_t mh1_radial_reverse_chunk_base =\n"
            "    sizeof(Scalar) == 4 ? "
         << fp32_chunk_base
         << " : 64;\n"
            "constexpr std::int32_t mh1_radial_reverse_chunk_fit =\n"
            "    static_cast<std::int32_t>((48u * 1024u)\n"
            "        / (sizeof(Mh1RadialReverseEdge)\n"
            "            + 3u * mh1_radial_reverse_warps * sizeof(Scalar)));\n"
            "constexpr std::int32_t mh1_radial_reverse_chunk =\n"
            "    mh1_radial_reverse_chunk_fit < mh1_radial_reverse_chunk_base\n"
            "        ? mh1_radial_reverse_chunk_fit : mh1_radial_reverse_chunk_base;\n"
            "static_assert(mh1_radial_reverse_chunk >= 1,\n"
            "    \"one staged reverse edge must fit static shared memory\");\n\n"
         << qualifier
         << "void mh1_radial_stage_reverse(\n"
            "    const SymmetrixMh1RadialSourceArgsV1& source_args,\n"
            "    const SymmetrixMh1RadialEdgeArgsV1& edge_args,\n"
            "    const std::int32_t receiver_type, const Scalar density_adjoint,\n"
            "    const std::int32_t edge, Mh1RadialReverseEdge& state,\n"
            "    const bool with_density, const Scalar inv_h)\n"
            "{\n"
            "    state.source = source_args.neigh_indices[edge];\n"
            "    state.edge_type = source_args.neigh_types[edge]\n"
            "        * static_cast<std::int32_t>(source_args.active_type_count)\n"
            "        + receiver_type;\n"
            "    const EvaluationPoint point = evaluation_point_inv_h(\n"
            "        source_args.radial, source_args.radius[edge], inv_h);\n"
            "    state.interval = point.interval;\n"
            "    state.x = point.x;\n"
            "    const std::size_t coordinate_offset =\n"
            "        static_cast<std::size_t>(3) * edge;\n"
            "    const std::size_t edge_offset =\n"
            "        static_cast<std::size_t>(edge) * "
         << edge_harmonics << ";\n"
            "    if (edge_args.coordinates_are_unit != 0) {\n"
            "        if (edge_args.coordinate_scalar_size == sizeof(float)) {\n"
            "            const float* unit_xyz_float =\n"
            "                static_cast<const float*>(edge_args.xyz);\n"
            "            state.x_over_r = static_cast<Scalar>(unit_xyz_float[coordinate_offset]);\n"
            "            state.y_over_r = static_cast<Scalar>(unit_xyz_float[coordinate_offset + 1]);\n"
            "            state.z_over_r = static_cast<Scalar>(unit_xyz_float[coordinate_offset + 2]);\n"
            "        } else {\n"
            "            const double* unit_xyz_double =\n"
            "                static_cast<const double*>(edge_args.xyz);\n"
            "            state.x_over_r = static_cast<Scalar>(unit_xyz_double[coordinate_offset]);\n"
            "            state.y_over_r = static_cast<Scalar>(unit_xyz_double[coordinate_offset + 1]);\n"
            "            state.z_over_r = static_cast<Scalar>(unit_xyz_double[coordinate_offset + 2]);\n"
            "        }\n"
            "    } else {\n"
            "        const double* coords = static_cast<const double*>(edge_args.xyz);\n"
            "        const Scalar inv_r = Scalar(1) / static_cast<Scalar>(source_args.radius[edge]);\n"
            "        state.x_over_r = static_cast<Scalar>(coords[coordinate_offset]) * inv_r;\n"
            "        state.y_over_r = static_cast<Scalar>(coords[coordinate_offset + 1]) * inv_r;\n"
            "        state.z_over_r = static_cast<Scalar>(coords[coordinate_offset + 2]) * inv_r;\n"
            "    }\n" "    const Scalar* harmonics_values =\n"
            "        static_cast<const Scalar*>(edge_args.harmonics_values);\n"
            "    for (std::int32_t lm = 0; lm < "
         << edge_harmonics
         << "; ++lm)\n"
            "        state.harmonic[lm] = harmonics_values[edge_offset + lm];\n"
            "    const Scalar* harmonics_gradients =\n"
            "        static_cast<const Scalar*>(edge_args.harmonics_gradients);\n"
            "    if (harmonics_gradients == nullptr) {\n"
            "        direct_harmonic_gradients(\n"
            "            edge_args.xyz, edge_args.coordinate_scalar_size,\n"
            "            edge_args.coordinates_are_unit, coordinate_offset,\n"
            "            source_args.radius[edge], state.gradient);\n"
            "    } else {\n"
            "        for (std::int32_t index = 0; index < "
         << 3 * edge_harmonics
         << "; ++index)\n"
            "            state.gradient[index] =\n"
            "                harmonics_gradients[3 * edge_offset + index];\n"
            "    }\n"
            // The density term is not shared: the legacy kernel's table has
            // the rendered `density_function` as its trailing column, while the
            // factored table's density is its runtime `functions - 1` column
            // (see `mh1_factored_r0_reverse_density`). Factored callers stage
            // no density term here, so the legacy spline evaluation - and its
            // per-column-pass repeat - is skipped instead of being discarded.
            "    state.density_force = Scalar(0);\n"
            "    if (with_density) {\n"
            "        Scalar density_value = Scalar(0);\n"
            "        Scalar density_derivative = Scalar(0);\n"
            "        evaluate_radial(\n"
            "            edge_args.radial, state.edge_type, point, "
         << program.density_function
         << ",\n"
            "            density_value, density_derivative);\n"
            "        state.density_force = density_derivative * density_adjoint;\n"
            "    }\n"
            "}\n";
    return text.str();
}

// The device reverse kernel entry over `mh1_reverse_edge_state_source`.
std::string mh1_reverse_receiver_kernel(
    const Mh1RadialProgram& program, const std::vector<Mh1Band>& bands,
    const std::string& stage, const std::string& target)
{
    const auto channels = program.channels;
    std::vector<bool> used_lm2(
        static_cast<std::size_t>(program.source_harmonics), false);
    for (const Mh1Band& band : bands)
        for (const Mh1BandPath& band_path : band.paths)
            for (const auto& entry : band_path.rows_by_lm1)
                for (const Mh1RadialRow* row : entry.second)
                    used_lm2[static_cast<std::size_t>(row->lm2)] = true;

    std::ostringstream text;
    text << "extern \"C\" __global__\n"
            "__launch_bounds__(mh1_radial_reverse_threads, mh1_radial_reverse_min_blocks)\n"
            "void symmetrix_mh1_"
         << stage
         << "(\n"
            "    const SymmetrixMh1RadialSourceArgsV1 source_args,\n"
            "    const SymmetrixMh1RadialEdgeArgsV1 edge_args)\n"
            "{\n"
            "    __shared__ Mh1RadialReverseEdge tile[mh1_radial_reverse_chunk];\n"
            "    __shared__ Scalar force_partials[\n"
            "        3 * mh1_radial_reverse_warps * mh1_radial_reverse_chunk];\n"
            "    const std::int32_t channel = static_cast<std::int32_t>(threadIdx.x);\n"
            "    const std::int32_t lane = channel % 32;\n"
            "    const std::int32_t warp = channel / 32;\n"
            "    const bool active = channel < "
         << channels
         << ";\n"
            "    Scalar* source_adjoint = static_cast<Scalar*>(source_args.source_adjoint);\n"
            "    const Scalar* output_adjoint =\n"
            "        static_cast<const Scalar*>(source_args.output_adjoint);\n";
    if (!program.output_mask_identity)
        text << "    const Scalar* output_mask =\n"
                "        static_cast<const Scalar*>(source_args.output_mask);\n";
    text << "    const Scalar inv_h = Scalar(1) / static_cast<Scalar>(source_args.radial.h);\n"
            "    for (std::int64_t receiver_index = blockIdx.x;\n"
            "         receiver_index < source_args.num_nodes;\n"
            "         receiver_index += gridDim.x) {\n"
            "        const std::int32_t receiver =\n"
            "            static_cast<std::int32_t>(receiver_index);\n"
            "        const std::int32_t edge_begin = source_args.receiver_offsets[receiver];\n"
            "        const std::int32_t edge_end = source_args.receiver_offsets[receiver + 1];\n"
            "        if (edge_begin == edge_end) continue;\n"
            "        const std::int32_t receiver_type = source_args.node_types[receiver];\n"
            "        const Scalar density_adjoint =\n"
            "            static_cast<const Scalar*>(source_args.node_density_adjoint)[receiver];\n";
    for (long long lme = 0; lme < program.output_components; ++lme)
        text << "        Scalar output_adjoint_" << lme << " = Scalar(0);\n";
    text << "        if (active) {\n";
    for (long long lme = 0; lme < program.output_components; ++lme) {
        text << "            output_adjoint_" << lme << " = output_adjoint["
             << mh1_radial_lmajor_index(
                    program.output_slots[static_cast<std::size_t>(lme)],
                    "receiver", "source_args.num_nodes", "channel")
             << "]";
        if (!program.output_mask_identity)
            text << "\n                * output_mask[" << lme << " * "
                 << channels << " + channel]";
        text << ";\n";
    }
    text << "        }\n"
            "        for (std::int32_t chunk_begin = edge_begin; chunk_begin < edge_end;\n"
            "             chunk_begin += mh1_radial_reverse_chunk) {\n"
            "            const std::int32_t count =\n"
            "                edge_end - chunk_begin < mh1_radial_reverse_chunk\n"
            "                    ? edge_end - chunk_begin : mh1_radial_reverse_chunk;\n"
            "            __syncthreads();\n"
            "            for (std::int32_t slot = channel; slot < count;\n"
            "                 slot += static_cast<std::int32_t>(blockDim.x))\n"
            "                mh1_radial_stage_reverse(source_args, edge_args,\n"
            "                    receiver_type, density_adjoint, chunk_begin + slot,\n"
            "                    tile[slot], true, inv_h);\n"
            "            __syncthreads();\n"
            "            for (std::int32_t slot = 0; slot < count; ++slot) {\n"
            "                const Mh1RadialReverseEdge& state = tile[slot];\n"
            "                Scalar local_force_x = Scalar(0);\n"
            "                Scalar local_force_y = Scalar(0);\n"
            "                Scalar local_force_z = Scalar(0);\n"
            "                if (active) {\n"
            "                const std::int32_t source = state.source;\n"
            "                const std::int32_t edge_type = state.edge_type;\n"
            "                const PointScalar xx = state.x * state.x;\n"
            "                const EvaluationPoint point = {\n"
            "                    state.interval, state.x, xx, xx * state.x};\n"
            "                const Scalar x_over_r = state.x_over_r;\n"
            "                const Scalar y_over_r = state.y_over_r;\n"
            "                const Scalar z_over_r = state.z_over_r;\n"
            "                const Scalar* edge_gradients = state.gradient;\n";
    for (std::size_t lm2 = 0; lm2 < used_lm2.size(); ++lm2)
        if (used_lm2[lm2])
            text << "                Scalar source_acc_" << lm2
                 << " = Scalar(0);\n";
    text << mh1_render_bands(program, bands);
    for (std::size_t lm2 = 0; lm2 < used_lm2.size(); ++lm2)
        if (used_lm2[lm2])
            text << "                atomicAdd(source_adjoint + "
                 << mh1_radial_source_index(program,
                        program.source_slots[lm2], "source",
                        "source_args.num_nodes", "channel")
                 << ", source_acc_" << lm2 << ");\n";
    const auto shuffle = [&target](const char* value) {
        const auto mask = radial_shuffle_mask(target);
        return std::string("__shfl_down_sync(") + mask + ", " + value
            + ", offset, 32)";
    };
    text << "                }\n"
            "                for (std::int32_t offset = 16; offset > 0; offset /= 2) {\n"
            "                    local_force_x += "
         << shuffle("local_force_x")
         << ";\n"
            "                    local_force_y += "
         << shuffle("local_force_y")
         << ";\n"
            "                    local_force_z += "
         << shuffle("local_force_z")
         << ";\n"
            "                }\n"
            "                if (lane == 0) {\n"
            "                    Scalar* partial = force_partials\n"
            "                        + 3 * (warp * mh1_radial_reverse_chunk + slot);\n"
            "                    partial[0] = local_force_x;\n"
            "                    partial[1] = local_force_y;\n"
            "                    partial[2] = local_force_z;\n"
            "                }\n"
            "            }\n"
            "            __syncthreads();\n"
            "            for (std::int32_t slot = channel; slot < count;\n"
            "                 slot += static_cast<std::int32_t>(blockDim.x)) {\n"
            "                const Mh1RadialReverseEdge& state = tile[slot];\n"
            "                Scalar force_x = force_partials[3 * slot];\n"
            "                Scalar force_y = force_partials[3 * slot + 1];\n"
            "                Scalar force_z = force_partials[3 * slot + 2];\n"
            "                for (std::int32_t other = 1; other < mh1_radial_reverse_warps;\n"
            "                     ++other) {\n"
            "                    const Scalar* partial = force_partials\n"
            "                        + 3 * (other * mh1_radial_reverse_chunk + slot);\n"
            "                    force_x += partial[0];\n"
            "                    force_y += partial[1];\n"
            "                    force_z += partial[2];\n"
            "                }\n"
            "                force_x += state.density_force * state.x_over_r;\n"
            "                force_y += state.density_force * state.y_over_r;\n"
            "                force_z += state.density_force * state.z_over_r;\n"
            "                const std::size_t coordinate_offset =\n"
            "                    static_cast<std::size_t>(3) * (chunk_begin + slot);\n"
            "                edge_args.directed_forces[coordinate_offset] -=\n"
            "                    static_cast<double>(force_x);\n"
            "                edge_args.directed_forces[coordinate_offset + 1] -=\n"
            "                    static_cast<double>(force_y);\n"
            "                edge_args.directed_forces[coordinate_offset + 2] -=\n"
            "                    static_cast<double>(force_z);\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n";
    return text.str();
}

// Task 7d: the device receiver-sliced twin of the legacy radial reverse
// kernel. It is emitted BESIDE the untiled entries (R15), so the untiled
// device text is unchanged. The caller has offset the node-major inputs
// (`node_types`, `node_density_adjoint`, `receiver_offsets`) to the tile's
// first receiver and set `num_nodes` to the tile row count; the resident
// l-major tensors (`output_adjoint`, `source_adjoint`, `neighbor_features`)
// keep their full-N base and are addressed at `tile_first + row` with
// `tile_node_stride` (the full node count) as the prefix stride (R11).
// `neighbor_features` is source-indexed and shared across receiver tiles, so
// it is never offset (R10). The compact edge stream stays global-indexed:
// the caller's sliced receiver offsets select this tile's edges, and each
// edge's directed force is owned by exactly one receiver, hence one tile.
std::string mh1_reverse_tile_receiver_kernel(
    const Mh1RadialProgram& program, const std::vector<Mh1Band>& bands,
    const std::string& stage, const std::string& target)
{
    const auto channels = program.channels;
    std::vector<bool> used_lm2(
        static_cast<std::size_t>(program.source_harmonics), false);
    for (const Mh1Band& band : bands)
        for (const Mh1BandPath& band_path : band.paths)
            for (const auto& entry : band_path.rows_by_lm1)
                for (const Mh1RadialRow* row : entry.second)
                    used_lm2[static_cast<std::size_t>(row->lm2)] = true;

    std::ostringstream text;
    text << "extern \"C\" __global__\n"
            "__launch_bounds__(mh1_radial_reverse_threads, mh1_radial_reverse_min_blocks)\n"
            "void symmetrix_mh1_"
         << stage
         << "_tile(\n"
            "    const SymmetrixMh1RadialSourceArgsV1 source_args,\n"
            "    const SymmetrixMh1RadialEdgeArgsV1 edge_args)\n"
            "{\n"
            "    __shared__ Mh1RadialReverseEdge tile[mh1_radial_reverse_chunk];\n"
            "    __shared__ Scalar force_partials[\n"
            "        3 * mh1_radial_reverse_warps * mh1_radial_reverse_chunk];\n"
            "    const std::int32_t channel = static_cast<std::int32_t>(threadIdx.x);\n"
            "    const std::int32_t lane = channel % 32;\n"
            "    const std::int32_t warp = channel / 32;\n"
            "    const bool active = channel < "
         << channels
         << ";\n"
            "    Scalar* source_adjoint = static_cast<Scalar*>(source_args.source_adjoint);\n"
            "    const Scalar* output_adjoint =\n"
            "        static_cast<const Scalar*>(source_args.output_adjoint);\n";
    if (!program.output_mask_identity)
        text << "    const Scalar* output_mask =\n"
                "        static_cast<const Scalar*>(source_args.output_mask);\n";
    text << "    const Scalar inv_h = Scalar(1) / static_cast<Scalar>(source_args.radial.h);\n"
            "    for (std::int64_t receiver_index = blockIdx.x;\n"
            "         receiver_index < source_args.num_nodes;\n"
            "         receiver_index += gridDim.x) {\n"
            "        const std::int32_t receiver =\n"
            "            static_cast<std::int32_t>(receiver_index);\n"
            "        const std::int32_t edge_begin = source_args.receiver_offsets[receiver];\n"
            "        const std::int32_t edge_end = source_args.receiver_offsets[receiver + 1];\n"
            "        if (edge_begin == edge_end) continue;\n"
            "        const std::int32_t receiver_type = source_args.node_types[receiver];\n"
            "        const Scalar density_adjoint =\n"
            "            static_cast<const Scalar*>(source_args.node_density_adjoint)[receiver];\n";
    for (long long lme = 0; lme < program.output_components; ++lme)
        text << "        Scalar output_adjoint_" << lme << " = Scalar(0);\n";
    text << "        if (active) {\n";
    for (long long lme = 0; lme < program.output_components; ++lme) {
        text << "            output_adjoint_" << lme << " = output_adjoint["
             << mh1_radial_lmajor_index(
                    program.output_slots[static_cast<std::size_t>(lme)],
                    "receiver + source_args.tile_first",
                    "source_args.tile_node_stride", "channel")
             << "]";
        if (!program.output_mask_identity)
            text << "\n                * output_mask[" << lme << " * "
                 << channels << " + channel]";
        text << ";\n";
    }
    text << "        }\n"
            "        for (std::int32_t chunk_begin = edge_begin; chunk_begin < edge_end;\n"
            "             chunk_begin += mh1_radial_reverse_chunk) {\n"
            "            const std::int32_t count =\n"
            "                edge_end - chunk_begin < mh1_radial_reverse_chunk\n"
            "                    ? edge_end - chunk_begin : mh1_radial_reverse_chunk;\n"
            "            __syncthreads();\n"
            "            for (std::int32_t slot = channel; slot < count;\n"
            "                 slot += static_cast<std::int32_t>(blockDim.x))\n"
            "                mh1_radial_stage_reverse(source_args, edge_args,\n"
            "                    receiver_type, density_adjoint, chunk_begin + slot,\n"
            "                    tile[slot], true, inv_h);\n"
            "            __syncthreads();\n"
            "            for (std::int32_t slot = 0; slot < count; ++slot) {\n"
            "                const Mh1RadialReverseEdge& state = tile[slot];\n"
            "                Scalar local_force_x = Scalar(0);\n"
            "                Scalar local_force_y = Scalar(0);\n"
            "                Scalar local_force_z = Scalar(0);\n"
            "                if (active) {\n"
            "                const std::int32_t source = state.source;\n"
            "                const std::int32_t edge_type = state.edge_type;\n"
            "                const PointScalar xx = state.x * state.x;\n"
            "                const EvaluationPoint point = {\n"
            "                    state.interval, state.x, xx, xx * state.x};\n"
            "                const Scalar x_over_r = state.x_over_r;\n"
            "                const Scalar y_over_r = state.y_over_r;\n"
            "                const Scalar z_over_r = state.z_over_r;\n"
            "                const Scalar* edge_gradients = state.gradient;\n";
    for (std::size_t lm2 = 0; lm2 < used_lm2.size(); ++lm2)
        if (used_lm2[lm2])
            text << "                Scalar source_acc_" << lm2
                 << " = Scalar(0);\n";
    text << mh1_render_bands(program, bands, "source_args.tile_node_stride");
    for (std::size_t lm2 = 0; lm2 < used_lm2.size(); ++lm2)
        if (used_lm2[lm2])
            text << "                atomicAdd(source_adjoint + "
                 << mh1_radial_source_index(program,
                        program.source_slots[lm2], "source",
                        "source_args.tile_node_stride", "channel")
                 << ", source_acc_" << lm2 << ");\n";
    const auto shuffle = [&target](const char* value) {
        const auto mask = radial_shuffle_mask(target);
        return std::string("__shfl_down_sync(") + mask + ", " + value
            + ", offset, 32)";
    };
    text << "                }\n"
            "                for (std::int32_t offset = 16; offset > 0; offset /= 2) {\n"
            "                    local_force_x += "
         << shuffle("local_force_x")
         << ";\n"
            "                    local_force_y += "
         << shuffle("local_force_y")
         << ";\n"
            "                    local_force_z += "
         << shuffle("local_force_z")
         << ";\n"
            "                }\n"
            "                if (lane == 0) {\n"
            "                    Scalar* partial = force_partials\n"
            "                        + 3 * (warp * mh1_radial_reverse_chunk + slot);\n"
            "                    partial[0] = local_force_x;\n"
            "                    partial[1] = local_force_y;\n"
            "                    partial[2] = local_force_z;\n"
            "                }\n"
            "            }\n"
            "            __syncthreads();\n"
            "            for (std::int32_t slot = channel; slot < count;\n"
            "                 slot += static_cast<std::int32_t>(blockDim.x)) {\n"
            "                const Mh1RadialReverseEdge& state = tile[slot];\n"
            "                Scalar force_x = force_partials[3 * slot];\n"
            "                Scalar force_y = force_partials[3 * slot + 1];\n"
            "                Scalar force_z = force_partials[3 * slot + 2];\n"
            "                for (std::int32_t other = 1; other < mh1_radial_reverse_warps;\n"
            "                     ++other) {\n"
            "                    const Scalar* partial = force_partials\n"
            "                        + 3 * (other * mh1_radial_reverse_chunk + slot);\n"
            "                    force_x += partial[0];\n"
            "                    force_y += partial[1];\n"
            "                    force_z += partial[2];\n"
            "                }\n"
            "                force_x += state.density_force * state.x_over_r;\n"
            "                force_y += state.density_force * state.y_over_r;\n"
            "                force_z += state.density_force * state.z_over_r;\n"
            "                const std::size_t coordinate_offset =\n"
            "                    static_cast<std::size_t>(3) * (chunk_begin + slot);\n"
            "                edge_args.directed_forces[coordinate_offset] -=\n"
            "                    static_cast<double>(force_x);\n"
            "                edge_args.directed_forces[coordinate_offset + 1] -=\n"
            "                    static_cast<double>(force_y);\n"
            "                edge_args.directed_forces[coordinate_offset + 2] -=\n"
            "                    static_cast<double>(force_z);\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n";
    return text.str();
}

} // namespace

// ---------------------------------------------------------------------------
// Source assembly (global scope: the exported entries have C linkage).
// ---------------------------------------------------------------------------

std::string render_mh1_radial_stage_source(
    const std::string& stage, bool reverse, const nlohmann::json& model,
    const std::string& target)
{
    const bool named_reverse = stage.find("_reverse") != std::string::npos;
    const bool named_forward = stage.find("_forward") != std::string::npos;
    if (named_forward == named_reverse)
        reject(
            "MH1 radial renderer renders only forward and reverse stages, got '"
            + stage + "'");
    if (named_reverse != reverse)
        reject(
            "MH1 radial stage '" + stage + "' declares the "
            + (reverse ? "reverse" : "forward") + " direction but its name says '"
            + (named_reverse ? "reverse" : "forward") + "'");
    const bool forward = !reverse;
    const bool factored_r0 = stage == "r0_forward" || stage == "r0_reverse";
    if (stage.find("r0_") != 0 && stage.find("r1_") != 0
        && stage.find("r2_") != 0)
        reject(
            "MH1 radial renderer renders the radial slots r0_forward, "
            "r0_reverse, r1_forward, r1_reverse, got '" + stage + "'");
    if (!is_supported_target(target))
        reject("MH1 stage target must be host, a CUDA sm_<arch>, or a gfx target");
    const bool device = is_device_target(target);
    const std::string_view shuffle_mask = radial_shuffle_mask(target);
    // Both radial forward stages keep the base 64-edge tile and the
    // one-argument __launch_bounds__. Upstream k_Phi1's 128-edge chunk with
    // fwd_blocks = 640 / 128 = 5 regressed r1_forward on the 5,000-atom graph
    // in both schedules (R1 closure: +124.5 us, 1,379.6 -> 1,504.1; one-block:
    // +111.2 us, 1,389.3 -> 1,500.6), so the base emission is retained.
    Mh1RadialProgram program = mh1_radial_program(model);
    program.mask_halo_address = is_gfx_target(target) && !factored_r0;
    const std::vector<Mh1Band> bands = mh1_reverse_bands(program);
    const std::string qualifier =
        device ? "__device__ __attribute__((always_inline)) inline\n"
               : "inline\n";

    std::ostringstream text;
    text << "// MH1 " << stage
         << " stage body (M2 Task 4). Rendered by the C++ radial stage\n"
            "// renderer from the projected MH1 contract; the registry emits\n"
            "// the ABI header, identity symbols, and entry points around this\n"
            "// body. No whole-module generator identity appears here.\n"
            "\n"
         << (is_gfx_target(target)
                 ? "#if defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)\n"
                 : "#if defined(__CUDACC_RTC__)\n")
         << "namespace std {\n"
            "using ::int32_t;\n"
            "using ::uint32_t;\n"
            "using ::int64_t;\n"
            "using size_t = decltype(sizeof(0));\n"
            "}\n"
            "#else\n"
            "#include <cmath>\n"
            "#include <cstddef>\n"
            "#include <cstdint>\n"
            "#endif\n"
            "\n"
         << (device ? std::string()
                    : std::string(
                          "// Test-only counters for the Host channel-block\n"
                          "// schedule: the radial stage parity test builds this\n"
                          "// source with -DSYMMETRIX_MH1_RADIAL_CHANNEL_COUNTER\n"
                          "// and reads the symbols to prove the per-edge state\n"
                          "// is hoisted out of the channel lanes and every\n"
                          "// channel still evaluates exactly once. Production\n"
                          "// artifacts compile both hooks out.\n"
                          "#if defined(SYMMETRIX_MH1_RADIAL_CHANNEL_COUNTER)\n"
                          "extern \"C\" unsigned long long\n"
                          "    symmetrix_mh1_radial_edge_setups = 0;\n"
                          "extern \"C\" unsigned long long\n"
                          "    symmetrix_mh1_radial_lane_blocks = 0;\n"
                          "extern \"C\" unsigned long long\n"
                          "    symmetrix_mh1_radial_channel_lanes = 0;\n"
                          "#define MH1_RADIAL_EDGE_SETUP() \\\n"
                          "    (++symmetrix_mh1_radial_edge_setups)\n"
                          "#define MH1_RADIAL_LANE_BLOCK() \\\n"
                          "    (++symmetrix_mh1_radial_lane_blocks)\n"
                          "#define MH1_RADIAL_CHANNEL_LANE() \\\n"
                          "    (++symmetrix_mh1_radial_channel_lanes)\n"
                          "#else\n"
                          "#define MH1_RADIAL_EDGE_SETUP() static_cast<void>(0)\n"
                          "#define MH1_RADIAL_LANE_BLOCK() static_cast<void>(0)\n"
                          "#define MH1_RADIAL_CHANNEL_LANE() static_cast<void>(0)\n"
                          "#endif\n"
                          "\n"))
         << (!device && forward
                    ? std::string(
                          "#if defined(SYMMETRIX_MH1_RADIAL_CHANNEL_COUNTER)\n"
                          "extern \"C\" unsigned long long\n"
                          "    symmetrix_mh1_radial_block_visits = 0;\n"
                          "#define MH1_RADIAL_BLOCK_VISIT() \\\n"
                          "    (++symmetrix_mh1_radial_block_visits)\n"
                          "#else\n"
                          "#define MH1_RADIAL_BLOCK_VISIT() static_cast<void>(0)\n"
                          "#endif\n\n")
                    : std::string())
         << "namespace {\n"
            "\n"
            "using Scalar = float;\n"
            "\n"
         << (device ? std::string()
                    : std::string(
                          "constexpr std::int32_t mh1_radial_channel_block = "
                              "16;\n"
                          "\n"))
         << mh1_spline_helpers_source(qualifier) << "\n"
         << mh1_harmonic_gradients_source(qualifier, program.edge_harmonics)
         << "\n";

    // Keeping the channel out of the address selection avoids hipRTC
    // spilling the R1 reverse accumulators on gfx1151. Both bases are
    // unsigned element offsets, so only the selected one is dereferenced.
    if (program.mask_halo_address)
        text << qualifier
             << "std::size_t mh1_radial_source_base(bool remote, std::size_t owned, std::size_t halo)\n"
                "{\n"
                "    const auto mask = -static_cast<std::size_t>(remote);\n"
                "    return owned ^ ((owned ^ halo) & mask);\n"
                "}\n\n";

    if (forward) {
        if (device)
            text << mh1_forward_receiver_source(program, qualifier) << "\n";
        else
            text << mh1_forward_owner_host_source(program) << "\n";
        if (factored_r0)
            text << mh1_factored_r0_forward_owner_source(
                program, qualifier, device, shuffle_mask)
                 << "\n";
    } else if (device || factored_r0) {
        // One staged-edge state (spline point, unit direction, harmonics,
        // harmonic gradients, density force) feeds the legacy device kernel
        // and the factored r0 route; the factored Host entry stages the same
        // state serially.
        text << mh1_reverse_edge_state_source(
                    program, qualifier, device,
                    stage == "r1_reverse" ? 74 : 128)
             << "\n";
    }
    if (factored_r0 && !forward)
        text << mh1_factored_r0_reverse_source(
                    program, qualifier, device, shuffle_mask)
             << "\n";

    text << "} // namespace\n\n";

    if (forward) {
        if (device) {
            text << "extern \"C\" __global__\n"
                    "__launch_bounds__(mh1_radial_forward_threads)\n"
                    "void symmetrix_mh1_"
                 << (factored_r0 ? stage + "_unfactored" : stage)
                 << "(const SymmetrixMh1RadialForwardArgsV1 args)\n"
                    "{\n"
                    "    __shared__ Mh1RadialForwardEdge tile[mh1_radial_edge_tile];\n"
                    "    const std::int32_t channel = static_cast<std::int32_t>(threadIdx.x);\n"
                    "    const bool active = channel < "
                 << program.channels
                 << ";\n"
                    "    for (std::int64_t receiver = blockIdx.x;\n"
                    "         receiver < args.num_nodes; receiver += gridDim.x) {\n"
                    "        mh1_radial_forward_receiver(\n"
                    "            &args, static_cast<std::int32_t>(receiver), channel, active,\n"
                    "            tile, static_cast<Scalar*>(args.output));\n"
                    "    }\n"
                    "}\n";
        } else {
            text << "extern \"C\" void symmetrix_mh1_"
                 << (factored_r0 ? stage + "_unfactored" : stage)
                 << "(\n"
                    "    const SymmetrixMh1RadialForwardArgsV1* args)\n"
                    "{\n"
                    "    Scalar* output = static_cast<Scalar*>(args->output);\n"
                    "    for (std::int32_t receiver = 0;\n"
                    "         receiver < static_cast<std::int32_t>(args->num_nodes);\n"
                    "         ++receiver) {\n"
                    "        for (std::int32_t channel_begin = 0;\n"
                    "             channel_begin < "
                 << program.channels
                 << ";\n"
                    "             channel_begin += mh1_radial_channel_block) {\n"
                    "            const std::int32_t remaining = "
                 << program.channels
                 << " - channel_begin;\n"
                    "            const std::int32_t lane_count =\n"
                    "                remaining < mh1_radial_channel_block\n"
                    "                    ? remaining : mh1_radial_channel_block;\n"
                    "            mh1_radial_forward_owner_block(\n"
                    "                args, receiver, channel_begin, lane_count,\n"
                    "                output);\n"
                    "        }\n"
                    "    }\n"
                    "}\n";
        }
        if (factored_r0) {
            if (device) {
                text << "extern \"C\" __global__\n"
                        "__launch_bounds__(mh1_factored_r0_forward_threads)\n"
                        "void symmetrix_mh1_r0_forward(\n"
                        "    const SymmetrixMh1RadialForwardArgsV1 args)\n"
                        "{\n"
                        "    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x) & 31;\n"
                        "    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x) >> 5;\n"
                        "    const std::int32_t nodes_per_block =\n"
                        "        static_cast<std::int32_t>(blockDim.x) >> 5;\n"
                        "    for (std::int64_t node =\n"
                        "             static_cast<std::int64_t>(nodes_per_block) * blockIdx.x + warp;\n"
                        "         node < args.num_nodes;\n"
                        "         node += static_cast<std::int64_t>(nodes_per_block) * gridDim.x)\n"
                        "        mh1_factored_r0_forward_receiver(\n"
                        "            &args, static_cast<std::int32_t>(node), lane,\n"
                        "            static_cast<Scalar*>(args.output));\n"
                        "}\n";
            } else {
                text << "extern \"C\" void symmetrix_mh1_r0_forward(\n"
                        "    const SymmetrixMh1RadialForwardArgsV1* args)\n"
                        "{\n"
                        "    Scalar* output = static_cast<Scalar*>(args->output);\n"
                        "    for (std::int32_t receiver = 0;\n"
                        "         receiver < static_cast<std::int32_t>(args->num_nodes);\n"
                        "         ++receiver)\n"
                        "        mh1_factored_r0_forward_receiver(\n"
                        "            args, receiver, 0, 1, output);\n"
                        "}\n";
            }
        }
    }

    if (reverse) {
        const std::string legacy_stage = factored_r0 ? stage + "_unfactored" : stage;
        if (device) {
            text << mh1_reverse_receiver_kernel(program, bands, legacy_stage, target);
            if (factored_r0) {
                const long long r0_levels = static_cast<long long>(
                    std::llround(std::sqrt(static_cast<double>(program.edge_harmonics))));
                const long long r0_mp_count = r0_levels > 1
                    ? (r0_levels - 1) * (r0_levels - 1) : 1;
                text << "extern \"C\" __global__\n"
                        "__launch_bounds__(mh1_factored_r0_reverse_threads)\n"
                        "void symmetrix_mh1_r0_reverse(\n"
                        "    const SymmetrixMh1RadialSourceArgsV1 source_args,\n"
                        "    const SymmetrixMh1RadialEdgeArgsV1 edge_args)\n"
                        "{\n"
                        "    __shared__ Mh1FactoredR0ReverseEdge\n"
                        "        tile[mh1_factored_r0_reverse_stage_edges];\n"
                        "    __shared__ Scalar fp_tile[mh1_factored_r0_reverse_stage_edges][4][3];\n"
                        "    const std::int32_t thread =\n"
                        "        static_cast<std::int32_t>(threadIdx.x);\n"
                        "    const std::int32_t nb =\n"
                        "        static_cast<std::int32_t>(\n"
                        "            source_args.radial.functions) - 1;\n"
                        "    const std::int32_t group_threads =\n"
                        "        32 * ((nb + 31) / 32);\n"
                        "    const std::int32_t group = thread / group_threads;\n"
                        "    const std::int32_t f = thread - group * group_threads;\n"
                        "    const std::int32_t g_warp = f >> 5;\n"
                        "    const std::int32_t g_warps = group_threads >> 5;\n"
                        "    const std::int32_t active_type_count =\n"
                        "        static_cast<std::int32_t>(source_args.active_type_count);\n"
                        "    const std::int32_t stride = active_type_count + 1;\n"
                        "    const Scalar inv_h = Scalar(1) / static_cast<Scalar>(source_args.radial.h);\n"
                        "    for (std::int64_t receiver_index = blockIdx.x;\n"
                        "         receiver_index < source_args.num_nodes;\n"
                        "         receiver_index += gridDim.x) {\n"
                        "        const std::int32_t receiver =\n"
                        "            static_cast<std::int32_t>(receiver_index);\n"
                        "        const std::int32_t receiver_type =\n"
                        "            source_args.node_types[receiver];\n"
                        // Upstream's grid.y is the source species: the block
                        // walks only that type's range of the type-sorted
                        // compact stream, so no per-edge type filter scan.
                        "        for (std::int32_t source_type =\n"
                        "                 static_cast<std::int32_t>(blockIdx.y);\n"
                        "             source_type < active_type_count;\n"
                        "             source_type +=\n"
                        "                 static_cast<std::int32_t>(gridDim.y)) {\n"
                        "            const std::int32_t column = source_type * nb + f;\n"
                        "            const bool owns_column = f < nb;\n"
                        "            Scalar adjoint_lm["
                     << program.edge_harmonics
                     << "];\n"
                        "            Scalar Tg[3][" << r0_mp_count << "];\n"
                        "            if (owns_column) {\n"
                        "                mh1_factored_r0_reverse_adjoints(\n"
                        "                    source_args, receiver, column, adjoint_lm);\n"
                        "                mh1_factored_r0_build_T(adjoint_lm, Tg);\n"
                        "            }\n"
                        "            const std::int64_t type_begin =\n"
                        "                source_args.type_offsets[\n"
                        "                    static_cast<std::int64_t>(receiver) * stride\n"
                        "                        + source_type];\n"
                        "            const std::int64_t type_end =\n"
                        "                source_args.type_offsets[\n"
                        "                    static_cast<std::int64_t>(receiver) * stride\n"
                        "                        + source_type + 1];\n"
                        "            for (std::int64_t slot_begin = type_begin;\n"
                        "                 slot_begin < type_end;\n"
                        "                 slot_begin +=\n"
                        "                     mh1_factored_r0_reverse_stage_edges) {\n"
                        "                const std::int32_t count =\n"
                        "                    static_cast<std::int32_t>(\n"
                        "                        type_end - slot_begin\n"
                        "                                < mh1_factored_r0_reverse_stage_edges\n"
                        "                            ? type_end - slot_begin\n"
                        "                            : mh1_factored_r0_reverse_stage_edges);\n"
                        "                __syncthreads();\n"
                        "                if (thread < mh1_factored_r0_reverse_stage_edges\n"
                        "                    && slot_begin + thread < type_end)\n"
                        "                    mh1_factored_r0_stage_reverse(source_args,\n"
                        "                        edge_args, receiver_type,\n"
                        "                        source_args.type_edges[slot_begin + thread],\n"
                        "                        tile[thread], inv_h);\n"
                        "                __syncthreads();\n"
                        "                for (std::int32_t slot = group; slot < count; slot += 2) {\n"
                        "                    const Mh1FactoredR0ReverseEdge& state = tile[slot];\n"
                        "                    Scalar force_x = Scalar(0);\n"
                        "                    Scalar force_y = Scalar(0);\n"
                        "                    Scalar force_z = Scalar(0);\n"
                        "                    if (owns_column)\n"
                        "                        mh1_factored_r0_reverse_column(source_args,\n"
                        "                            edge_args, column, adjoint_lm, Tg, state,\n"
                        "                            force_x, force_y, force_z);\n"
                        "                    if (f == 0)\n"
                        "                        mh1_factored_r0_reverse_density(\n"
                        "                            source_args, edge_args, receiver,\n"
                        "                            state, force_x, force_y, force_z);\n"
                        "                    for (std::int32_t offset = 16; offset > 0; offset /= 2) {\n"
                        "                        force_x += __shfl_down_sync(" << shuffle_mask << ", force_x, offset, 32);\n"
                        "                        force_y += __shfl_down_sync(" << shuffle_mask << ", force_y, offset, 32);\n"
                        "                        force_z += __shfl_down_sync(" << shuffle_mask << ", force_z, offset, 32);\n"
                        "                    }\n"
                        "                    if ((thread & 31) == 0) {\n"
                        "                        fp_tile[slot][g_warp][0] = force_x;\n"
                        "                        fp_tile[slot][g_warp][1] = force_y;\n"
                        "                        fp_tile[slot][g_warp][2] = force_z;\n"
                        "                    }\n"
                        "                }\n"
                        "                __syncthreads();\n"
                        "                if (thread < count) {\n"
                        "                    Scalar fx = Scalar(0), fy = Scalar(0), fz = Scalar(0);\n"
                        "                    for (std::int32_t w = 0; w < g_warps; ++w) {\n"
                        "                        fx += fp_tile[thread][w][0];\n"
                        "                        fy += fp_tile[thread][w][1];\n"
                        "                        fz += fp_tile[thread][w][2];\n"
                        "                    }\n"
                        "                    double* dst = edge_args.directed_forces\n"
                        "                        + static_cast<std::size_t>(3) * tile[thread].edge;\n"
                        "                    dst[0] -= static_cast<double>(fx);\n"
                        "                    dst[1] -= static_cast<double>(fy);\n"
                        "                    dst[2] -= static_cast<double>(fz);\n"
                        "                }\n"
                        "            }\n"
                        "        }\n"
                        "    }\n"
                        "}\n";
            }
            // Task 7d: append the receiver-sliced device twin after the
            // untiled (and factored) entries, so the untiled device text is
            // unchanged (R15).
            text << mh1_reverse_tile_receiver_kernel(program, bands, stage, target);
        } else {
            text << "extern \"C\" void symmetrix_mh1_" << legacy_stage
                 << "(\n"
                    "    const SymmetrixMh1RadialSourceArgsV1* source_args_ptr,\n"
                    "    const SymmetrixMh1RadialEdgeArgsV1* edge_args_ptr)\n"
                    "{\n"
                    "    const SymmetrixMh1RadialSourceArgsV1& source_args = *source_args_ptr;\n"
                    "    const SymmetrixMh1RadialEdgeArgsV1& edge_args = *edge_args_ptr;\n"
                    "    Scalar* source_adjoint = static_cast<Scalar*>(source_args.source_adjoint);\n"
                    "    const Scalar* harmonics_values =\n"
                    "        static_cast<const Scalar*>(edge_args.harmonics_values);\n"
                    "    const Scalar* harmonics_gradients =\n"
                    "        static_cast<const Scalar*>(edge_args.harmonics_gradients);\n"
                    "    for (std::int32_t receiver = 0;\n"
                    "         receiver < static_cast<std::int32_t>(source_args.num_nodes);\n"
                    "         ++receiver) {\n"
                    "        const std::int32_t edge_begin = source_args.receiver_offsets[receiver];\n"
                    "        const std::int32_t edge_end = source_args.receiver_offsets[receiver + 1];\n"
                    "        for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {\n"
                 << mh1_reverse_edge_body(program, bands)
                 << "        }\n"
                    "    }\n"
                    "}\n";
            if (factored_r0) {
                text << "extern \"C\" void symmetrix_mh1_r0_reverse(\n"
                        "    const SymmetrixMh1RadialSourceArgsV1* source_args_ptr,\n"
                        "    const SymmetrixMh1RadialEdgeArgsV1* edge_args_ptr)\n"
                        "{\n"
                        "    const SymmetrixMh1RadialSourceArgsV1& source_args = *source_args_ptr;\n"
                        "    const SymmetrixMh1RadialEdgeArgsV1& edge_args = *edge_args_ptr;\n"
                        "    const std::int32_t nb =\n"
                        "        static_cast<std::int32_t>(source_args.radial.functions) - 1;\n"
                        "    const Scalar inv_h = Scalar(1) / static_cast<Scalar>(source_args.radial.h);\n"
                        "    for (std::int32_t receiver = 0; receiver < source_args.num_nodes; ++receiver) {\n"
                        "        const std::int32_t receiver_type = source_args.node_types[receiver];\n"
                        "        const Scalar density_adjoint =\n"
                        "            static_cast<const Scalar*>(source_args.node_density_adjoint)[receiver];\n"
                        "        for (std::int32_t edge = source_args.receiver_offsets[receiver];\n"
                        "             edge < source_args.receiver_offsets[receiver + 1]; ++edge) {\n"
                        "            Mh1RadialReverseEdge state;\n"
                        "            mh1_radial_stage_reverse(source_args, edge_args,\n"
                        "                receiver_type, density_adjoint, edge, state,\n"
                        "                false, inv_h);\n"
                        "            Scalar force_x = Scalar(0);\n"
                        "            Scalar force_y = Scalar(0);\n"
                        "            Scalar force_z = Scalar(0);\n"
                        // The receiver adjoint of column `source*NB + function`
                        // only exists for the edge's own source species: the
                        // Phi0 rows are block-diagonal in the source pair, so
                        // the columns of the other source blocks never consume
                        // this edge.
                        "            const std::int32_t column_begin =\n"
                        "                source_args.neigh_types[edge] * nb;\n"
                        "            const std::int32_t column_end = column_begin + nb;\n"
                        "            for (std::int32_t column = column_begin;\n"
                        "                 column < column_end; ++column) {\n"
                        "                Scalar adjoint_lm["
                     << program.edge_harmonics
                     << "];\n"
                        "                mh1_factored_r0_reverse_adjoints(\n"
                        "                    source_args, receiver, column, adjoint_lm);\n"
                        "                Scalar x = Scalar(0);\n"
                        "                Scalar y = Scalar(0);\n"
                        "                Scalar z = Scalar(0);\n"
                        "                mh1_factored_r0_reverse_column(source_args,\n"
                        "                    edge_args, column, adjoint_lm, state, x, y, z);\n"
                        "                force_x += x;\n"
                        "                force_y += y;\n"
                        "                force_z += z;\n"
                        "            }\n"
                        "            mh1_factored_r0_reverse_density(\n"
                        "                source_args, edge_args, receiver, state,\n"
                        "                force_x, force_y, force_z);\n"
                        "            const std::size_t offset = static_cast<std::size_t>(3) * edge;\n"
                        "            edge_args.directed_forces[offset] -=\n"
                        "                static_cast<double>(force_x);\n"
                        "            edge_args.directed_forces[offset + 1] -=\n"
                        "                static_cast<double>(force_y);\n"
                        "            edge_args.directed_forces[offset + 2] -=\n"
                        "                static_cast<double>(force_z);\n"
                        "        }\n"
                        "    }\n"
                        "}\n";
            }
            // Task 6: emit the receiver-sliced twin beside the untiled (and
            // factored) entries, host-only, so the untiled artifact text is
            // unchanged (R15).
            text << mh1_reverse_host_tile_source(program, bands, stage);
        }
    }

    return text.str();
}

} // namespace symmetrix::render
