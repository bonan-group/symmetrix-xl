#include "foundation_launch_policy.hpp"
// C++ port of symmetrix.foundation_pipeline_r0_codegen (M1 Task 6).
//
// Mirrors the Python renderer exactly: the same staged solid harmonics, the
// same 35-term gradient table, and the same emitted kernel structure. The
// Python renderer stays the production path and the numerical oracle; this
// port exists for the unified C++ render stage (Task 10 cutover).
//
// Tables:
// - _SH_NORM and _GRAD_TERMS are transcribed verbatim from
//   foundation_pipeline_r0_codegen.py:27-44 and :48-84 (the Python source
//   itself transcribes them; they are upstream precontracted constants).
// - The sn_norm_c entries are COMPUTED as _SH_NORM[lm] *
//   _MACE_HARMONIC_NORMALIZATION in double precision, exactly like
//   foundation_pipeline_r0_codegen.py:92-93 — never transcribed.

#include "hip_target_capabilities.hpp"
#include "jit_stage_render_common.hpp"
#include "jit_stage_render_m.hpp"
#include "jit_stage_render_r1.hpp"
#include "jit_stage_render_readout.hpp"

#include <array>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace symmetrix::render {
namespace {

// foundation_pipeline_r0_codegen.py:24
constexpr double kMaceHarmonicNormalization = 3.5449077018110318;

// Sphericart-orthonormal constants for lm = 0..15 (solid-harmonic sh_norm).
// Transcribed from foundation_pipeline_r0_codegen.py:27-44.
constexpr std::array<double, 16> kShNorm = {
    0.28209479177387814, 0.4886025119029199,  0.4886025119029199,
    0.4886025119029199,  1.0925484305920792,  1.0925484305920792,
    0.31539156525252,    1.0925484305920792,  0.5462742152960396,
    0.5900435899266435,  2.8906114426405543,  0.4570457994644657,
    0.3731763325901154,  0.4570457994644657,  1.4453057213202771,
    0.5900435899266435,
};

// Upstream precontracted derivative tensor terms: (lm, shuffled axis d,
// mp, c) with d/dx_shuf_d solid_lm = sum(c * solid_mp).
// Transcribed from foundation_pipeline_r0_codegen.py:48-84.
struct GradTerm {
    int lm;
    int d;
    int mp;
    int coefficient;
};

constexpr std::array<GradTerm, 35> kGradTerms = {{
    {1, 1, 0, 1},   {2, 2, 0, 1},   {3, 0, 0, 1},   {4, 0, 1, 1},
    {4, 1, 3, 1},   {5, 1, 2, 1},   {5, 2, 1, 1},   {6, 0, 3, -2},
    {6, 1, 1, -2},  {6, 2, 2, 4},   {7, 0, 2, 1},   {7, 2, 3, 1},
    {8, 0, 3, 2},   {8, 1, 1, -2},  {9, 0, 4, 6},   {9, 1, 8, 3},
    {10, 0, 5, 1},  {10, 1, 7, 1},  {10, 2, 4, 1},  {11, 0, 4, -2},
    {11, 1, 6, 2},  {11, 1, 8, 1},  {11, 2, 5, 8},  {12, 0, 7, -6},
    {12, 1, 5, -6}, {12, 2, 6, 3},  {13, 0, 6, 2},  {13, 0, 8, -1},
    {13, 1, 4, -2}, {13, 2, 7, 8},  {14, 0, 7, 2},  {14, 1, 5, -2},
    {14, 2, 8, 1},  {15, 0, 8, 3},  {15, 1, 4, -6},
}};


// foundation_pipeline_r0_codegen.py:87-89.
int t_index(int l, int d, int mp)
{
    const int base = l == 1 ? 0 : (l == 2 ? 3 : 12);
    return base + d * (2 * l - 1) + mp - (l - 1) * (l - 1);
}

// The gradient-table degree of one lm (l = 1 below 4, 2 below 9, else 3),
// as used by _t_index calls in foundation_pipeline_r0_codegen.py:113/144.
int term_l(int lm)
{
    return lm < 4 ? 1 : (lm < 9 ? 2 : 3);
}
// foundation_pipeline_r0_codegen.py:92-93 (the computed sn_norm_c table).
std::string sn_norm_c_literal(int lm)
{
    return codegen::c_float(kShNorm[lm] * kMaceHarmonicNormalization);
}

// The solid-harmonic staging truncates to the declared harmonic count: the
// s[] arrays are pipeline_r0_harmonics-sized, so shells above the declared
// l_max must not be written. The s[0] line stays in the template literal;
// this emits the lm>=1 tail. For 16 harmonics the emitted lines are the
// canonical table verbatim.
std::string solid_harmonics_lines(int harmonics, int first_lm)
{
    static const char* kSolidLines[16] = {
        "s[0] = 1.0f;",
        "s[1] = y;",
        "s[2] = z;",
        "s[3] = x;",
        "s[4] = x*y;",
        "s[5] = y*z;",
        "s[6] = 3.0f*zz - r2;",
        "s[7] = x*z;",
        "s[8] = xx - yy;",
        "s[9] = y*(3.0f*xx - yy);",
        "s[10] = x*y*z;",
        "s[11] = y*f5;",
        "s[12] = z*(5.0f*zz - 3.0f*r2);",
        "s[13] = x*f5;",
        "s[14] = z*(xx - yy);",
        "s[15] = x*(xx - 3.0f*yy);",
    };
    std::vector<std::string> lines;
    for (int lm = first_lm; lm < harmonics && lm < 16; ++lm)
        lines.push_back(std::string("    ") + kSolidLines[lm]);
    return join(lines, "\n");
}

// foundation_pipeline_r0_codegen.py:96-101 (aC-indexed form) and
// :755-760 (aC_T-indexed host form). The host form indexes "aC_T[lm][b]".
std::string term_expression(
    int lm, int coefficient, const char* array_name, const char* index_tail)
{
    const std::string base =
        std::string(array_name) + "[" + std::to_string(lm) + index_tail;
    if (coefficient == 1)
        return base;
    if (coefficient == -1)
        return "-" + base;
    return codegen::c_float(static_cast<double>(coefficient)) + " * " + base;
}

// foundation_pipeline_r0_codegen.py:104-121. The staged solid harmonics and
// the tg indices they feed truncate to the declared harmonic count; slots
// outside the declared shells keep the fixed-tail zero fill.
std::string render_tg_build(int harmonics)
{
    std::map<int, std::string> seen;
    std::vector<std::string> lines;
    for (const auto& term : kGradTerms) {
        if (term.lm >= harmonics)
            continue;
        const int index = t_index(term_l(term.lm), term.d, term.mp);
        const std::string expression =
            term_expression(term.lm, term.coefficient, "aC", "]");
        const auto existing = seen.find(index);
        if (existing != seen.end()) {
            lines.push_back(
                "    tg[" + std::to_string(index) + "] += " + expression + ";");
        } else {
            seen.emplace(index, expression);
            lines.push_back(
                "    tg[" + std::to_string(index) + "] = " + expression + ";");
        }
    }
    std::vector<std::string> zeroed;
    for (int index = 0; index < 27; ++index)
        if (seen.find(index) == seen.end())
            zeroed.push_back("    tg[" + std::to_string(index) + "] = 0.0f;");
    zeroed.insert(zeroed.end(), lines.begin(), lines.end());
    return join(zeroed, "\n");
}

// foundation_pipeline_r0_codegen.py:124-135. Missing per-l VL terms must be
// zero: the fixed tail arithmetic (vl_total/vl_degree) references all four.
std::string render_vl_sums(int harmonics)
{
    std::vector<std::string> lines;
    for (int l = 0; l < 4; ++l) {
        if (l * l >= harmonics) {
            lines.push_back(
                "        const float vl" + std::to_string(l) + " = 0.0f;");
            continue;
        }
        std::vector<int> entries;
        for (int lm = l * l; lm < 16 && lm < (l + 1) * (l + 1); ++lm)
            entries.push_back(lm);
        lines.push_back(
            "        float vl" + std::to_string(l) + " = aC["
            + std::to_string(entries[0]) + "] * S[" + std::to_string(entries[0])
            + "];");
        for (std::size_t index = 1; index < entries.size(); ++index)
            lines.push_back(
                "        vl" + std::to_string(l) + " += aC["
                + std::to_string(entries[index]) + "] * S["
                + std::to_string(entries[index]) + "];");
    }
    return join(lines, "\n");
}

// foundation_pipeline_r0_codegen.py:138-153. mp < lm < harmonics bounds
// every S[] read; an axis with no declared terms keeps an explicit zero.
std::string render_tensor_sums(int harmonics)
{
    std::vector<std::string> lines;
    for (int d = 0; d < 3; ++d) {
        std::set<std::pair<int, int>> entries;
        for (const auto& term : kGradTerms)
            if (term.d == d && term.lm < harmonics)
                entries.emplace(
                    t_index(term_l(term.lm), d, term.mp), term.mp);
        if (entries.empty()) {
            lines.push_back("        float ts" + std::to_string(d) + " = 0.0f;");
            continue;
        }
        bool first = true;
        for (const auto& [index, mp] : entries) {
            if (first) {
                lines.push_back(
                    "        float ts" + std::to_string(d) + " = tg["
                    + std::to_string(index) + "] * S[" + std::to_string(mp)
                    + "];");
                first = false;
            } else {
                lines.push_back(
                    "        ts" + std::to_string(d) + " += tg["
                    + std::to_string(index) + "] * S[" + std::to_string(mp)
                    + "];");
            }
        }
    }
    return join(lines, "\n");
}

// One 32-lane basis tile per warp-lane step. Width 64 is two full tiles
// and emits the historical two-accumulator text byte for byte; a partial
// last tile guards the lanes beyond the width (no basis element, no phi0
// slot).
struct BasisTiles {
    int count = 2;
    int full = 2;

    explicit BasisTiles(const int basis_width)
        : count((basis_width + 31) / 32), full(basis_width / 32)
    {
    }
};

// The basis index of one forward tile relative to the warp lane.
std::string basis_lane_expression(const int tile)
{
    if (tile == 0)
        return "lane";
    if (tile == 1)
        return "lane + 32";
    return "lane + 32 * " + std::to_string(tile);
}

std::string render_forward_accumulators(const BasisTiles& tiles)
{
    std::vector<std::string> lines;
    for (int tile = 0; tile < tiles.count; ++tile)
        lines.push_back(
            "    float acc" + std::to_string(tile)
            + "[pipeline_r0_harmonics] = {};");
    return join(lines, "\n");
}

// Vectorized shared staging for PipelineR0Stage.s: a 16-byte-aligned S[16]
// at offset zero lets the stager store and the forward slot load whole
// 128-bit groups; any tail past the last full group stays scalar.
std::string render_stage_s_store(const int harmonics)
{
    std::vector<std::string> lines;
    lines.push_back("    float s[pipeline_r0_harmonics];");
    lines.push_back("    pipeline_r0_solid_harmonics(uz, ux, uy, s);");
    const int groups = harmonics / 4;
    for (int group = 0; group < groups; ++group) {
        const int base = 4 * group;
        lines.push_back(
            "    *reinterpret_cast<float4*>(staged.s + "
            + std::to_string(base) + ") = make_float4(s["
            + std::to_string(base) + "], s["
            + std::to_string(base + 1) + "], s["
            + std::to_string(base + 2) + "], s["
            + std::to_string(base + 3) + "]);");
    }
    for (int lm = 4 * groups; lm < harmonics; ++lm)
        lines.push_back(
            "    staged.s[" + std::to_string(lm) + "] = s["
            + std::to_string(lm) + "];");
    return join(lines, "\n");
}

std::string render_slot_s_load(const int harmonics)
{
    std::vector<std::string> lines;
    lines.push_back("            float S[pipeline_r0_harmonics];");
    static const char* components[4] = {"x", "y", "z", "w"};
    const int groups = harmonics / 4;
    for (int group = 0; group < groups; ++group) {
        const int base = 4 * group;
        const std::string vector = "r0_s" + std::to_string(group);
        lines.push_back(
            "            const float4 " + vector
            + " = *reinterpret_cast<const float4*>(q.s + "
            + std::to_string(base) + ");");
        for (int component = 0; component < 4; ++component)
            lines.push_back(
                "            S[" + std::to_string(base + component)
                + "] = " + vector + "." + components[component] + ";");
    }
    for (int lm = 4 * groups; lm < harmonics; ++lm)
        lines.push_back(
            "            S[" + std::to_string(lm) + "] = q.s["
            + std::to_string(lm) + "];");
    return join(lines, "\n");
}

// The per-edge-slot accumulation of the CUDA forward kernel.
std::string render_forward_slot_body(const BasisTiles& tiles, const int harmonics)
{
    std::vector<std::string> lines;
    lines.push_back(render_slot_s_load(harmonics));
    for (int tile = 0; tile < tiles.count; ++tile)
        lines.push_back(
            "            float beta" + std::to_string(tile) + " = 0.0f;");
    for (int tile = 0; tile < tiles.count; ++tile)
        lines.push_back(
            "            float unused" + std::to_string(tile) + " = 0.0f;");
    for (int tile = 0; tile < tiles.count; ++tile) {
        const std::string index = std::to_string(tile);
        const std::string lane = basis_lane_expression(tile);
        const bool partial = tile >= tiles.full;
        if (partial)
            lines.push_back(
                "            if (" + lane + " < pipeline_r0_basis_width)");
        lines.push_back(
            std::string(partial ? "                " : "            ")
            + "pipeline_r0_cubic(packet, q.pair, q.interval, q.x, " + lane + ",");
        lines.push_back(
            std::string(partial ? "                    " : "                ")
            + "&beta" + index + ", &unused" + index + ");");
    }
    lines.push_back("#pragma unroll");
    lines.push_back(
        "            for (int lm = 0; lm < pipeline_r0_harmonics; ++lm) {");
    for (int tile = 0; tile < tiles.count; ++tile)
        lines.push_back(
            "                acc" + std::to_string(tile)
            + "[lm] += q.weight * (beta" + std::to_string(tile)
            + " * S[lm]);");
    lines.push_back("            }");
    return join(lines, "\n");
}

// The phi0 store of the CUDA forward kernel, one statement per tile.
std::string render_forward_writes(const BasisTiles& tiles)
{
    std::vector<std::string> lines;
    for (int tile = 0; tile < tiles.count; ++tile) {
        const std::string index = std::to_string(tile);
        const std::string lane = basis_lane_expression(tile);
        const bool partial = tile >= tiles.full;
        const std::string pad = partial ? "            " : "        ";
        if (partial)
            lines.push_back(
                "        if (" + lane + " < pipeline_r0_basis_width) {");
        lines.push_back(
            pad + "packet.phi0[pipeline_r0_phi_offset(packet, row, species, lm, "
            + lane + ")] =");
        lines.push_back(
            pad + "    pipeline_r0_sn_norm_c[lm] * acc" + index + "[lm];");
        if (partial)
            lines.push_back("        }");
    }
    return join(lines, "\n");
}

// The host forward kernel stages every lane of a tile explicitly.
std::string render_host_forward_accumulators(const BasisTiles& tiles)
{
    std::vector<std::string> lines;
    for (int tile = 0; tile < tiles.count; ++tile)
        lines.push_back(
            "            float acc" + std::to_string(tile)
            + "[32 * pipeline_r0_harmonics] = {};");
    return join(lines, "\n");
}

std::string render_host_forward_lane_body(const BasisTiles& tiles)
{
    std::vector<std::string> lines;
    for (int tile = 0; tile < tiles.count; ++tile)
        lines.push_back(
            "                    float beta" + std::to_string(tile) + " = 0.0f;");
    lines.push_back("                    float unused = 0.0f;");
    for (int tile = 0; tile < tiles.count; ++tile) {
        const std::string index = std::to_string(tile);
        const std::string lane = basis_lane_expression(tile);
        const bool partial = tile >= tiles.full;
        const std::string pad =
            partial ? "                        " : "                    ";
        if (partial)
            lines.push_back(
                "                    if (" + lane
                + " < pipeline_r0_basis_width) {");
        lines.push_back(pad + "pipeline_r0_cubic(");
        lines.push_back(
            pad + "    packet, pair, interval, x, " + lane + ", beta" + index
            + ", unused);");
        if (partial)
            lines.push_back("                    }");
    }
    lines.push_back(
        "                    for (int lm = 0; lm < pipeline_r0_harmonics; ++lm) {");
    for (int tile = 0; tile < tiles.count; ++tile) {
        const std::string index = std::to_string(tile);
        lines.push_back(
            "                        acc" + index
            + "[lane * pipeline_r0_harmonics + lm]");
        lines.push_back(
            "                            += weight * (beta" + index
            + " * s[lm]);");
    }
    lines.push_back("                    }");
    return join(lines, "\n");
}

// The phi0 store of the host forward kernel: one pass over a 32-wide basis
// group, one contiguous write per tile. The caller hoists the harmonic's
// first basis offset once per harmonic and its normalization factor, and a
// basis element only adds its own index to that offset, so the basis index
// stays innermost and each tile's writes are contiguous. The last tile
// guards the lanes beyond the width (no basis element, no phi0 slot).
std::string render_host_forward_writes(const BasisTiles& tiles)
{
    std::vector<std::string> lines;
    for (int tile = 0; tile < tiles.count; ++tile) {
        const std::string index = std::to_string(tile);
        const std::string offset = tile == 0
            ? std::string("basis")
            : std::to_string(32 * tile) + " + basis";
        const bool partial = tile >= tiles.full;
        if (partial) {
            const std::string bound = tile == 0
                ? "basis < pipeline_r0_basis_width"
                : offset + " < pipeline_r0_basis_width";
            lines.push_back(
                "                    if (" + bound + ") {");
        }
        const std::string pad =
            partial ? "                        " : "                    ";
        lines.push_back(
            pad + "packet.phi0[phi0_offset + " + offset + "] = norm");
        lines.push_back(
            pad + "    * acc" + index + "[basis * pipeline_r0_harmonics + lm];");
        if (partial)
            lines.push_back("                    }");
    }
    return join(lines, "\n");
}

// The reverse kernel keeps one basis element per thread while the width is
// one or two whole 32-lane groups per 64-thread half-block (the group
// shift, the lane mask, and the slot stride follow the width); width 64 is
// the historical text. Every other width walks 64-wide basis tiles instead.
bool r0_group_form(const int basis_width)
{
    return basis_width == 32 || basis_width == 64;
}

// Prefix every line of a rendered fragment.
std::string indent_lines(const std::string& text, const std::string& prefix)
{
    std::string out;
    std::string::size_type begin = 0;
    while (begin < text.size()) {
        const std::string::size_type end = text.find('\n', begin);
        out += prefix;
        out += text.substr(begin, end == std::string::npos ? end : end - begin);
        if (end == std::string::npos)
            break;
        out += '\n';
        begin = end + 1;
    }
    return out;
}

constexpr const char* kR0ReverseForceReduction =
    "            fx = pipeline_r0_warp_sum(fx);\n"
    "            fy = pipeline_r0_warp_sum(fy);\n"
    "            fz = pipeline_r0_warp_sum(fz);\n"
    "            if ((threadIdx.x & 31) == 0) {\n"
    "                atomicAdd(packet.directed_forces + 3 * q.edge, fx);\n"
    "                atomicAdd(packet.directed_forces + 3 * q.edge + 1, fy);\n"
    "                atomicAdd(packet.directed_forces + 3 * q.edge + 2, fz);\n"
    "            }\n";

constexpr const char* kR0HipForceReduction = R"SOURCE(            fx = pipeline_r0_warp_sum(fx);
            fy = pipeline_r0_warp_sum(fy);
            fz = pipeline_r0_warp_sum(fz);
            if constexpr (pipeline_r0_basis_width <= 32) {
                if ((threadIdx.x & 31) == 0) {
                    packet.directed_forces[3 * q.edge] += fx;
                    packet.directed_forces[3 * q.edge + 1] += fy;
                    packet.directed_forces[3 * q.edge + 2] += fz;
                }
            } else {
                fx += __shfl_xor(fx, 32, 64);
                fy += __shfl_xor(fy, 32, 64);
                fz += __shfl_xor(fz, 32, 64);
                if ((threadIdx.x & 63) == 0) {
                    packet.directed_forces[3 * q.edge] += fx;
                    packet.directed_forces[3 * q.edge + 1] += fy;
                    packet.directed_forces[3 * q.edge + 2] += fz;
                }
            }
)SOURCE";

// The CUDA reverse kernel for the group form (width 32 or 64).
constexpr const char* kR0ReverseGroupKernel = R"SOURCE(extern "C" __global__ __launch_bounds__(pipeline_r0_reverse_threads)
void symmetrix_foundation_r0_reverse(SymmetrixFoundationPipelineArgsV1 packet)
{
    __shared__ struct PipelineR0Stage staged[32];
    const int group = static_cast<int>(threadIdx.x) >> @@RGROUPSHIFT@@;
    const int basis = static_cast<int>(threadIdx.x) & @@RBASISMASK@@;
    const int row = static_cast<int>(packet.row_begin)
        + static_cast<int>(blockIdx.x);
    const int species = static_cast<int>(blockIdx.y);
    if (row >= packet.row_begin + packet.row_count
        || species >= packet.active_types
        || packet.basis_width != pipeline_r0_basis_width)
        return;

    float aC[pipeline_r0_harmonics];
#pragma unroll
    for (int lm = 0; lm < pipeline_r0_harmonics; ++lm)
        aC[lm] = packet.phi0_adj[pipeline_r0_phi_offset(
            packet, row, species, lm, basis)] * pipeline_r0_sn_norm_c[lm];

    float tg[27];
    @@TGBUILD@@

    const int segment = row * (packet.active_types + 1) + species;
    const int begin = packet.neighbor_offsets[segment];
    const int end = packet.neighbor_offsets[segment + 1];
    for (int tile = begin; tile < end; tile += 32) {
        __syncthreads();
        const int count = min(32, end - tile);
        if (threadIdx.x < 32 && tile + static_cast<int>(threadIdx.x) < end)
            pipeline_r0_stage(packet, tile + static_cast<int>(threadIdx.x),
                staged[threadIdx.x]);
        __syncthreads();
        for (int slot = group; slot < count; slot += @@RGROUPS@@) {
            const struct PipelineR0Stage& q = staged[slot];
            const float* S = q.s;
            @@VLSUMS@@
            @@TENSORSUMS@@
            float radial = 0.0f;
            float radial_derivative = 0.0f;
            pipeline_r0_cubic(packet, q.pair, q.interval, q.x, basis,
                &radial, &radial_derivative);
            const float vl_total = (vl0 + vl1) + (vl2 + vl3);
            const float vl_degree = vl1 + 2.0f * vl2 + 3.0f * vl3;
            const float radial_scaled =
                radial_derivative * vl_total - radial * vl_degree * q.rinv;
            const float angular_scaled = radial * q.rinv;
            float fx = -(radial_scaled * q.ux + angular_scaled * ts1);
            float fy = -(radial_scaled * q.uy + angular_scaled * ts2);
            float fz = -(radial_scaled * q.uz + angular_scaled * ts0);
            fx *= q.weight;
            fy *= q.weight;
            fz *= q.weight;
@@FORCE_REDUCTION@@
        }
    }
}
)SOURCE";

// The CUDA reverse kernel for every other width: each thread walks 64-wide
// basis tiles (one basis element per tile) and accumulates its force
// contributions before the warp reduction; lanes beyond the width add zero.
constexpr const char* kR0ReverseTiledKernel = R"SOURCE(extern "C" __global__ __launch_bounds__(pipeline_r0_reverse_threads)
void symmetrix_foundation_r0_reverse(SymmetrixFoundationPipelineArgsV1 packet)
{
    // Declared inside the kernel: r0_parts starts the reverse stage at the
    // launch-bounds marker above, so a namespace-scope tile count would be
    // compiled with the forward stage only.
    constexpr int pipeline_r0_basis_tiles = @@TILES@@;
    __shared__ struct PipelineR0Stage staged[32];
    const int group = static_cast<int>(threadIdx.x) >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int row = static_cast<int>(packet.row_begin)
        + static_cast<int>(blockIdx.x);
    const int species = static_cast<int>(blockIdx.y);
    if (row >= packet.row_begin + packet.row_count
        || species >= packet.active_types
        || packet.basis_width != pipeline_r0_basis_width)
        return;

    float aC[pipeline_r0_basis_tiles][pipeline_r0_harmonics];
    float tg[pipeline_r0_basis_tiles][27];
#pragma unroll
    for (int tile = 0; tile < pipeline_r0_basis_tiles; ++tile) {
        const int basis = lane + 64 * tile;
        float* aC_tile = aC[tile];
        float* tg_tile = tg[tile];
#pragma unroll
        for (int lm = 0; lm < pipeline_r0_harmonics; ++lm)
            aC_tile[lm] = basis < pipeline_r0_basis_width
                ? packet.phi0_adj[pipeline_r0_phi_offset(
                    packet, row, species, lm, basis)]
                    * pipeline_r0_sn_norm_c[lm]
                : 0.0f;
@@TGBUILD_T@@
    }

    const int segment = row * (packet.active_types + 1) + species;
    const int begin = packet.neighbor_offsets[segment];
    const int end = packet.neighbor_offsets[segment + 1];
    for (int edge_tile = begin; edge_tile < end; edge_tile += 32) {
        __syncthreads();
        const int count = min(32, end - edge_tile);
        if (threadIdx.x < 32 && edge_tile + static_cast<int>(threadIdx.x) < end)
            pipeline_r0_stage(packet, edge_tile + static_cast<int>(threadIdx.x),
                staged[threadIdx.x]);
        __syncthreads();
        for (int slot = group; slot < count; slot += 2) {
            const struct PipelineR0Stage& q = staged[slot];
            float fx = 0.0f;
            float fy = 0.0f;
            float fz = 0.0f;
#pragma unroll
            for (int tile = 0; tile < pipeline_r0_basis_tiles; ++tile) {
                const int basis = lane + 64 * tile;
                const float* aC_tile = aC[tile];
                const float* tg_tile = tg[tile];
                const float* S = q.s;
@@VLSUMS_T@@
@@TENSORSUMS_T@@
                float radial = 0.0f;
                float radial_derivative = 0.0f;
                if (basis < pipeline_r0_basis_width)
                    pipeline_r0_cubic(packet, q.pair, q.interval, q.x, basis,
                        &radial, &radial_derivative);
                const float vl_total = (vl0 + vl1) + (vl2 + vl3);
                const float vl_degree = vl1 + 2.0f * vl2 + 3.0f * vl3;
                const float radial_scaled =
                    radial_derivative * vl_total - radial * vl_degree * q.rinv;
                const float angular_scaled = radial * q.rinv;
                fx += -(radial_scaled * q.ux + angular_scaled * ts1);
                fy += -(radial_scaled * q.uy + angular_scaled * ts2);
                fz += -(radial_scaled * q.uz + angular_scaled * ts0);
            }
            fx *= q.weight;
            fy *= q.weight;
            fz *= q.weight;
@@FORCE_REDUCTION@@
        }
    }
}
)SOURCE";

// The CUDA deterministic reverse kernel for the group form (width 32 or
// 64): the baseline arithmetic with the whole-module force tail. Each
// warp's fixed-order shuffle tree still produces the half-basis partial;
// instead of both warp leaders atomicAdd-ing into the same per-edge
// directed_forces element, the leaders stage their partials in shared
// memory and one lane per edge adds them in a fixed warp order with a
// single plain read-add-write, so the per-edge result no longer depends
// on atomic scheduling. The combine for one tile runs after the barrier
// that opens the next tile (and once more after the loop), before the
// staging of the next tile overwrites the shared edge records.
constexpr const char* kR0ReverseDeterministicKernel = R"SOURCE(__device__ __forceinline__ void pipeline_r0_combine_force_partials(
    const SymmetrixFoundationPipelineArgsV1 packet,
    const struct PipelineR0Stage& q,
    const float (*partials)[3],
    const int warps_per_group)
{
    const int edge = 3 * q.edge;
    for (int axis = 0; axis < 3; ++axis) {
        float total = partials[0][axis];
        for (int warp = 1; warp < warps_per_group; ++warp)
            total += partials[warp][axis];
        packet.directed_forces[edge + axis] += total;
    }
}

extern "C" __global__ __launch_bounds__(pipeline_r0_reverse_threads)
void symmetrix_foundation_r0_reverse(SymmetrixFoundationPipelineArgsV1 packet)
{
    __shared__ struct PipelineR0Stage staged[32];
    __shared__ float r0_force_partials[32][@@RWARPS@@][3];
    const int group = static_cast<int>(threadIdx.x) >> @@RGROUPSHIFT@@;
    const int basis = static_cast<int>(threadIdx.x) & @@RBASISMASK@@;
    const int row = static_cast<int>(packet.row_begin)
        + static_cast<int>(blockIdx.x);
    const int species = static_cast<int>(blockIdx.y);
    if (row >= packet.row_begin + packet.row_count
        || species >= packet.active_types
        || packet.basis_width != pipeline_r0_basis_width)
        return;

    float aC[pipeline_r0_harmonics];
#pragma unroll
    for (int lm = 0; lm < pipeline_r0_harmonics; ++lm)
        aC[lm] = packet.phi0_adj[pipeline_r0_phi_offset(
            packet, row, species, lm, basis)] * pipeline_r0_sn_norm_c[lm];

    float tg[27];
    @@TGBUILD@@

    const int segment = row * (packet.active_types + 1) + species;
    const int begin = packet.neighbor_offsets[segment];
    const int end = packet.neighbor_offsets[segment + 1];
    int staged_count = 0;
    for (int tile = begin; tile < end; tile += 32) {
        __syncthreads();
        // Combine the previous tile's staged partials: one lane per edge,
        // fixed warp order, one plain read-add-write per component.
        if (staged_count > 0
            && static_cast<int>(threadIdx.x) < staged_count)
            pipeline_r0_combine_force_partials(
                packet, staged[threadIdx.x],
                r0_force_partials[threadIdx.x], @@RWARPS@@);
        const int count = min(32, end - tile);
        if (threadIdx.x < 32 && tile + static_cast<int>(threadIdx.x) < end)
            pipeline_r0_stage(packet, tile + static_cast<int>(threadIdx.x),
                staged[threadIdx.x]);
        __syncthreads();
        for (int slot = group; slot < count; slot += @@RGROUPS@@) {
            const struct PipelineR0Stage& q = staged[slot];
            const float* S = q.s;
            @@VLSUMS@@
            @@TENSORSUMS@@
            float radial = 0.0f;
            float radial_derivative = 0.0f;
            pipeline_r0_cubic(packet, q.pair, q.interval, q.x, basis,
                &radial, &radial_derivative);
            const float vl_total = (vl0 + vl1) + (vl2 + vl3);
            const float vl_degree = vl1 + 2.0f * vl2 + 3.0f * vl3;
            const float radial_scaled =
                radial_derivative * vl_total - radial * vl_degree * q.rinv;
            const float angular_scaled = radial * q.rinv;
            float fx = -(radial_scaled * q.ux + angular_scaled * ts1);
            float fy = -(radial_scaled * q.uy + angular_scaled * ts2);
            float fz = -(radial_scaled * q.uz + angular_scaled * ts0);
            fx *= q.weight;
            fy *= q.weight;
            fz *= q.weight;
            fx = pipeline_r0_warp_sum(fx);
            fy = pipeline_r0_warp_sum(fy);
            fz = pipeline_r0_warp_sum(fz);
            if ((threadIdx.x & 31) == 0) {
                const int warp =
                    (static_cast<int>(threadIdx.x) >> 5) & (@@RWARPS@@ - 1);
                r0_force_partials[slot][warp][0] = fx;
                r0_force_partials[slot][warp][1] = fy;
                r0_force_partials[slot][warp][2] = fz;
            }
        }
        staged_count = count;
    }
    __syncthreads();
    if (staged_count > 0
        && static_cast<int>(threadIdx.x) < staged_count)
        pipeline_r0_combine_force_partials(
            packet, staged[threadIdx.x],
            r0_force_partials[threadIdx.x], @@RWARPS@@);
}
)SOURCE";

// The R0 hidden width without a contract declaration: the compact radial
// network's penultimate dim (production: extract_mace_data reads R0
// shape[-2]). A request declaring neither carrier rejects by name instead
// of silently assuming the qualified width.
int undeclared_basis_width(const nlohmann::json& model)
{
    const auto radial = model.find("compact_radial");
    if (radial != model.end() && radial->is_object()) {
        const auto networks = radial->find("networks");
        if (networks != radial->end() && networks->is_object()) {
            const auto network = networks->find("R0");
            if (network != networks->end() && network->is_object()) {
                const auto shape = network->find("shape");
                if (shape != network->end() && shape->is_array()
                    && shape->size() >= 2) {
                    const auto& hidden = shape->at(shape->size() - 2);
                    if (!hidden.is_boolean() && hidden.is_number_integer()
                        && hidden.get<long long>() >= 1)
                        return static_cast<int>(hidden.get<long long>());
                }
            }
        }
    }
    reject(
        "foundation R0 model data must declare the hidden width "
        "(execution_contracts.R0.radial_embedding or "
        "compact_radial.networks.R0.shape); got neither");
}

// foundation_pipeline_r0_codegen.py:156-194
struct R0Shape {
    int basis_width;
    int harmonics;
};

R0Shape r0_shape(const nlohmann::json& model)
{
    if (!model.is_object())
        reject("foundation R0 model data must be a mapping");
    const nlohmann::json* contract = nullptr;
    const auto contracts = model.find("execution_contracts");
    if (contracts != model.end() && contracts->is_object()) {
        const auto r0 = contracts->find("R0");
        if (r0 != contracts->end() && r0->is_object())
            contract = &*r0;
    }
    if (contract == nullptr) {
        const auto single = model.find("execution_contract");
        if (single != model.end() && single->is_object()) {
            const auto interaction = single->find("interaction");
            if (interaction != single->end() && interaction->is_string()
                && *interaction == "R0")
                contract = &*single;
        }
    }
    if (contract == nullptr)
        return {undeclared_basis_width(model), 16};
    const auto edge = contract->find("edge_harmonics");
    int harmonics = 16;
    if (edge != contract->end() && edge->is_object()) {
        const auto l_max = edge->find("l_max");
        if (l_max != edge->end()) {
            // Mirrors foundation_pipeline_shape._r0_shape: bools are not
            // integers and the declared count derives from l_max in 0..3.
            if (l_max->is_boolean() || !l_max->is_number_integer())
                reject(
                    "foundation R0 contract edge_harmonics.l_max must be an "
                    "integer, got edge_harmonics.l_max: " + l_max->dump());
            const int value = l_max->get<int>();
            if (value < 0)
                reject(
                    "foundation R0 kernel arithmetic requires "
                    "edge_harmonics.l_max at least 0, got "
                    "edge_harmonics.l_max: " + l_max->dump());
            if (value > 3)
                reject(
                    "foundation R0 kernel arithmetic requires "
                    "edge_harmonics.l_max at most 3 (16 harmonics), got "
                    "edge_harmonics.l_max: " + l_max->dump());
            harmonics = (value + 1) * (value + 1);
        }
    }
    const auto radial = contract->find("radial_embedding");
    if (radial != contract->end() && !radial->is_boolean()
        && (radial->is_number_integer() || radial->is_number_unsigned())
        && radial->get<long long>() >= 1)
        return {static_cast<int>(radial->get<long long>()), harmonics};
    reject(
        "foundation R0 contract must declare radial_embedding (the basis "
        "width); got radial_embedding: "
        + (radial == contract->end() ? std::string("null") : radial->dump()));
}

// foundation_pipeline_r0_codegen.py:197-431 (_render_r0_source). The literal
// kernel text mirrors the Python f-string byte for byte; only the computed
// fragments (sn_norm_c, tg_build, vl_sums, tensor_sums) and the two shape
// constants vary with the build request.
std::string render_r0_source(const nlohmann::json& model)
{
    if (!model.is_object())
        throw std::invalid_argument("foundation R0 model data must be a mapping");
    const R0Shape shape = r0_shape(model);

    std::vector<std::string> sn_literals;
    for (int lm = 0; lm < 16; ++lm)
        sn_literals.push_back(sn_norm_c_literal(lm));
    const std::string sn_norm_c = join(sn_literals, ", ");
    const std::string basis_width = std::to_string(shape.basis_width);
    const std::string harmonics = std::to_string(shape.harmonics);
    const BasisTiles tiles(shape.basis_width);

    std::string source = R"SOURCE(namespace {

constexpr int pipeline_r0_basis_width = @@BASIS@@;
constexpr int pipeline_r0_harmonics = @@HARMONICS@@;
constexpr int pipeline_r0_forward_threads = 64;
constexpr int pipeline_r0_reverse_threads = 128;

// sh_norm * 2*sqrt(pi): folds the MACE harmonic normalization into both the
// forward write and the reverse adjoint scaling.
__device__ __constant__ const float pipeline_r0_sn_norm_c[16] = {
    @@SNNORMC@@
};

struct __align__(16) PipelineR0Stage {
    float s[pipeline_r0_harmonics];
    float ux;
    float uy;
    float uz;
    float rinv;
    float weight;
    float x;
    int pair;
    int interval;
    int edge;
};

__device__ __forceinline__ void pipeline_r0_solid_harmonics(
    const float x, const float y, const float z, float* s)
{
    const float xx = x*x;
    const float yy = y*y;
    const float zz = z*z;
    const float r2 = xx + yy + zz;
    const float f5 = 5.0f*zz - r2;
    s[0] = 1.0f;
@@SOLID@@
}

__device__ __forceinline__ void pipeline_r0_stage(
    const SymmetrixFoundationPipelineArgsV1 packet, const int edge,
    struct PipelineR0Stage& staged)
{
    // The slab's edge origin makes the stream index slab-local: the packet
    // carries the tile's edge origin under the tiled walk and zero under a
    // declared window, so the staged record and the force write use the
    // local edge.
    const int local = edge - static_cast<int>(packet.slab_edge_begin);
    const long long offset = static_cast<long long>(4) * local;
    const float ux = packet.geometry[offset];
    const float uy = packet.geometry[offset + 1];
    const float uz = packet.geometry[offset + 2];
    const float r = packet.geometry[offset + 3];
@@STAGE_S_STORE@@
    staged.ux = ux;
    staged.uy = uy;
    staged.uz = uz;
    staged.rinv = 1.0f/r;
    staged.x = packet.r0_spline_coordinates[local];
    staged.pair = packet.pair_types[local];
    staged.interval = packet.r0_spline_intervals[local];
    staged.edge = local;
    // Alchemical edge weight (a null field binds unity).
    staged.weight = packet.edge_weights != nullptr
        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
}

__device__ __forceinline__ void pipeline_r0_cubic(
    const SymmetrixFoundationPipelineArgsV1 packet,
    const int pair, const int interval, const float x, const int basis,
    float* value, float* derivative)
{
    const long long base =
        ((static_cast<long long>(pair) * packet.r0_intervals + interval) * 4)
        * pipeline_r0_basis_width + basis;
    const float* coefficients = packet.r0_basis_coefficients + base;
    const float c0 = coefficients[0 * pipeline_r0_basis_width];
    const float c1 = coefficients[1 * pipeline_r0_basis_width];
    const float c2 = coefficients[2 * pipeline_r0_basis_width];
    const float c3 = coefficients[3 * pipeline_r0_basis_width];
    *value = c0 + x * (c1 + x * (c2 + x * c3));
    *derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);
}

__device__ __forceinline__ long long pipeline_r0_phi_offset(
    const SymmetrixFoundationPipelineArgsV1 packet,
    const int row, const int species, const int lm, const int basis)
{
    int l = 0;
    while ((l + 1) * (l + 1) <= lm) ++l;
    const int m = lm - l * l;
    // The row slabs are sized by the packet's slab extent (the tile's row
    // count under the tiled walk; the graph everywhere else), so the global
    // row is addressed slab-locally inside the slab.
    const long long slab_row =
        static_cast<long long>(row) - packet.slab_row_begin;
    return static_cast<long long>(packet.slab_rows) * l * l
            * packet.active_types * pipeline_r0_basis_width
        + ((slab_row * (2 * l + 1) + m)
            * packet.active_types + species) * pipeline_r0_basis_width
        + basis;
}

__device__ __forceinline__ float pipeline_r0_warp_sum(float value)
{
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(mask, value, offset);
    return value;
}

} // namespace

extern "C" __global__ __launch_bounds__(pipeline_r0_forward_threads)
void symmetrix_foundation_r0_forward(SymmetrixFoundationPipelineArgsV1 packet)
{
    __shared__ struct PipelineR0Stage staged[2][32];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(packet.row_begin)
        + 2 * static_cast<int>(blockIdx.x) + warp;
    const int species = static_cast<int>(blockIdx.y);
    if (row >= packet.row_begin + packet.row_count
        || species >= packet.active_types
        || packet.basis_width != pipeline_r0_basis_width)
        return;

    const int segment = row * (packet.active_types + 1) + species;
    const int begin = packet.neighbor_offsets[segment];
    const int end = packet.neighbor_offsets[segment + 1];
@@FWDACC@@
    for (int tile = begin; tile < end; tile += 32) {
        __syncwarp();
        const int count = min(32, end - tile);
        if (lane < count)
            pipeline_r0_stage(packet, tile + lane, staged[warp][lane]);
        __syncwarp();
        for (int slot = 0; slot < count; ++slot) {
            const struct PipelineR0Stage& q = staged[warp][slot];
@@FWDSLOT@@
        }
    }

#pragma unroll
    for (int lm = 0; lm < pipeline_r0_harmonics; ++lm) {
@@FWDWRITE@@
    }
}

)SOURCE";
    if (r0_group_form(shape.basis_width))
        source += kR0ReverseGroupKernel;
    else
        source += replace_all(
            kR0ReverseTiledKernel, "@@TILES@@", std::to_string(tiles.count));
    source = replace_all(
        source, "@@FORCE_REDUCTION@@\n", kR0ReverseForceReduction);
    source = replace_all(source, "@@BASIS@@", basis_width);
    source = replace_all(source, "@@HARMONICS@@", harmonics);
    source = replace_all(source, "@@SNNORMC@@", sn_norm_c);
    source = replace_all(
        source, "@@SOLID@@", solid_harmonics_lines(shape.harmonics, 1));
    source = replace_all(
        source, "@@FWDACC@@", render_forward_accumulators(tiles));
    source = replace_all(
        source, "@@FWDSLOT@@", render_forward_slot_body(tiles, shape.harmonics));
    source = replace_all(source, "@@FWDWRITE@@", render_forward_writes(tiles));
    source = replace_all(
        source, "@@STAGE_S_STORE@@", render_stage_s_store(shape.harmonics));
    if (r0_group_form(shape.basis_width)) {
        source = replace_all(
            source, "@@RGROUPSHIFT@@", shape.basis_width == 64 ? "6" : "5");
        source = replace_all(
            source, "@@RBASISMASK@@", std::to_string(shape.basis_width - 1));
        source = replace_all(
            source, "@@RGROUPS@@", std::to_string(128 / shape.basis_width));
    } else {
        // The tiled kernel keeps one adjoint and gradient row per basis
        // tile: the shared fragments take the tile-local array names.
        source = replace_all(
            source, "@@TGBUILD_T@@",
            indent_lines(
                replace_all(
                    replace_all(
                        render_tg_build(shape.harmonics), "aC[", "aC_tile["),
                    "tg[", "tg_tile["),
                "    "));
        source = replace_all(
            source, "@@VLSUMS_T@@",
            indent_lines(
                replace_all(
                    render_vl_sums(shape.harmonics), "aC[", "aC_tile["),
                "        "));
        source = replace_all(
            source, "@@TENSORSUMS_T@@",
            indent_lines(
                replace_all(
                    render_tensor_sums(shape.harmonics), "tg[", "tg_tile["),
                "        "));
    }
    source = replace_all(source, "@@TGBUILD@@", render_tg_build(shape.harmonics));
    source = replace_all(source, "@@VLSUMS@@", render_vl_sums(shape.harmonics));
    source = replace_all(
        source, "@@TENSORSUMS@@", render_tensor_sums(shape.harmonics));
    return source;
}

// foundation_pipeline_r0_codegen.py:434-451 (_r0_parts). The markers are the
// launch-bounds lines; the prelude ends at the forward marker and the
// reverse body starts at the reverse marker.
constexpr const char* kR0ForwardMarker =
    "extern \"C\" __global__ __launch_bounds__(pipeline_r0_forward_threads)";
constexpr const char* kR0ReverseMarker =
    "extern \"C\" __global__ __launch_bounds__(pipeline_r0_reverse_threads)";

struct R0Parts {
    std::string prelude;
    std::string forward;
    std::string reverse;
};

R0Parts r0_parts(const nlohmann::json& model)
{
    const std::string source = render_r0_source(model);
    const std::size_t forward_start = source.find(kR0ForwardMarker);
    const std::size_t reverse_start =
        source.find(kR0ReverseMarker, forward_start);
    if (forward_start == std::string::npos
        || reverse_start == std::string::npos)
        throw std::runtime_error("R0 renderer emitted an unexpected structure");
    return {
        source.substr(0, forward_start),
        source.substr(forward_start, reverse_start - forward_start),
        source.substr(reverse_start)};
}

std::string sn_table()
{
    std::vector<std::string> sn_literals;
    for (int lm = 0; lm < 16; ++lm)
        sn_literals.push_back(sn_norm_c_literal(lm));
    return join(sn_literals, ", ");
}


// Python: the upstream_v03 text transform over one baseline stage body
// (foundation_pipeline_r0_codegen.py:476-576) — folded symmetric-pair
// coefficient-table addressing (helper + hoist below, @@BASIS@@ filled
// from the model shape), tighter launch bounds, and, on the reverse
// stage only, the butterfly warp_add3 tail replacing the warp_sum
// reductions and their lane-0 atomic writes.
constexpr const char* kR0V03HelperTemplate = R"SOURCE(
__device__ __forceinline__ void pipeline_r0_cubic_table(
    const float* table, const int interval, const float x, const int basis,
    float* value, float* derivative)
{
    const float* coefficients = table + interval * 4 * @@BASIS@@ + basis;
    const float c0 = coefficients[0 * @@BASIS@@];
    const float c1 = coefficients[1 * @@BASIS@@];
    const float c2 = coefficients[2 * @@BASIS@@];
    const float c3 = coefficients[3 * @@BASIS@@];
    *value = c0 + x * (c1 + x * (c2 + x * c3));
    *derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);
}

__device__ __forceinline__ void pipeline_r0_warp_add3(
    float* dst, const float f0, const float f1, const float f2)
{
    const int lane = threadIdx.x & 31;
    const bool hi = (lane & 16) != 0;
    const bool b8 = (lane & 8) != 0;
    const float k0 = hi ? f2 : f0;
    const float k1 = hi ? 0.0f : f1;
    const float s0 = hi ? f0 : f2;
    const float s1 = hi ? f1 : 0.0f;
    const float a = k0 + __shfl_xor_sync(0xffffffffu, s0, 16);
    const float b = k1 + __shfl_xor_sync(0xffffffffu, s1, 16);
    float c = (b8 ? b : a)
        + __shfl_xor_sync(0xffffffffu, b8 ? a : b, 8);
    c += __shfl_xor_sync(0xffffffffu, c, 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    if ((lane & 7) == 0 && lane < 24)
        atomicAdd(dst + (lane >> 3), c);
}
)SOURCE";

constexpr const char* kR0V03HoistTemplate = R"SOURCE(    const int receiver = packet.row_to_node[row];
    const int receiver_type = packet.node_types[receiver];
    const int receiver_active = packet.type_to_active[receiver_type];
    // The basis coefficient table is uploaded in the folded symmetric pair
    // layout the fill kernel stamps per edge; a dense receiver*A+species
    // row would mis-number cross pairs and read past the last table row.
    const int lo = receiver_active < species ? receiver_active : species;
    const int hi = receiver_active < species ? species : receiver_active;
    const int pair = lo * (2 * packet.active_types - lo - 1) / 2 + hi;
    const float* table = packet.r0_basis_coefficients +
        static_cast<long long>(pair) * packet.r0_intervals * 4 * @@BASIS@@;)SOURCE";

std::string render_r0_upstream_v03(
    const R0Parts& parts, const bool forward, const int basis_width)
{
    // The v03 transform rewrites the group-form text only (one spline call
    // per basis element); other widths refuse by name instead of keeping a
    // q.pair the hoist removed.
    if (!r0_group_form(basis_width))
        reject(
            "the R0 upstream_v03 variant specialises hidden widths 32 and 64 "
            "only; request the baseline variant for hidden width "
            + std::to_string(basis_width));
    std::string source = forward ? parts.prelude + parts.forward
                                 : parts.prelude + parts.reverse;
    source = replace_all(
        source, "__launch_bounds__(pipeline_r0_forward_threads)",
        "__launch_bounds__(64, 16)");
    source = replace_all(
        source, "__launch_bounds__(pipeline_r0_reverse_threads)",
        "__launch_bounds__(128, 8)");
    source = replace_all(
        source, "    staged.pair = packet.pair_types[local];\n", "");
    const std::string basis = std::to_string(basis_width);
    const std::string helper =
        replace_all(kR0V03HelperTemplate, "@@BASIS@@", basis);
    source = replace_all(
        source,
        "__device__ __forceinline__ long long pipeline_r0_phi_offset(",
        helper
            + "\n__device__ __forceinline__ long long pipeline_r0_phi_offset(");
    const std::string hoist =
        replace_all(kR0V03HoistTemplate, "@@BASIS@@", basis);
    source = replace_all(
        source,
        "    const int segment = row * (packet.active_types + 1) + species;",
        hoist
            + "    const int segment = row * (packet.active_types + 1)"
              " + species;");
    source = replace_all(
        source, "pipeline_r0_cubic(packet, q.pair, q.interval, q.x, lane,",
        "pipeline_r0_cubic_table(table, q.interval, q.x, lane,");
    source = replace_all(
        source,
        "pipeline_r0_cubic(packet, q.pair, q.interval, q.x, lane + 32,",
        "pipeline_r0_cubic_table(table, q.interval, q.x, lane + 32,");
    source = replace_all(
        source, "pipeline_r0_cubic(packet, q.pair, q.interval, q.x, basis,",
        "pipeline_r0_cubic_table(table, q.interval, q.x, basis,");
    if (!forward)
        source = replace_all(
            source, kR0ReverseForceReduction,
            "            pipeline_r0_warp_add3(packet.directed_forces"
            " + 3 * q.edge, fx, fy, fz);\n");
    return source;
}

// The opt-in deterministic reverse device body: the baseline group-form
// arithmetic with the fixed-order multi-warp force tail.  Warp leaders
// stage their half-basis partials in shared memory and one lane per edge
// adds them in a fixed warp order with a single plain read-add-write, so
// the per-edge bytes no longer depend on atomic scheduling.  No Python
// oracle: the first C++ emission is the recorded contract.  Non-group
// widths refuse by name exactly like the upstream_v03 transform.
std::string render_r0_reverse_deterministic_device(
    const nlohmann::json& model, const R0Parts& parts)
{
    const R0Shape shape = r0_shape(model);
    if (!r0_group_form(shape.basis_width))
        reject(
            "the R0 deterministic variant specialises hidden widths 32 and "
            "64 only; request the baseline variant for hidden width "
            + std::to_string(shape.basis_width));
    std::vector<std::string> sn_literals;
    for (int lm = 0; lm < 16; ++lm)
        sn_literals.push_back(sn_norm_c_literal(lm));
    std::string source = parts.prelude + kR0ReverseDeterministicKernel;
    source = replace_all(
        source, "@@BASIS@@", std::to_string(shape.basis_width));
    source = replace_all(source, "@@HARMONICS@@",
        std::to_string(shape.harmonics));
    source = replace_all(source, "@@SNNORMC@@", join(sn_literals, ", "));
    source = replace_all(
        source, "@@SOLID@@", solid_harmonics_lines(shape.harmonics, 1));
    source = replace_all(
        source, "@@TGBUILD@@", render_tg_build(shape.harmonics));
    source = replace_all(
        source, "@@VLSUMS@@", render_vl_sums(shape.harmonics));
    source = replace_all(
        source, "@@TENSORSUMS@@", render_tensor_sums(shape.harmonics));
    source = replace_all(
        source, "@@RGROUPSHIFT@@", shape.basis_width == 64 ? "6" : "5");
    source = replace_all(source, "@@RBASISMASK@@",
        std::to_string(shape.basis_width - 1));
    source = replace_all(source, "@@RGROUPS@@",
        std::to_string(128 / shape.basis_width));
    source = replace_all(
        source, "@@RWARPS@@", std::to_string(shape.basis_width / 32));
    return source;
}
} // namespace

// Every candidate visits edges in their original order, with the same
// per-receiver/per-species basis ownership. Only the staging batch changes.
// In the forward 64-edge candidate each lane loads two edge records. The
// reverse block already has enough threads to load 64 records directly.
namespace {
std::string render_r0_autotune(const R0Parts& parts, bool forward)
{
    using execution::FoundationR0Schedule;
    const auto schedule = FoundationR0Schedule::derive("autotune");
    const std::string primary = forward
        ? "symmetrix_foundation_r0_forward" : "symmetrix_foundation_r0_reverse";
    const std::string& baseline = forward ? parts.forward : parts.reverse;
    std::string source = parts.prelude + baseline;
    for (unsigned index = 1; index < schedule.entry_count(); ++index) {
        const auto& kernel = schedule.kernels[index];
        const std::string tile = std::to_string(kernel.staging_edges);
        std::string body = baseline;
        const auto replace = [&](const std::string& from, const std::string& to) {
            if (body.find(from) == std::string::npos)
                throw std::logic_error("R0 autotune kernel transform missing: " + from);
            body = replace_all(body, from, to);
        };
        replace(primary, schedule.entry(primary, index));
        if (forward) {
            replace("staged[2][32]", "staged[2][" + tile + "]");
            replace("tile += 32)", "tile += " + tile + ")");
            replace("min(32, end - tile)", "min(" + tile + ", end - tile)");
            if (kernel.staging_edges > 32)
                replace(
                    "if (lane < count)\n"
                    "            pipeline_r0_stage(packet, tile + lane, staged[warp][lane]);",
                    "for (int load = lane; load < count; load += 32)\n"
                    "            pipeline_r0_stage(packet, tile + load, staged[warp][load]);");
        } else {
            replace("staged[32]", "staged[" + tile + "]");
            replace("tile += 32)", "tile += " + tile + ")");
            // The tiled-basis body spells the tile variable edge_tile.
            replace(body.find("min(32, end - edge_tile)") != std::string::npos
                    ? "min(32, end - edge_tile)" : "min(32, end - tile)",
                body.find("min(32, end - edge_tile)") != std::string::npos
                    ? "min(" + tile + ", end - edge_tile)"
                    : "min(" + tile + ", end - tile)");
            replace("threadIdx.x < 32 &&", "threadIdx.x < " + tile + " &&");
        }
        source += body;
    }
    return source;
}
} // namespace

// Python: render_r0_stage_kernels(model_data, stage=..., variant=...)
// (foundation_pipeline_r0_codegen.py:461-571). The baseline bodies and the
// upstream_v03 transform both mirror the Python emission byte for byte.
std::string render_r0_stage_kernels(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant)
{
    const bool forward = stage == "r0_forward";
    if (!forward && stage != "r0_reverse")
        reject("unknown R0 stage '" + stage + "'");
    if (variant != "baseline" && variant != "upstream_v03"
        && variant != "deterministic" && variant != "autotune")
        reject("unknown R0 variant '" + variant + "'");
    if (variant == "deterministic" && forward)
        reject(
            "the R0 deterministic variant specialises the reverse stage "
            "only");
    const R0Parts parts = r0_parts(model);
    if (variant == "autotune")
        return render_r0_autotune(parts, forward);
    if (variant == "upstream_v03") {
        const int basis_width = r0_shape(model).basis_width;
        if (basis_width != 64)
            reject(
                "upstream_v03 requires the qualified 64-wide R0 basis, got "
                "radial_embedding: "
                + std::to_string(basis_width));
        return render_r0_upstream_v03(parts, forward, basis_width);
    }
    if (variant == "deterministic")
        return render_r0_reverse_deterministic_device(model, parts);
    return forward ? parts.prelude + parts.forward
                   : parts.prelude + parts.reverse;
}

// Python: render_foundation_pipeline_r0_forward_host
// (foundation_pipeline_r0_codegen.py:580-729).
std::string render_r0_forward_host(const nlohmann::json& model)
{
    if (!model.is_object())
        throw std::invalid_argument("foundation R0 model data must be a mapping");
    const R0Shape shape = r0_shape(model);
    const BasisTiles tiles(shape.basis_width);
    std::string source = R"HOST(#include <cmath>

namespace {

constexpr int pipeline_r0_basis_width = @@BASIS@@;
constexpr int pipeline_r0_harmonics = @@HARMONICS@@;

// sh_norm * 2*sqrt(pi): folds the MACE harmonic normalization into the
// forward write, matching the CUDA baseline staging exactly.
static const float pipeline_r0_sn_norm_c[16] = {
    @@SNNORMC@@
};

static inline void pipeline_r0_solid_harmonics(
    const float x, const float y, const float z, float* s)
{
    const float xx = x*x;
    const float yy = y*y;
    const float zz = z*z;
    const float r2 = xx + yy + zz;
    const float f5 = 5.0f*zz - r2;
    s[0] = 1.0f;
@@SOLID@@
}

static inline long long pipeline_r0_phi_offset(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const long long row, const int species, const int lm, const int basis)
{
    int l = 0;
    while ((l + 1) * (l + 1) <= lm) ++l;
    const int m = lm - l * l;
    // The row slabs are sized by the packet's slab extent (the tile's row
    // count under the tiled walk; the graph everywhere else), so the global
    // row is addressed slab-locally inside the slab.
    const long long slab_row = row - packet.slab_row_begin;
    return static_cast<long long>(packet.slab_rows) * l * l
            * packet.active_types * pipeline_r0_basis_width
        + ((slab_row * (2 * l + 1) + m) * packet.active_types + species)
            * pipeline_r0_basis_width
        + basis;
}

static inline void pipeline_r0_cubic(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int pair, const int interval, const float x, const int basis,
    float& value, float& derivative)
{
    const long long base =
        ((static_cast<long long>(pair) * packet.r0_intervals + interval) * 4)
        * pipeline_r0_basis_width + basis;
    const float* coefficients = packet.r0_basis_coefficients + base;
    const float c0 = coefficients[0 * pipeline_r0_basis_width];
    const float c1 = coefficients[1 * pipeline_r0_basis_width];
    const float c2 = coefficients[2 * pipeline_r0_basis_width];
    const float c3 = coefficients[3 * pipeline_r0_basis_width];
    value = c0 + x * (c1 + x * (c2 + x * c3));
    derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);
}

} // namespace

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1* packet_ptr)
{
    const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;
    if (packet.basis_width != pipeline_r0_basis_width) return;
    #pragma omp parallel for schedule(dynamic, 8)
    for (long long row = packet.row_begin;
         row < packet.row_begin + packet.row_count; ++row) {
        for (int species = 0; species < packet.active_types; ++species) {
            const int segment = row * (packet.active_types + 1) + species;
            const int begin = packet.neighbor_offsets[segment];
            const int end = packet.neighbor_offsets[segment + 1];
            // The CUDA baseline owns one accumulator per basis lane (warp
            // lane); phi0 must hold the per-lane spline value, not a sum
            // over lanes.
@@HOSTACC@@
            for (int edge = begin; edge < end; ++edge) {
                // The slab's edge origin makes the stream index slab-local
                // (the packet carries the tile's edge origin under the
                // tiled walk; a declared window keeps the graph's stream).
                const long long local = edge - packet.slab_edge_begin;
                const float weight = packet.edge_weights != nullptr
                    ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
                const long long offset = static_cast<long long>(4) * local;
                const float ux = packet.geometry[offset];
                const float uy = packet.geometry[offset + 1];
                const float uz = packet.geometry[offset + 2];
                const float r = packet.geometry[offset + 3];
                (void)r;
                float s[pipeline_r0_harmonics];
                pipeline_r0_solid_harmonics(uz, ux, uy, s);
                const float x = packet.r0_spline_coordinates[local];
                const int pair = packet.pair_types[local];
                const int interval = packet.r0_spline_intervals[local];
                for (int lane = 0; lane < 32; ++lane) {
@@HOSTSLOT@@
                }
            }
            for (int lm = 0; lm < pipeline_r0_harmonics; ++lm) {
                const long long phi0_offset = pipeline_r0_phi_offset(
                    packet, row, species, lm, 0);
                const float norm = pipeline_r0_sn_norm_c[lm];
                for (int basis = 0; basis < 32; ++basis) {
@@HOSTWRITE@@
                }
            }
        }
    }
}
)HOST";
    source = replace_all(source, "@@BASIS@@", std::to_string(shape.basis_width));
    source = replace_all(
        source, "@@HARMONICS@@", std::to_string(shape.harmonics));
    source = replace_all(source, "@@SNNORMC@@", sn_table());
    source = replace_all(
        source, "@@SOLID@@", solid_harmonics_lines(shape.harmonics, 1));
    source = replace_all(
        source, "@@HOSTACC@@", render_host_forward_accumulators(tiles));
    source = replace_all(
        source, "@@HOSTSLOT@@", render_host_forward_lane_body(tiles));
    source = replace_all(
        source, "@@HOSTWRITE@@", render_host_forward_writes(tiles));
    return source;
}
namespace {

// Python: render_foundation_pipeline_r0_reverse_host
// (foundation_pipeline_r0_codegen.py:732-946).
std::string render_r0_reverse_host_impl(const nlohmann::json& model)
{
    if (!model.is_object())
        throw std::invalid_argument("foundation R0 model data must be a mapping");
    const R0Shape shape = r0_shape(model);

    std::vector<std::string> tg_zero;
    for (int index = 0; index < 27; ++index)
        tg_zero.push_back(
            "                tg_T[" + std::to_string(index) + "][b] = 0.0f;");
    std::vector<std::string> tg_terms;
    for (const auto& term : kGradTerms) {
        if (term.lm >= shape.harmonics)
            continue;
        tg_terms.push_back(
            "                tg_T["
            + std::to_string(t_index(term_l(term.lm), term.d, term.mp))
            + "][b] += "
            + term_expression(term.lm, term.coefficient, "aC_T", "][b]")
            + ";");
    }
    std::vector<std::string> vl_lines;
    for (int l = 0; l < 4; ++l) {
        if (l * l >= shape.harmonics)
            continue;
        for (int lm = l * l; lm < 16 && lm < (l + 1) * (l + 1); ++lm)
            vl_lines.push_back(
                "                    vl" + std::to_string(l)
                + " += aC_T[" + std::to_string(lm) + "][b] * s[" + std::to_string(lm)
                + "];");
    }
    std::vector<std::string> ts_lines;
    for (int d = 0; d < 3; ++d) {
        std::set<std::pair<int, int>> entries;
        for (const auto& term : kGradTerms)
            if (term.d == d && term.lm < shape.harmonics)
                entries.emplace(t_index(term_l(term.lm), d, term.mp), term.mp);
        for (const auto& [index, mp] : entries)
            ts_lines.push_back(
                "                    ts" + std::to_string(d) + " += tg_T["
                + std::to_string(index) + "][b] * s[" + std::to_string(mp)
                + "];");
    }

    std::string source = R"HOST(#include <cmath>

namespace {

constexpr int pipeline_r0_basis_width = @@BASIS@@;
constexpr int pipeline_r0_harmonics = @@HARMONICS@@;

// sh_norm * 2*sqrt(pi): scales the reverse adjoint load, matching the CUDA
// baseline staging exactly.
static const float pipeline_r0_sn_norm_c[16] = {
    @@SNNORMC@@
};

static inline void pipeline_r0_solid_harmonics(
    const float x, const float y, const float z, float* s)
{
    const float xx = x*x;
    const float yy = y*y;
    const float zz = z*z;
    const float r2 = xx + yy + zz;
    const float f5 = 5.0f*zz - r2;
    s[0] = 1.0f;
@@SOLID@@
}

static inline long long pipeline_r0_phi_offset(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const long long row, const int species, const int lm, const int basis)
{
    int l = 0;
    while ((l + 1) * (l + 1) <= lm) ++l;
    const int m = lm - l * l;
    // The row slabs are sized by the packet's slab extent (the tile's row
    // count under the tiled walk; the graph everywhere else), so the global
    // row is addressed slab-locally inside the slab.
    const long long slab_row = row - packet.slab_row_begin;
    return static_cast<long long>(packet.slab_rows) * l * l
            * packet.active_types * pipeline_r0_basis_width
        + ((slab_row * (2 * l + 1) + m) * packet.active_types + species)
            * pipeline_r0_basis_width
        + basis;
}

static inline void pipeline_r0_cubic(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int pair, const int interval, const float x, const int basis,
    float& value, float& derivative)
{
    const long long base =
        ((static_cast<long long>(pair) * packet.r0_intervals + interval) * 4)
        * pipeline_r0_basis_width + basis;
    const float* coefficients = packet.r0_basis_coefficients + base;
    const float c0 = coefficients[0 * pipeline_r0_basis_width];
    const float c1 = coefficients[1 * pipeline_r0_basis_width];
    const float c2 = coefficients[2 * pipeline_r0_basis_width];
    const float c3 = coefficients[3 * pipeline_r0_basis_width];
    value = c0 + x * (c1 + x * (c2 + x * c3));
    derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);
}

} // namespace

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1* packet_ptr)
{
    const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;
    if (packet.basis_width != pipeline_r0_basis_width) return;
    #pragma omp parallel for schedule(dynamic, 8)
    for (long long row = packet.row_begin;
         row < packet.row_begin + packet.row_count; ++row) {
        for (int species = 0; species < packet.active_types; ++species) {
            const int segment = row * (packet.active_types + 1) + species;
            const int begin = packet.neighbor_offsets[segment];
            const int end = packet.neighbor_offsets[segment + 1];
            alignas(64) float aC_T[pipeline_r0_harmonics]
                [pipeline_r0_basis_width];
            for (int lm = 0; lm < pipeline_r0_harmonics; ++lm) {
                const long long base_lm = pipeline_r0_phi_offset(
                    packet, row, species, lm, 0);
                const float norm = pipeline_r0_sn_norm_c[lm];
                #pragma omp simd
                for (int b = 0; b < pipeline_r0_basis_width; ++b)
                    aC_T[lm][b] = packet.phi0_adj[base_lm + b] * norm;
            }
            // The adjoint tensor is loop-invariant per (row, species);
            // build it transposed so each component row is a basis lane.
            alignas(64) float tg_T[27][pipeline_r0_basis_width];
            for (int b = 0; b < pipeline_r0_basis_width; ++b) {
@@TGZERO@@
@@TGLINES@@
            }
            for (int edge = begin; edge < end; ++edge) {
                // The slab's edge origin makes the stream index slab-local
                // (the packet carries the tile's edge origin under the
                // tiled walk; a declared window keeps the graph's stream).
                const long long local = edge - packet.slab_edge_begin;
                const float weight = packet.edge_weights != nullptr
                    ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
                const long long offset = static_cast<long long>(4) * local;
                const float ux = packet.geometry[offset];
                const float uy = packet.geometry[offset + 1];
                const float uz = packet.geometry[offset + 2];
                const float r = packet.geometry[offset + 3];
                const float rinv = 1.0f / r;
                float s[pipeline_r0_harmonics];
                pipeline_r0_solid_harmonics(uz, ux, uy, s);
                const float x = packet.r0_spline_coordinates[local];
                const int pair = packet.pair_types[local];
                const int interval = packet.r0_spline_intervals[local];
                const float* cb = packet.r0_basis_coefficients
                    + ((static_cast<long long>(pair)
                        * packet.r0_intervals + interval) * 4)
                        * pipeline_r0_basis_width;
                float fx = 0.0f;
                float fy = 0.0f;
                float fz = 0.0f;
                #pragma omp simd reduction(+:fx,fy,fz)
                for (int b = 0; b < pipeline_r0_basis_width; ++b) {
                    float vl0 = 0.0f;
                    float vl1 = 0.0f;
                    float vl2 = 0.0f;
                    float vl3 = 0.0f;
                    float ts0 = 0.0f;
                    float ts1 = 0.0f;
                    float ts2 = 0.0f;
@@VLBLOCK@@
@@TSBLOCK@@
                    const float radial = cb[b]
                        + x * (cb[pipeline_r0_basis_width + b]
                            + x * (cb[2 * pipeline_r0_basis_width + b]
                                + x * cb[3 * pipeline_r0_basis_width + b]));
                    const float radial_derivative
                        = cb[pipeline_r0_basis_width + b]
                        + x * (2.0f * cb[2 * pipeline_r0_basis_width + b]
                            + x * 3.0f
                                * cb[3 * pipeline_r0_basis_width + b]);
                    const float vl_total = (vl0 + vl1) + (vl2 + vl3);
                    const float vl_degree = vl1 + 2.0f * vl2 + 3.0f * vl3;
                    const float radial_scaled =
                        radial_derivative * vl_total
                        - radial * vl_degree * rinv;
                    const float angular_scaled = radial * rinv;
                    fx += -(radial_scaled * ux + angular_scaled * ts1);
                    fy += -(radial_scaled * uy + angular_scaled * ts2);
                    fz += -(radial_scaled * uz + angular_scaled * ts0);
                }
                packet.directed_forces[3 * local]
                    += weight * fx;
                packet.directed_forces[3 * local + 1]
                    += weight * fy;
                packet.directed_forces[3 * local + 2]
                    += weight * fz;
            }
        }
    }
}
)HOST";
    source = replace_all(source, "@@BASIS@@", std::to_string(shape.basis_width));
    source = replace_all(
        source, "@@HARMONICS@@", std::to_string(shape.harmonics));
    source = replace_all(source, "@@SNNORMC@@", sn_table());
    source = replace_all(source, "@@TGZERO@@", join(tg_zero, "\n"));
    source = replace_all(source, "@@TGLINES@@", join(tg_terms, "\n"));
    source = replace_all(source, "@@VLBLOCK@@", join(vl_lines, "\n"));
    source = replace_all(source, "@@TSBLOCK@@", join(ts_lines, "\n"));
    source = replace_all(
        source, "@@SOLID@@", solid_harmonics_lines(shape.harmonics, 1));
    return source;
}

} // namespace

// Public entry (declared in jit_stage_render_r0.hpp); the emission lives in
// the anonymous namespace above with the shared tables and helpers.
std::string render_r0_reverse_host(const nlohmann::json& model)
{
    return render_r0_reverse_host_impl(model);
}

// The opt-in deterministic reverse host body (declared in
// jit_stage_render_r0.hpp): the host schedule is receiver-serial per row
// and already fixed-order, so the variant keeps the baseline host body
// and its bytes on the host target.
std::string render_r0_reverse_deterministic_host(const nlohmann::json& model)
{
    return render_r0_reverse_host(model);
}

std::string mh0_scalar_spelling(
    const std::string& body, const bool device, const unsigned scalar_kind,
    const unsigned scalar_size)
{
    if (scalar_kind == 1u && scalar_size == 4u)
        return body;
    if (!(scalar_kind == 2u && scalar_size == 8u))
        reject(
            "foundation stage scalar kind/size must be (1, 4) float32 or "
            "(2, 8) float64; got (" + std::to_string(scalar_kind) + ", "
            + std::to_string(scalar_size) + ")");

    const auto identifier_char = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z')
            || (c >= 'A' && c <= 'Z') || c == '_';
    };
    // Drop the `f` suffix of every decimal floating literal: the same
    // constant in double. Hex and integer literals are left untouched. The
    // scanner reports whether it removed a suffix so a body that still
    // carries one after the rewrite is refused rather than compiled.
    const auto drop_float_suffixes =
        [&](const std::string& text, bool* found) {
            std::string stripped;
            stripped.reserve(text.size());
            std::size_t position = 0;
            while (position < text.size()) {
                const char c = text[position];
                const bool boundary = position == 0
                    || !(identifier_char(text[position - 1])
                        || text[position - 1] == '.');
                const bool starts_number = (c >= '0' && c <= '9')
                    || (c == '.' && position + 1 < text.size()
                        && text[position + 1] >= '0'
                        && text[position + 1] <= '9');
                if (!boundary || !starts_number) {
                    stripped += c;
                    ++position;
                    continue;
                }
                if (c == '0' && position + 1 < text.size()
                    && (text[position + 1] == 'x'
                        || text[position + 1] == 'X')) {
                    stripped += c;
                    ++position;
                    while (position < text.size()
                        && identifier_char(text[position]))
                        stripped += text[position++];
                    continue;
                }
                std::size_t end = position;
                if (text[end] == '.') {
                    ++end;
                    while (end < text.size()
                        && ((text[end] >= '0' && text[end] <= '9')
                            || text[end] == '_'))
                        ++end;
                } else {
                    while (end < text.size()
                        && ((text[end] >= '0' && text[end] <= '9')
                            || text[end] == '_'))
                        ++end;
                    if (end < text.size() && text[end] == '.') {
                        ++end;
                        while (end < text.size()
                            && ((text[end] >= '0' && text[end] <= '9')
                                || text[end] == '_'))
                            ++end;
                    }
                }
                if (end < text.size()
                    && (text[end] == 'e' || text[end] == 'E')) {
                    std::size_t exponent = end + 1;
                    if (exponent < text.size()
                        && (text[exponent] == '+' || text[exponent] == '-'))
                        ++exponent;
                    if (exponent < text.size() && text[exponent] >= '0'
                        && text[exponent] <= '9') {
                        while (exponent < text.size()
                            && ((text[exponent] >= '0'
                                    && text[exponent] <= '9')
                                || text[exponent] == '_'))
                            ++exponent;
                        end = exponent;
                    }
                }
                stripped.append(text, position, end - position);
                position = end;
                if (position < text.size()
                    && (text[position] == 'f' || text[position] == 'F')
                    && (position + 1 == text.size()
                        || !identifier_char(text[position + 1]))) {
                    ++position;
                    if (found != nullptr)
                        *found = true;
                }
            }
            return stripped;
        };

    const std::string stripped = drop_float_suffixes(body, nullptr);

    // Scalar type names: the exact `float` word, the CUDA vector spellings,
    // and the `make_floatN` constructors. The FP32 source is ordinary C++
    // where `float` is the scalar, so this rewrite carries the whole type
    // vocabulary of the pinned bodies.
    std::string spelled;
    spelled.reserve(stripped.size() + stripped.size() / 8);
    std::size_t position = 0;
    while (position < stripped.size()) {
        if (!identifier_char(stripped[position])) {
            spelled += stripped[position++];
            continue;
        }
        std::size_t end = position;
        while (end < stripped.size() && identifier_char(stripped[end]))
            ++end;
        const std::string token = stripped.substr(position, end - position);
        if (token == "float") {
            spelled += "double";
        } else if (token == "float2" || token == "float3"
            || token == "float4") {
            spelled += "double";
            spelled += token.back();
        } else if (token.rfind("make_float", 0) == 0) {
            spelled += "make_double";
            spelled += token.substr(10);
        } else {
            spelled += token;
        }
        position = end;
    }

    // The math vocabulary. The host target includes <cmath> and calls the
    // std overloads; a device stage is compiled by NVRTC under
    // __CUDACC_RTC__ (no standard library headers) and calls the
    // unqualified double overloads.
    struct Intrinsic {
        const char* from;
        const char* host;
        const char* device;
    };
    constexpr Intrinsic intrinsics[] = {
        {"expf(", "std::exp(", "exp("},
        {"sqrtf(", "std::sqrt(", "sqrt("},
        {"tanhf(", "std::tanh(", "tanh("},
        {"logf(", "std::log(", "log("},
        {"powf(", "std::pow(", "pow("},
        {"fabsf(", "std::fabs(", "fabs("},
        {"cosf(", "std::cos(", "cos("},
        {"sinf(", "std::sin(", "sin("},
        {"erff(", "std::erf(", "erf("},
    };
    for (const auto& intrinsic : intrinsics)
        spelled = replace_all(
            std::move(spelled), intrinsic.from,
            device ? intrinsic.device : intrinsic.host);

    bool residual_suffix = false;
    const std::string residual =
        drop_float_suffixes(spelled, &residual_suffix);
    if (residual_suffix)
        reject(
            "foundation float64 stage rendering left a float-suffixed "
            "literal; extend the scalar-spelling table rather than "
            "compiling a float-only constant into an FP64 stage");
    constexpr const char* unhandled_types[] = {
        "float", "float2", "float3", "float4", "make_float2",
        "make_float3", "make_float4"};
    constexpr const char* unhandled_intrinsics[] = {
        "expf", "sqrtf", "tanhf", "logf", "powf", "fabsf", "cosf", "sinf",
        "erff"};
    for (const char* token : unhandled_types) {
        const std::string needle = token;
        std::size_t cursor = 0;
        while ((cursor = residual.find(needle, cursor)) != std::string::npos) {
            const bool left = cursor == 0
                || !identifier_char(residual[cursor - 1]);
            const std::size_t after = cursor + needle.size();
            const bool right = after == residual.size()
                || !identifier_char(residual[after]);
            if (left && right)
                reject(
                    "foundation float64 stage rendering left the float "
                    "spelling '" + needle
                    + "'; extend the scalar-spelling table rather than "
                      "compiling a float-only statement into an FP64 stage");
            cursor = after;
        }
    }
    for (const char* token : unhandled_intrinsics) {
        const std::string needle = std::string(token) + "(";
        if (residual.find(needle) != std::string::npos)
            reject(
                "foundation float64 stage rendering left the float "
                "intrinsic '" + needle
                + "'; extend the scalar-spelling table rather than "
                  "compiling a float-only function into an FP64 stage");
    }
    return residual;
}

// Unified stage-body dispatch (declared in jit_stage_render_common.hpp).
std::string render_stage_source(
    const std::string& kind, const std::string& variant,
    const nlohmann::json& model, const std::string& target,
    const long long edge_tile, const unsigned scalar_kind,
    const unsigned scalar_size)
{
    if (!is_supported_target(target))
        throw std::invalid_argument(
            "foundation stage target must be sm_120 or host");
    const bool device = is_device_target(target);
    const auto device_source = [&] (std::string source) {
        if (!is_gfx_target(target))
            return source;
        source = replace_all(source, "constexpr unsigned int mask",
            "constexpr unsigned long long mask");
        source = replace_all(source, "constexpr unsigned mask",
            "constexpr unsigned long long mask");
        source = replace_all(
            source, "0xffffffffu", "0xffffffffffffffffull");
        source = replace_all(source, "~0u", "~0ull");
        std::size_t cursor = 0;
        while (true) {
            const std::size_t begin = source.find("__shfl", cursor);
            if (begin == std::string::npos)
                break;
            const std::string_view rest = std::string_view(source).substr(begin);
            if (!rest.starts_with("__shfl_sync(")
                    && !rest.starts_with("__shfl_xor_sync(")
                    && !rest.starts_with("__shfl_down_sync(")) {
                cursor = begin+6;
                continue;
            }
            const std::size_t open = source.find('(', begin);
            int depth = 0;
            int arguments = 1;
            std::size_t end = open;
            for (; end < source.size(); ++end) {
                if (source[end] == '(') {
                    ++depth;
                } else if (source[end] == ')') {
                    if (--depth == 0)
                        break;
                } else if (source[end] == ',' && depth == 1) {
                    ++arguments;
                }
            }
            if (end == source.size())
                throw std::runtime_error("Unterminated stage shuffle intrinsic.");
            if (arguments == 3) {
                source.insert(end, ", 32");
                cursor = end+5;
            } else {
                cursor = end+1;
            }
        }
        return source;
    };
    // One seam for every family: each body leaves this dispatch through the
    // scalar spelling exactly once, so a family cannot escape it and no body
    // is rewritten twice. The FP32 declaration returns the pinned bytes.
    const auto spell = [&] (std::string source) {
        return mh0_scalar_spelling(
            source, device, scalar_kind, scalar_size);
    };
    if (kind == "r0_forward" || kind == "r0_reverse") {
        if (variant == "autotune" && (!target.starts_with("sm_")
                || scalar_kind != 1u || scalar_size != 4u))
            reject("R0 autotune requires a CUDA float32 stage target");
        if (device) {
            std::string rendered = render_r0_stage_kernels(model, kind, variant);
            if (kind == "r0_reverse" && variant == "baseline"
                && stageidentity::is_gfx_target(target)
                && symmetrix::execution::hip_isa_lacks_native_fp32_atomics(
                    target)) {
                rendered = replace_all(
                    rendered, kR0ReverseForceReduction, kR0HipForceReduction);
                rendered = replace_all(
                    rendered,
                    "__launch_bounds__(pipeline_r0_reverse_threads)",
                    "__launch_bounds__(pipeline_r0_reverse_threads, 4)");
                rendered =
                    "#define SYMMETRIX_HIP_NO_NATIVE_FP32_ATOMICS 1\n"
                    + rendered;
            }
            return spell(device_source(std::move(rendered)));
        }
        if (kind == "r0_forward") {
            if (variant != "baseline")
                throw std::invalid_argument(
                    "the host stage target currently supports only "
                    "r0_forward/baseline");
            return spell(render_r0_forward_host(model));
        }
        if (variant != "baseline" && variant != "deterministic")
            throw std::invalid_argument(
                "the host stage target currently supports only "
                "r0_reverse/baseline,deterministic");
        return spell(variant == "deterministic"
                ? render_r0_reverse_deterministic_host(model)
                : render_r0_reverse_host(model));
    }
    if (kind == "r1_forward" || kind == "r1_reverse") {
        if (device) {
            if (variant == "eb_tiled")
                throw std::invalid_argument(
                    "foundation stage " + kind
                    + " variant 'eb_tiled' is host-only; "
                      "request it on the host target");
            const bool cuda_fp32 = scalar_kind == 1u && scalar_size == 4u
                && stageidentity::is_cuda_target(target);
            const bool forward = kind == "r1_forward";
            using execution::FoundationR1Schedule;
            const auto rows = FoundationR1Schedule::derive(
                forward, variant, target, edge_tile);
            if (FoundationR1Schedule::row_variant(variant)) {
                if (!cuda_fp32)
                    throw std::invalid_argument(
                        "foundation R1 row schedules require CUDA FP32");
                const auto render = [&](unsigned i) {
                    const auto& kernel = rows.kernels[i];
                    const auto ownership = kernel.warp
                        ? R1RowSchedule::warp : R1RowSchedule::block;
                    return render_r1_stage_source(model, kind,
                        forward ? "baseline" : "packed_edge",
                        forward ? 64 : 128, ownership, kernel.tile, kernel.unroll);
                };
                if (!rows.multiple_entries)
                    return render(rows.default_warp ? 1 : 0);
                // Isolate device helpers. C linkage preserves kernel names.
                const auto entry = "symmetrix_foundation_" + kind;
                std::string source;
                for (unsigned i = 0; i < rows.entry_count(); ++i) {
                    const std::string scope = i == 0 ? "block_rows"
                        : i == 1 ? "warp_rows" : "rows_" + std::to_string(i);
                    source += "namespace " + scope + " {\n"
                        + (i ? replace_all(render(i), entry, rows.entry(entry, i))
                             : render(i))
                        + "\n}\n";
                }
                return source;
            }
            auto schedule = R1RowSchedule::generic;
            if (cuda_fp32 && rows.enabled)
                schedule = rows.default_warp
                    ? R1RowSchedule::warp : R1RowSchedule::block;
            auto reverse_schedule = R1ReverseSchedule::standard;
            bool pack_bp8 = false;
            if (stageidentity::is_gfx_target(target)
                && scalar_kind == 1u && scalar_size == 4u) {
                const auto [channels, paths] = r1_radial_dimensions(model);
                pack_bp8 = symmetrix::execution::should_use_r1_packed_bp8(
                    target, channels, paths);
                if (kind == "r1_reverse" && variant == "packed_edge") {
                    if (symmetrix::execution::hip_isa_lacks_native_fp32_atomics(
                            target))
                        reverse_schedule = R1ReverseSchedule::avoid_fp32_atomics;
                    else if (pack_bp8
                        && symmetrix::execution::hip_isa_prefers_r1_bp8_prefetch(
                            target, channels, paths))
                        reverse_schedule = R1ReverseSchedule::prefetch_bp8;
                }
            }
            // gfx906 is shared by Vega and Z-series DCUs. Keep the
            // baseline radial arithmetic on other unpacked ROCm targets.
            const bool specialized_radial = pack_bp8 || target == "gfx906"
                || execution::hip_isa_is_hygon_dcu(target);
            std::string rendered = render_r1_stage_source(
                model, kind, variant, edge_tile, schedule, 0, 0,
                reverse_schedule, specialized_radial);
            if (pack_bp8)
                rendered = "#define SYMMETRIX_R1_PACKED_BP8 1\n" + rendered;
            return spell(device_source(std::move(rendered)));
        }
        if (variant == "baseline")
            return spell(kind == "r1_forward"
                ? render_r1_forward_host(model)
                : render_r1_reverse_host(model));
        if (variant == "eb_tiled")
            return spell(kind == "r1_forward"
                ? render_r1_forward_eb_host(model)
                : render_r1_reverse_eb_host(model));
        if (variant == "deterministic" && kind == "r1_reverse")
            return spell(render_r1_reverse_deterministic_host(model));
        throw std::invalid_argument(
            "the host stage target currently supports only "
            "r1_forward/baseline,eb_tiled r1_reverse/baseline,eb_tiled,"
            "deterministic");
    }
    if (kind == "m0_forward" || kind == "m0_reverse" || kind == "m1_forward"
        || kind == "m1_reverse") {
        if (device)
            return spell(
                device_source(render_m_stage_source(model, kind, variant, scalar_size == 8u)));
        return spell(render_m_stage_source_host(model, kind, variant, scalar_size == 8u));
    }
    if (kind == "readout") {
        const ReadoutTopology topology = readout_topology(model);
        const bool single_layer = model.value("num_interactions", 2LL) == 1;
        if (single_layer) {
            if (device)
                return spell(device_source(render_single_layer_readout_kernel(
                    model, variant, topology.channels, topology.hidden, scalar_size == 8u)));
            if (variant != "baseline")
                throw std::invalid_argument(
                    "the host stage target currently supports only the readout "
                    "baseline variant");
            return spell(render_single_layer_readout_host(
                model, topology.channels, topology.hidden, scalar_size == 8u));
        }
        if (device)
            return spell(device_source(render_readout_kernel(
                variant, topology.channels, topology.hidden,
                execution::hip_isa_lacks_native_fp64(target))));
        if (variant != "baseline")
            throw std::invalid_argument(
                "the host stage target currently supports only the readout "
                "baseline variant");
        return spell(render_readout_host(topology.channels, topology.hidden));
    }
    throw std::invalid_argument("unknown stage kind '" + kind + "'");
}

} // namespace symmetrix::render
