// C++ port of symmetrix.foundation_pipeline_r1_codegen (M1 Task 8).
//
// Mirrors the Python renderer exactly, section by section: the same static
// program extraction (_r1_contract / _static_program / _r1_spline_points),
// the same 35-term gradient table, and the same emitted kernel structure
// for every registry-reachable variant. The Python renderer stays the
// production path and the numerical oracle; this port exists for the
// unified C++ render stage (Task 10 cutover).
//
// Tables:
// - _SH_NORM and _GRAD_TERMS are transcribed verbatim from
//   foundation_pipeline_r1_codegen.py:47-64 and :69-105 (the Python source
//   itself transcribes them; they are upstream precontracted constants).
// - The sn_norm_c table, the folded D-table entries, and every coefficient
//   literal are COMPUTED in double precision exactly like the Python
//   emission (never transcribed).

#include "jit_stage_render_common.hpp"
#include "jit_stage_render_r1.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace symmetrix::render {
namespace {

// foundation_pipeline_r1_codegen.py:25-28 and :44.
constexpr std::string_view kReverseBaseline = "baseline";
constexpr std::string_view kForwardBaseline = "baseline";
constexpr int kDefaultEdgeTile = 64;
constexpr double kMaceHarmonicNormalization = 3.5449077018110318;

// foundation_pipeline_r1_codegen.py:36-42 (SM120 budgets, V3 schedule).
constexpr long long kSm120SharedPerMultiprocessor = 102400;
constexpr long long kSm120ThreadsPerMultiprocessor = 1536;
constexpr long long kV03RequestedBlocksForward = 5;
constexpr long long kV03RequestedBlocksReverse = 4;
constexpr long long kV03RecordBytesForward = 112;
constexpr long long kV03RecordBytesReverse = 256;

// Sphericart-orthonormal constants for lm = 0..15 (solid-harmonic sh_norm).
// Transcribed from foundation_pipeline_r1_codegen.py:47-64.
constexpr std::array<double, 16> kShNorm = {
    0.28209479177387814, 0.4886025119029199,  0.4886025119029199,
    0.4886025119029199,  1.0925484305920792,  1.0925484305920792,
    0.31539156525252,    1.0925484305920792,  0.5462742152960396,
    0.5900435899266435,  2.8906114426405543,  0.4570457994644657,
    0.3731763325901154,  0.4570457994644657,  1.4453057213202771,
    0.5900435899266435,
};

// Raw solid-harmonic gradient terms (lm, shuffled axis, mp, coefficient).
// Transcribed from foundation_pipeline_r1_codegen.py:69-105.
struct GradTerm {
    int lm;
    int axis;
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

// f"{value:.17g}f" — the raw table literal formatting the Python R1
// emission uses (no ".0" fixup; the table values never fold to integers).
std::string g17f(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return std::string(buffer) + "f";
}

// ---------------------------------------------------------------------------
// Contract extraction (foundation_pipeline_r1_codegen.py:123-191)
// ---------------------------------------------------------------------------

const nlohmann::json* r1_contract(const nlohmann::json& model)
{
    for (const char* key : {"execution_contract", "execution_contracts"}) {
        const auto contracts = model.find(key);
        if (contracts == model.end() || !contracts->is_object())
            continue;
        const auto r1 = contracts->find("R1");
        if (r1 != contracts->end() && r1->is_object())
            return &*r1;
        const auto interaction = contracts->find("interaction");
        if (interaction != contracts->end() && interaction->is_string()
            && interaction->get<std::string>() == "R1")
            return &*contracts;
    }
    const auto pipeline = model.find("foundation_pipeline");
    if (pipeline != model.end() && pipeline->is_object()) {
        const auto r1 = pipeline->find("R1");
        const auto r1_lower = pipeline->find("r1");
        const nlohmann::json* found = nullptr;
        if (r1 != pipeline->end())
            found = &*r1;
        else if (r1_lower != pipeline->end())
            found = &*r1_lower;
        if (found != nullptr && found->is_object()) {
            const auto nested = found->find("contract");
            if (nested != found->end() && nested->is_object())
                return &*nested;
            return found;
        }
    }
    return &model;
}

// Python isinstance(value, int) and not bool with the minimum rule
// (foundation_pipeline_r1_codegen.py:164-167). Floats and strings are NOT
// coerced here: _require_int is a type gate, unlike int().
long long require_int(
    const nlohmann::json& value, const std::string& name, long long minimum)
{
    const bool integer =
        value.is_number_integer() || value.is_number_unsigned();
    if (!integer || value.get<long long>() < minimum)
        reject(
            "foundation R1 " + name + " must be an integer >= "
            + std::to_string(minimum));
    return value.get<long long>();
}

bool json_is_mapping(const nlohmann::json& value)
{
    return value.is_object();
}

// foundation_pipeline_r1_codegen.py:170-191.
long long r1_spline_points(const nlohmann::json& model)
{
    const auto compact_entry = model.find("compact_radial");
    if (compact_entry == model.end() || !compact_entry->is_object())
        reject("foundation R1 render requires compact_radial");
    const nlohmann::json& compact = *compact_entry;
    const auto points_entry = compact.find("num_spline_points");
    const bool points_ok = points_entry != compact.end()
        && (points_entry->is_number_integer()
            || points_entry->is_number_unsigned())
        && points_entry->get<long long>() >= 4;
    if (!points_ok)
        reject(
            "foundation R1 render requires compact_radial.num_spline_points"
            " >= 4");
    long long points = points_entry->get<long long>();
    const nlohmann::json* overrides = nullptr;
    const auto overrides_entry = compact.find(
        "num_spline_points_by_interaction");
    if (overrides_entry != compact.end() && !overrides_entry->is_null())
        overrides = &*overrides_entry;
    if (overrides != nullptr && !overrides->is_object())
        reject(
            "foundation R1 render requires an interaction spline-point"
            " mapping");
    if (overrides != nullptr) {
        const auto one = overrides->find("1");
        if (one != overrides->end()) {
            const bool one_int =
                one->is_number_integer() || one->is_number_unsigned();
            if (!one_int || one->get<long long>() < 4)
                reject(
                    "foundation R1 render requires an interaction-1 spline"
                    " count >= 4");
            points = one->get<long long>();
        }
    }
    return points;
}

// ---------------------------------------------------------------------------
// Static program (foundation_pipeline_r1_codegen.py:194-365)
// ---------------------------------------------------------------------------

struct R1PathSpec {
    int index;
    int output_l;
    int edge_l;
    int source_l;
};

struct R1Component {
    int l;
    int m;
    int path;
    int local_path;
};

struct R1Term {
    int lme;
    int lm1;
    int lm2;
    int path;
    double coefficient;
};

struct R1Program {
    long long channels = 128;
    int edge_harmonics = 16;
    int source_harmonics = 4;
    std::vector<R1PathSpec> paths;
    std::vector<R1Component> outputs;
    std::vector<R1Term> terms;
    std::vector<std::vector<std::size_t>> terms_by_lme;
    std::vector<int> used_source;
    std::vector<int> used_paths;
};

const nlohmann::json* json_member(
    const nlohmann::json& parent, const char* key)
{
    const auto entry = parent.find(key);
    return entry == parent.end() ? nullptr : &*entry;
}

R1Program static_program(const nlohmann::json& model)
{
    if (!model.is_object())
        reject("foundation R1 model data must be a mapping");
    const nlohmann::json& contract = *r1_contract(model);
    const nlohmann::json* channels_value = json_member(contract, "channels");
    if (channels_value == nullptr)
        reject("foundation R1 channels must be an integer >= 1");
    const long long channels = require_int(*channels_value, "channels", 1);
    // The manifest topology (foundation_pipeline.channels) and the R1
    // kernel contract must declare the same channel count
    // (foundation_pipeline_r1_codegen.py:197-217).
    const nlohmann::json* pipeline =
        json_member(model, "foundation_pipeline");
    if (pipeline != nullptr && pipeline->is_object()) {
        const nlohmann::json* payload_channels =
            json_member(*pipeline, "channels");
        if (payload_channels != nullptr
            && (payload_channels->is_number_integer()
                || payload_channels->is_number_unsigned())
            && payload_channels->get<long long>() != channels)
            reject(
                "foundation R1 contract channels: "
                + std::to_string(channels)
                + " != foundation_pipeline.channels: "
                + payload_channels->dump());
    }
    const nlohmann::json* edge_harmonics =
        json_member(contract, "edge_harmonics");
    const nlohmann::json* source_harmonics =
        json_member(contract, "source_harmonics");
    if (edge_harmonics == nullptr || !edge_harmonics->is_object()
        || source_harmonics == nullptr || !source_harmonics->is_object())
        reject("foundation R1 contract must define edge/source harmonics");
    const nlohmann::json* edge_l_max = json_member(*edge_harmonics, "l_max");
    const nlohmann::json* source_l_max =
        json_member(*source_harmonics, "l_max");
    if (edge_l_max == nullptr)
        reject("foundation R1 edge l_max must be an integer >= 0");
    const long long edge_l = require_int(*edge_l_max, "edge l_max", 0);
    if (edge_l > 3)
        reject(
            std::string("foundation R1 kernel arithmetic requires")
            + " edge_harmonics.l_max at most 3, got edge_harmonics.l_max: "
            + edge_l_max->dump());
    if (source_l_max == nullptr)
        reject("foundation R1 source l_max must be an integer >= 0");
    const long long source_l = require_int(*source_l_max, "source l_max", 0);
    if (source_l > 2)
        reject(
            std::string("foundation R1 kernel arithmetic requires")
            + " source_harmonics.l_max at most 2, got source_harmonics.l_max: "
            + source_l_max->dump());
    const long long edge_count = (edge_l + 1) * (edge_l + 1);
    const long long source_count = (source_l + 1) * (source_l + 1);
    if (channels > 256)
        reject(
            "foundation R1 channels: " + std::to_string(channels)
            + " exceeds the 256-thread stage launch bound "
              "(one channel per thread)");
    if (channels % 32 != 0)
        reject(
            "foundation R1 channels: " + std::to_string(channels)
            + " must be a multiple of 32 (the reverse force reduction"
              " issues full-mask warp shuffles that require complete"
              " warps)");

    const nlohmann::json* paths_value = json_member(contract, "paths");
    const nlohmann::json* groups_value = json_member(contract, "groups");
    const nlohmann::json* sparse_value =
        json_member(contract, "sparse_coupling");
    if (paths_value == nullptr || !paths_value->is_array()
        || paths_value->empty())
        reject("foundation R1 contract must define paths");
    if (groups_value == nullptr || !groups_value->is_array()
        || groups_value->empty())
        reject("foundation R1 contract must define groups");
    const nlohmann::json* sparse_terms =
        sparse_value != nullptr && sparse_value->is_object()
            ? json_member(*sparse_value, "terms")
            : nullptr;
    if (sparse_terms == nullptr || !sparse_terms->is_array())
        reject("foundation R1 contract must define sparse coupling terms");

    std::vector<R1PathSpec> path_specs;
    for (std::size_t index = 0; index < paths_value->size(); ++index) {
        const nlohmann::json& path = (*paths_value)[index];
        if (!path.is_object())
            reject(
                "foundation R1 path " + std::to_string(index)
                + " is not an object");
        const nlohmann::json* path_index = json_member(path, "index");
        if (path_index == nullptr)
            reject(
                "foundation R1 paths[" + std::to_string(index)
                + "].index must be an integer >= 0");
        const long long declared = require_int(
            *path_index, "paths[" + std::to_string(index) + "].index", 0);
        if (declared != static_cast<long long>(index))
            reject("foundation R1 paths must have dense indices");
        const nlohmann::json* output_l = json_member(path, "output_l");
        const nlohmann::json* edge_l_value = json_member(path, "edge_l");
        const nlohmann::json* source_l_value = json_member(path, "source_l");
        if (output_l == nullptr)
            reject("foundation R1 path output_l must be an integer >= 0");
        if (edge_l_value == nullptr)
            reject("foundation R1 path edge_l must be an integer >= 0");
        if (source_l_value == nullptr)
            reject("foundation R1 path source_l must be an integer >= 0");
        path_specs.push_back(
            {static_cast<int>(declared),
             static_cast<int>(require_int(*output_l, "path output_l", 0)),
             static_cast<int>(require_int(*edge_l_value, "path edge_l", 0)),
             static_cast<int>(
                 require_int(*source_l_value, "path source_l", 0))});
    }

    std::vector<R1Component> output_components;
    for (const auto& group : *groups_value) {
        if (!group.is_object())
            reject("foundation R1 groups must be objects");
        const nlohmann::json* l_value = json_member(group, "l");
        if (l_value == nullptr)
            reject("foundation R1 group l must be an integer >= 0");
        const long long l = require_int(*l_value, "group l", 0);
        const nlohmann::json* path_indices =
            json_member(group, "path_indices");
        if (path_indices == nullptr || !path_indices->is_array())
            reject("foundation R1 group path_indices must be a list");
        for (long long magnetic = 0; magnetic < 2 * l + 1; ++magnetic) {
            for (std::size_t local_path = 0;
                 local_path < path_indices->size(); ++local_path) {
                const nlohmann::json& path_index_json =
                    (*path_indices)[local_path];
                const long long path_index =
                    require_int(path_index_json, "group path index", 0);
                if (path_index >= static_cast<long long>(path_specs.size()))
                    reject("foundation R1 group path index is out of range");
                output_components.push_back(
                    {static_cast<int>(l), static_cast<int>(magnetic),
                     static_cast<int>(path_index),
                     static_cast<int>(local_path)});
            }
        }
    }

    std::vector<int> path_for_row;
    std::vector<long long> path_row_offsets;
    path_row_offsets.push_back(0);
    for (const auto& path : path_specs)
        path_row_offsets.push_back(
            path_row_offsets.back()
            + (2 * path.edge_l + 1) * (2 * path.source_l + 1));
    for (const auto& term : *sparse_terms) {
        if (!term.is_object())
            reject("foundation R1 sparse terms must be objects");
        const nlohmann::json* row_value = json_member(term, "row");
        if (row_value == nullptr)
            reject("foundation R1 term row must be an integer >= 0");
        const long long row = require_int(*row_value, "term row", 0);
        const nlohmann::json* path_index = json_member(term, "path");
        long long resolved = -1;
        if (path_index != nullptr && !path_index->is_null()) {
            resolved = require_int(*path_index, "term path", 0);
        } else {
            for (std::size_t candidate = 0; candidate < path_specs.size();
                 ++candidate) {
                if (path_row_offsets[candidate] <= row
                    && row < path_row_offsets[candidate + 1]) {
                    resolved = static_cast<long long>(candidate);
                    break;
                }
            }
            if (resolved < 0)
                reject("foundation R1 term path must be an integer >= 0");
        }
        if (resolved >= static_cast<long long>(path_specs.size()))
            reject("foundation R1 term path is out of range");
        if (static_cast<std::size_t>(row) >= path_for_row.size())
            path_for_row.resize(static_cast<std::size_t>(row) + 1, -1);
        path_for_row[static_cast<std::size_t>(row)] =
            static_cast<int>(resolved);
    }

    std::vector<R1Term> terms;
    for (std::size_t index = 0; index < sparse_terms->size(); ++index) {
        const nlohmann::json& term = (*sparse_terms)[index];
        const std::string index_text = std::to_string(index);
        const nlohmann::json* lme = json_member(term, "lme");
        const nlohmann::json* lm1 = json_member(term, "lm1");
        const nlohmann::json* lm2 = json_member(term, "lm2");
        const nlohmann::json* row = json_member(term, "row");
        if (lme == nullptr)
            reject(
                "foundation R1 term " + index_text
                + " lme must be an integer >= 0");
        if (lm1 == nullptr)
            reject(
                "foundation R1 term " + index_text
                + " lm1 must be an integer >= 0");
        if (lm2 == nullptr)
            reject(
                "foundation R1 term " + index_text
                + " lm2 must be an integer >= 0");
        if (row == nullptr)
            reject(
                "foundation R1 term " + index_text
                + " row must be an integer >= 0");
        const long long lme_value =
            require_int(*lme, "term " + index_text + " lme", 0);
        const long long lm1_value =
            require_int(*lm1, "term " + index_text + " lm1", 0);
        const long long lm2_value =
            require_int(*lm2, "term " + index_text + " lm2", 0);
        require_int(*row, "term " + index_text + " row", 0);
        const long long row_value = row->get<long long>();
        const nlohmann::json* path_index = json_member(term, "path");
        long long resolved = -1;
        if (path_index != nullptr && !path_index->is_null())
            resolved =
                require_int(*path_index, "term " + index_text + " path", 0);
        else if (row_value < static_cast<long long>(path_for_row.size()))
            resolved = path_for_row[static_cast<std::size_t>(row_value)];
        if (resolved < 0)
            reject(
                "foundation R1 term " + index_text
                + " path must be an integer >= 0");
        const nlohmann::json* coefficient = json_member(term, "coefficient");
        if (coefficient == nullptr)
            coefficient = json_member(term, "cg");
        if (coefficient == nullptr
            || !(coefficient->is_number_integer()
                 || coefficient->is_number_unsigned()
                 || coefficient->is_number_float()))
            reject(
                "foundation R1 term " + index_text
                + " coefficient is not numeric");
        const double coefficient_value = coefficient->get<double>();
        if (!std::isfinite(coefficient_value))
            reject(
                "foundation R1 term " + index_text
                + " coefficient is not finite");
        if (lme_value >= static_cast<long long>(output_components.size())
            || lm1_value >= edge_count)
            reject(
                "foundation R1 term " + index_text
                + " exceeds output layout");
        if (lm2_value >= source_count)
            reject(
                "foundation R1 term " + index_text
                + " exceeds source layout");
        terms.push_back(
            {static_cast<int>(lme_value), static_cast<int>(lm1_value),
             static_cast<int>(lm2_value), static_cast<int>(resolved),
             coefficient_value});
    }

    R1Program program;
    program.channels = channels;
    program.edge_harmonics = static_cast<int>(edge_count);
    program.source_harmonics = static_cast<int>(source_count);
    program.paths = std::move(path_specs);
    program.outputs = std::move(output_components);
    program.terms_by_lme.resize(program.outputs.size());
    for (std::size_t index = 0; index < terms.size(); ++index)
        program.terms_by_lme[static_cast<std::size_t>(terms[index].lme)]
            .push_back(index);
    program.terms = std::move(terms);
    std::set<int> used_source;
    std::set<int> used_paths;
    for (const auto& term : program.terms) {
        used_source.insert(term.lm2);
        used_paths.insert(term.path);
    }
    program.used_source.assign(used_source.begin(), used_source.end());
    program.used_paths.assign(used_paths.begin(), used_paths.end());
    return program;
}

// ---------------------------------------------------------------------------
// Emit helpers (foundation_pipeline_r1_codegen.py:108-742)
// ---------------------------------------------------------------------------

// The harmonic reference flavor used by the term emitters: the flat-plane
// baseline ("edge_harmonics[i]"), the V3 AoS record ("q.S[i]"), or the
// vectorized register staging ("sh_reg[i]").
enum class HarmonicRef { EdgeHarmonics, RecordS, ShReg };

std::string harmonic_index(HarmonicRef ref, int lm1)
{
    switch (ref) {
    case HarmonicRef::RecordS:
        return "q.S[" + std::to_string(lm1) + "]";
    case HarmonicRef::ShReg:
        return "sh_reg[" + std::to_string(lm1) + "]";
    case HarmonicRef::EdgeHarmonics:
        break;
    }
    return "edge_harmonics[" + std::to_string(lm1) + "]";
}

// The angular-group guard flavor the term emitters emit.  The host and
// deterministic device bodies keep `if constexpr (Group ...)`.  The flat-plane
// and V3 device bodies use a two-body `template<bool AllGroups>` split:
// `AllGroups == true` serves the dominant `gridDim.y == 1` whole-graph launch
// with every guard short-circuited at compile time (zero branches, zero stack
// spills), while `AllGroups == false` serves every split-Y launch (`gridDim.y
// > 1`) through one runtime-guarded fallback instead of four per-group copies.
enum class GroupGuard { Constexpr, Runtime };

std::string group_guard(GroupGuard style, int group)
{
    const std::string value = std::to_string(group);
    return style == GroupGuard::Runtime
        ? "if (AllGroups || pipeline_r1_group == " + value + ")"
        : "if constexpr (Group < 0 || Group == " + value + ")";
}

// foundation_pipeline_r1_codegen.py:108-120.
std::string render_gradient_terms()
{
    static const char* targets[3] = {"tdx", "tdy", "tdz"};
    std::vector<std::string> lines;
    for (const auto& term : kGradTerms) {
        const std::string& target = targets[term.axis];
        std::string expression;
        if (term.coefficient == 1)
            expression = "s[" + std::to_string(term.mp) + "]";
        else if (term.coefficient == -1)
            expression = "-s[" + std::to_string(term.mp) + "]";
        else {
            // Python f"{coefficient:.1f}": one decimal place.
            char coefficient[32];
            std::snprintf(
                coefficient, sizeof(coefficient), "%.1f",
                static_cast<double>(term.coefficient));
            expression = std::string(coefficient) + "f * s["
                + std::to_string(term.mp) + "]";
        }
        lines.push_back(
            "    " + target + "[" + std::to_string(term.lm) + "] += "
            + expression + ";");
    }
    return join(lines, "\n");
}

// foundation_pipeline_r1_codegen.py:376-389 (_forward_terms).  `style`
// selects the angular-group guard spelling (see GroupGuard).
std::string forward_terms(
    const R1Program& program, HarmonicRef ref,
    GroupGuard style = GroupGuard::Constexpr)
{
    std::vector<std::string> lines;
    for (std::size_t lme = 0; lme < program.terms_by_lme.size(); ++lme) {
        for (const std::size_t index : program.terms_by_lme[lme]) {
            const R1Term& term = program.terms[index];
            lines.push_back(
                "                    "
                + group_guard(style, program.outputs[lme].l) + " values["
                + std::to_string(lme) + "] += "
                + codegen::c_float(term.coefficient) + " * radial_value["
                + std::to_string(term.path) + "] * "
                + harmonic_index(ref, term.lm1) + " * source_"
                + std::to_string(term.lm2) + ";");
        }
    }
    return lines.empty() ? "                    (void)values;"
                         : join(lines, "\n");
}

// foundation_pipeline_r1_codegen.py:392-418 (_reverse_terms).  `style`
// selects the angular-group guard spelling (see GroupGuard).
std::string reverse_terms(
    const R1Program& program, GroupGuard style = GroupGuard::Constexpr)
{
    std::vector<std::string> lines;
    for (std::size_t index = 0; index < program.terms.size(); ++index) {
        const R1Term& term = program.terms[index];
        const std::string coefficient = codegen::c_float(term.coefficient);
        const std::string scale = "term_scale_" + std::to_string(index);
        lines.push_back(
            "                    "
            + group_guard(style, program.outputs[term.lme].l) + " {");
        lines.push_back(
            "                    const Scalar " + scale + " = receiver_adj["
            + std::to_string(term.lme) + "]" + " * " + coefficient + ";");
        lines.push_back(
            "                    source_grad_" + std::to_string(term.lm2)
            + " += " + scale + " * radial_value["
            + std::to_string(term.path) + "] * edge_harmonics["
            + std::to_string(term.lm1) + "];");
        lines.push_back(
            "                    radial_force += " + scale + " * source_"
            + std::to_string(term.lm2) + " * edge_harmonics["
            + std::to_string(term.lm1) + "] * radial_derivative["
            + std::to_string(term.path) + "];");
        lines.push_back(
            "                    angular_" + std::to_string(term.lm1)
            + " += " + scale + " * source_" + std::to_string(term.lm2)
            + " * radial_value[" + std::to_string(term.path) + "];");
        lines.push_back("                    }");
    }
    return lines.empty() ? "                    (void)radial_force;"
                         : join(lines, "\n");
}

// foundation_pipeline_r1_codegen.py:421-475 (_reverse_terms_hoisted).
// `style` selects the angular-group guard spelling (see GroupGuard).
std::string reverse_terms_hoisted(
    const R1Program& program, HarmonicRef ref,
    GroupGuard style = GroupGuard::Constexpr)
{
    // Ordered (path, lm2) key groups with lm1 chains, exactly like the
    // Python dict grouping + sorted() iteration.
    std::map<std::pair<int, int>, std::map<int, std::vector<std::size_t>>>
        groups;
    for (std::size_t index = 0; index < program.terms.size(); ++index) {
        const R1Term& term = program.terms[index];
        groups[{term.path, term.lm2}][term.lm1].push_back(index);
    }
    std::vector<std::string> lines;
    int order = 0;
    for (const auto& [key, chains] : groups) {
        const int path = key.first;
        const int lm2 = key.second;
        const int group = program.paths[static_cast<std::size_t>(path)].output_l;
        const std::string index_text = std::to_string(order);
        const std::string rh = "r1_hoist_rh_" + index_text;
        const std::string accumulator = "r1_hoist_s_" + index_text;
        lines.push_back(
            "                    " + group_guard(style, group) + " {");
        lines.push_back(
            "                    const Scalar " + rh + " = radial_value["
            + std::to_string(path) + "] * source_" + std::to_string(lm2)
            + ";");
        lines.push_back(
            "                    Scalar " + accumulator + " = Scalar(0);");
        for (const auto& [lm1, chain] : chains) {
            const std::string weight =
                "r1_hoist_w_" + index_text + "_" + std::to_string(lm1);
            std::vector<std::string> folded;
            for (const std::size_t term_index : chain)
                folded.push_back(
                    codegen::c_float(program.terms[term_index].coefficient)
                    + " * receiver_adj["
                    + std::to_string(program.terms[term_index].lme) + "]");
            lines.push_back(
                "                    const Scalar " + weight + " = "
                + join(folded, " + ") + ";");
            lines.push_back(
                "                    " + accumulator + " += " + weight
                + " * " + harmonic_index(ref, lm1) + ";");
            lines.push_back(
                "                    angular_" + std::to_string(lm1)
                + " += " + weight + " * " + rh + ";");
        }
        lines.push_back(
            "                    source_grad_" + std::to_string(lm2)
            + " += radial_value[" + std::to_string(path) + "] * "
            + accumulator + ";");
        lines.push_back(
            "                    r1_hoist_hs_" + std::to_string(path)
            + " += source_" + std::to_string(lm2) + " * " + accumulator
            + ";");
        lines.push_back("                    }");
        ++order;
    }
    return lines.empty() ? "                    (void)radial_force;"
                         : join(lines, "\n");
}

// foundation_pipeline_r1_codegen.py:478-491 (verbatim literal).
const char* kH1OffsetStaticSource = R"SRC(template<int Lm> __device__ __forceinline__ long long
pipeline_r1_h1_offset_static(
    const SymmetrixFoundationPipelineArgsV1 packet,
    const int row, const int channel)
{
    constexpr int l = Lm < 1 ? 0 : Lm < 4 ? 1 : Lm < 9 ? 2 : 3;
    constexpr int magnetic = Lm - l*l;
    return static_cast<long long>(packet.nodes) * l * l
            * pipeline_r1_channels
        + (static_cast<long long>(row) * (2 * l + 1) + magnetic)
            * pipeline_r1_channels + channel;
})SRC";

// foundation_pipeline_r1_codegen.py:494-519 (verbatim literal).
const char* kWarpForceSource = R"SRC(__device__ __forceinline__ void pipeline_r1_warp_force(
    float* dst, const Scalar a, const Scalar gx, const Scalar gy,
    const Scalar gz, const Scalar ux, const Scalar uy, const Scalar uz)
{
    const int lane = threadIdx.x & 31;
    const bool hi = lane & 16;
    const bool b8 = lane & 8;
    const float p = (hi ? gz : a) + __shfl_xor_sync(~0u, hi ? a : gz, 16);
    const float q = (hi ? gy : gx) + __shfl_xor_sync(~0u, hi ? gx : gy, 16);
    float c = (b8 ? q : p) + __shfl_xor_sync(~0u, b8 ? p : q, 8);
    c += __shfl_xor_sync(~0u, c, 4);
    c += __shfl_xor_sync(~0u, c, 2);
    c += __shfl_xor_sync(~0u, c, 1);
    const float A = __shfl_sync(~0u, c, 0);
    const float GX = __shfl_sync(~0u, c, 8);
    const float GZ = __shfl_sync(~0u, c, 16);
    const float GY = __shfl_sync(~0u, c, 24);
    const float ug = ux*GX + uy*GY + uz*GZ;
    if (lane < 3) {
        const float u = lane == 0 ? ux : lane == 1 ? uy : uz;
        const float g = lane == 0 ? GX : lane == 1 ? GY : GZ;
        atomicAdd(dst + lane, -(A*u + g - u*ug));
    }
})SRC";

// foundation_pipeline_r1_codegen.py:522-535.
long long v03_blocks_per_sm(
    const std::string& stage, long long edge_tile, long long channels)
{
    const long long record_bytes =
        stage == "forward" ? kV03RecordBytesForward : kV03RecordBytesReverse;
    const long long requested = stage == "forward"
        ? kV03RequestedBlocksForward
        : kV03RequestedBlocksReverse;
    const long long resident_shared =
        kSm120SharedPerMultiprocessor / (edge_tile * record_bytes);
    const long long resident_threads =
        kSm120ThreadsPerMultiprocessor / channels;
    return std::max(
        static_cast<long long>(1),
        std::min(
            std::min(requested, resident_shared), resident_threads));
}

// foundation_pipeline_r1_codegen.py:538-615 (_v03_staged_records_source).
std::string v03_staged_records_source(bool include_grad)
{
    static const char* kSource = R"SRC(// Aligned AoS staged records: one record per staged edge, written by one
// thread and then read slot-wise by every channel of the receiver block.
struct __align__(16) PipelineR1StagedV3 {
    float S[pipeline_r1_edge_harmonics];
    float x, y, z, rinv, t;
    int row, pair, interval, edge;
};

// Forward record plus the padded 36-entry folded D-table; entry 35 is zero
// padding so the stager can write nine 128-bit stores.
struct __align__(16) PipelineR1StagedDV3 : PipelineR1StagedV3 {
    float D[pipeline_r1_grad_terms_padded];
};

__device__ __forceinline__ void pipeline_r1_stage_edge(
    const SymmetrixFoundationPipelineArgsV1 packet, const int edge,
    PipelineR1StagedV3& q)
{
    // The stream's per-edge views start at the packet's slab edge origin
    // (the tile's first edge under the tiled walk; zero under a declared
    // window), so the global compact edge is addressed slab-locally.
    const long long local = static_cast<long long>(edge) - packet.slab_edge_begin;
    const long long offset = static_cast<long long>(4) * local;
    const float ux = packet.geometry[offset];
    const float uy = packet.geometry[offset + 1];
    const float uz = packet.geometry[offset + 2];
    const float r = packet.geometry[offset + 3];
    float s[pipeline_r1_edge_harmonics];
    pipeline_r1_solid_harmonics(uz, ux, uy, s);
    // Alchemical edge weight (a null field binds unity); phi1, the directed
    // forces and the H1 adjoint atomics are all linear in the harmonics.
    const float edge_weight = packet.edge_weights != nullptr
        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
#pragma unroll
    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
        s[lm] = edge_weight * s[lm];
#pragma unroll
    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
        q.S[lm] = pipeline_r1_sn_norm_c[lm] * s[lm];
    q.x = ux;
    q.y = uy;
    q.z = uz;
    q.rinv = 1.0f/r;
    q.t = packet.r1_spline_coordinates[local];
    q.row = packet.source_rows[local];
    q.pair = packet.pair_types[local];
    q.interval = packet.r1_spline_intervals[local];
    q.edge = static_cast<int>(local);
})SRC";
    if (!include_grad)
        return kSource;
    static const char* kGrad = R"SRC(

// Reverse staging: the same record plus the folded D-table, both derived from
// one solid-harmonic evaluation.
__device__ __forceinline__ void pipeline_r1_stage_edge_grad(
    const SymmetrixFoundationPipelineArgsV1 packet, const int edge,
    PipelineR1StagedDV3& q)
{
    // The stream's per-edge views start at the packet's slab edge origin
    // (the tile's first edge under the tiled walk; zero under a declared
    // window), so the global compact edge is addressed slab-locally.
    const long long local = static_cast<long long>(edge) - packet.slab_edge_begin;
    const long long offset = static_cast<long long>(4) * local;
    const float ux = packet.geometry[offset];
    const float uy = packet.geometry[offset + 1];
    const float uz = packet.geometry[offset + 2];
    const float r = packet.geometry[offset + 3];
    const float rinv = 1.0f/r;
    const float edge_weight = packet.edge_weights != nullptr
        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
    pipeline_r1_stage_grad_terms(ux, uy, uz, rinv, q.S, q.D, edge_weight);
    q.x = ux;
    q.y = uy;
    q.z = uz;
    q.rinv = rinv;
    q.t = packet.r1_spline_coordinates[local];
    q.row = packet.source_rows[local];
    q.pair = packet.pair_types[local];
    q.interval = packet.r1_spline_intervals[local];
    q.edge = static_cast<int>(local);
})SRC";
    return std::string(kSource) + kGrad;
}

// foundation_pipeline_r1_codegen.py:618-629 (_dtable_stage_lines).  The
// folded lines truncate to the declared shells: sub-16 slots fold only
// the raw-gradient terms whose lm is inside the slot (every term reads
// s[mp] with mp < lm), so no staging read touches an undeclared shell.
std::string dtable_stage_lines(int max_lm)
{
    std::vector<std::string> lines;
    for (std::size_t index = 0; index < kGradTerms.size(); ++index) {
        const GradTerm& term = kGradTerms[index];
        if (term.lm >= max_lm)
            continue;
        const double folded = static_cast<double>(term.coefficient)
            * kShNorm[static_cast<std::size_t>(term.lm)]
            * kMaceHarmonicNormalization;
        lines.push_back(
            "        d[" + std::to_string(index) + "] = " + g17f(folded)
            + " * rinv * s[" + std::to_string(term.mp) + "];");
    }
    return join(lines, "\n");
}

// The fused harmonics + folded D-table stager shared by the V3 and the
// deferred flat-plane emitters.  `wrapped` reproduces the deferred
// emitter's harmonics line wrap so the historical 16-edge bytes stay
// identical in both; `padded_harmonics_slot` marks the emitters that
// define pipeline_r1_harmonics_slot_stride and therefore zero-fill the
// padded slot tail for sub-16 shapes.  Sub-16 D-tables zero-initialize
// the local table (the padding lanes store defined zeros) and fold only
// the declared shells, keeping the same numeric term order and the same
// nine 128-bit stores.
std::string stage_grad_terms_source(
    int edge_harmonics, bool wrapped, bool padded_harmonics_slot)
{
    std::string lines =
        "__device__ __forceinline__ void pipeline_r1_stage_grad_terms(\n"
        "    const float ux, const float uy, const float uz,\n"
        "    const float rinv, float* harmonics_slot, float* grad_terms,\n"
        "    const float edge_weight)\n"
        "{\n"
        "    float s[pipeline_r1_edge_harmonics];\n"
        "    pipeline_r1_solid_harmonics(uz, ux, uy, s);\n"
        "    #pragma unroll\n"
        "    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)\n"
        "        s[lm] = edge_weight * s[lm];\n"
        "#pragma unroll\n"
        "    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)\n";
    lines += wrapped
        ? "        harmonics_slot[lm] =\n"
          "            pipeline_r1_sn_norm_c[lm] * s[lm];\n"
        : "        harmonics_slot[lm] = pipeline_r1_sn_norm_c[lm] * s[lm];\n";
    if (edge_harmonics != 16 && padded_harmonics_slot)
        lines +=
            "    for (int lm = pipeline_r1_edge_harmonics;\n"
            "        lm < pipeline_r1_harmonics_slot_stride; ++lm)\n"
            "        harmonics_slot[lm] = 0.0f;\n";
    if (edge_harmonics == 16) {
        lines +=
            "    float d[pipeline_r1_grad_terms_padded];\n"
            + dtable_stage_lines(16)
            + "\n    d[35] = 0.0f;\n";
    } else {
        lines +=
            "    float d[pipeline_r1_grad_terms_padded] = {};\n"
            + dtable_stage_lines(edge_harmonics) + "\n";
    }
    lines +=
        "#pragma unroll\n"
        "    for (int q = 0; q < pipeline_r1_grad_terms_padded / 4; ++q)\n"
        "        *reinterpret_cast<float4*>(grad_terms + 4 * q)\n"
        "            = make_float4(d[4 * q], d[4 * q + 1], d[4 * q + 2],\n"
        "                d[4 * q + 3]);\n"
        "}\n\n";
    return lines;
}


// foundation_pipeline_r1_codegen.py:632-729 (_v03_shape_helpers_source).
std::string v03_shape_helpers_source(
    const std::array<long long, 4>& phi_paths_by_l,
    const std::array<long long, 4>& phi_offsets_by_l, long long spline_intervals,
    int edge_harmonics)
{
    std::string phi_paths;
    std::string phi_offsets;
    for (std::size_t index = 0; index < 4; ++index) {
        if (index != 0) {
            phi_paths += ", ";
            phi_offsets += ", ";
        }
        phi_paths += std::to_string(phi_paths_by_l[index]);
        phi_offsets += std::to_string(phi_offsets_by_l[index]);
    }
    return std::string(
               "// Padded D-table extent: 35 folded terms plus one zero"
               " entry so the\n"
               "// stager writes whole 128-bit groups.\n"
               "constexpr int pipeline_r1_grad_terms_padded = 36;\n\n")
        + kH1OffsetStaticSource
        + "\n\n"
          "// Shape constants baked from the model contract (upstream's\n"
          "// constexpr Shape specialization): the phi path counts and\n"
          "// cumulative lme offsets are render-time constants, so the\n"
          "// receiver-adjoint and phi1 accesses skip the runtime"
          " offset-array\n"
          "// pointer chases and the spline interval count folds into the\n"
          "// cubic base arithmetic.\n"
          "constexpr int pipeline_r1_phi_paths[4] = {"
        + phi_paths
        + "};\n"
          "constexpr int pipeline_r1_phi_offsets[4] = {"
        + phi_offsets
        + "};\n"
          "constexpr int pipeline_r1_spline_intervals = "
        + std::to_string(spline_intervals)
        + ";\n\n"
          "// Folded phi-offset helper: identical values to"
          " pipeline_r1_phi_offset\n"
          "// with the shell multipliers baked from the model.\n"
          "template<int L> __device__ __forceinline__ long long"
          " pipeline_r1_phi_offset_static(\n"
          "    const SymmetrixFoundationPipelineArgsV1 packet,\n"
          "    const long long receiver, const int magnetic,\n"
          "    const int path, const int channel)\n"
          "{\n"
          "    return static_cast<long long>(packet.nodes)\n"
          "            * pipeline_r1_phi_offsets[L] * pipeline_r1_channels\n"
          "        + ((receiver * (2 * L + 1) + magnetic)\n"
          "               * pipeline_r1_phi_paths[L] + path)\n"
          "            * pipeline_r1_channels + channel;\n"
          "}\n\n"
          "// Cubic evaluation with the baked spline interval count:"
          " identical\n"
          "// arithmetic to pipeline_r1_cubic with the count immediate.\n"
          "__device__ __forceinline__ void pipeline_r1_cubic_static(\n"
          "    const SymmetrixFoundationPipelineArgsV1 packet,\n"
          "    const int pair, const int interval, const float x,\n"
          "    const int path, const int channel,\n"
          "    float& value, float& derivative)\n"
          "{\n"
          "#if defined(SYMMETRIX_R1_PACKED_BP8)\n"
          "    if constexpr (sizeof(value) == 4) {\n"
          "        constexpr unsigned long long kScaleBytes =\n"
          "            static_cast<unsigned long long>(((pipeline_r1_path_count * 16 + 63) / 64) * 64);\n"
          "        constexpr unsigned long long kBlockBytes =\n"
          "            kScaleBytes + static_cast<unsigned long long>(pipeline_r1_path_count)\n"
          "                * static_cast<unsigned long long>(pipeline_r1_channels) * 8ULL;\n"
          "        const int u_pair = __builtin_amdgcn_readfirstlane(pair);\n"
          "        const int u_int = __builtin_amdgcn_readfirstlane(interval);\n"
          "        const unsigned long long addr =\n"
          "            reinterpret_cast<unsigned long long>(packet.r1_coefficients)\n"
          "            + static_cast<unsigned long long>(static_cast<long long>(u_pair)\n"
          "                * pipeline_r1_spline_intervals + u_int) * kBlockBytes;\n"
          "        typedef const __attribute__((address_space(4))) float* r1_const_f32_ptr_t;\n"
          "        const r1_const_f32_ptr_t sp = reinterpret_cast<r1_const_f32_ptr_t>(addr) + path * 4;\n"
          "        const float s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];\n"
          "        const uint2 q = reinterpret_cast<const uint2*>(addr + kScaleBytes)\n"
          "            [path * pipeline_r1_channels + channel];\n"
          "        const float c0 = static_cast<float>(static_cast<int>(q.x) >> 11) * s0;\n"
          "        const float c2 = static_cast<float>(static_cast<int>(__builtin_amdgcn_alignbit(q.x, q.y, 11u)) >> 19) * s2;\n"
          "        const float c1 = static_cast<float>(static_cast<int>(q.y << 2u) >> 11) * s1;\n"
          "        const float c3 = static_cast<float>(static_cast<int>(q.y << 23u) >> 23) * s3;\n"
          "        const float b2 = fmaf(c3, x, c2);\n"
          "        const float b1 = fmaf(b2, x, c1);\n"
          "        value = fmaf(b1, x, c0);\n"
          "        derivative = fmaf(fmaf(c3, x, b2), x, b1);\n"
          "        return;\n"
          "    }\n"
          "#endif\n"
          "    const long long functions = static_cast<long long>(\n"
          "        pipeline_r1_path_count * pipeline_r1_channels);\n"
          "    const long long function = static_cast<long long>(path)\n"
          "        * pipeline_r1_channels + channel;\n"
          "    const long long base = ((static_cast<long long>(pair)\n"
          "        * pipeline_r1_spline_intervals + interval) * functions"
          " + function) * 4;\n"
          "    const float* coefficients = packet.r1_coefficients + base;\n"
          "#if defined(__CUDACC__) || defined(__HIPCC__)\n"
          "    const float4 c = *reinterpret_cast<const float4*>(coefficients);\n"
          "    const float c0 = c.x;\n"
          "    const float c1 = c.y;\n"
          "    const float c2 = c.z;\n"
          "    const float c3 = c.w;\n"
          "#else\n"
          "    const float c0 = coefficients[0];\n"
          "    const float c1 = coefficients[1];\n"
          "    const float c2 = coefficients[2];\n"
          "    const float c3 = coefficients[3];\n"
          "#endif\n"
          "@@R1_CUBIC@@\n"
          "}\n\n"
          "// Stage the normalized harmonics and the folded D-table from"
          " one\n"
          "// solid-harmonic evaluation (the upstream stage()/stage_grad()\n"
          "// split), with the table written as nine 128-bit stores.\n"
        + stage_grad_terms_source(edge_harmonics, false, false)
        + "// Packed butterfly force reduction: one shuffle reduction"
          " carries the\n"
          "// radial weight and the three angular-gradient partials,"
          " projects the\n"
          "// gradient tangentially once, and one lane triple issues the"
          " coalesced\n"
          "// atomic per warp.\n"
        + kWarpForceSource;
}

// foundation_pipeline_r1_codegen.py:732-742 (_angular_force_v4).
std::string angular_force_v4(const R1Program& program, int plane)
{
    static const char* prefixes[3] = {"gx", "gy", "gz"};
    static const char* components[3] = {
        "local_force_x", "local_force_y", "local_force_z"};
    const std::string prefix = prefixes[plane];
    const std::string component = components[plane];
    std::set<int> lm1_values;
    for (const auto& term : program.terms)
        lm1_values.insert(term.lm1);
    std::vector<std::string> lines;
    for (int lm1 : lm1_values) {
        const int group = lm1 / 4;
        const char comp = "xyzw"[lm1 % 4];
        lines.push_back(
            "                " + component + " += angular_"
            + std::to_string(lm1) + " * r1_" + prefix
            + std::to_string(group) + "." + comp + ";");
    }
    return join(lines, "\n");
}

// The shared sn_norm / sn_norm_c literal tables
// (foundation_pipeline_r1_codegen.py:1082-1085, 1729-1733, and the host
// renderers): ", ".join(f"{value:.17g}f").
std::string sn_norm_table()
{
    std::vector<std::string> entries;
    for (double value : kShNorm)
        entries.push_back(g17f(value));
    return join(entries, ", ");
}

std::string sn_norm_c_table()
{
    std::vector<std::string> entries;
    for (double value : kShNorm)
        entries.push_back(g17f(value * kMaceHarmonicNormalization));
    return join(entries, ", ");
}

// The staged solid harmonics truncate to the declared edge harmonic count:
// every caller-side s[] array is pipeline_r1_edge_harmonics-sized, so
// shells above the declared l_max must not be written. For the full 16 the
// emitted lines are the canonical table verbatim.
std::string solid_staging_lines(int harmonics, int first_lm)
{
    static const char* kLines[16] = {
        "    s[0] = 1.0f;",       "    s[1] = y;",
        "    s[2] = z;",          "    s[3] = x;",
        "    s[4] = x*y;",        "    s[5] = y*z;",
        "    s[6] = 3.0f*zz - r2;", "    s[7] = x*z;",
        "    s[8] = xx - yy;",    "    s[9] = y*(3.0f*xx - yy);",
        "    s[10] = x*y*z;",     "    s[11] = y*f5;",
        "    s[12] = z*(5.0f*zz - 3.0f*r2);", "    s[13] = x*f5;",
        "    s[14] = z*(xx - yy);", "    s[15] = x*(xx - 3.0f*yy);",
    };
    std::vector<std::string> lines;
    for (int lm = first_lm; lm < harmonics && lm < 16; ++lm)
        lines.push_back(kLines[lm]);
    return join(lines, "\n");
}

// foundation_pipeline_r1_codegen.py:745-851 (_r1_namespace_head).
std::string r1_namespace_head(
    long long path_count, long long output_count, long long edge_tile,
    const std::string& gradient_term_count_line,
    const std::string& sn_norm, const std::string& sn_norm_c,
    const std::string& gradient_terms, const std::string& gradient_helpers,
    long long channels, int edge_harmonics, int source_harmonics,
    bool round_squares = false)
{
    // NVRTC can contract a square into the r2 sum in just one schedule.
    // Round before summing so changing ownership preserves phi1 bitwise.
    const std::string squares = round_squares
        ? "    const float xx = __fmul_rn(x, x);\n"
          "    const float yy = __fmul_rn(y, y);\n"
          "    const float zz = __fmul_rn(z, z);\n"
        : "    const float xx = x*x;\n"
          "    const float yy = y*y;\n"
          "    const float zz = z*z;\n";
    // The staged solid harmonics truncate to the declared edge harmonic
    // count: the caller-side s[] arrays are pipeline_r1_edge_harmonics-sized
    // and shells above the declared l_max must not be written. For 16
    // harmonics the emitted lines are the canonical table verbatim, so the
    // historical source bytes stay identical.
    const std::string solid_lines = solid_staging_lines(edge_harmonics, 0);
    // Shape assertions ride along only for shapes that deviate from the
    // historical 16-edge/4-source default so that emission stays
    // byte-identical to the recorded oracle.
    const std::string shape_asserts =
        edge_harmonics != 16 || source_harmonics != 4
        ? "static_assert(pipeline_r1_edge_harmonics >= 1);\n"
          "static_assert(pipeline_r1_edge_harmonics <= 16);\n"
          "static_assert(pipeline_r1_source_harmonics >= 1);\n"
          "static_assert(pipeline_r1_source_harmonics <= 16);\n"
        : "";
    return "namespace {\n"
           "\n"
           "using Scalar = float;\n"
           "\n"
           "constexpr int pipeline_r1_channels = "
        + std::to_string(channels)
        + ";\n"
          "constexpr int pipeline_r1_edge_harmonics = "
        + std::to_string(edge_harmonics)
        + ";\n"
          "constexpr int pipeline_r1_source_harmonics = "
        + std::to_string(source_harmonics)
        + ";\n"
          "constexpr int pipeline_r1_path_count = "
        + std::to_string(path_count)
        + ";\n"
          "constexpr int pipeline_r1_output_components = "
        + std::to_string(output_count)
        + ";\n"
          "constexpr int pipeline_r1_edge_tile = "
        + std::to_string(edge_tile) + ";" + gradient_term_count_line
        + "\n"
        + shape_asserts
        + "\n"
          "// Sphericart-orthonormal constants and the MACE normalization\n"
          "// 2*sqrt(pi) folded once (sn_norm_c = sh_norm *"
          " mace_normalization).\n"
          "__device__ __constant__ const float pipeline_r1_sh_norm[16] = {\n"
          "    "
        + sn_norm
        + "\n"
          "};\n"
          "__device__ __constant__ const float pipeline_r1_sn_norm_c[16] = {\n"
          "    "
        + sn_norm_c
        + "\n"
          "};\n"
          "__device__ __constant__ const float"
          " pipeline_r1_mace_normalization =\n    "
        + g17f(kMaceHarmonicNormalization)
        + ";\n"
          "\n"
          "// Raw solid harmonics at a shuffled (x, y, z) = (uz, ux, uy)"
          " direction; the\n"
          "// staged values stay normalization-free so the same staging"
          " serves the\n"
          "// forward values and the per-lm tangential gradients.\n"
          "__device__ __forceinline__ void pipeline_r1_solid_harmonics(\n"
          "    const float x, const float y, const float z, float* s)\n"
          "{\n"
        + squares +
          "    const float r2 = xx + yy + zz;\n"
          "    const float f5 = 5.0f*zz - r2;\n"
        + solid_lines + "\n"
          "}\n"
          "\n"
          "// Straight-line per-lm raw-solid-harmonic derivatives in"
          " shuffled axes:\n"
          "// tdx/y/z[lm] = d solid_lm / d x_shuf_(x/y/z), from the same"
          " 35-term\n"
          "// polynomial-gradient table the precontracted R0 tensor uses.\n"
          "__device__ __forceinline__ void pipeline_r1_solid_gradients(\n"
          "    const float* s, float* tdx, float* tdy, float* tdz)\n"
          "{\n"
        + gradient_terms
        + "\n"
          "}\n"
          "\n"
          "// Physical-order tangential gradient of the normalized"
          " harmonics for one\n"
          "// edge: gradients[c*16+lm] = (2*sqrt(pi)/r) * sh_norm(lm) *\n"
          "// (d solid_lm/d x_shuf_axis(c) - axis_projection), matching the"
          " retired\n"
          "// staged per-edge gradient layout [component][lm] exactly.\n"
          "__device__ __forceinline__ void pipeline_r1_staged_gradients(\n"
          "    const float ux, const float uy, const float uz, const float"
          " rinv,\n"
          "    const float edge_weight, float* gradients)\n"
          "{\n"
          // The gradient table reads all 16 s[] lanes; the truncated solid
          // staging writes only the declared shells, so shapes below the
          // historical bound zero-fill (byte-identical emission at 16,
          // matching the host templates since 95c40abd).
        + (edge_harmonics < 16 ? "    float s[16] = {};\n"
                              : "    float s[16];\n")
        + "    pipeline_r1_solid_harmonics(uz, ux, uy, s);\n"
        + "    #pragma unroll\n"
          "    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)\n"
          "        s[lm] = edge_weight * s[lm];\n"
          "    float tdx[16] = {};\n"
          "    float tdy[16] = {};\n"
          "    float tdz[16] = {};\n"
          "    pipeline_r1_solid_gradients(s, tdx, tdy, tdz);\n"
          "    const float scale = pipeline_r1_mace_normalization * rinv;\n"
          "#pragma unroll\n"
          "    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm) {\n"
          "        const float radial_sum =\n"
          "            tdx[lm]*uz + tdy[lm]*ux + tdz[lm]*uy;\n"
          "        gradients[0 * pipeline_r1_edge_harmonics + lm] = scale\n"
          "            * pipeline_r1_sh_norm[lm] * (tdy[lm] -"
          " ux*radial_sum);\n"
          "        gradients[1 * pipeline_r1_edge_harmonics + lm] = scale\n"
          "            * pipeline_r1_sh_norm[lm] * (tdz[lm] -"
          " uy*radial_sum);\n"
          "        gradients[2 * pipeline_r1_edge_harmonics + lm] = scale\n"
          "            * pipeline_r1_sh_norm[lm] * (tdx[lm] -"
          " uz*radial_sum);\n"
          "    }\n"
          "}\n"
        + gradient_helpers;
}

// ---------------------------------------------------------------------------
// V3 emission (foundation_pipeline_r1_codegen.py:854-1135)
// ---------------------------------------------------------------------------

std::string render_r1_v03_source(const nlohmann::json& model)
{
    const long long spline_points = r1_spline_points(model);
    const R1Program program = static_program(model);
    // The V3 AoS record layout generalizes over the declared harmonic
    // count: q.S truncates to the live shells, the 36-entry folded
    // D-table is shape-independent, and no float4 access touches a
    // record slot beyond the declared entries.
    const long long path_count =
        static_cast<long long>(program.paths.size());
    const long long output_count =
        static_cast<long long>(program.outputs.size());
    const std::vector<int>& used_source = program.used_source;
    const std::vector<int>& used_paths = program.used_paths;
    const long long edge_tile = 128;
    const long long forward_blocks =
        v03_blocks_per_sm("forward", edge_tile, program.channels);
    const long long reverse_blocks =
        v03_blocks_per_sm("reverse", edge_tile, program.channels);

    std::array<long long, 4> phi_paths_by_l = {0, 0, 0, 0};
    for (int l = 0; l < 4; ++l) {
        long long count = 0;
        for (const auto& component : program.outputs)
            if (component.l == l && !component.m)
                ++count;
        phi_paths_by_l[static_cast<std::size_t>(l)] = count;
    }
    std::array<long long, 4> phi_offsets_by_l = {0, 0, 0, 0};
    for (int l = 1; l < 4; ++l)
        phi_offsets_by_l[static_cast<std::size_t>(l)] =
            phi_offsets_by_l[static_cast<std::size_t>(l - 1)]
            + (2 * (l - 1) + 1)
                * phi_paths_by_l[static_cast<std::size_t>(l - 1)];
    std::set<int> harmonic_lm1_set;
    for (const auto& term : program.terms)
        harmonic_lm1_set.insert(term.lm1);
    const std::vector<int> harmonic_lm1(
        harmonic_lm1_set.begin(), harmonic_lm1_set.end());
    const auto source_offset = [](int lm2) {
        return "pipeline_r1_h1_offset_static<" + std::to_string(lm2)
            + ">(packet, source_row, channel)";
    };

    // Helper block: render-time shape constants, static source/phi offsets,
    // the fused harmonic + D-table stager, the packed butterfly reduction,
    // and the AoS records with their one-edge-per-thread stagers.
    const std::string gradient_helpers =
        v03_shape_helpers_source(
            phi_paths_by_l, phi_offsets_by_l, spline_points - 1,
            program.edge_harmonics)
        + "\n\n" + v03_staged_records_source(true) + "\n";

    const std::string forward_values =
        "    Scalar values[" + std::to_string(output_count) + "] = {};";
    const std::string forward_code =
        forward_terms(program, HarmonicRef::RecordS, GroupGuard::Runtime);
    std::vector<std::string> slot_sources;
    for (int lm2 : used_source)
        slot_sources.push_back(
            "            const Scalar source_" + std::to_string(lm2)
            + " = h1[" + source_offset(lm2) + "];");
    std::vector<std::string> slot_cubics;
    for (int path : used_paths)
        slot_cubics.push_back(
            "            pipeline_r1_cubic_static(packet, q.pair,"
            " q.interval, q.t, " + std::to_string(path)
            + ", channel, radial_value[" + std::to_string(path)
            + "], radial_derivative[" + std::to_string(path) + "]);");
    const std::string forward_slot_body =
        join(slot_sources, "\n")
        + "\n"
          "            Scalar radial_value[pipeline_r1_path_count];\n"
          "            Scalar radial_derivative[pipeline_r1_path_count];\n"
        + join(slot_cubics, "\n") + "\n" + forward_code;
    std::vector<std::string> output_write_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        output_write_lines.push_back(
            "    " + group_guard(GroupGuard::Runtime, component.l)
            + " packet.phi1[pipeline_r1_phi_offset_static<"
            + std::to_string(component.l) + ">(packet, receiver, "
            + std::to_string(component.m) + ", "
            + std::to_string(component.local_path) + ", channel)] = values["
            + std::to_string(lme) + "];");
    }
    const std::string output_writes = join(output_write_lines, "\n");

    const std::string forward_group =
        "template<bool AllGroups> __device__ __forceinline__\n"
        "void pipeline_r1_forward_group(\n"
        "    SymmetrixFoundationPipelineArgsV1 packet,"
        " PipelineR1StagedV3* staged)\n"
        "{\n"
        "    const long long receiver = packet.row_begin\n"
        "        + static_cast<long long>(blockIdx.x);\n"
        "    const int channel = static_cast<int>(threadIdx.x);\n"
        "    if (receiver >= packet.row_begin + packet.row_count\n"
        "        || channel >= pipeline_r1_channels)\n"
        "        return;\n"
        "    const int pipeline_r1_group = static_cast<int>(blockIdx.y);\n"
        "    const float* h1 = packet.h1;\n"
        + forward_values
        + "\n"
          "    const int first = packet.receiver_offsets[receiver];\n"
          "    const int last = packet.receiver_offsets[receiver + 1];\n"
          "    for (int tile_begin = first; tile_begin < last;\n"
          "         tile_begin += pipeline_r1_edge_tile) {\n"
          "        const int tile_count = min(pipeline_r1_edge_tile,"
          " last - tile_begin);\n"
          "        if (threadIdx.x < tile_count)\n"
          "            pipeline_r1_stage_edge(packet,\n"
          "                tile_begin + static_cast<int>(threadIdx.x),\n"
          "                staged[threadIdx.x]);\n"
          "        __syncthreads();\n"
          "        for (int slot = 0; slot < tile_count; ++slot) {\n"
          "            const PipelineR1StagedV3& q = staged[slot];\n"
          "            const int source_row = q.row;\n"
        + forward_slot_body
        + "\n"
          "        }\n"
          "        __syncthreads();\n"
          "    }\n"
        + output_writes
        + "\n"
          "}\n";

    std::vector<std::string> adjoint_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        adjoint_lines.push_back(
            "        " + group_guard(GroupGuard::Runtime, component.l)
            + " receiver_adj[" + std::to_string(lme)
            + "] = packet.phi1_adj[pipeline_r1_phi_offset_static<"
            + std::to_string(component.l) + ">(packet, receiver, "
            + std::to_string(component.m) + ", "
            + std::to_string(component.local_path) + ", channel)];");
    }
    const std::string receiver_adjoint_loads = join(adjoint_lines, "\n");
    std::vector<std::string> angular_declaration_lines;
    for (int lm1 : harmonic_lm1)
        angular_declaration_lines.push_back(
            "            Scalar angular_" + std::to_string(lm1)
            + " = Scalar(0);");
    const std::string angular_declarations =
        join(angular_declaration_lines, "\n");
    std::vector<std::string> hoist_declaration_lines;
    for (int path : used_paths)
        hoist_declaration_lines.push_back(
            "            Scalar r1_hoist_hs_" + std::to_string(path)
            + " = Scalar(0);");
    std::vector<std::string> hoist_finish_lines;
    for (int path : used_paths)
        hoist_finish_lines.push_back(
            "            radial_force += radial_derivative["
            + std::to_string(path) + "] * r1_hoist_hs_"
            + std::to_string(path) + ";");
    const std::string reverse_accumulators =
        "            Scalar radial_force = Scalar(0);\n"
        + angular_declarations + "\n" + join(hoist_declaration_lines, "\n")
        + "\n"
        + reverse_terms_hoisted(
            program, HarmonicRef::RecordS, GroupGuard::Runtime) + "\n"
        + join(hoist_finish_lines, "\n");
    std::vector<std::string> source_grad_declaration_lines;
    for (int lm2 : used_source)
        source_grad_declaration_lines.push_back(
            "            Scalar source_grad_" + std::to_string(lm2)
            + " = Scalar(0);");
    const std::string source_grad_declarations =
        join(source_grad_declaration_lines, "\n");
    std::vector<std::string> source_grad_store_lines;
    // Unconditional coalesced atomicAdd per active lm2 (upstream
    // phi1_reverse's adjoint scatter): the h1_adj slab is zeroed before
    // the stage, so issuing the zero adds is bitwise indistinguishable
    // from skipping them and removes the divergent per-edge branch.
    for (int lm2 : used_source)
        source_grad_store_lines.push_back(
            "            atomicAdd(h1_adj + " + source_offset(lm2)
            + ", source_grad_" + std::to_string(lm2) + ");");
    const std::string source_grad_stores =
        join(source_grad_store_lines, "\n");
    // Deferred tangential projection: the 35 folded D-table entries
    // contract the per-lm adjoint products into three gradient partials,
    // then one packed butterfly projects and issues the force atomics.
    static const int deferred_component[3] = {2, 0, 1};
    static const char* axis_names[3] = {"x", "y", "z"};
    std::vector<std::string> dt_lines;
    for (std::size_t index = 0; index < kGradTerms.size(); ++index) {
        const GradTerm& term = kGradTerms[index];
        if (program.edge_harmonics != 16
            && harmonic_lm1_set.count(term.lm) == 0)
            // Shells above the declared slots never accumulate an
            // angular_ value; the historical 16-edge emission stays
            // verbatim.
            continue;
        dt_lines.push_back(
            std::string("            angular_grad_")
            + axis_names[deferred_component[term.axis]] + " += q.D["
            + std::to_string(index) + "] * angular_"
            + std::to_string(term.lm) + ";");
    }
    const std::string force_tail =
        "            Scalar angular_grad_x = Scalar(0);\n"
        "            Scalar angular_grad_y = Scalar(0);\n"
        "            Scalar angular_grad_z = Scalar(0);\n"
        + join(dt_lines, "\n")
        + "\n"
          "            pipeline_r1_warp_force(packet.directed_forces"
          " + 3 * edge,\n"
          "                radial_force, angular_grad_x, angular_grad_y,\n"
          "                angular_grad_z, q.x, q.y, q.z);";
    const std::string reverse_slot_body =
        join(slot_sources, "\n") + "\n" + source_grad_declarations + "\n"
        "            Scalar radial_value[pipeline_r1_path_count];\n"
        "            Scalar radial_derivative[pipeline_r1_path_count];\n"
        + join(slot_cubics, "\n") + "\n" + reverse_accumulators + "\n"
        + source_grad_stores + "\n" + force_tail;
    const std::string reverse_group =
        "template<bool AllGroups> __device__ __forceinline__\n"
        "void pipeline_r1_reverse_group(\n"
        "    SymmetrixFoundationPipelineArgsV1 packet,"
        " PipelineR1StagedDV3* staged)\n"
        "{\n"
        "    const long long receiver = packet.row_begin\n"
        "        + static_cast<long long>(blockIdx.x);\n"
        "    const int channel = static_cast<int>(threadIdx.x);\n"
        "    if (receiver >= packet.row_begin + packet.row_count\n"
        "        || channel >= pipeline_r1_channels)\n"
        "    return;\n"
        "    const int pipeline_r1_group = static_cast<int>(blockIdx.y);\n"
        "    const float* h1 = packet.h1;\n"
        "    float* h1_adj = packet.h1_adj;\n"
        "    float receiver_adj[pipeline_r1_output_components];\n"
        + receiver_adjoint_loads
        + "\n"
          "    const int first = packet.receiver_offsets[receiver];\n"
          "    const int last = packet.receiver_offsets[receiver + 1];\n"
        "    const long long degree = static_cast<long long>(last)"
        " - first;\n"
        "    const int slice_begin = static_cast<int>(\n"
        "        static_cast<long long>(first)\n"
        "        + degree * blockIdx.z / gridDim.z);\n"
        "    const int slice_end = static_cast<int>(\n"
        "        static_cast<long long>(first)\n"
        "        + degree * (blockIdx.z + 1) / gridDim.z);\n"
        "    for (int tile_begin = slice_begin; tile_begin < slice_end;\n"
        "     tile_begin += pipeline_r1_edge_tile) {\n"
        "    const int tile_count = min(\n"
        "        pipeline_r1_edge_tile, slice_end - tile_begin);\n"
        "    if (threadIdx.x < tile_count)\n"
        "        pipeline_r1_stage_edge_grad(packet,\n"
        "            tile_begin + static_cast<int>(threadIdx.x),\n"
          "            staged[threadIdx.x]);\n"
          "    __syncthreads();\n"
          "    for (int slot = 0; slot < tile_count; ++slot) {\n"
          "        const PipelineR1StagedDV3& q = staged[slot];\n"
          "        const int edge = q.edge;\n"
          "        const int source_row = q.row;\n"
        + reverse_slot_body
        + "\n"
          "    }\n"
          "    __syncthreads();\n"
          "    }\n"
          "}\n";

    const std::string namespace_text = r1_namespace_head(
        path_count, output_count, edge_tile, "", sn_norm_table(),
        sn_norm_c_table(), render_gradient_terms(), gradient_helpers,
        program.channels, program.edge_harmonics, program.source_harmonics);
    const std::string namespace_close = "} // namespace\n\n";
    // Emission order matches the flat-plane layout the stage slicer
    // expects: forward group, reverse group, forward entry point, reverse
    // entry point.
    const std::string forward_entry =
        "extern \"C\" __global__ __launch_bounds__("
        + channel_launch_bound(program.channels) + ", "
        + std::to_string(forward_blocks)
        + ")\n"
          "void symmetrix_foundation_r1_forward("
          "SymmetrixFoundationPipelineArgsV1 packet)\n"
          "{\n"
          "    __shared__ PipelineR1StagedV3 staged[pipeline_r1_edge_tile];\n"
          "    if (gridDim.y == 1) {\n"
          "        pipeline_r1_forward_group<true>(packet, staged);\n"
          "        return;\n"
          "    }\n"
          "    pipeline_r1_forward_group<false>(packet, staged);\n"
          "}\n";
    const std::string reverse_entry =
        "extern \"C\" __global__ __launch_bounds__("
        + channel_launch_bound(program.channels) + ", "
        + std::to_string(reverse_blocks)
        + ")\n"
          "void symmetrix_foundation_r1_reverse("
          "SymmetrixFoundationPipelineArgsV1 packet)\n"
          "{\n"
          "    __shared__ PipelineR1StagedDV3 staged[pipeline_r1_edge_tile];\n"
          "    if (gridDim.y == 1) {\n"
          "        pipeline_r1_reverse_group<true>(packet, staged);\n"
          "        return;\n"
          "    }\n"
          "    pipeline_r1_reverse_group<false>(packet, staged);\n"
          "}\n";
    return namespace_text + namespace_close + forward_group + reverse_group
        + forward_entry + reverse_entry;
}


// The flat-plane template (foundation_pipeline_r1_codegen.py:1735-1980)
// with one marker per f-string interpolation. Braces are literal (the
// Python source doubles them), so a plain raw string mirrors the bytes.
const char* kFlatPlaneTemplate = R"TEMPLATE(@@HEAD@@
__device__ __forceinline__ void pipeline_r1_stage_common(
    const SymmetrixFoundationPipelineArgsV1 packet, const int edge,
    int* source_row_slot, int* pair_slot, int* interval_slot, float* x_slot,
    float* harmonics_slot)
{
    // The stream's per-edge views start at the packet's slab edge origin
    // (the tile's first edge under the tiled walk; zero under a declared
    // window), so the global compact edge is addressed slab-locally.
    const long long local = static_cast<long long>(edge) - packet.slab_edge_begin;
    const long long offset = static_cast<long long>(4) * local;
    const float ux = packet.geometry[offset];
    const float uy = packet.geometry[offset + 1];
    const float uz = packet.geometry[offset + 2];
    float s[pipeline_r1_edge_harmonics];
    pipeline_r1_solid_harmonics(uz, ux, uy, s);
    // Alchemical edge weight (a null field binds unity); phi1, the directed
    // forces and the H1 adjoint atomics are all linear in the harmonics.
    const float edge_weight = packet.edge_weights != nullptr
        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
#pragma unroll
    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
        s[lm] = edge_weight * s[lm];
#pragma unroll
    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
        harmonics_slot[lm] =
            pipeline_r1_sn_norm_c[lm] * s[lm];
@@HARMONICS_PAD_ZERO@@    *source_row_slot = packet.source_rows[local];
    *pair_slot = packet.pair_types[local];
    *interval_slot = packet.r1_spline_intervals[local];
    *x_slot = packet.r1_spline_coordinates[local];
}

// Reverse staging adds the compact edge identity, the physical direction,
// and the in-kernel tangential gradients; no retained global harmonic or
// gradient plane is read.
__device__ __forceinline__ void pipeline_r1_stage_reverse(
    const SymmetrixFoundationPipelineArgsV1 packet, const int edge,
    int* edge_slot, int* source_row_slot, int* pair_slot, int* interval_slot,
    float* x_slot, float* ux_slot, float* uy_slot, float* uz_slot,
    float* harmonics_slot, float* @@REVERSE_STAGE_PARAM@@)
{
    // The stream's per-edge views are slab-local (see
    // pipeline_r1_stage_common); the record carries the slab-local edge and
    // the per-edge writes beside it stay inside the slab.
    const long long local = static_cast<long long>(edge) - packet.slab_edge_begin;
    const long long offset = static_cast<long long>(4) * local;
    const float ux = packet.geometry[offset];
    const float uy = packet.geometry[offset + 1];
    const float uz = packet.geometry[offset + 2];
    const float r = packet.geometry[offset + 3];
    *edge_slot = static_cast<int>(local);
    *ux_slot = ux;
    *uy_slot = uy;
    *uz_slot = uz;
@@STAGE_COMMON_CALL@@
@@REVERSE_STAGE_GRAD_CALL@@
}

__device__ __forceinline__ void pipeline_r1_cubic(
    const SymmetrixFoundationPipelineArgsV1 packet,
    const int pair, const int interval, const float x,
    const int path, const int channel,
    float& value, float& derivative)
{
#if defined(SYMMETRIX_R1_PACKED_BP8)
    if constexpr (sizeof(value) == 4) {
        constexpr unsigned long long kScaleBytes =
            static_cast<unsigned long long>(((pipeline_r1_path_count * 16 + 63) / 64) * 64);
        constexpr unsigned long long kBlockBytes =
            kScaleBytes + static_cast<unsigned long long>(pipeline_r1_path_count)
                * static_cast<unsigned long long>(pipeline_r1_channels) * 8ULL;
        const int u_pair = __builtin_amdgcn_readfirstlane(pair);
        const int u_int = __builtin_amdgcn_readfirstlane(interval);
        const unsigned long long addr =
            reinterpret_cast<unsigned long long>(packet.r1_coefficients)
            + static_cast<unsigned long long>(static_cast<long long>(u_pair)
                * packet.r1_intervals + u_int) * kBlockBytes;
        typedef const __attribute__((address_space(4))) float* r1_const_f32_ptr_t;
        const r1_const_f32_ptr_t sp = reinterpret_cast<r1_const_f32_ptr_t>(addr) + path * 4;
        const float s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
        const uint2 q = reinterpret_cast<const uint2*>(addr + kScaleBytes)
            [path * pipeline_r1_channels + channel];
        const float c0 = static_cast<float>(static_cast<int>(q.x) >> 11) * s0;
        const float c2 = static_cast<float>(static_cast<int>(__builtin_amdgcn_alignbit(q.x, q.y, 11u)) >> 19) * s2;
        const float c1 = static_cast<float>(static_cast<int>(q.y << 2u) >> 11) * s1;
        const float c3 = static_cast<float>(static_cast<int>(q.y << 23u) >> 23) * s3;
        const float b2 = fmaf(c3, x, c2);
        const float b1 = fmaf(b2, x, c1);
        value = fmaf(b1, x, c0);
        derivative = fmaf(fmaf(c3, x, b2), x, b1);
        return;
    }
#endif
    const long long functions = static_cast<long long>(
        pipeline_r1_path_count * pipeline_r1_channels);
    const long long function = static_cast<long long>(path)
        * pipeline_r1_channels + channel;
    const long long base = ((static_cast<long long>(pair)
        * packet.r1_intervals + interval) * functions + function) * 4;
    const float* coefficients = packet.r1_coefficients + base;
#if defined(__CUDACC__) || defined(__HIPCC__)
    const float4 c = *reinterpret_cast<const float4*>(coefficients);
    const float c0 = c.x;
    const float c1 = c.y;
    const float c2 = c.z;
    const float c3 = c.w;
#else
    const float c0 = coefficients[0];
    const float c1 = coefficients[1];
    const float c2 = coefficients[2];
    const float c3 = coefficients[3];
#endif
@@R1_CUBIC@@
}

__device__ __forceinline__ long long pipeline_r1_phi_offset(
    const SymmetrixFoundationPipelineArgsV1 packet,
    const long long receiver, const int l, const int magnetic,
    const int path, const int channel)
{
    // The row slabs are sized by the packet's slab extent (the tile's row
    // count under the tiled walk; the graph everywhere else), so the global
    // receiver is addressed slab-locally inside the slab.
    const long long slab_row = receiver - packet.slab_row_begin;
    return static_cast<long long>(packet.slab_rows) * packet.phi_offsets[l]
            * pipeline_r1_channels
        + ((slab_row * (2 * l + 1) + magnetic) * packet.phi_paths[l] + path)
            * pipeline_r1_channels + channel;
}

__device__ __forceinline__ long long pipeline_r1_h1_offset(
    const SymmetrixFoundationPipelineArgsV1 packet,
    const int row, const int lm, const int channel)
{
    int l = 0;
    while ((l + 1) * (l + 1) <= lm) ++l;
    const int magnetic = lm - l * l;
    return static_cast<long long>(packet.nodes) * l * l
            * pipeline_r1_channels
        + (static_cast<long long>(row) * (2 * l + 1) + magnetic)
            * pipeline_r1_channels + channel;
}

__device__ __forceinline__ Scalar pipeline_r1_warp_sum(Scalar value)
{
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(mask, value, offset);
    return value;
}

struct @@STAGE_STRUCT_ALIGN@@PipelineR1Stage {
    int edge[@@STAGE_TILE@@];
    int source_row[@@STAGE_TILE@@];
    int pair[@@STAGE_TILE@@];
    int interval[@@STAGE_TILE@@];
    float x[@@STAGE_TILE@@];
    float ux[@@STAGE_TILE@@];
    float uy[@@STAGE_TILE@@];
    float uz[@@STAGE_TILE@@];
    float harmonics[@@HARMONICS_ARRAY_EXTENT@@];
@@STAGE_STRUCT_FIELDS@@
};

} // namespace

template<bool AllGroups> __device__ __forceinline__
void pipeline_r1_forward_group(SymmetrixFoundationPipelineArgsV1 packet, PipelineR1Stage& staged)
{
    @@ROW_CHANNEL@@
    if (receiver >= packet.row_begin + packet.row_count
        || channel >= pipeline_r1_channels)
        return;
    const int pipeline_r1_group = static_cast<int>(blockIdx.y);
    const float* h1 = packet.h1;
    @@FORWARD_VALUES@@
    const int first = packet.receiver_offsets[receiver];
    const int last = packet.receiver_offsets[receiver + 1];
    for (int tile_begin = first; tile_begin < last;
         tile_begin += @@STAGE_TILE@@) {
        int* staged_source_row = staged.source_row;
        int* staged_pair = staged.pair;
        int* staged_interval = staged.interval;
        float* staged_x = staged.x;
        float* staged_harmonics = staged.harmonics;
        const int tile_count = min(
            @@STAGE_TILE@@, last - tile_begin);
        if (@@STAGER@@ < tile_count) {
            const int slot = static_cast<int>(@@STAGER@@);
            @@FORWARD_STAGE_COMMON@@
        }
        @@BARRIER@@
        // Rotating one-slot prefetch: the next edge's sender row (its h1
        // source values) and its spline location (pair, interval, x) resolve
        // a slot ahead so their loads overlap the current contraction.  The
        // coefficient vectors stay inside the contraction -- ten per lane
        // does not fit the register budget -- and every term keeps its
        // arithmetic order; only the h1 load issue order moves.
        int prefetch_pair = 0;
        int prefetch_interval = 0;
        float prefetch_x = 0.0f;
        @@FORWARD_PREFETCH_DECLS@@
        if (tile_count > 0) {
            const int first_source_row = staged_source_row[0];
            prefetch_pair = staged_pair[0];
            prefetch_interval = staged_interval[0];
            prefetch_x = staged_x[0];
            @@FORWARD_PREFETCH_FIRST@@
        }
@@SLOT_UNROLL@@        for (int slot = 0; slot < tile_count; ++slot) {
            const int pair = prefetch_pair;
            const int interval = prefetch_interval;
            const float x = prefetch_x;
            const float* edge_harmonics = staged_harmonics
                + slot * @@FORWARD_HARMONICS_STRIDE@@;
            @@FORWARD_SOURCE_USE@@
            @@RADIAL_DECLARATIONS@@
            @@FORWARD_RADIAL_EVALUATION@@
            @@FORWARD_CODE@@
            const int next_slot = slot + 1;
            if (next_slot < tile_count) {
                prefetch_pair = staged_pair[next_slot];
                prefetch_interval = staged_interval[next_slot];
                prefetch_x = staged_x[next_slot];
                @@FORWARD_PREFETCH_NEXT@@
            }
        }
        @@BARRIER@@
    }
    @@OUTPUT_WRITES@@
}

template<bool AllGroups> __device__ __forceinline__
void pipeline_r1_reverse_group(SymmetrixFoundationPipelineArgsV1 packet, PipelineR1Stage& staged)
{
    @@ROW_CHANNEL@@
    if (receiver >= packet.row_begin + packet.row_count
        || channel >= pipeline_r1_channels)
        return;
    const int pipeline_r1_group = static_cast<int>(blockIdx.y);
    const float* h1 = packet.h1;
    float* h1_adj = packet.h1_adj;
    float receiver_adj[pipeline_r1_output_components];
    @@RECEIVER_ADJOINT_LOADS@@
    const int first = packet.receiver_offsets[receiver];
    const int last = packet.receiver_offsets[receiver + 1];
    @@REVERSE_SLICE_PRELUDE@@
    @@REVERSE_LOOP@@
         tile_begin += @@STAGE_TILE@@) {
        int* staged_edge = staged.edge;
        int* staged_source_row = staged.source_row;
        int* staged_pair = staged.pair;
        int* staged_interval = staged.interval;
        float* staged_x = staged.x;
        float* staged_ux = staged.ux;
        float* staged_uy = staged.uy;
        float* staged_uz = staged.uz;
        float* staged_harmonics = staged.harmonics;
@@REVERSE_STAGE_LOCALS@@
        const int tile_count = min(
            @@STAGE_TILE@@, @@REVERSE_TILE_COUNT@@);
        if (@@STAGER@@ < tile_count) {
            const int slot = static_cast<int>(@@STAGER@@);
            pipeline_r1_stage_reverse(packet, @@REVERSE_EDGE_INDEX@@,
                &staged_edge[slot], &staged_source_row[slot],
                &staged_pair[slot], &staged_interval[slot],
                &staged_x[slot], &staged_ux[slot], &staged_uy[slot],
                &staged_uz[slot],
                staged_harmonics + slot * @@HARMONICS_SLOT_STRIDE@@,
                @@REVERSE_STAGE_SLOT_POINTER@@);
        }
        @@BARRIER@@@@REVERSE_SLOT_PRE@@
@@SLOT_UNROLL@@        for (int slot = 0; slot < tile_count; ++slot) {
            const int edge = staged_edge[slot];
            const int source_row = staged_source_row[slot];
            const float* edge_harmonics = staged_harmonics
                + slot * @@HARMONICS_SLOT_STRIDE@@;
@@SLOT_GRADIENT_POINTER@@
            @@SOURCE_DECLARATIONS@@
            @@SOURCE_GRAD_DECLARATIONS@@
            @@RADIAL_DECLARATIONS@@
            @@RADIAL_EVALUATION@@
@@REVERSE_ACCUMULATORS@@
            @@SOURCE_GRAD_STORES@@
@@FORCE_TAIL@@
        }@@REVERSE_SLOT_POST@@
        @@BARRIER@@@@REVERSE_TILE_POST@@
    }
}

extern "C" __global__ __launch_bounds__(@@THREADS@@)
void symmetrix_foundation_r1_forward(SymmetrixFoundationPipelineArgsV1 packet)
{
    @@STORAGE@@
    if (gridDim.y == 1) { pipeline_r1_forward_group<true>(packet, staged); return; }
    pipeline_r1_forward_group<false>(packet, staged);
}

@@REVERSE_KERNEL_HEADER@@
void symmetrix_foundation_r1_reverse(SymmetrixFoundationPipelineArgsV1 packet)
{
    @@STORAGE@@
    if (gridDim.y == 1) { pipeline_r1_reverse_group<true>(packet, staged); return; }
    pipeline_r1_reverse_group<false>(packet, staged);
}
)TEMPLATE";

// ---------------------------------------------------------------------------
// Flat-plane emission (foundation_pipeline_r1_codegen.py:1138-1980)
// ---------------------------------------------------------------------------

std::string output_offset_expression(const R1Component& component)
{
    return "pipeline_r1_phi_offset(packet, receiver, "
        + std::to_string(component.l) + ", " + std::to_string(component.m)
        + ", " + std::to_string(component.local_path) + ", channel)";
}

std::string output_offset_static_expression(const R1Component& component)
{
    return "pipeline_r1_phi_offset_static<" + std::to_string(component.l)
        + ">(packet, receiver, " + std::to_string(component.m) + ", "
        + std::to_string(component.local_path) + ", channel)";
}

std::string hoist_declarations_text(const std::vector<int>& used_paths)
{
    std::vector<std::string> lines;
    for (int path : used_paths)
        lines.push_back(
            "                Scalar r1_hoist_hs_" + std::to_string(path)
            + " = Scalar(0);");
    return join(lines, "\n");
}

std::string hoist_finish_text(const std::vector<int>& used_paths)
{
    std::vector<std::string> lines;
    for (int path : used_paths)
        lines.push_back(
            "                radial_force += radial_derivative["
            + std::to_string(path) + "] * r1_hoist_hs_"
            + std::to_string(path) + ";");
    return join(lines, "\n");
}

// Round-up-to-4 float counts: the padded slot strides keep every float4
// access inside its padded slot and 16B aligned.
int float4_groups(int count)
{
    return (count + 3) / 4;
}

int padded_stride(int count)
{
    return 4 * float4_groups(count);
}

std::string sh_loads_text(int groups)
{
    std::vector<std::string> lines;
    for (int g = 0; g < groups; ++g)
        lines.push_back(
            "            const float4 r1_sh" + std::to_string(g)
            + " = *reinterpret_cast<const float4*>(edge_harmonics + "
            + std::to_string(4 * g) + ");");
    return join(lines, "\n");
}

std::string sh_init_text(int groups)
{
    std::vector<std::string> parts;
    for (int g = 0; g < groups; ++g)
        for (int c = 0; c < 4; ++c)
            parts.push_back(
                "r1_sh" + std::to_string(g) + "."
                + std::string(1, "xyzw"[c]));
    return join(parts, ", ");
}

// The float4 register staging declaration.  Sub-16 slots size the
// register array to the loaded float4 group count; the historical 16-edge
// emission keeps the recorded extent expression.
std::string sh_register_declaration(int edge_harmonics, int groups)
{
    return edge_harmonics == 16
        ? "            float sh_reg[pipeline_r1_edge_harmonics] = { "
        : "            float sh_reg[" + std::to_string(4 * groups)
            + "] = { ";
}

// The deferred force emission, shared by the flat deferred branch
// (upstream_full / packed_edge) and the deterministic source-row reverse
// body: the namespace-head helpers (padded D-table constants, the static
// source-plane and phi offsets, the baked spline interval count, the fused
// D-table stager, the packed butterfly), the per-slot float4 harmonics
// register staging, and the D-table contraction lines that feed the
// butterfly.  One emission keeps the per-edge force numerics identical
// across every body that uses it.
struct DeferredForceEmission {
    std::string gradient_helpers;
    std::string slot_gradient_pointer;
    std::vector<std::string> dt_lines;
};

DeferredForceEmission deferred_force_emission(
    const R1Program& program, long long spline_points, bool prefetch_bp8 = false)
{
    const int edge_harmonics = program.edge_harmonics;
    const bool padded_slots = edge_harmonics != 16;
    const int sh_groups = float4_groups(edge_harmonics);
    const int harmonics_padding =
        padded_slots ? padded_stride(edge_harmonics) : 20;
    std::set<int> lm1_set;
    for (const auto& term : program.terms)
        lm1_set.insert(term.lm1);
    static const int deferred_component[3] = {2, 0, 1};
    std::vector<std::string> dt_lines;
    for (std::size_t index = 0; index < kGradTerms.size(); ++index) {
        const GradTerm& term = kGradTerms[index];
        // A sparse program can omit an angular component even at l_max=3.
        if (lm1_set.count(term.lm) == 0)
            continue;
        const char component = "xyz"[deferred_component[term.axis]];
        dt_lines.push_back(
            std::string("                angular_grad_") + component
            + " += staged_grad_terms[slot"
              " * pipeline_r1_grad_terms_padded + "
            + std::to_string(index) + "] * angular_"
            + std::to_string(term.lm) + ";");
    }
    // Per-l phi path counts and cumulative lme offsets baked from the
    // program outputs (values equal the host-side phi_paths/phi_offsets
    // arrays: phi_paths[l] = A1_weights(l).extent(0)/C, phi_offsets[l] =
    // sum over l' < l of (2l'+1)*phi_paths[l']).
    std::array<long long, 4> phi_paths_by_l = {0, 0, 0, 0};
    for (int l = 0; l < 4; ++l) {
        long long count = 0;
        for (const auto& component : program.outputs)
            if (component.l == l && component.m == 0)
                ++count;
        phi_paths_by_l[static_cast<std::size_t>(l)] = count;
    }
    std::array<long long, 4> phi_offsets_by_l = {0, 0, 0, 0};
    for (int l = 1; l < 4; ++l)
        phi_offsets_by_l[static_cast<std::size_t>(l)] =
            phi_offsets_by_l[static_cast<std::size_t>(l - 1)]
            + (2 * (l - 1) + 1)
                * phi_paths_by_l[static_cast<std::size_t>(l - 1)];
    std::string phi_paths_text;
    std::string phi_offsets_text;
    for (std::size_t index = 0; index < 4; ++index) {
        if (index != 0) {
            phi_paths_text += ", ";
            phi_offsets_text += ", ";
        }
        phi_paths_text += std::to_string(phi_paths_by_l[index]);
        phi_offsets_text += std::to_string(phi_offsets_by_l[index]);
    }
    std::string gradient_helpers =
        std::string(
            "constexpr int pipeline_r1_grad_terms_padded = 36;\n")
        + (padded_slots
          ? std::string(
              "static_assert(pipeline_r1_grad_terms_padded % 4 == 0);\n"
              "// Padded harmonics slot stride: round_up(E, 4) floats\n"
              "// keeps every float4 slot access in bounds and 16B\n"
              "// aligned; the live shells are zero-filled so the\n"
              "// padding lanes read 0 (the historical 16-edge layout\n"
              "// uses 20 for the bank-spread schedule).\n"
              "constexpr int pipeline_r1_harmonics_slot_stride = "
            + std::to_string(harmonics_padding) + ";\n"
              "static_assert(pipeline_r1_harmonics_slot_stride % 4 == 0);\n"
              "static_assert(\n"
              "    pipeline_r1_harmonics_slot_stride\n"
              "    >= pipeline_r1_edge_harmonics);\n\n")
          : std::string(
              "// Padded harmonics slot stride: 80 bytes is an odd"
              " multiple of\n"
              "// 16B, so the staging STS.128 of consecutive slots"
              " spreads the\n"
              "// warp across all eight 16B bank rows (a 64B stride"
              " maps lanes\n"
              "// two apart onto identical banks).\n"
              "constexpr int pipeline_r1_harmonics_slot_stride = 20;\n\n"))
        + kH1OffsetStaticSource
        + "\n\n"
          "// Common staging without the harmonics target: the"
          " deferred\n"
          "// variant writes the harmonics inside the fused D-table"
          " stager.\n"
          "__device__ __forceinline__ void"
          " pipeline_r1_stage_common_no_h(\n"
          "    const SymmetrixFoundationPipelineArgsV1 packet,"
          " const int edge,\n"
          "    int* source_row_slot, int* pair_slot, int* interval_slot,"
          " float* x_slot)\n"
          "{\n"
          "    *source_row_slot = packet.source_rows[edge];\n"
          "    *pair_slot = packet.pair_types[edge];\n"
          "    *interval_slot = packet.r1_spline_intervals[edge];\n"
          "    *x_slot = packet.r1_spline_coordinates[edge];\n"
          "}\n\n"
          "// Shape constants baked from the model contract (upstream's\n"
          "// constexpr Shape specialization): the phi path counts and\n"
          "// cumulative lme offsets are render-time constants, so the\n"
          "// receiver-adjoint loads skip the runtime offset-array\n"
          "// pointer chases and the spline interval count folds into\n"
          "// the cubic base arithmetic.\n"
          "constexpr int pipeline_r1_phi_paths[4] = {"
        + phi_paths_text
        + "};\n"
          "constexpr int pipeline_r1_phi_offsets[4] = {"
        + phi_offsets_text
        + "};\n"
          "constexpr int pipeline_r1_spline_intervals = "
        + std::to_string(spline_points - 1)
        + ";\n\n"
          "// Folded phi-offset helper: identical values to"
          " pipeline_r1_phi_offset\n"
          "// with the shell multipliers baked from the model.\n"
          "template<int L> __device__ __forceinline__ long long"
          " pipeline_r1_phi_offset_static(\n"
          "    const SymmetrixFoundationPipelineArgsV1 packet,\n"
          "    const long long receiver, const int magnetic,\n"
          "    const int path, const int channel)\n"
          "{\n"
          "    const long long slab_row = receiver - packet.slab_row_begin;\n"
          "    return static_cast<long long>(packet.slab_rows)\n"
          "            * pipeline_r1_phi_offsets[L]"
          " * pipeline_r1_channels\n"
          "        + ((slab_row * (2 * L + 1) + magnetic)\n"
          "               * pipeline_r1_phi_paths[L] + path)\n"
          "            * pipeline_r1_channels + channel;\n"
          "}\n\n"
          "// Cubic evaluation with the baked spline interval count:"
          " identical\n"
          "// arithmetic to pipeline_r1_cubic with the count"
          " immediate.\n"
          "__device__ __forceinline__ void pipeline_r1_cubic_static(\n"
        + (prefetch_bp8
          ? "    unsigned long long addr, unsigned long long bits, float x,\n"
            "    int path, float& value, float& derivative)\n"
            "{\n"
          : "    const SymmetrixFoundationPipelineArgsV1 packet,\n"
          "    const int pair, const int interval, const float x,\n"
          "    const int path, const int channel,\n"
          "    float& value, float& derivative)\n"
          "{\n"
          "#if defined(SYMMETRIX_R1_PACKED_BP8)\n"
          "    if constexpr (sizeof(value) == 4) {\n"
          "        constexpr unsigned long long kScaleBytes =\n"
          "            static_cast<unsigned long long>(((pipeline_r1_path_count * 16 + 63) / 64) * 64);\n"
          "        constexpr unsigned long long kBlockBytes =\n"
          "            kScaleBytes + static_cast<unsigned long long>(pipeline_r1_path_count)\n"
          "                * static_cast<unsigned long long>(pipeline_r1_channels) * 8ULL;\n"
          "        const int u_pair = __builtin_amdgcn_readfirstlane(pair);\n"
          "        const int u_int = __builtin_amdgcn_readfirstlane(interval);\n"
          "        const unsigned long long addr =\n"
          "            reinterpret_cast<unsigned long long>(packet.r1_coefficients)\n"
          "            + static_cast<unsigned long long>(static_cast<long long>(u_pair)\n"
          "                * pipeline_r1_spline_intervals + u_int) * kBlockBytes;\n")
        + "        typedef const __attribute__((address_space(4))) float* r1_const_f32_ptr_t;\n"
          "        const r1_const_f32_ptr_t sp = reinterpret_cast<r1_const_f32_ptr_t>(addr) + path * 4;\n"
          "        const float s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];\n"
        + (prefetch_bp8
          ? "        const uint2 q = {static_cast<unsigned int>(bits),\n"
            "                         static_cast<unsigned int>(bits >> 32)};\n"
          : "        const uint2 q = reinterpret_cast<const uint2*>(addr + kScaleBytes)\n"
          "            [path * pipeline_r1_channels + channel];\n")
        + "        const float c0 = static_cast<float>(static_cast<int>(q.x) >> 11) * s0;\n"
          "        const float c2 = static_cast<float>(static_cast<int>(__builtin_amdgcn_alignbit(q.x, q.y, 11u)) >> 19) * s2;\n"
          "        const float c1 = static_cast<float>(static_cast<int>(q.y << 2u) >> 11) * s1;\n"
          "        const float c3 = static_cast<float>(static_cast<int>(q.y << 23u) >> 23) * s3;\n"
          "        const float b2 = fmaf(c3, x, c2);\n"
          "        const float b1 = fmaf(b2, x, c1);\n"
          "        value = fmaf(b1, x, c0);\n"
          "        derivative = fmaf(fmaf(c3, x, b2), x, b1);\n"
        + (prefetch_bp8 ? "" :
          "        return;\n"
          "    }\n"
          "#endif\n"
          "    const long long functions = static_cast<long long>(\n"
          "        pipeline_r1_path_count * pipeline_r1_channels);\n"
          "    const long long function = static_cast<long long>(path)\n"
          "        * pipeline_r1_channels + channel;\n"
          "    const long long base = ((static_cast<long long>(pair)\n"
          "        * pipeline_r1_spline_intervals + interval) * functions"
          " + function) * 4;\n"
          "    const float* coefficients = packet.r1_coefficients"
          " + base;\n"
          "#if defined(__CUDACC__) || defined(__HIPCC__)\n"
          "    const float4 c = *reinterpret_cast<const float4*>(coefficients);\n"
          "    const float c0 = c.x;\n"
          "    const float c1 = c.y;\n"
          "    const float c2 = c.z;\n"
          "    const float c3 = c.w;\n"
          "#else\n"
          "    const float c0 = coefficients[0];\n"
          "    const float c1 = coefficients[1];\n"
          "    const float c2 = coefficients[2];\n"
          "    const float c3 = coefficients[3];\n"
          "#endif\n"
          "@@R1_CUBIC@@\n")
        + "}\n\n"
          "// Staging evaluates the solid harmonics once and emits"
          " both the\n"
          "// normalized harmonics and the D-table from the same"
          " values (the\n"
          "// upstream stage()/stage_grad() split), with the table"
          " written as\n"
          "// nine 128-bit stores.\n"
        + stage_grad_terms_source(edge_harmonics, true, true)
        + "// Packed butterfly force reduction: one shuffle reduction"
          " carries the\n"
          "// radial weight and the three angular-gradient partials,"
          " projects the\n"
          "// gradient tangentially once, and one lane triple issues"
          " the coalesced\n"
          "// atomic per warp.\n"
        + kWarpForceSource;
    const std::string slot_gradient_pointer =
        sh_loads_text(sh_groups) + "\n"
        + sh_register_declaration(edge_harmonics, sh_groups)
        + sh_init_text(sh_groups) + " };";
    return {std::move(gradient_helpers), std::move(slot_gradient_pointer),
        std::move(dt_lines)};
}

// The float4 gradient-pointer staging of the vectorized reverse variants
// (foundation_pipeline_r1_codegen.py:1620-1658).  The historical 16-edge
// emission strides by the unpadded 3*16 extent; sub-16 slots stride by
// the padded pipeline_r1_gradients_slot_stride plane layout.
std::string v4_gradient_pointer_text(int edge_harmonics)
{
    static const char* prefixes[3] = {"gx", "gy", "gz"};
    const int groups = float4_groups(edge_harmonics);
    const bool historical = edge_harmonics == 16;
    const int plane_stride = historical ? 16 : padded_stride(edge_harmonics);
    std::vector<std::string> lines;
    for (int plane = 0; plane < 3; ++plane) {
        const std::string prefix = prefixes[plane];
        for (int q = 0; q < groups; ++q) {
            const int offset = plane * plane_stride + 4 * q;
            lines.push_back(
                "            const float4 r1_" + prefix
                + std::to_string(q)
                + " = *reinterpret_cast<const float4*>"
                + (historical
                    ? std::string("(staged_gradients + slot * 3\n"
                      "                * pipeline_r1_edge_harmonics + ")
                    : std::string("(staged_gradients + slot\n"
                      "                * pipeline_r1_gradients_slot_stride"
                      " + "))
                + std::to_string(offset) + ");");
        }
    }
    return join(lines, "\n");
}

std::string render_r1_source_impl(
    const nlohmann::json& model, long long edge_tile,
    const std::string& reverse_variant, const std::string& forward_variant,
    bool is_forward, R1RowSchedule schedule,
    int staging_tile, int unroll,
    R1ReverseSchedule reverse_schedule = R1ReverseSchedule::standard)
{
    if (!model.is_object())
        reject("foundation R1 model data must be a mapping");
    if (edge_tile != 64 && edge_tile != 128)
        reject("foundation R1 edge tile must be 64 or 128");
    static const std::vector<std::string> kReverseVariants = {
        "baseline",      "sparse_hoist", "sparse_hoist_v4",
        "upstream_full", "packed_edge",  "upstream_v03"};
    static const std::vector<std::string> kForwardVariants = {
        "baseline", "packed_edge", "upstream_v03"};
    if (std::find(
            kReverseVariants.begin(), kReverseVariants.end(), reverse_variant)
        == kReverseVariants.end())
        reject(
            "foundation R1 reverse variant must be baseline, sparse_hoist, "
            "sparse_hoist_v4, upstream_full, packed_edge, or upstream_v03");
    if (std::find(
            kForwardVariants.begin(), kForwardVariants.end(), forward_variant)
        == kForwardVariants.end())
        reject(
            "foundation R1 forward variant must be baseline, packed_edge, "
            "or upstream_v03");
    if (reverse_variant == "upstream_v03"
        || forward_variant == "upstream_v03")
        // The V3 AoS schedule is a whole-emission path: record layout,
        // tile, and thread mapping differ from every flat-plane variant,
        // so it is rendered by a dedicated emitter rather than overloaded
        // onto packed_edge.  Both stage bodies are emitted so the existing
        // stage slicing selects exactly one entry point per render.
        return render_r1_v03_source(model);
    const bool upstream_full_like =
        reverse_variant == "upstream_full"
        || reverse_variant == "packed_edge";
    const bool packed_forward = forward_variant == "packed_edge";
    const bool vectorized = reverse_variant == "sparse_hoist_v4"
        || reverse_variant == "upstream_full"
        || reverse_variant == "packed_edge";
    const bool packed_reverse = reverse_variant == "packed_edge";
    // The receiver-split slice bounds stay 64-bit through the degree
    // product (degree * (blockIdx.z + 1) overflows int at the CSR limit),
    // but the resolved slice bounds are compact edge indices: the packet's
    // receiver_offsets CSR is int32, so the walk itself carries int loop
    // state -- a 64-bit loop bound would otherwise live across the slot
    // loop and spill to the stack.
    const std::string reverse_slice_prelude =
        packed_reverse
        ? "const long long degree = static_cast<long long>(last) - first;\n"
          "    const int slice_begin = static_cast<int>(\n"
          "        static_cast<long long>(first)\n"
          "        + degree * blockIdx.z / gridDim.z);\n"
          "    const int slice_end = static_cast<int>(\n"
          "        static_cast<long long>(first)\n"
          "        + degree * (blockIdx.z + 1) / gridDim.z);"
        : "";
    const std::string reverse_loop =
        packed_reverse
        ? "for (int tile_begin = slice_begin; tile_begin < slice_end;"
        : "for (int tile_begin = first; tile_begin < last;";
    const std::string reverse_tile_count =
        packed_reverse ? "slice_end - tile_begin" : "last - tile_begin";
    const std::string reverse_edge_index = "tile_begin + slot";
    const bool deferred = upstream_full_like;
    // The spline interval count is a model property (upstream bakes the
    // same value through its constexpr Shape specialization).
    const long long spline_points = deferred ? r1_spline_points(model) : 0;
    const R1Program program = static_program(model);
    // Padded float4 slot geometry: the harmonics slot and each gradient
    // component plane round the live extent up to a float4 multiple so
    // every 128-bit slot access stays in bounds and 16B aligned.  The
    // historical 16-edge emission keeps its recorded literals (harmonics
    // stride 20 for the bank-spread schedule, gradients 3*16), so the
    // oracle digests are unchanged.
    const int edge_harmonics = program.edge_harmonics;
    const bool padded_slots = edge_harmonics != 16;
    const int sh_groups = float4_groups(edge_harmonics);
    const int harmonics_padding = padded_slots ? padded_stride(edge_harmonics) : 20;
    const int gradient_padding = padded_stride(edge_harmonics);
    const long long path_count =
        static_cast<long long>(program.paths.size());
    const long long output_count =
        static_cast<long long>(program.outputs.size());
    const std::vector<int>& used_source = program.used_source;
    const std::vector<int>& used_paths = program.used_paths;
    const auto source_offset = [vectorized](int lm2) {
        return vectorized
            ? "pipeline_r1_h1_offset_static<" + std::to_string(lm2)
                + ">(packet, source_row, channel)"
            : "pipeline_r1_h1_offset(packet, source_row, "
                + std::to_string(lm2) + ", channel)";
    };
    const std::string stage_common_call =
        upstream_full_like
        ? "    pipeline_r1_stage_common_no_h(packet, local, source_row_slot,"
          "\n        pair_slot, interval_slot, x_slot);"
        : "    pipeline_r1_stage_common(packet, edge, source_row_slot,"
          " pair_slot,\n        interval_slot, x_slot, harmonics_slot);";
    const std::string harmonics_slot_stride =
        upstream_full_like || (vectorized && padded_slots)
        ? "pipeline_r1_harmonics_slot_stride"
        : "pipeline_r1_edge_harmonics";
    const bool cap_deferred_stage_tile = !is_forward && deferred;
    // A warp owns a 32-channel slice of one receiver. Walk all receivers
    // for each slice so nearby warps reuse the same spline coefficients.
    // The registry launches one thread per channel. Every warp owns a
    // complete slice, including on widths that are not powers of two.
    const bool warp_rows = schedule == R1RowSchedule::warp;
    const std::string warps = std::to_string(program.channels / 32);
    const std::string threads = warp_rows ? std::to_string(program.channels)
                                          : channel_launch_bound(program.channels);
    // A block stager fills one slot per live channel. A single warp cannot
    // fill a 64-edge tile, even when the logical launch tile is larger.
    const std::string stage_tile_expr = warp_rows
        ? "pipeline_r1_warp_tile"
        : staging_tile > 0
        ? std::to_string(staging_tile)
        : program.channels < 64
        ? "pipeline_r1_channels"
        : cap_deferred_stage_tile
        ? "pipeline_r1_reverse_stage_tile"
        : "pipeline_r1_edge_tile";
    const std::string harmonics_array_extent =
        (upstream_full_like || packed_forward || (vectorized && padded_slots))
        ? stage_tile_expr + " * pipeline_r1_harmonics_slot_stride"
        : stage_tile_expr + " * pipeline_r1_edge_harmonics";
    std::vector<std::string> source_declaration_lines;
    for (int lm2 : used_source)
        source_declaration_lines.push_back(
            "                const Scalar source_" + std::to_string(lm2)
            + " = h1[" + source_offset(lm2) + "];");
    const std::string source_declarations =
        join(source_declaration_lines, "\n");
    std::vector<std::string> source_grad_declaration_lines;
    for (int lm2 : used_source)
        source_grad_declaration_lines.push_back(
            "                Scalar source_grad_" + std::to_string(lm2)
            + " = Scalar(0);");
    const std::string source_grad_declarations =
        join(source_grad_declaration_lines, "\n");
    std::vector<std::string> source_grad_store_lines;
    const bool avoid_fp32_force_atomics =
        reverse_schedule == R1ReverseSchedule::avoid_fp32_atomics;
    const bool prefetch_bp8 =
        reverse_schedule == R1ReverseSchedule::prefetch_bp8;
    std::string reverse_slot_pre;
    std::string reverse_slot_post;
    if (prefetch_bp8)
        reverse_slot_pre = R"SRC(
        // Every tile is nonempty. Issue global loads for the next edge
        // before contracting the current one, including on partial tiles.
        struct PackedEdge {
            unsigned long long address;
            unsigned long long bits[pipeline_r1_path_count];
        };
        auto prefetch_edge = [&](int i) {
            constexpr unsigned long long scale_bytes =
                ((pipeline_r1_path_count * 16 + 63) / 64) * 64;
            constexpr unsigned long long block_bytes = scale_bytes
                + 8ULL * pipeline_r1_path_count * pipeline_r1_channels;
            const int pair = __builtin_amdgcn_readfirstlane(staged_pair[i]);
            const int interval = __builtin_amdgcn_readfirstlane(staged_interval[i]);
            PackedEdge next;
            next.address = reinterpret_cast<unsigned long long>(packet.r1_coefficients)
                + (static_cast<unsigned long long>(pair) * pipeline_r1_spline_intervals
                   + interval) * block_bytes;
            using GlobalWords = const __attribute__((address_space(1))) unsigned long long*;
            const auto words = reinterpret_cast<GlobalWords>(next.address + scale_bytes);
            #pragma unroll
            for (int path = 0; path < pipeline_r1_path_count; ++path)
                next.bits[path] = words[path * pipeline_r1_channels + channel];
            return next;
        };
        PackedEdge pending = prefetch_edge(0);)SRC";
    // Unconditional coalesced atomicAdd per active lm2, exactly like the
    // upstream phi1_reverse adjoint scatter: the h1_adj slab is zeroed
    // before the stage, so a skipped zero add and an issued one are
    // bitwise indistinguishable, and the per-edge value test was a
    // divergent branch on the hot scatter path.
    //
    // On HIP targets lacking native hardware FP32 atomics (e.g. gfx906),
    // LLVM lowers each atomicAdd(float*) into a serial load + CAS spin-loop
    // that stalls on s_waitcnt vmcnt(0) twice per component. Batching all
    // active lm2 loads and atomicCAS calls in flight simultaneously — and
    // for <= 4 source harmonics overlapping the CAS return latency with the
    // next edge slot's radial/angular FMA contraction — hides the L2 CAS
    // round-trip while preserving exact FP32 atomic semantics (draining
    // slot k-1 before loading slot k guarantees safety even on duplicate
    // periodic source_rows).
    const bool use_pipelined_cas =
        avoid_fp32_force_atomics && !is_forward && !warp_rows
        && used_source.size() >= 2;
    const bool use_slot_overlapped_cas =
        use_pipelined_cas && used_source.size() <= 4;
    if (use_slot_overlapped_cas) {
        std::vector<std::string> pre_lines;
        pre_lines.push_back("        bool r1_cas_pending = false;");
        std::vector<std::string> or_terms;
        std::vector<std::string> retry_lines;
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            pre_lines.push_back(
                "        unsigned int* r1_cas_u_" + s + " = nullptr;"
                " unsigned int r1_cas_o_" + s + " = 0u, r1_cas_r_" + s + " = 0u;"
                " float r1_cas_v_" + s + " = 0.0f;");
            or_terms.push_back("(r1_cas_r_" + s + " ^ r1_cas_o_" + s + ")");
            retry_lines.push_back(
                "                    while (r1_cas_r_" + s + " != r1_cas_o_" + s
                + ") { r1_cas_o_" + s + " = r1_cas_r_" + s
                + "; r1_cas_r_" + s + " = atomicCAS(r1_cas_u_" + s
                + ", r1_cas_o_" + s
                + ", __float_as_uint(__uint_as_float(r1_cas_o_" + s
                + ") + r1_cas_v_" + s + ")); }");
        }
        reverse_slot_pre = "\n" + join(pre_lines, "\n");
        const std::string drain_block =
            "            if (r1_cas_pending) {\n"
            "                if (__builtin_expect("
            + join(or_terms, " | ") + ", 0)) {\n"
            + join(retry_lines, "\n") + "\n"
            "                }\n"
            "            }";
        reverse_slot_post = "\n" + drain_block;
        source_grad_store_lines.push_back(drain_block);
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            source_grad_store_lines.push_back(
                "            r1_cas_u_" + s
                + " = reinterpret_cast<unsigned int*>(h1_adj + "
                + source_offset(lm2) + ");");
        }
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            source_grad_store_lines.push_back(
                "            r1_cas_o_" + s
                + " = __hip_atomic_load(r1_cas_u_" + s
                + ", __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);");
        }
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            source_grad_store_lines.push_back(
                "            r1_cas_v_" + s + " = source_grad_" + s + ";");
        }
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            source_grad_store_lines.push_back(
                "            r1_cas_r_" + s + " = atomicCAS(r1_cas_u_" + s
                + ", r1_cas_o_" + s
                + ", __float_as_uint(__uint_as_float(r1_cas_o_" + s
                + ") + r1_cas_v_" + s + "));");
        }
        source_grad_store_lines.push_back("            r1_cas_pending = true;");
    } else if (use_pipelined_cas) {
        std::vector<std::string> or_terms;
        std::vector<std::string> retry_lines;
        source_grad_store_lines.push_back("            {");
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            source_grad_store_lines.push_back(
                "                unsigned int* r1_cas_u_" + s
                + " = reinterpret_cast<unsigned int*>(h1_adj + "
                + source_offset(lm2) + ");");
        }
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            source_grad_store_lines.push_back(
                "                unsigned int r1_cas_o_" + s
                + " = __hip_atomic_load(r1_cas_u_" + s
                + ", __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);");
        }
        for (int lm2 : used_source) {
            const std::string s = std::to_string(lm2);
            source_grad_store_lines.push_back(
                "                unsigned int r1_cas_r_" + s
                + " = atomicCAS(r1_cas_u_" + s + ", r1_cas_o_" + s
                + ", __float_as_uint(__uint_as_float(r1_cas_o_" + s
                + ") + source_grad_" + s + "));");
            or_terms.push_back("(r1_cas_r_" + s + " ^ r1_cas_o_" + s + ")");
            retry_lines.push_back(
                "                    while (r1_cas_r_" + s + " != r1_cas_o_" + s
                + ") { r1_cas_o_" + s + " = r1_cas_r_" + s
                + "; r1_cas_r_" + s + " = atomicCAS(r1_cas_u_" + s
                + ", r1_cas_o_" + s
                + ", __float_as_uint(__uint_as_float(r1_cas_o_" + s
                + ") + source_grad_" + s + ")); }");
        }
        source_grad_store_lines.push_back(
            "                if (__builtin_expect(" + join(or_terms, " | ")
            + ", 0)) {\n" + join(retry_lines, "\n") + "\n                }");
        source_grad_store_lines.push_back("            }");
    } else {
        for (int lm2 : used_source)
            source_grad_store_lines.push_back(
                "                atomicAdd(h1_adj + " + source_offset(lm2)
                + ", source_grad_" + std::to_string(lm2) + ");");
    }
    const std::string source_grad_stores =
        join(source_grad_store_lines, "\n");
    const std::string radial_declarations =
        "                Scalar radial_value[pipeline_r1_path_count];\n"
        "                Scalar radial_derivative[pipeline_r1_path_count];";
    // Spline operands of the slot being evaluated.  The flat staged planes
    // use per-slot indexing; the V3 AoS schedule reads the record fields
    // instead.
    std::vector<std::string> radial_lines;
    if (prefetch_bp8)
        radial_lines.emplace_back(
            "const PackedEdge current = pending;\n"
            "            if (slot + 1 < tile_count) pending = prefetch_edge(slot + 1);");
    for (int path : used_paths) {
        const std::string index = std::to_string(path);
        const std::string args = prefetch_bp8
            ? "current.address, current.bits[" + index + "]"
            : "packet, staged_pair[slot], staged_interval[slot]";
        radial_lines.push_back(
            std::string("                ")
            + (deferred ? "pipeline_r1_cubic_static" : "pipeline_r1_cubic")
            + "(" + args + ", staged_x[slot], " + index
            + (prefetch_bp8 ? "" : ", channel")
            + ", radial_value[" + index + "], radial_derivative[" + index + "]);");
    }
    const std::string radial_evaluation = join(radial_lines, "\n");
    // Forward one-slot prefetch: the next edge's sender-row (h1) loads and
    // its spline location resolve a slot ahead of the current contraction so
    // their global loads overlap the contraction's arithmetic.  The forward
    // is always rendered non-vectorized (the reverse variant is reset to
    // baseline), so the h1 offsets use the runtime resolver.  The coefficient
    // vectors are not prefetched and the arithmetic order is unchanged.
    std::vector<std::string> prefetch_decl_lines;
    std::vector<std::string> prefetch_first_lines;
    std::vector<std::string> prefetch_next_lines;
    std::vector<std::string> source_use_lines;
    for (int lm2 : used_source) {
        const std::string name = std::to_string(lm2);
        prefetch_decl_lines.push_back(
            "        Scalar prefetch_source_" + name + " = Scalar(0);");
        prefetch_first_lines.push_back(
            "            prefetch_source_" + name
            + " = h1[pipeline_r1_h1_offset(packet, first_source_row, "
            + name + ", channel)];");
        prefetch_next_lines.push_back(
            "                prefetch_source_" + name
            + " = h1[pipeline_r1_h1_offset(packet,"
            " staged_source_row[next_slot], " + name + ", channel)];");
        source_use_lines.push_back(
            "                const Scalar source_" + name
            + " = prefetch_source_" + name + ";");
    }
    const std::string forward_prefetch_decls =
        join(prefetch_decl_lines, "\n");
    const std::string forward_prefetch_first =
        join(prefetch_first_lines, "\n");
    const std::string forward_prefetch_next =
        join(prefetch_next_lines, "\n");
    const std::string forward_source_use = join(source_use_lines, "\n");
    std::vector<std::string> forward_radial_lines;
    if (is_forward) {
        forward_radial_lines.push_back(
            "#if defined(SYMMETRIX_R1_PACKED_BP8)\n"
            "                if constexpr (sizeof(radial_value[0]) == 4) {\n"
            "                    constexpr unsigned long long kScaleBytes =\n"
            "                        static_cast<unsigned long long>(((pipeline_r1_path_count * 16 + 63) / 64) * 64);\n"
            "                    constexpr unsigned long long kBlockBytes =\n"
            "                        kScaleBytes + static_cast<unsigned long long>(pipeline_r1_path_count)\n"
            "                            * static_cast<unsigned long long>(pipeline_r1_channels) * 8ULL;\n"
            "                    const int u_pair = __builtin_amdgcn_readfirstlane(pair);\n"
            "                    const int u_int = __builtin_amdgcn_readfirstlane(interval);\n"
            "                    const unsigned long long r1_addr =\n"
            "                        reinterpret_cast<unsigned long long>(packet.r1_coefficients)\n"
            "                        + static_cast<unsigned long long>(static_cast<long long>(u_pair)\n"
            "                            * packet.r1_intervals + u_int) * kBlockBytes;\n"
            "                    const r1_const_f32_ptr_t r1_sc = reinterpret_cast<r1_const_f32_ptr_t>(r1_addr);\n"
            "                    const uint2* r1_qb = reinterpret_cast<const uint2*>(r1_addr + kScaleBytes);");
        for (int path : used_paths)
            forward_radial_lines.push_back(
                std::string("                    pipeline_r1_cubic_at_bp8(r1_sc, r1_qb, ")
                + std::to_string(path) + ", channel, x, radial_value["
                + std::to_string(path) + "], radial_derivative["
                + std::to_string(path) + "]);");
        forward_radial_lines.push_back(
            "                } else {\n"
            "#endif\n"
            "                const long long r1_dense_functions =\n"
            "                    static_cast<long long>(pipeline_r1_path_count)\n"
            "                    * pipeline_r1_channels;\n"
            "                const float* r1_coeff_base = packet.r1_coefficients\n"
            "                    + ((static_cast<long long>(pair)\n"
            "                        * packet.r1_intervals + interval)\n"
            "                        * r1_dense_functions + channel) * 4;");
        for (int path : used_paths)
            forward_radial_lines.push_back(
                std::string("                pipeline_r1_cubic_at(r1_coeff_base + ")
                + std::to_string(path)
                + " * pipeline_r1_channels * 4, x,\n"
                "                    radial_value[" + std::to_string(path)
                + "], radial_derivative[" + std::to_string(path) + "]);");
        forward_radial_lines.push_back(
            "#if defined(SYMMETRIX_R1_PACKED_BP8)\n"
            "                }\n"
            "#endif");
    } else {
        for (int path : used_paths)
            forward_radial_lines.push_back(
                std::string("                pipeline_r1_cubic(packet, pair,"
                              " interval, x, ")
                + std::to_string(path)
                + ", channel, radial_value[" + std::to_string(path)
                + "], radial_derivative[" + std::to_string(path) + "]);");
    }
    const std::string forward_radial_evaluation =
        join(forward_radial_lines, "\n");
    const std::string forward_values =
        "                Scalar values[" + std::to_string(output_count)
        + "] = {};";
    std::vector<std::string> output_write_lines;
    if (!deferred) {
        std::set<int> output_l_values;
        for (const auto& component : program.outputs)
            output_l_values.insert(component.l);
        output_write_lines.push_back(
            "    const long long r1_phi_slab_row = receiver - packet.slab_row_begin;");
        output_write_lines.push_back(
            "    const long long r1_phi_slab_rows = static_cast<long long>(packet.slab_rows);");
        for (int l : output_l_values) {
            output_write_lines.push_back(
                "    const int r1_phi_offsets_" + std::to_string(l)
                + " = packet.phi_offsets[" + std::to_string(l) + "];");
            output_write_lines.push_back(
                "    const int r1_phi_paths_" + std::to_string(l)
                + " = packet.phi_paths[" + std::to_string(l) + "];");
        }
        for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
            const R1Component& component = program.outputs[lme];
            const std::string l = std::to_string(component.l);
            const std::string offset =
                "r1_phi_slab_rows * r1_phi_offsets_" + l
                + " * pipeline_r1_channels + (("
                "r1_phi_slab_row * " + std::to_string(2 * component.l + 1)
                + " + " + std::to_string(component.m) + ") * r1_phi_paths_" + l
                + " + " + std::to_string(component.local_path)
                + ") * pipeline_r1_channels + channel";
            output_write_lines.push_back(
                "    " + group_guard(GroupGuard::Runtime, component.l)
                + " packet.phi1[" + offset + "] = values["
                + std::to_string(lme) + "];");
        }
    } else {
        for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
            const R1Component& component = program.outputs[lme];
            const std::string offset =
                output_offset_static_expression(component);
            output_write_lines.push_back(
                "        " + group_guard(GroupGuard::Runtime, component.l)
                + " packet.phi1[" + offset + "] = values["
                + std::to_string(lme) + "];");
        }
    }
    const std::string output_writes = join(output_write_lines, "\n");
    std::vector<std::string> adjoint_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        const std::string offset = deferred
            ? output_offset_static_expression(component)
            : output_offset_expression(component);
        adjoint_lines.push_back(
            "        " + group_guard(GroupGuard::Runtime, component.l)
            + " receiver_adj[" + std::to_string(lme)
            + "] = packet.phi1_adj[" + offset + "];");
    }
    const std::string receiver_adjoint_loads = join(adjoint_lines, "\n");
    std::set<int> lm1_set;
    for (const auto& term : program.terms)
        lm1_set.insert(term.lm1);
    const std::vector<int> harmonic_lm1(lm1_set.begin(), lm1_set.end());
    std::vector<std::string> angular_declaration_lines;
    for (int lm1 : harmonic_lm1)
        angular_declaration_lines.push_back(
            "                Scalar angular_" + std::to_string(lm1)
            + " = Scalar(0);");
    const std::string angular_declarations =
        join(angular_declaration_lines, "\n");
    std::vector<std::string> angular_force_x_lines;
    std::vector<std::string> angular_force_y_lines;
    std::vector<std::string> angular_force_z_lines;
    for (int lm1 : harmonic_lm1) {
        angular_force_x_lines.push_back(
            "                local_force_x += angular_"
            + std::to_string(lm1) + " * gradients["
            + std::to_string(lm1) + "];");
        angular_force_y_lines.push_back(
            "                local_force_y += angular_"
            + std::to_string(lm1)
            + " * gradients[pipeline_r1_edge_harmonics + "
            + std::to_string(lm1) + "];");
        angular_force_z_lines.push_back(
            "                local_force_z += angular_"
            + std::to_string(lm1)
            + " * gradients[2 * pipeline_r1_edge_harmonics + "
            + std::to_string(lm1) + "];");
    }
    const std::string angular_force_x = join(angular_force_x_lines, "\n");
    const std::string angular_force_y = join(angular_force_y_lines, "\n");
    const std::string angular_force_z = join(angular_force_z_lines, "\n");
    const std::string forward_code = forward_terms(
        program, HarmonicRef::EdgeHarmonics, GroupGuard::Runtime);
    const std::string forward_stage_common =
        packed_forward
        ? "pipeline_r1_stage_common(packet, tile_begin + slot,"
          " &staged_source_row[slot], &staged_pair[slot],"
          " &staged_interval[slot], &staged_x[slot],"
          " staged_harmonics + slot * pipeline_r1_harmonics_slot_stride);"
        : "pipeline_r1_stage_common(packet, tile_begin + slot,"
          " &staged_source_row[slot], &staged_pair[slot],"
          " &staged_interval[slot], &staged_x[slot],"
          " staged_harmonics + slot * pipeline_r1_edge_harmonics);";
    const std::string forward_harmonics_stride =
        packed_forward ? "pipeline_r1_harmonics_slot_stride"
                       : "pipeline_r1_edge_harmonics";
    const bool hoisted_reverse = reverse_variant == "sparse_hoist"
        || reverse_variant == "sparse_hoist_v4"
        || reverse_variant == "upstream_full"
        || reverse_variant == "packed_edge";
    std::string reverse_accumulators;
    if (hoisted_reverse) {
        // Per-path radial-derivative staging: the deferred hs
        // accumulators are reduced once per path after all key groups, so
        // the spline derivative multiplies one product per path instead
        // of one per term.
        const std::string reverse_code = reverse_terms_hoisted(
            program, HarmonicRef::EdgeHarmonics, GroupGuard::Runtime);
        reverse_accumulators =
            "            Scalar radial_force = Scalar(0);\n"
            "            " + angular_declarations + "\n"
            "            " + hoist_declarations_text(used_paths) + "\n"
            "            " + reverse_code + "\n"
            "            " + hoist_finish_text(used_paths);
    } else {
        const std::string reverse_code =
            reverse_terms(program, GroupGuard::Runtime);
        reverse_accumulators =
            "            Scalar radial_force = Scalar(0);\n"
            "            " + angular_declarations + "\n"
            "            " + reverse_code;
    }
    std::string gradient_helpers;
    std::string stage_struct_align;
    std::string gradient_term_count_line;
    std::string stage_struct_fields;
    std::string reverse_stage_param;
    std::string reverse_stage_grad_call;
    std::string reverse_stage_locals;
    std::string reverse_stage_slot_pointer;
    std::string slot_gradient_pointer;
    std::string force_tail;
    if (deferred) {
        // Complete upstream force formulation on the vectorized staging
        // base: the hoisted key stream feeds per-lm adjoint products, the
        // 35 staged D-table terms (one per gradient term, coefficients
        // folded with the harmonic norms at render time) contract those
        // products into three gradient partials, and one packed butterfly
        // projects the partials tangentially once and issues the coalesced
        // force atomic triple.  Near-zero force elements fall outside the
        // measured ULP envelope (advisory tier for this declared pair);
        // absolute and relative criteria stay enforced.
        const DeferredForceEmission deferred_parts =
            deferred_force_emission(program, spline_points, prefetch_bp8);
        gradient_helpers = std::move(deferred_parts.gradient_helpers);
        stage_struct_align = "__align__(16) ";
        const bool use_tile_deferred_force =
            avoid_fp32_force_atomics && !warp_rows && !is_forward
            && (program.channels == 64 || program.channels == 128);
        const int deferred_stage_cap =
            (use_tile_deferred_force && program.channels == 128) ? 56 : 64;
        gradient_term_count_line = cap_deferred_stage_tile
            ? "\nconstexpr int pipeline_r1_reverse_stage_tile ="
              " pipeline_r1_edge_tile > " + std::to_string(deferred_stage_cap)
              + " ? " + std::to_string(deferred_stage_cap)
              + " : pipeline_r1_edge_tile;"
            : "";
        // The per-edge folded D-table stages parallel at tile top with
        // `pipeline_r1_reverse_stage_tile` capped at 64: every edge computes
        // solid harmonics once (no refill loop and only 2 barriers per 64
        // edges) while holding PipelineR1Stage at 16 KiB (64 * (32 + 80 +
        // 144) B) so both sm_120 (100 KiB/SM) and sm_80 (164 KiB/SM) keep
        // four resident blocks/SM with headroom for L1.
        stage_struct_fields =
            "    float grad_terms[\n"
            "        " + stage_tile_expr
            + " * pipeline_r1_grad_terms_padded];"
            + (use_tile_deferred_force && program.channels == 128
                ? "\n    float tile_force[" + stage_tile_expr + " * 6];"
                : "");
        reverse_stage_param = "grad_terms_slot";
        reverse_stage_grad_call =
            "    const float edge_weight = packet.edge_weights != nullptr\n"
            "        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;\n"
            "    pipeline_r1_stage_grad_terms(ux, uy, uz, 1.0f/r,\n"
            "        harmonics_slot, grad_terms_slot, edge_weight);";
        reverse_stage_locals =
            "        float* staged_grad_terms = staged.grad_terms;";
        reverse_stage_slot_pointer =
            "staged_grad_terms + slot"
            " * pipeline_r1_grad_terms_padded";
        slot_gradient_pointer = deferred_parts.slot_gradient_pointer;
        // The slot contraction reads the staged D-table directly and the
        // packed butterfly issues the force atomic triple; the only two
        // barriers per tile are the stager's publication pair around the
        // slot loop (upstream k_Phi1_reverse's schedule).
        if (use_tile_deferred_force) {
            const std::string wave_store = program.channels == 128
                ? "                if ((threadIdx.x & 63) < 3) {\n"
                  "                    staged.tile_force[slot * 6 + (threadIdx.x >> 6) * 3 + lane] = f_lane;\n"
                  "                }\n"
                : "                if ((threadIdx.x & 63) < 3) {\n"
                  "                    float* dst = packet.directed_forces + 3 * edge + lane;\n"
                  "                    if (AllGroups) { *dst += f_lane; } else { atomicAdd(dst, f_lane); }\n"
                  "                }\n";
            force_tail =
                "            Scalar angular_grad_x = Scalar(0);\n"
                "            Scalar angular_grad_y = Scalar(0);\n"
                "            Scalar angular_grad_z = Scalar(0);\n"
                + join(deferred_parts.dt_lines, "\n")
                + "\n            {\n"
                  "                const int lane = threadIdx.x & 31;\n"
                  "                const bool hi = lane & 16;\n"
                  "                const bool b8 = lane & 8;\n"
                  "                const float p = (hi ? angular_grad_z : radial_force) + __shfl_xor_sync(~0ull, hi ? radial_force : angular_grad_z, 16, 32);\n"
                  "                const float q = (hi ? angular_grad_y : angular_grad_x) + __shfl_xor_sync(~0ull, hi ? angular_grad_x : angular_grad_y, 16, 32);\n"
                  "                float c = (b8 ? q : p) + __shfl_xor_sync(~0ull, b8 ? p : q, 8, 32);\n"
                  "                c += __shfl_xor_sync(~0ull, c, 4, 32);\n"
                  "                c += __shfl_xor_sync(~0ull, c, 2, 32);\n"
                  "                c += __shfl_xor_sync(~0ull, c, 1, 32);\n"
                  "                const float A = __shfl_sync(~0ull, c, 0, 32);\n"
                  "                const float GX = __shfl_sync(~0ull, c, 8, 32);\n"
                  "                const float GZ = __shfl_sync(~0ull, c, 16, 32);\n"
                  "                const float GY = __shfl_sync(~0ull, c, 24, 32);\n"
                  "                const float ux_s = staged_ux[slot], uy_s = staged_uy[slot], uz_s = staged_uz[slot];\n"
                  "                const float ug = ux_s*GX + uy_s*GY + uz_s*GZ;\n"
                  "                float f_lane = 0.0f;\n"
                  "                if (lane < 3) {\n"
                  "                    const float u = lane == 0 ? ux_s : lane == 1 ? uy_s : uz_s;\n"
                  "                    const float g = lane == 0 ? GX : lane == 1 ? GY : GZ;\n"
                  "                    f_lane = -(A*u + g - u*ug);\n"
                  "                }\n"
                  "                f_lane += __shfl_xor(f_lane, 32, 64);\n"
                + wave_store
                + "            }";
        } else {
            force_tail =
                "            Scalar angular_grad_x = Scalar(0);\n"
                "            Scalar angular_grad_y = Scalar(0);\n"
                "            Scalar angular_grad_z = Scalar(0);\n"
                + join(deferred_parts.dt_lines, "\n")
                + "\n            pipeline_r1_warp_force(packet.directed_forces"
                  " + 3 * edge,\n"
                  "                radial_force, angular_grad_x,"
                  " angular_grad_y,\n"
                  "                angular_grad_z, staged_ux[slot],"
                  " staged_uy[slot],\n"
                  "                staged_uz[slot]);";
        }
    } else if (vectorized) {
        // Vectorized staging variant: the sparse_hoist adjoint algebra
        // with 128-bit shared-memory accesses.  The harmonics and the
        // dense per-lm tangential gradients stage and load as float4
        // groups (slot strides are float4 multiples, the stage struct is
        // 16-byte aligned), the harmonics are read once per edge into
        // registers, and the source-plane offsets resolve at compile
        // time.  Values and accumulation order are identical to
        // sparse_hoist; only the shared-memory instruction profile
        // changes, matching the upstream kernel's LDS/STS mix.
        gradient_helpers =
            std::string(
                "\n// Compile-time lm -> (l, magnetic) resolution for the"
                " source-plane offsets;\n"
                "// the baseline helper resolves the same mapping at"
                " runtime.\n")
            + (padded_slots
              ? std::string(
                  "// Padded slot strides: the harmonics slot and each\n"
                  "// gradient component plane round the live extent up\n"
                  "// to a float4 multiple so every 128-bit access stays\n"
                  "// in bounds and 16B aligned; the staging zero-fills\n"
                  "// the padding lanes.\n"
                  "constexpr int pipeline_r1_harmonics_slot_stride = "
                + std::to_string(harmonics_padding) + ";\n"
                  "constexpr int pipeline_r1_gradients_slot_stride = "
                + std::to_string(3 * gradient_padding) + ";\n"
                  "static_assert(pipeline_r1_harmonics_slot_stride % 4 == 0);\n"
                  "static_assert(\n"
                  "    pipeline_r1_harmonics_slot_stride\n"
                  "    >= pipeline_r1_edge_harmonics);\n"
                  "static_assert(pipeline_r1_gradients_slot_stride % 4 == 0);\n"
                  "\n")
              : "")
            + kH1OffsetStaticSource
            + "\n\n"
              "// Dense tangential-gradient staging with float4 stores:"
              " identical values\n"
              "// and ordering to pipeline_r1_staged_gradients, one"
              " 128-bit store per\n"
              "// four harmonics.\n"
            + (padded_slots
              ? std::string(
                  "__device__ __forceinline__ void"
                  " pipeline_r1_staged_gradients_v4(\n"
                  "    const float ux, const float uy, const float uz,"
                  " const float rinv,\n"
                  "    const float edge_weight, float* gradients)\n"
                  "{\n"
                  "    float g[3 * pipeline_r1_edge_harmonics];\n"
                  "    pipeline_r1_staged_gradients(ux, uy, uz, rinv,"
                  " edge_weight, g);\n"
                  "    float padded[3 * pipeline_r1_gradients_slot_stride]"
                  " = {};\n"
                  "#pragma unroll\n"
                  "    for (int lm = 0; lm < pipeline_r1_edge_harmonics;"
                  " ++lm) {\n"
                  "        padded[lm] = g[lm];\n"
                  "        padded[pipeline_r1_gradients_slot_stride + lm]\n"
                  "            = g[pipeline_r1_edge_harmonics + lm];\n"
                  "        padded[2 * pipeline_r1_gradients_slot_stride"
                  " + lm]\n"
                  "            = g[2 * pipeline_r1_edge_harmonics + lm];\n"
                  "    }\n"
                  "#pragma unroll\n"
                  "    for (int q = 0; q < 3 *"
                  " pipeline_r1_gradients_slot_stride / 4; ++q)\n"
                  "        *reinterpret_cast<float4*>(gradients + 4 * q)\n"
                  "            = make_float4(padded[4 * q], padded[4 * q + 1],"
                  " padded[4 * q + 2],\n"
                  "                padded[4 * q + 3]);\n"
                  "}\n")
              : std::string(
                  "__device__ __forceinline__ void"
                  " pipeline_r1_staged_gradients_v4(\n"
                  "    const float ux, const float uy, const float uz,"
                  " const float rinv,\n"
                  "    const float edge_weight, float* gradients)\n"
                  "{\n"
                  "    float g[3 * pipeline_r1_edge_harmonics];\n"
                  "    pipeline_r1_staged_gradients(ux, uy, uz, rinv,"
                  " edge_weight, g);\n"
                  "#pragma unroll\n"
                  "    for (int q = 0; q < 3 * pipeline_r1_edge_harmonics / 4;"
                  " ++q)\n"
                  "        *reinterpret_cast<float4*>(gradients + 4 * q)\n"
                  "            = make_float4(g[4 * q], g[4 * q + 1],"
                  " g[4 * q + 2], g[4 * q + 3]);\n"
                  "}\n"));
        stage_struct_align = "__align__(16) ";
        gradient_term_count_line = "";
        stage_struct_fields =
            padded_slots
            ? "    float gradients[\n"
              "        pipeline_r1_edge_tile *"
              " pipeline_r1_gradients_slot_stride];"
            : "    float gradients[\n"
              "        pipeline_r1_edge_tile * 3 * pipeline_r1_edge_harmonics];";
        reverse_stage_param = "gradients_slot";
        reverse_stage_grad_call =
            "    const float edge_weight = packet.edge_weights != nullptr\n"
            "        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;\n"
            "    pipeline_r1_staged_gradients_v4(ux, uy, uz, 1.0f/r,"
            " edge_weight, gradients_slot);";
        reverse_stage_locals =
            "        float* staged_gradients = staged.gradients;";
        reverse_stage_slot_pointer =
            padded_slots
            ? "staged_gradients + slot * pipeline_r1_gradients_slot_stride"
            : "staged_gradients + slot * 3 * pipeline_r1_edge_harmonics";
        slot_gradient_pointer = sh_loads_text(sh_groups) + "\n"
            + sh_register_declaration(edge_harmonics, sh_groups)
            + sh_init_text(sh_groups) + " };\n"
            + v4_gradient_pointer_text(edge_harmonics);
        force_tail =
            "            Scalar local_force_x = radial_force"
            " * staged_ux[slot];\n"
            "            Scalar local_force_y = radial_force"
            " * staged_uy[slot];\n"
            "            Scalar local_force_z = radial_force"
            " * staged_uz[slot];\n"
            "            " + angular_force_v4(program, 0) + "\n"
            "            " + angular_force_v4(program, 1) + "\n"
            "            " + angular_force_v4(program, 2) + "\n"
            "            local_force_x ="
            " pipeline_r1_warp_sum(local_force_x);\n"
            "            local_force_y ="
            " pipeline_r1_warp_sum(local_force_y);\n"
            "            local_force_z ="
            " pipeline_r1_warp_sum(local_force_z);\n"
            "            if ((threadIdx.x & 31) == 0) {\n"
            "                atomicAdd(packet.directed_forces"
            " + 3 * edge,\n"
            "                    -local_force_x);\n"
            "                atomicAdd(packet.directed_forces"
            " + 3 * edge + 1,\n"
            "                    -local_force_y);\n"
            "                atomicAdd(packet.directed_forces"
            " + 3 * edge + 2,\n"
            "                    -local_force_z);\n"
            "            }";
    } else {
        stage_struct_align = packed_forward ? "__align__(16) " : "";
        gradient_helpers =
            packed_forward
            ? (padded_slots
              ? std::string(
                  "// Padded harmonics slot stride: round_up(E, 4) floats\n"
                  "// keeps every per-slot access in bounds and 16B"
                  " aligned.\n"
                  "constexpr int pipeline_r1_harmonics_slot_stride = "
                + std::to_string(harmonics_padding) + ";\n"
                  "static_assert(pipeline_r1_harmonics_slot_stride % 4 == 0);\n"
                  "static_assert(\n"
                  "    pipeline_r1_harmonics_slot_stride\n"
                  "    >= pipeline_r1_edge_harmonics);\n")
              : std::string(
                  "constexpr int pipeline_r1_harmonics_slot_stride = 20;\n"))
            : "";
        gradient_term_count_line = "";
        stage_struct_fields =
            "    float gradients[\n"
            "        pipeline_r1_edge_tile * 3 * pipeline_r1_edge_harmonics];";
        reverse_stage_param = "gradients_slot";
        reverse_stage_grad_call =
            "    const float edge_weight = packet.edge_weights != nullptr\n"
            "        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;\n"
            "    pipeline_r1_staged_gradients(ux, uy, uz, 1.0f/r,"
            " edge_weight, gradients_slot);";
        reverse_stage_locals =
            "        float* staged_gradients = staged.gradients;";
        reverse_stage_slot_pointer =
            "staged_gradients + slot * 3 * pipeline_r1_edge_harmonics";
        slot_gradient_pointer =
            "            const float* gradients = staged_gradients\n"
            "                + slot * 3 * pipeline_r1_edge_harmonics;";
        force_tail =
            "            Scalar local_force_x = radial_force"
            " * staged_ux[slot];\n"
            "            Scalar local_force_y = radial_force"
            " * staged_uy[slot];\n"
            "            Scalar local_force_z = radial_force"
            " * staged_uz[slot];\n"
            "            " + angular_force_x + "\n"
            "            " + angular_force_y + "\n"
            "            " + angular_force_z + "\n"
            "            local_force_x ="
            " pipeline_r1_warp_sum(local_force_x);\n"
            "            local_force_y ="
            " pipeline_r1_warp_sum(local_force_y);\n"
            "            local_force_z ="
            " pipeline_r1_warp_sum(local_force_z);\n"
            "            if ((threadIdx.x & 31) == 0) {\n"
            "                atomicAdd(packet.directed_forces"
            " + 3 * edge,\n"
            "                    -local_force_x);\n"
            "                atomicAdd(packet.directed_forces"
            " + 3 * edge + 1,\n"
            "                    -local_force_y);\n"
            "                atomicAdd(packet.directed_forces"
            " + 3 * edge + 2,\n"
            "                    -local_force_z);\n"
            "            }";
    }
    if (is_forward) {
        gradient_helpers +=
            "#if defined(SYMMETRIX_R1_PACKED_BP8)\n\n"
            "typedef const __attribute__((address_space(4))) float* r1_const_f32_ptr_t;\n"
            "__device__ __forceinline__ void pipeline_r1_cubic_at_bp8(\n"
            "    const r1_const_f32_ptr_t scales, const uint2* qbase,\n"
            "    const int path, const int channel, const float x,\n"
            "    float& value, float& derivative)\n"
            "{\n"
            "    const r1_const_f32_ptr_t sp = scales + path * 4;\n"
            "    const float s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];\n"
            "    const uint2 q = qbase[path * pipeline_r1_channels + channel];\n"
            "    const float c0 = static_cast<float>(static_cast<int>(q.x) >> 11) * s0;\n"
            "    const float c2 = static_cast<float>(static_cast<int>(__builtin_amdgcn_alignbit(q.x, q.y, 11u)) >> 19) * s2;\n"
            "    const float c1 = static_cast<float>(static_cast<int>(q.y << 2u) >> 11) * s1;\n"
            "    const float c3 = static_cast<float>(static_cast<int>(q.y << 23u) >> 23) * s3;\n"
            "    value = fmaf(fmaf(fmaf(c3, x, c2), x, c1), x, c0);\n"
            "    derivative = 0.0f;\n"
            "}\n"
            "#endif\n"
            "\n// Flat-plane forward cubic from a precomputed per-slot coefficient base.\n"
            "__device__ __forceinline__ void pipeline_r1_cubic_at(\n"
            "    const float* coefficients, const float x,\n"
            "    float& value, float& derivative)\n"
            "{\n"
            "#if defined(__CUDACC__) || defined(__HIPCC__)\n"
            "    const float4 c = *reinterpret_cast<const float4*>(coefficients);\n"
            "    const float c0 = c.x;\n"
            "    const float c1 = c.y;\n"
            "    const float c2 = c.z;\n"
            "    const float c3 = c.w;\n"
            "#else\n"
            "    const float c0 = coefficients[0];\n"
            "    const float c1 = coefficients[1];\n"
            "    const float c2 = coefficients[2];\n"
            "    const float c3 = coefficients[3];\n"
            "#endif\n"
            "@@R1_CUBIC@@\n"
            "}\n";
    }
    // The forward kernel never reads a tangential gradient, so its stage
    // struct carries no reverse-only plane: the forward render drops the
    // ``gradients`` array the reverse still stages.  The reverse body is
    // sliced out of the forward render, so nothing in the forward emission
    // references the field.
    if (is_forward)
        stage_struct_fields = "";
    if (warp_rows)
        gradient_term_count_line =
            "\nconstexpr int pipeline_r1_warp_tile = "
            + std::to_string(staging_tile > 0 ? staging_tile : is_forward ? 4 : 3)
            + ";";
    const std::string namespace_text = r1_namespace_head(
        path_count, output_count, edge_tile, gradient_term_count_line,
        sn_norm_table(), sn_norm_c_table(), render_gradient_terms(),
        gradient_helpers, program.channels, program.edge_harmonics,
        program.source_harmonics,
        is_forward && schedule != R1RowSchedule::generic);
    std::string source = replace_all(
        kFlatPlaneTemplate, "@@THREADS@@", threads);
    source = replace_all(source, "@@HEAD@@", namespace_text);
    source = replace_all(
        source, "@@REVERSE_STAGE_PARAM@@", reverse_stage_param);
    source = replace_all(source, "@@STAGE_COMMON_CALL@@", stage_common_call);
    source = replace_all(
        source, "@@REVERSE_STAGE_GRAD_CALL@@", reverse_stage_grad_call);
    source = replace_all(source, "@@STAGE_STRUCT_ALIGN@@", stage_struct_align);
    // Sub-16 float4 slot layouts zero-fill the padded harmonics tail the
    // slot loads read; the historical 16-edge emission leaves the marker
    // empty (its padding is never read).
    const std::string harmonics_pad_zero =
        padded_slots && (vectorized || packed_forward)
        ? "    for (int lm = pipeline_r1_edge_harmonics;\n"
          "        lm < pipeline_r1_harmonics_slot_stride; ++lm)\n"
          "        harmonics_slot[lm] = 0.0f;\n"
        : "";
    source = replace_all(
        source, "@@HARMONICS_PAD_ZERO@@", harmonics_pad_zero);
    source = replace_all(source, "@@STAGE_TILE@@", stage_tile_expr);
    source = replace_all(source, "@@SLOT_UNROLL@@",
        unroll ? "        #pragma unroll " + std::to_string(unroll) + "\n" : "");
    // Linearize in 64 bits before transposing the row and warp axes.
    source = replace_all(source, "@@ROW_CHANNEL@@", warp_rows
        ? "const long long warp = " + warps + R"SRC(LL * blockIdx.x + threadIdx.x / 32;
    const long long receiver = packet.row_begin + warp % gridDim.x;
    const int channel = 32 * (warp / gridDim.x) + threadIdx.x % 32;)SRC"
        : R"SRC(const long long receiver = packet.row_begin
        + static_cast<long long>(blockIdx.x);
    const int channel = static_cast<int>(threadIdx.x);)SRC");
    source = replace_all(source, "@@STAGER@@",
        warp_rows ? "threadIdx.x % 32" : "threadIdx.x");
    source = replace_all(source, "@@BARRIER@@",
        warp_rows ? "__syncwarp();" : "__syncthreads();");
    const std::string reverse_tile_post =
        (avoid_fp32_force_atomics && deferred && !warp_rows && !is_forward
            && program.channels == 128)
        ? "\n        for (int idx_w = static_cast<int>(threadIdx.x);"
          " idx_w < tile_count * 3; idx_w += 128) {\n"
          "            const int slot_w = idx_w / 3;\n"
          "            const int comp = idx_w % 3;\n"
          "            const float* wf = staged.tile_force + slot_w * 6 + comp;\n"
          "            const float total_f = wf[0] + wf[3];\n"
          "            float* dst = packet.directed_forces + 3 * staged_edge[slot_w] + comp;\n"
          "            if (AllGroups) {\n"
          "                *dst += total_f;\n"
          "            } else {\n"
          "                atomicAdd(dst, total_f);\n"
          "            }\n"
          "        }\n"
          "        __syncthreads();"
        : "";
    source = replace_all(source, "@@REVERSE_TILE_POST@@", reverse_tile_post);
    source = replace_all(source, "@@REVERSE_SLOT_PRE@@", reverse_slot_pre);
    source = replace_all(source, "@@REVERSE_SLOT_POST@@", reverse_slot_post);
    source = replace_all(source, "@@STORAGE@@", warp_rows
        ? "__shared__ PipelineR1Stage storage[" + warps + R"SRC(];
    PipelineR1Stage& staged = storage[threadIdx.x / 32];)SRC"
        : "__shared__ PipelineR1Stage staged;");
    source = replace_all(
        source, "@@HARMONICS_ARRAY_EXTENT@@", harmonics_array_extent);
    source = replace_all(
        source, "@@STAGE_STRUCT_FIELDS@@", stage_struct_fields);
    source = replace_all(source, "@@FORWARD_VALUES@@", forward_values);
    source = replace_all(
        source, "@@FORWARD_STAGE_COMMON@@", forward_stage_common);
    source = replace_all(
        source, "@@FORWARD_HARMONICS_STRIDE@@", forward_harmonics_stride);
    source = replace_all(
        source, "@@FORWARD_PREFETCH_DECLS@@", forward_prefetch_decls);
    source = replace_all(
        source, "@@FORWARD_PREFETCH_FIRST@@", forward_prefetch_first);
    source = replace_all(
        source, "@@FORWARD_SOURCE_USE@@", forward_source_use);
    source = replace_all(
        source, "@@FORWARD_RADIAL_EVALUATION@@",
        forward_radial_evaluation);
    source = replace_all(
        source, "@@FORWARD_PREFETCH_NEXT@@", forward_prefetch_next);
    source = replace_all(
        source, "@@SOURCE_DECLARATIONS@@", source_declarations);
    source = replace_all(
        source, "@@RADIAL_DECLARATIONS@@", radial_declarations);
    source = replace_all(source, "@@RADIAL_EVALUATION@@", radial_evaluation);
    source = replace_all(source, "@@FORWARD_CODE@@", forward_code);
    source = replace_all(source, "@@OUTPUT_WRITES@@", output_writes);
    source = replace_all(
        source, "@@RECEIVER_ADJOINT_LOADS@@", receiver_adjoint_loads);
    source = replace_all(
        source, "@@REVERSE_SLICE_PRELUDE@@", reverse_slice_prelude);
    source = replace_all(source, "@@REVERSE_LOOP@@", reverse_loop);
    source = replace_all(
        source, "@@REVERSE_TILE_COUNT@@", reverse_tile_count);
    source = replace_all(
        source, "@@REVERSE_STAGE_LOCALS@@", reverse_stage_locals);
    source = replace_all(
        source, "@@REVERSE_EDGE_INDEX@@", reverse_edge_index);
    source = replace_all(
        source, "@@HARMONICS_SLOT_STRIDE@@", harmonics_slot_stride);
    source = replace_all(
        source, "@@REVERSE_STAGE_SLOT_POINTER@@",
        reverse_stage_slot_pointer);
    source = replace_all(
        source, "@@SLOT_GRADIENT_POINTER@@", slot_gradient_pointer);
    source = replace_all(
        source, "@@SOURCE_GRAD_DECLARATIONS@@", source_grad_declarations);
    source = replace_all(
        source, "@@REVERSE_ACCUMULATORS@@", reverse_accumulators);
    source = replace_all(
        source, "@@SOURCE_GRAD_STORES@@", source_grad_stores);
    source = replace_all(source, "@@FORCE_TAIL@@", force_tail);
    const std::string reverse_kernel_header =
        (packed_reverse && program.channels <= 128)
        ? "extern \"C\" __global__ __launch_bounds__(" + threads + ", 4)"
        : "extern \"C\" __global__ __launch_bounds__(" + threads + ")";
    source = replace_all(
        source, "@@REVERSE_KERNEL_HEADER@@", reverse_kernel_header);
    return source;
}

// foundation_pipeline_r1_codegen.py:1983-2080 (_r1_parts +
// render_r1_stage_kernels): one stage body with the shared prelude.  The
// forward stage never carries reverse-variant emission, so the reverse
// variant is reset before rendering regardless of the request.
constexpr const char* kR1ForwardGroupMarker =
    "void pipeline_r1_forward_group(";
constexpr const char* kR1ReverseGroupMarker =
    "void pipeline_r1_reverse_group(";
constexpr const char* kR1ForwardEntryMarker =
    "void symmetrix_foundation_r1_forward(";
constexpr const char* kR1ReverseEntryMarker =
    "void symmetrix_foundation_r1_reverse(";

std::string render_r1_stage_kernels_impl(
    const nlohmann::json& model, const std::string& stage, long long edge_tile,
    std::string reverse_variant, const std::string& forward_variant,
    R1RowSchedule schedule,
    int staging_tile, int unroll,
    R1ReverseSchedule reverse_schedule = R1ReverseSchedule::standard)
{
    if (stage == "r1_forward")
        reverse_variant = "baseline";
    const std::string source = render_r1_source_impl(
        model, edge_tile, reverse_variant, forward_variant,
        stage == "r1_forward", schedule, staging_tile, unroll,
        reverse_schedule);
    const std::string namespace_close = "} // namespace\n";
    const std::size_t namespace_end =
        source.find(namespace_close) + namespace_close.size();
    const std::size_t forward_group_marker =
        source.find(kR1ForwardGroupMarker);
    const std::size_t reverse_group_marker =
        source.find(kR1ReverseGroupMarker);
    const std::size_t forward_entry_marker =
        source.find(kR1ForwardEntryMarker);
    const std::size_t reverse_entry_marker =
        source.find(kR1ReverseEntryMarker);
    // The device group bodies are `template<bool AllGroups>` functions
    // (compile-time guard-free whole-graph fast path plus one runtime split
    // fallback), so each body starts at its template header.
    const std::string group_prefix = "template<bool AllGroups>";
    const std::size_t forward_group_start =
        source.rfind(group_prefix, forward_group_marker);
    const std::size_t reverse_group_start =
        source.rfind(group_prefix, reverse_group_marker);
    const std::string entry_prefix = "extern \"C\" __global__";
    const std::size_t forward_entry_start =
        source.rfind(entry_prefix, forward_entry_marker);
    const std::size_t reverse_entry_start =
        source.rfind(entry_prefix, reverse_entry_marker);
    if (namespace_end > forward_group_start)
        reject("R1 renderer layout is inconsistent");
    if (stage == "r1_forward")
        return source.substr(0, forward_group_start)
            + source.substr(
                   forward_group_start,
                   reverse_group_start - forward_group_start)
            + source.substr(
                   forward_entry_start,
                   reverse_entry_start - forward_entry_start);
    if (stage == "r1_reverse")
        return source.substr(0, forward_group_start)
            + source.substr(
                   reverse_group_start,
                   forward_entry_start - reverse_group_start)
            + source.substr(reverse_entry_start);
    reject("unknown R1 stage '" + stage + "'");
}

// The deterministic source-row reverse device body: the packed_edge
// arithmetic with whole-module's ownership.  One block per source row
// (blockIdx.x), one thread per channel; the block walks its incoming
// edges through the evaluator's source-row index in the index's order,
// accumulates each h1_adj element of the row in registers, and writes
// every element once — no atomicAdd touches h1_adj.  The angular groups
// run inside the block (the only instantiated template argument is
// Group = -1), and the per-edge force keeps the packed_edge numerics
// (the staged D-table, the deferred contraction, and the warp
// butterfly) with a deterministic multi-warp tail: each warp stages its
// three force components into a shared buffer indexed by slot parity,
// one barrier per edge slot, and one thread per component folds the
// warps in ascending warp order and adds once — no atomicAdd touches
// directed_forces.  The edge's receiver comes from a fixed binary
// search over the receiver CSR, so the walk's inputs depend on the
// graph only.  No Python oracle: the first C++ emission is the recorded
// contract.
const char* kR1RowDeterministicTemplate = R"TEMPLATE(@@HEAD@@
// The edge's receiver: the receiver CSR is an ascending prefix over
// edges grouped by receiver, so the owner is the unique row whose
// half-open range contains the edge.  A fixed binary search over that
// prefix keeps the resolved receiver independent of thread scheduling.
__device__ __forceinline__ int pipeline_r1_edge_receiver(
    const SymmetrixFoundationPipelineArgsV1 packet, const int edge)
{
    int low = 0;
    int high = static_cast<int>(packet.nodes);
    while (low + 1 < high) {
        const int mid = low + (high - low) / 2;
        if (packet.receiver_offsets[mid] <= edge)
            low = mid;
        else
            high = mid;
    }
    return low;
}

// The deterministic force tail's staging half: the same butterfly
// reduction as pipeline_r1_warp_force, but the lane triple stages the
// warp's three force components into shared memory instead of issuing
// its atomic — the block folds the warps in a fixed order afterwards.
__device__ __forceinline__ void pipeline_r1_warp_force_stage(
    float* partials, const Scalar a, const Scalar gx, const Scalar gy,
    const Scalar gz, const Scalar ux, const Scalar uy, const Scalar uz)
{
    const int lane = threadIdx.x & 31;
    const bool hi = lane & 16;
    const bool b8 = lane & 8;
    const float p = (hi ? gz : a) + __shfl_xor_sync(~0u, hi ? a : gz, 16);
    const float q = (hi ? gy : gx) + __shfl_xor_sync(~0u, hi ? gx : gy, 16);
    float c = (b8 ? q : p) + __shfl_xor_sync(~0u, b8 ? p : q, 8);
    c += __shfl_xor_sync(~0u, c, 4);
    c += __shfl_xor_sync(~0u, c, 2);
    c += __shfl_xor_sync(~0u, c, 1);
    const float A = __shfl_sync(~0u, c, 0);
    const float GX = __shfl_sync(~0u, c, 8);
    const float GZ = __shfl_sync(~0u, c, 16);
    const float GY = __shfl_sync(~0u, c, 24);
    const float ug = ux*GX + uy*GY + uz*GZ;
    if (lane < 3) {
        const float u = lane == 0 ? ux : lane == 1 ? uy : uz;
        const float g = lane == 0 ? GX : lane == 1 ? GY : GZ;
        partials[lane] = -(A*u + g - u*ug);
    }
}

// Reverse staging for the source-row walk: the compact edge identity,
// its receiver, and the same staged planes and D-table the packed_edge
// body stages, so the per-edge numerics stay the same terms.
__device__ __forceinline__ void pipeline_r1_stage_reverse_row(
    const SymmetrixFoundationPipelineArgsV1 packet, const int edge,
    const int receiver,
    int* edge_slot, int* receiver_slot, int* pair_slot, int* interval_slot,
    float* x_slot, float* ux_slot, float* uy_slot, float* uz_slot,
    float* harmonics_slot, float* grad_terms_slot)
{
    const long long offset = static_cast<long long>(4) * edge;
    const float ux = packet.geometry[offset];
    const float uy = packet.geometry[offset + 1];
    const float uz = packet.geometry[offset + 2];
    const float r = packet.geometry[offset + 3];
    // The source-row walk enumerates the window's global compact edges; the
    // stream's per-edge views start at the slab's edge origin, so the record
    // carries the slab-local edge.
    const long long local = static_cast<long long>(edge) - packet.slab_edge_begin;
    *edge_slot = static_cast<int>(local);
    *receiver_slot = receiver;
    *ux_slot = ux;
    *uy_slot = uy;
    *uz_slot = uz;
    *pair_slot = packet.pair_types[local];
    *interval_slot = packet.r1_spline_intervals[local];
    *x_slot = packet.r1_spline_coordinates[local];
    const float edge_weight = packet.edge_weights != nullptr
        ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
    pipeline_r1_stage_grad_terms(ux, uy, uz, 1.0f/r, harmonics_slot,
        grad_terms_slot, edge_weight);
}

struct __align__(16) PipelineR1RowStage {
    int edge[pipeline_r1_edge_tile];
    int receiver[pipeline_r1_edge_tile];
    int pair[pipeline_r1_edge_tile];
    int interval[pipeline_r1_edge_tile];
    float x[pipeline_r1_edge_tile];
    float ux[pipeline_r1_edge_tile];
    float uy[pipeline_r1_edge_tile];
    float uz[pipeline_r1_edge_tile];
    float harmonics[pipeline_r1_edge_tile * pipeline_r1_harmonics_slot_stride];
    float grad_terms[
        pipeline_r1_edge_tile * pipeline_r1_grad_terms_padded];
};

} // namespace

template<int Group> __device__ __forceinline__
void pipeline_r1_reverse_row_group(
    SymmetrixFoundationPipelineArgsV1 packet, PipelineR1RowStage& staged,
    const int* source_row_offsets, const int* source_row_edges)
{
    const int source_row = static_cast<int>(blockIdx.x);
    const int channel = static_cast<int>(threadIdx.x);
    if (source_row >= packet.nodes || channel >= pipeline_r1_channels)
        return;
    const float* h1 = packet.h1;
    float* h1_adj = packet.h1_adj;
    const int first = source_row_offsets[source_row];
    const int last = source_row_offsets[source_row + 1];
    // The deterministic force tail's staging buffer: one component
    // triple per warp per edge slot, double-buffered by slot parity;
    // the warp count is derived from the channel count, never a
    // literal.
    __shared__ float force_partials[2][pipeline_r1_channels / 32][3];

@@ROW_SOURCE_DECLARATIONS@@
@@ROW_ACCUMULATOR_LOADS@@
    for (int tile_begin = first; tile_begin < last;
         tile_begin += pipeline_r1_edge_tile) {
        int* staged_edge = staged.edge;
        int* staged_receiver = staged.receiver;
        int* staged_pair = staged.pair;
        int* staged_interval = staged.interval;
        float* staged_x = staged.x;
        float* staged_ux = staged.ux;
        float* staged_uy = staged.uy;
        float* staged_uz = staged.uz;
        float* staged_harmonics = staged.harmonics;
        float* staged_grad_terms = staged.grad_terms;
        const int tile_count = min(pipeline_r1_edge_tile, last - tile_begin);
        if (threadIdx.x < tile_count) {
            const int slot = static_cast<int>(threadIdx.x);
            const int edge = source_row_edges[tile_begin + slot];
            pipeline_r1_stage_reverse_row(packet, edge,
                pipeline_r1_edge_receiver(packet, edge),
                &staged_edge[slot], &staged_receiver[slot],
                &staged_pair[slot], &staged_interval[slot],
                &staged_x[slot], &staged_ux[slot], &staged_uy[slot],
                &staged_uz[slot],
                staged_harmonics + slot * pipeline_r1_harmonics_slot_stride,
                staged_grad_terms + slot * pipeline_r1_grad_terms_padded);
        }
        __syncthreads();
        for (int slot = 0; slot < tile_count; ++slot) {
            const int edge = staged_edge[slot];
            const int receiver = staged_receiver[slot];
            float receiver_adj[pipeline_r1_output_components];
@@RECEIVER_ADJOINT_LOADS@@
@@SOURCE_GRAD_DECLARATIONS@@
@@RADIAL_DECLARATIONS@@
@@RADIAL_EVALUATION@@
            const float* edge_harmonics = staged_harmonics
                + slot * pipeline_r1_harmonics_slot_stride;
@@SLOT_GRADIENT_POINTER@@
@@REVERSE_ACCUMULATORS@@
@@ROW_ACCUMULATION@@
@@FORCE_TAIL@@
        }
        __syncthreads();
    }
@@ROW_ACCUMULATOR_STORES@@
}

extern "C" __global__ __launch_bounds__(@@THREADS@@)
void symmetrix_foundation_r1_reverse(
    SymmetrixFoundationPipelineArgsV1 packet,
    const int* source_row_offsets, const int* source_row_edges)
{
    __shared__ PipelineR1RowStage staged;
    // One block per source row owns the row's h1_adj elements and the
    // angular groups run inside the block, so a grid-y beyond one must
    // not multiply writers: only the first y block walks the row.
    if (blockIdx.y != 0)
        return;
    // The same ownership holds along grid-z: the launch identity freezes
    // max_receiver_split = 1 for this variant today, and a future
    // receiver split must not multiply the row's writers either.
    if (blockIdx.z != 0)
        return;
    pipeline_r1_reverse_row_group<-1>(
        packet, staged, source_row_offsets, source_row_edges);
}
)TEMPLATE";

std::string render_r1_reverse_deterministic_device_impl(
    const nlohmann::json& model, long long edge_tile)
{
    if (!model.is_object())
        reject("foundation R1 model data must be a mapping");
    if (edge_tile != 64 && edge_tile != 128)
        reject("foundation R1 edge tile must be 64 or 128");
    const R1Program program = static_program(model);
    const long long path_count =
        static_cast<long long>(program.paths.size());
    const long long output_count =
        static_cast<long long>(program.outputs.size());
    const std::vector<int>& used_source = program.used_source;
    const std::vector<int>& used_paths = program.used_paths;
    std::set<int> lm1_set;
    for (const auto& term : program.terms)
        lm1_set.insert(term.lm1);
    const std::vector<int> harmonic_lm1(lm1_set.begin(), lm1_set.end());
    const long long spline_points = r1_spline_points(model);
    const DeferredForceEmission deferred =
        deferred_force_emission(program, spline_points);
    // The per-slot line pieces reuse the flat deferred emission text, so
    // the per-edge arithmetic is the packed_edge arithmetic verbatim;
    // only the ownership changes: the block's row is the source row, the
    // receiver is per edge, and the force tail stages the warp partials
    // and folds them in a fixed warp order instead of the atomic triple.
    const auto source_offset = [](int lm2) {
        return "pipeline_r1_h1_offset_static<" + std::to_string(lm2)
            + ">(packet, source_row, channel)";
    };
    std::vector<std::string> row_source_lines;
    for (int lm2 : used_source)
        row_source_lines.push_back(
            "        const Scalar source_" + std::to_string(lm2)
            + " = h1[" + source_offset(lm2) + "];");
    std::vector<std::string> row_load_lines;
    for (int lm2 : used_source)
        row_load_lines.push_back(
            "        Scalar row_grad_" + std::to_string(lm2)
            + " = h1_adj[" + source_offset(lm2) + "];");
    std::vector<std::string> adjoint_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        adjoint_lines.push_back(
            "            if constexpr (Group < 0 || Group == "
            + std::to_string(component.l) + ") receiver_adj["
            + std::to_string(lme) + "] = packet.phi1_adj["
            + output_offset_static_expression(component) + "];");
    }
    std::vector<std::string> source_grad_lines;
    for (int lm2 : used_source)
        source_grad_lines.push_back(
            "            Scalar source_grad_" + std::to_string(lm2)
            + " = Scalar(0);");
    const std::string radial_declarations =
        "                Scalar radial_value[pipeline_r1_path_count];\n"
        "                Scalar radial_derivative[pipeline_r1_path_count];";
    std::vector<std::string> radial_lines;
    for (int path : used_paths)
        radial_lines.push_back(
            "                pipeline_r1_cubic_static(packet,"
            " staged_pair[slot], staged_interval[slot],"
            " staged_x[slot], " + std::to_string(path)
            + ", channel, radial_value[" + std::to_string(path)
            + "], radial_derivative[" + std::to_string(path) + "]);");
    std::vector<std::string> angular_declaration_lines;
    for (int lm1 : harmonic_lm1)
        angular_declaration_lines.push_back(
            "                Scalar angular_" + std::to_string(lm1)
            + " = Scalar(0);");
    const std::string angular_declarations =
        join(angular_declaration_lines, "\n");
    const std::string reverse_code =
        reverse_terms_hoisted(program, HarmonicRef::EdgeHarmonics);
    const std::string reverse_accumulators =
        "            Scalar radial_force = Scalar(0);\n"
        "            " + angular_declarations + "\n"
        "            " + hoist_declarations_text(used_paths) + "\n"
        "            " + reverse_code + "\n"
        "            " + hoist_finish_text(used_paths);
    std::vector<std::string> row_accumulation_lines;
    for (int lm2 : used_source)
        row_accumulation_lines.push_back(
            "            row_grad_" + std::to_string(lm2)
            + " += source_grad_" + std::to_string(lm2) + ";");
    std::vector<std::string> row_store_lines;
    for (int lm2 : used_source)
        row_store_lines.push_back(
            "        h1_adj[" + source_offset(lm2) + "] = row_grad_"
            + std::to_string(lm2) + ";");
    const std::string force_tail =
        "            Scalar angular_grad_x = Scalar(0);\n"
        "            Scalar angular_grad_y = Scalar(0);\n"
        "            Scalar angular_grad_z = Scalar(0);\n"
        + join(deferred.dt_lines, "\n")
        + "\n            pipeline_r1_warp_force_stage(\n"
          "                force_partials[slot & 1]"
          "[static_cast<int>(threadIdx.x) >> 5],\n"
          "                radial_force, angular_grad_x,"
          " angular_grad_y,\n"
          "                angular_grad_z, staged_ux[slot],"
          " staged_uy[slot],\n"
          "                staged_uz[slot]);\n"
          "            // One barrier per edge slot: it orders every"
          " warp's staging\n"
          "            // write before the fold reads it.  The buffer is"
          " indexed by\n"
          "            // slot parity, so a warp that runs ahead to the"
          " next slot\n"
          "            // writes the other parity's buffer and cannot"
          " overwrite\n"
          "            // what the fold still reads; to reach this"
          " slot's parity\n"
          "            // again it must first pass the next slot's"
          " barrier, which\n"
          "            // the fold threads reach only after this slot's"
          " fold has\n"
          "            // finished.\n"
          "            __syncthreads();\n"
          "            if (threadIdx.x < 3) {\n"
          "                // One thread per component folds the warps"
          " in\n"
          "                // ascending warp order and adds once: the"
          " writers of\n"
          "                // this edge's three force slots in this"
          " launch are\n"
          "                // this block's warps, and this fold is the"
          " last of\n"
          "                // them, so the add is a plain"
          " read-add-write.\n"
          "                const int component ="
          " static_cast<int>(threadIdx.x);\n"
          "                float total = force_partials[slot & 1][0]"
          "[component];\n"
          "                for (int warp = 1;"
          " warp < pipeline_r1_channels / 32;\n"
          "                     ++warp)\n"
          "                    total += force_partials[slot & 1][warp]"
          "[component];\n"
          "                packet.directed_forces[3 * edge + component]"
          " += total;\n"
          "            }";
    const std::string namespace_text = r1_namespace_head(
        path_count, output_count, edge_tile, "", sn_norm_table(),
        sn_norm_c_table(), render_gradient_terms(), deferred.gradient_helpers,
        program.channels, program.edge_harmonics, program.source_harmonics);
    std::string source = replace_all(kR1RowDeterministicTemplate,
        "@@THREADS@@", channel_launch_bound(program.channels));
    source = replace_all(source, "@@HEAD@@", namespace_text);
    source = replace_all(source, "@@ROW_SOURCE_DECLARATIONS@@",
        join(row_source_lines, "\n"));
    source = replace_all(
        source, "@@ROW_ACCUMULATOR_LOADS@@", join(row_load_lines, "\n"));
    source = replace_all(
        source, "@@RECEIVER_ADJOINT_LOADS@@", join(adjoint_lines, "\n"));
    source = replace_all(source, "@@SOURCE_GRAD_DECLARATIONS@@",
        join(source_grad_lines, "\n"));
    source = replace_all(
        source, "@@RADIAL_DECLARATIONS@@", radial_declarations);
    source = replace_all(
        source, "@@RADIAL_EVALUATION@@", join(radial_lines, "\n"));
    source = replace_all(
        source, "@@SLOT_GRADIENT_POINTER@@", deferred.slot_gradient_pointer);
    source = replace_all(
        source, "@@REVERSE_ACCUMULATORS@@", reverse_accumulators);
    source = replace_all(source, "@@ROW_ACCUMULATION@@",
        join(row_accumulation_lines, "\n"));
    source = replace_all(source, "@@ROW_ACCUMULATOR_STORES@@",
        join(row_store_lines, "\n"));
    source = replace_all(source, "@@FORCE_TAIL@@", force_tail);
    return source;
}
// ---------------------------------------------------------------------------
// Host baseline bodies (foundation_pipeline_r1_codegen.py:2086-2569)
// ---------------------------------------------------------------------------

std::string host_forward_template()
{
    return R"HFTEMPLATE(#include <cmath>

namespace {

using Scalar = float;

constexpr int pipeline_r1_channels = @@CHANNELS@@;
constexpr int pipeline_r1_edge_harmonics = @@EDGE_HARMONICS@@;
constexpr int pipeline_r1_path_count = @@PATH_COUNT@@;
constexpr int pipeline_r1_output_components = @@OUTPUT_COUNT@@;

static const float pipeline_r1_sh_norm[16] = {
    @@SN_NORM@@
};
static const float pipeline_r1_sn_norm_c[16] = {
    @@SN_NORM_C@@
};

static inline void pipeline_r1_solid_harmonics(
    const float x, const float y, const float z, float* s)
{
    const float xx = x*x;
    const float yy = y*y;
    const float zz = z*z;
    const float r2 = xx + yy + zz;
    const float f5 = 5.0f*zz - r2;
    s[0] = 1.0f;
@@SOLID_TAIL@@
}

static inline long long pipeline_r1_h1_offset(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int row, const int lm, const int channel)
{
    int l = 0;
    while ((l + 1) * (l + 1) <= lm) ++l;
    const int magnetic = lm - l * l;
    return static_cast<long long>(packet.nodes) * l * l
            * pipeline_r1_channels
        + (static_cast<long long>(row) * (2 * l + 1) + magnetic)
            * pipeline_r1_channels + channel;
}

static inline long long pipeline_r1_phi_offset(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const long long receiver, const int l, const int magnetic,
    const int path, const int channel)
{
    // The row slabs are sized by the packet's slab extent (the tile's row
    // count under the tiled walk; the graph everywhere else), so the global
    // receiver is addressed slab-locally inside the slab.
    const long long slab_row = receiver - packet.slab_row_begin;
    return static_cast<long long>(packet.slab_rows) * packet.phi_offsets[l]
            * pipeline_r1_channels
        + ((slab_row * (2 * l + 1) + magnetic) * packet.phi_paths[l] + path)
            * pipeline_r1_channels + channel;
}

template<int Group>
static void pipeline_r1_forward_write(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const long long receiver, const int channel, const Scalar* values)
{
@@OUTPUT_WRITES@@
}

static inline void pipeline_r1_cubic(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int pair, const int interval, const float x,
    const int path, const int channel,
    float& value, float& derivative)
{
    const long long functions = static_cast<long long>(
        pipeline_r1_path_count * pipeline_r1_channels);
    const long long function = static_cast<long long>(path)
        * pipeline_r1_channels + channel;
    const long long base = ((static_cast<long long>(pair)
        * packet.r1_intervals + interval) * functions + function) * 4;
    const float* coefficients = packet.r1_coefficients + base;
    const float c0 = coefficients[0];
    const float c1 = coefficients[1];
    const float c2 = coefficients[2];
    const float c3 = coefficients[3];
    value = c0 + x * (c1 + x * (c2 + x * c3));
    derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);
}

template<int Group>
static void pipeline_r1_forward_channel(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int channel, const int source_row, const int pair,
    const int interval, const float x,
    const float* edge_harmonics, const float* h1,
    Scalar* values)
{
@@SOURCE_DECLARATIONS@@
@@RADIAL_DECLARATIONS@@
@@RADIAL_EVALUATION@@
@@FORWARD_CODE@@
}

} // namespace

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1* packet_ptr)
{
    const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;
    const float* h1 = packet.h1;
    #pragma omp parallel for schedule(dynamic, 8)
    for (long long receiver = packet.row_begin;
         receiver < packet.row_begin + packet.row_count; ++receiver) {
        const int first = packet.receiver_offsets[receiver];
        const int last = packet.receiver_offsets[receiver + 1];
        Scalar values[pipeline_r1_channels * pipeline_r1_output_components] = {};
        float edge_harmonics[pipeline_r1_edge_harmonics];
        for (int edge = first; edge < last; ++edge) {
            // The stream's per-edge views start at the packet's slab edge
            // origin (zero under a declared window).
            const long long local = static_cast<long long>(edge)
                - packet.slab_edge_begin;
            const long long offset = static_cast<long long>(4) * local;
            const float ux = packet.geometry[offset];
            const float uy = packet.geometry[offset + 1];
            const float uz = packet.geometry[offset + 2];
            float s[pipeline_r1_edge_harmonics];
            pipeline_r1_solid_harmonics(uz, ux, uy, s);
            // Alchemical edge weight (a null field binds unity).
            const float edge_weight = packet.edge_weights != nullptr
                ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
            for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
                s[lm] = edge_weight * s[lm];
            for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
                edge_harmonics[lm] = pipeline_r1_sn_norm_c[lm] * s[lm];
            const int source_row = packet.source_rows[local];
            const int pair = packet.pair_types[local];
            const int interval = packet.r1_spline_intervals[local];
            const float x = packet.r1_spline_coordinates[local];
            for (int channel = 0; channel < pipeline_r1_channels; ++channel)
                pipeline_r1_forward_channel<-1>(
                    packet, channel, source_row, pair, interval, x,
                    edge_harmonics, h1,
                    values + static_cast<long long>(channel)
                        * pipeline_r1_output_components);
        }
        for (int channel = 0; channel < pipeline_r1_channels; ++channel)
            pipeline_r1_forward_write<-1>(
                packet, receiver, channel,
                values + static_cast<long long>(channel)
                    * pipeline_r1_output_components);
    }
}
)HFTEMPLATE";
}

std::string render_r1_forward_host_impl(const nlohmann::json& model)
{
    if (!model.is_object())
        reject("foundation R1 model data must be a mapping");
    const R1Program program = static_program(model);
    const long long path_count =
        static_cast<long long>(program.paths.size());
    const long long output_count =
        static_cast<long long>(program.outputs.size());
    std::vector<std::string> source_declaration_lines;
    for (int lm2 : program.used_source)
        source_declaration_lines.push_back(
            "        const Scalar source_" + std::to_string(lm2)
            + " = h1[pipeline_r1_h1_offset(packet, source_row, "
            + std::to_string(lm2) + ", channel)];");
    const std::string radial_declarations =
        "        Scalar radial_value[pipeline_r1_path_count];\n"
        "        Scalar radial_derivative[pipeline_r1_path_count];";
    std::vector<std::string> radial_lines;
    for (int path : program.used_paths)
        radial_lines.push_back(
            "        pipeline_r1_cubic(packet, pair, interval, x, "
            + std::to_string(path) + ", channel, radial_value["
            + std::to_string(path) + "], radial_derivative["
            + std::to_string(path) + "]);");
    std::vector<std::string> forward_lines;
    for (std::size_t lme = 0; lme < program.terms_by_lme.size(); ++lme)
        for (const std::size_t index : program.terms_by_lme[lme]) {
            const R1Term& term = program.terms[index];
            forward_lines.push_back(
                "            if constexpr (Group < 0 || Group == "
                + std::to_string(program.outputs[lme].l) + ") values["
                + std::to_string(lme) + "] += "
                + codegen::c_float(term.coefficient) + " * radial_value["
                + std::to_string(term.path) + "] * edge_harmonics["
                + std::to_string(term.lm1) + "] * source_"
                + std::to_string(term.lm2) + ";");
        }
    const std::string forward_code = forward_lines.empty()
        ? "            (void)values;"
        : join(forward_lines, "\n");
    std::vector<std::string> output_write_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        output_write_lines.push_back(
            "        if constexpr (Group < 0 || Group == "
            + std::to_string(component.l) + ") packet.phi1["
            + output_offset_expression(component)
            + "] = values[" + std::to_string(lme) + "];");
    }
    std::string source = host_forward_template();
    source = replace_all(
        source, "@@CHANNELS@@", std::to_string(program.channels));
    source = replace_all(
        source, "@@EDGE_HARMONICS@@",
        std::to_string(program.edge_harmonics));
    source = replace_all(
        source, "@@PATH_COUNT@@", std::to_string(path_count));
    source = replace_all(
        source, "@@OUTPUT_COUNT@@", std::to_string(output_count));
    source = replace_all(source, "@@SN_NORM@@", sn_norm_table());
    source = replace_all(source, "@@SN_NORM_C@@", sn_norm_c_table());
    source = replace_all(
        source, "@@SOLID_TAIL@@",
        solid_staging_lines(program.edge_harmonics, 1));
    source = replace_all(
        source, "@@OUTPUT_WRITES@@", join(output_write_lines, "\n"));
    source = replace_all(
        source, "@@SOURCE_DECLARATIONS@@",
        join(source_declaration_lines, "\n"));
    source = replace_all(
        source, "@@RADIAL_DECLARATIONS@@", radial_declarations);
    source = replace_all(
        source, "@@RADIAL_EVALUATION@@", join(radial_lines, "\n"));
    source = replace_all(source, "@@FORWARD_CODE@@", forward_code);
    return source;
}


std::string host_reverse_template()
{
    return R"HRTEMPLATE(#include <cmath>

namespace {

using Scalar = float;

constexpr int pipeline_r1_channels = @@CHANNELS@@;
constexpr int pipeline_r1_edge_harmonics = @@EDGE_HARMONICS@@;
constexpr int pipeline_r1_source_harmonics = @@SOURCE_HARMONICS@@;
constexpr int pipeline_r1_path_count = @@PATH_COUNT@@;
constexpr int pipeline_r1_output_components = @@OUTPUT_COUNT@@;

static const float pipeline_r1_sh_norm[16] = {
    @@SN_NORM@@
};
static const float pipeline_r1_sn_norm_c[16] = {
    @@SN_NORM_C@@
};
static const float pipeline_r1_mace_normalization =
    @@MACE_NORMALIZATION@@;

static inline void pipeline_r1_solid_harmonics(
    const float x, const float y, const float z, float* s)
{
    const float xx = x*x;
    const float yy = y*y;
    const float zz = z*z;
    const float r2 = xx + yy + zz;
    const float f5 = 5.0f*zz - r2;
    s[0] = 1.0f;
@@SOLID_TAIL@@
}

static inline void pipeline_r1_solid_gradients(
    const float* s, float* tdx, float* tdy, float* tdz)
{
@@GRADIENT_TERMS@@
}

static inline void pipeline_r1_staged_gradients(
    const float ux, const float uy, const float uz, const float rinv,
    const float edge_weight, float* gradients)
{
@@GRADIENT_S_DECL@@
    pipeline_r1_solid_harmonics(uz, ux, uy, s);
    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
        s[lm] = edge_weight * s[lm];
    float tdx[16] = {};
    float tdy[16] = {};
    float tdz[16] = {};
    pipeline_r1_solid_gradients(s, tdx, tdy, tdz);
    const float scale = pipeline_r1_mace_normalization * rinv;
    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm) {
        const float radial_sum =
            tdx[lm]*uz + tdy[lm]*ux + tdz[lm]*uy;
        gradients[0 * pipeline_r1_edge_harmonics + lm] = scale
            * pipeline_r1_sh_norm[lm] * (tdy[lm] - ux*radial_sum);
        gradients[1 * pipeline_r1_edge_harmonics + lm] = scale
            * pipeline_r1_sh_norm[lm] * (tdz[lm] - uy*radial_sum);
        gradients[2 * pipeline_r1_edge_harmonics + lm] = scale
            * pipeline_r1_sh_norm[lm] * (tdx[lm] - uz*radial_sum);
    }
}

static inline long long pipeline_r1_phi_offset(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const long long receiver, const int l, const int magnetic,
    const int path, const int channel)
{
    // The row slabs are sized by the packet's slab extent (the tile's row
    // count under the tiled walk; the graph everywhere else), so the global
    // receiver is addressed slab-locally inside the slab.
    const long long slab_row = receiver - packet.slab_row_begin;
    return static_cast<long long>(packet.slab_rows) * packet.phi_offsets[l]
            * pipeline_r1_channels
        + ((slab_row * (2 * l + 1) + magnetic) * packet.phi_paths[l] + path)
            * pipeline_r1_channels + channel;
}

static inline long long pipeline_r1_h1_offset(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int row, const int lm, const int channel)
{
    int l = 0;
    while ((l + 1) * (l + 1) <= lm) ++l;
    const int magnetic = lm - l * l;
    return static_cast<long long>(packet.nodes) * l * l
            * pipeline_r1_channels
        + (static_cast<long long>(row) * (2 * l + 1) + magnetic)
            * pipeline_r1_channels + channel;
}

static inline void pipeline_r1_cubic(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int pair, const int interval, const float x,
    const int path, const int channel,
    float& value, float& derivative)
{
    const long long functions = static_cast<long long>(
        pipeline_r1_path_count * pipeline_r1_channels);
    const long long function = static_cast<long long>(path)
        * pipeline_r1_channels + channel;
    const long long base = ((static_cast<long long>(pair)
        * packet.r1_intervals + interval) * functions + function) * 4;
    const float* coefficients = packet.r1_coefficients + base;
    const float c0 = coefficients[0];
    const float c1 = coefficients[1];
    const float c2 = coefficients[2];
    const float c3 = coefficients[3];
    value = c0 + x * (c1 + x * (c2 + x * c3));
    derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);
}

template<int Group>
static void pipeline_r1_reverse_channel(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const long long receiver, const int channel,
    const int source_row, const int pair, const int interval, const float x,
    const float ux, const float uy, const float uz,
    const float* edge_harmonics, const float* gradients,
    const float* h1, float* h1_adj,
    float& force_x, float& force_y, float& force_z)
{
    Scalar receiver_adj[pipeline_r1_output_components];
@@RECEIVER_ADJOINT_LOADS@@
@@SOURCE_DECLARATIONS@@
@@SOURCE_GRAD_DECLARATIONS@@
@@RADIAL_DECLARATIONS@@
@@RADIAL_EVALUATION@@
    Scalar radial_force = Scalar(0);
@@ANGULAR_DECLARATIONS@@
@@REVERSE_CODE@@
@@SOURCE_GRAD_STORES@@
    force_x += radial_force * ux;
    force_y += radial_force * uy;
    force_z += radial_force * uz;
@@ANGULAR_FORCE_X@@
@@ANGULAR_FORCE_Y@@
@@ANGULAR_FORCE_Z@@
}

} // namespace

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1* packet_ptr)
{
    const SymmetrixFoundationPipelineArgsV1& packet = *packet_ptr;
    const float* h1 = packet.h1;
    float* h1_adj = packet.h1_adj;
    #pragma omp parallel for schedule(dynamic, 8)
    for (long long receiver = packet.row_begin;
         receiver < packet.row_begin + packet.row_count; ++receiver) {
        const int first = packet.receiver_offsets[receiver];
        const int last = packet.receiver_offsets[receiver + 1];
        float edge_harmonics[pipeline_r1_edge_harmonics];
        float gradients[3 * pipeline_r1_edge_harmonics];
        for (int edge = first; edge < last; ++edge) {
            // The stream's per-edge views and the force slots share the
            // slab's edge origin: one slab-local edge indexes both.
            const long long local = static_cast<long long>(edge)
                - packet.slab_edge_begin;
            const long long offset = static_cast<long long>(4) * local;
            const float ux = packet.geometry[offset];
            const float uy = packet.geometry[offset + 1];
            const float uz = packet.geometry[offset + 2];
            const float r = packet.geometry[offset + 3];
            float s[pipeline_r1_edge_harmonics];
            pipeline_r1_solid_harmonics(uz, ux, uy, s);
            // Alchemical edge weight (a null field binds unity).
            const float edge_weight = packet.edge_weights != nullptr
                ? static_cast<float>(packet.edge_weights[local]) : 1.0f;
            for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
                s[lm] = edge_weight * s[lm];
            for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)
                edge_harmonics[lm] = pipeline_r1_sn_norm_c[lm] * s[lm];
            pipeline_r1_staged_gradients(ux, uy, uz, 1.0f/r, edge_weight, gradients);
            const int source_row = packet.source_rows[local];
            const int pair = packet.pair_types[local];
            const int interval = packet.r1_spline_intervals[local];
            const float x = packet.r1_spline_coordinates[local];
            float force_x = 0.0f;
            float force_y = 0.0f;
            float force_z = 0.0f;
            for (int channel = 0; channel < pipeline_r1_channels; ++channel)
                pipeline_r1_reverse_channel<-1>(
                    packet, receiver, channel, source_row, pair, interval, x,
                    ux, uy, uz, edge_harmonics, gradients, h1, h1_adj,
                    force_x, force_y, force_z);
            packet.directed_forces[3 * local]
                += -force_x;
            packet.directed_forces[3 * local + 1]
                += -force_y;
            packet.directed_forces[3 * local + 2]
                += -force_z;
        }
    }
}
)HRTEMPLATE";
}

std::string render_r1_reverse_host_impl(const nlohmann::json& model)
{
    if (!model.is_object())
        reject("foundation R1 model data must be a mapping");
    const R1Program program = static_program(model);
    const long long path_count =
        static_cast<long long>(program.paths.size());
    const long long output_count =
        static_cast<long long>(program.outputs.size());
    std::set<int> lm1_set;
    for (const auto& term : program.terms)
        lm1_set.insert(term.lm1);
    const std::vector<int> harmonic_lm1(lm1_set.begin(), lm1_set.end());
    std::vector<std::string> adjoint_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        adjoint_lines.push_back(
            "        if constexpr (Group < 0 || Group == "
            + std::to_string(component.l) + ") receiver_adj["
            + std::to_string(lme) + "] = packet.phi1_adj["
            + output_offset_expression(component) + "];");
    }
    std::vector<std::string> source_declaration_lines;
    for (int lm2 : program.used_source)
        source_declaration_lines.push_back(
            "        const Scalar source_" + std::to_string(lm2)
            + " = h1[pipeline_r1_h1_offset(packet, source_row, "
            + std::to_string(lm2) + ", channel)];");
    std::vector<std::string> source_grad_declaration_lines;
    for (int lm2 : program.used_source)
        source_grad_declaration_lines.push_back(
            "        Scalar source_grad_" + std::to_string(lm2)
            + " = Scalar(0);");
    std::vector<std::string> source_grad_store_lines;
    for (int lm2 : program.used_source)
        source_grad_store_lines.push_back(
            "        #pragma omp atomic update\n"
            "        h1_adj[pipeline_r1_h1_offset(packet, source_row, "
            + std::to_string(lm2) + ", channel)] += source_grad_"
            + std::to_string(lm2) + ";");
    const std::string radial_declarations =
        "        Scalar radial_value[pipeline_r1_path_count];\n"
        "        Scalar radial_derivative[pipeline_r1_path_count];";
    std::vector<std::string> radial_lines;
    for (int path : program.used_paths)
        radial_lines.push_back(
            "        pipeline_r1_cubic(packet, pair, interval, x, "
            + std::to_string(path) + ", channel, radial_value["
            + std::to_string(path) + "], radial_derivative["
            + std::to_string(path) + "]);");
    std::vector<std::string> angular_declaration_lines;
    for (int lm1 : harmonic_lm1)
        angular_declaration_lines.push_back(
            "        Scalar angular_" + std::to_string(lm1)
            + " = Scalar(0);");
    const std::string reverse_code = reverse_terms(program);
    std::vector<std::string> angular_force_x_lines;
    std::vector<std::string> angular_force_y_lines;
    std::vector<std::string> angular_force_z_lines;
    for (int lm1 : harmonic_lm1) {
        angular_force_x_lines.push_back(
            "        force_x += angular_" + std::to_string(lm1)
            + " * gradients[" + std::to_string(lm1) + "];");
        angular_force_y_lines.push_back(
            "        force_y += angular_" + std::to_string(lm1)
            + " * gradients[pipeline_r1_edge_harmonics + "
            + std::to_string(lm1) + "];");
        angular_force_z_lines.push_back(
            "        force_z += angular_" + std::to_string(lm1)
            + " * gradients[2 * pipeline_r1_edge_harmonics + "
            + std::to_string(lm1) + "];");
    }
    std::string source = host_reverse_template();
    source = replace_all(
        source, "@@CHANNELS@@", std::to_string(program.channels));
    source = replace_all(
        source, "@@EDGE_HARMONICS@@",
        std::to_string(program.edge_harmonics));
    source = replace_all(
        source, "@@SOURCE_HARMONICS@@",
        std::to_string(program.source_harmonics));
    // The gradient table reads all 16 s[] lanes; the truncated solid
    // staging leaves the shells above the declared count unwritten, so
    // only those shapes zero-fill (byte-identical emission at 16).
    source = replace_all(
        source, "@@GRADIENT_S_DECL@@",
        program.edge_harmonics < 16 ? "    float s[16] = {};"
                                    : "    float s[16];");
    source = replace_all(
        source, "@@PATH_COUNT@@", std::to_string(path_count));
    source = replace_all(
        source, "@@OUTPUT_COUNT@@", std::to_string(output_count));
    source = replace_all(source, "@@SN_NORM@@", sn_norm_table());
    source = replace_all(source, "@@SN_NORM_C@@", sn_norm_c_table());
    source = replace_all(
        source, "@@MACE_NORMALIZATION@@", g17f(kMaceHarmonicNormalization));
    source = replace_all(
        source, "@@SOLID_TAIL@@",
        solid_staging_lines(program.edge_harmonics, 1));
    source = replace_all(
        source, "@@GRADIENT_TERMS@@", render_gradient_terms());
    source = replace_all(
        source, "@@RECEIVER_ADJOINT_LOADS@@", join(adjoint_lines, "\n"));
    source = replace_all(
        source, "@@SOURCE_DECLARATIONS@@",
        join(source_declaration_lines, "\n"));
    source = replace_all(
        source, "@@SOURCE_GRAD_DECLARATIONS@@",
        join(source_grad_declaration_lines, "\n"));
    source = replace_all(
        source, "@@RADIAL_DECLARATIONS@@", radial_declarations);
    source = replace_all(
        source, "@@RADIAL_EVALUATION@@", join(radial_lines, "\n"));
    source = replace_all(
        source, "@@ANGULAR_DECLARATIONS@@",
        join(angular_declaration_lines, "\n"));
    source = replace_all(source, "@@REVERSE_CODE@@", reverse_code);
    source = replace_all(
        source, "@@SOURCE_GRAD_STORES@@",
        join(source_grad_store_lines, "\n"));
    source = replace_all(
        source, "@@ANGULAR_FORCE_X@@",
        join(angular_force_x_lines, "\n"));
    source = replace_all(
        source, "@@ANGULAR_FORCE_Y@@",
        join(angular_force_y_lines, "\n"));
    source = replace_all(
        source, "@@ANGULAR_FORCE_Z@@",
        join(angular_force_z_lines, "\n"));
    return source;
}

// ---------------------------------------------------------------------------
// EB-tiled host bodies (foundation_pipeline_r1_codegen.py:2572-3181)
// ---------------------------------------------------------------------------

struct EbKeyGroup {
    int index;
    int path;
    int lm2;
    std::map<int, std::vector<std::size_t>> chains;
};

// foundation_pipeline_r1_codegen.py:2572-2597 (_eb_key_groups).
std::vector<EbKeyGroup> eb_key_groups(const R1Program& program)
{
    std::map<std::pair<int, int>, std::map<int, std::vector<std::size_t>>>
        grouped;
    for (std::size_t index = 0; index < program.terms.size(); ++index) {
        const R1Term& term = program.terms[index];
        grouped[{term.path, term.lm2}][term.lm1].push_back(index);
    }
    std::vector<EbKeyGroup> ordered;
    int index = 0;
    for (const auto& [key, chains] : grouped) {
        EbKeyGroup group;
        group.index = index;
        group.path = key.first;
        group.lm2 = key.second;
        group.chains = chains;
        ordered.push_back(std::move(group));
        ++index;
    }
    return ordered;
}

// foundation_pipeline_r1_codegen.py:2600-2723 (_eb_common_head).
std::string eb_common_head(
    long long path_count, bool gradients, long long channels,
    int edge_harmonics, int source_harmonics)
{
    // The staged solid harmonics truncate to the declared edge harmonic
    // count; shells above it are never written, and the full 16-wide
    // gradient terms would otherwise read them uninitialized. Zero-fill
    // only below the historical bound so the default 16-edge emission
    // keeps its recorded bytes.
    const std::string gradient_staging_decl =
        edge_harmonics < 16 ? "    float s[16] = {};\n" : "    float s[16];\n";
    const std::string gradient_block = gradients
        ? std::string(
              "static inline void pipeline_r1_solid_gradients(\n"
              "    const float* s, float* tdx, float* tdy, float* tdz)\n"
              "{\n")
            + render_gradient_terms()
            + "\n"
              "}\n"
              "\n"
              "static inline void pipeline_r1_staged_gradients(\n"
              "    const float ux, const float uy, const float uz,"
              " const float rinv, const float edge_weight,\n"
              "    float* gradients)\n"
              "{\n"
        + gradient_staging_decl
        + "    pipeline_r1_solid_harmonics(uz, ux, uy, s);\n"
        + "    for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)\n"
          "        s[lm] = edge_weight * s[lm];\n"
              "    float tdx[16] = {};\n"
              "    float tdy[16] = {};\n"
              "    float tdz[16] = {};\n"
              "    pipeline_r1_solid_gradients(s, tdx, tdy, tdz);\n"
              "    const float scale = pipeline_r1_mace_normalization"
              " * rinv;\n"
              "    for (int lm = 0; lm < pipeline_r1_edge_harmonics;"
              " ++lm) {\n"
              "        const float radial_sum = tdx[lm]*uz + tdy[lm]*ux"
              " + tdz[lm]*uy;\n"
              "        gradients[0 * pipeline_r1_edge_harmonics + lm]"
              " = scale\n"
              "            * pipeline_r1_sh_norm[lm] * (tdy[lm]"
              " - ux*radial_sum);\n"
              "        gradients[1 * pipeline_r1_edge_harmonics + lm]"
              " = scale\n"
              "            * pipeline_r1_sh_norm[lm] * (tdz[lm]"
              " - uy*radial_sum);\n"
              "        gradients[2 * pipeline_r1_edge_harmonics + lm]"
              " = scale\n"
              "            * pipeline_r1_sh_norm[lm] * (tdx[lm]"
              " - uz*radial_sum);\n"
              "    }\n"
              "}\n"
        : "";
    // The EB bodies derive every harmonic width from the program: the
    // historical 16/4 counts are the qualified default only, and the gh
    // staging, gh loads/stores, and both scatters below are sized and
    // bound by these constants. The shape asserts ride along only off the
    // default so the recorded default emission stays byte-identical (the
    // r1_namespace_head pattern).
    const std::string shape_asserts =
        edge_harmonics != 16 || source_harmonics != 4
        ? "static_assert(pipeline_r1_edge_harmonics >= 1);\n"
          "static_assert(pipeline_r1_edge_harmonics <= 16);\n"
          "static_assert(pipeline_r1_source_harmonics >= 1);\n"
          "static_assert(pipeline_r1_source_harmonics <= 16);\n"
        : "";
    const std::string cubic_derivative_parameter =
        gradients ? ", float* deriv" : "";
    const std::string cubic_derivative_line =
        gradients
        ? "        deriv[w] = cc[4*w+1] + x * (2.0f * cc[4*w+2] + x"
          " * 3.0f * cc[4*w+3]);\n"
        : "";
    return "namespace {\n"
           "\n"
           "using Scalar = float;\n"
           "\n"
           "constexpr int pipeline_r1_channels = "
        + std::to_string(channels)
        + ";\n"
          "constexpr int pipeline_r1_edge_harmonics = "
        + std::to_string(edge_harmonics)
        + ";\n"
          "constexpr int pipeline_r1_source_harmonics = "
        + std::to_string(source_harmonics)
        + ";\n"
        + shape_asserts
        + "constexpr int pipeline_r1_path_count = "
        + std::to_string(path_count)
        + ";\n"
          "constexpr int pipeline_r1_v = 16;\n"
          "constexpr int pipeline_r1_chunks = pipeline_r1_channels"
          " / pipeline_r1_v;\n"
          "\n"
          "static const float pipeline_r1_sh_norm[16] = {\n"
          "    "
        + sn_norm_table()
        + "\n"
          "};\n"
          "static const float pipeline_r1_sn_norm_c[16] = {\n"
          "    "
        + sn_norm_c_table()
        + "\n"
          "};\n"
          "static const float pipeline_r1_mace_normalization =\n"
          "    "
        + g17f(kMaceHarmonicNormalization)
        + ";\n"
          "\n"
          "static inline void pipeline_r1_solid_harmonics(\n"
          "    const float x, const float y, const float z, float* s)\n"
          "{\n"
          "    const float xx = x*x;\n"
          "    const float yy = y*y;\n"
          "    const float zz = z*z;\n"
          "    const float r2 = xx + yy + zz;\n"
          "    const float f5 = 5.0f*zz - r2;\n"
          "    s[0] = 1.0f;\n"
        + solid_staging_lines(edge_harmonics, 1)
        + "\n}\n"
          "\n"
        + gradient_block
        + "\n"
          "// V-lane cubic over [pair][interval][path*C + channel][4].\n"
          "static inline void pipeline_r1_cubic_v(\n"
          "    const float* block, const int path, const int chunk,"
          " const float x,\n"
          "    float* value" + cubic_derivative_parameter + ")\n"
          "{\n"
          "    const long long lane4 = 4 * (static_cast<long long>(path)\n"
          "            * pipeline_r1_channels\n"
          "        + chunk * pipeline_r1_v);\n"
          "    const float* cc = block + lane4;\n"
          "#if defined(_OPENMP)\n"
          "#pragma omp simd\n"
          "#endif\n"
          "    for (int w = 0; w < pipeline_r1_v; ++w) {\n"
          "        value[w] = cc[4*w] + x * (cc[4*w+1] + x * (cc[4*w+2]"
          " + x * cc[4*w+3]));\n"
        + cubic_derivative_line
        + "    }\n"
          "}\n"
          "\n"
          "} // namespace\n";
}

// The shared helper namespace of both EB bodies
// (foundation_pipeline_r1_codegen.py:2802-2827). The h1 shell walk derives
// l = 0..2 from the declared source harmonics; for 4 source harmonics the
// emitted body is the historical l<=1 branch verbatim.
std::string eb_helper_namespace(int source_harmonics)
{
    const char* h1_body =
        source_harmonics <= 4
        ? "    const int l = lm2 < 1 ? 0 : 1;\n"
          "    const int magnetic = lm2 - l * l;\n"
        : "    int l = 0;\n"
          "    while ((l + 1) * (l + 1) <= lm2) ++l;\n"
          "    const int magnetic = lm2 - l * l;\n";
    return (
        std::string(R"EBHELP(namespace {

static inline long long pipeline_r1_h1_static(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const int row, const int lm2)
{
)EBHELP")
        + h1_body
        + R"EBHELP(    return static_cast<long long>(packet.nodes) * l * l
            * pipeline_r1_channels
        + (static_cast<long long>(row) * (2 * l + 1) + magnetic)
            * pipeline_r1_channels;
}

static inline long long pipeline_r1_phi_offset(
    const SymmetrixFoundationPipelineArgsV1& packet,
    const long long receiver, const int l, const int magnetic,
    const int path, const int channel)
{
    // The row slabs are sized by the packet's slab extent (the tile's row
    // count under the tiled walk; the graph everywhere else), so the global
    // receiver is addressed slab-locally inside the slab.
    const long long slab_row = receiver - packet.slab_row_begin;
    return static_cast<long long>(packet.slab_rows) * packet.phi_offsets[l]
            * pipeline_r1_channels
        + ((slab_row * (2 * l + 1) + magnetic) * packet.phi_paths[l] + path)
            * pipeline_r1_channels + channel;
}

} // namespace)EBHELP");
}

std::string render_r1_forward_eb_host_impl(const nlohmann::json& model)
{
    if (!model.is_object())
        reject("foundation R1 model data must be a mapping");
    const R1Program program = static_program(model);
    const long long path_count =
        static_cast<long long>(program.paths.size());
    const long long output_count =
        static_cast<long long>(program.outputs.size());
    const std::vector<int>& used_source = program.used_source;
    const std::vector<int>& used_paths = program.used_paths;

    std::vector<std::string> radial_tile_parts;
    for (int path : used_paths)
        radial_tile_parts.push_back(
            "Scalar r1_eb_r" + std::to_string(path)
            + "[pipeline_r1_channels];");
    std::vector<std::string> source_tile_parts;
    for (int lm2 : used_source)
        source_tile_parts.push_back(
            "Scalar r1_eb_h" + std::to_string(lm2)
            + "[pipeline_r1_channels];");
    std::vector<std::string> radial_eval_lines;
    for (int path : used_paths)
        radial_eval_lines.push_back(
            "                    for (int c = 0; c < pipeline_r1_chunks;"
            " ++c) pipeline_r1_cubic_v(cb, " + std::to_string(path)
            + ", c, x, r1_eb_r" + std::to_string(path)
            + " + c * pipeline_r1_v);");
    std::vector<std::string> source_base_lines;
    for (int lm2 : used_source)
        source_base_lines.push_back(
            "                    const float* hb" + std::to_string(lm2)
            + " = h1 + pipeline_r1_h1_static(packet, source_row, "
            + std::to_string(lm2) + ");");
    std::vector<std::string> source_load_lines;
    for (int lm2 : used_source)
        source_load_lines.push_back(
            "                    for (int ch = 0; ch <"
            " pipeline_r1_channels; ++ch) r1_eb_h" + std::to_string(lm2)
            + "[ch] = hb" + std::to_string(lm2) + "[ch];");
    std::vector<std::string> forward_vec_lines;
    for (std::size_t lme = 0; lme < program.terms_by_lme.size(); ++lme)
        for (const std::size_t index : program.terms_by_lme[lme]) {
            const R1Term& term = program.terms[index];
            forward_vec_lines.push_back(
                "                    #pragma omp simd"
                "\n                    for (int ch = 0; ch <"
                " pipeline_r1_channels; ++ch)"
                "\n                        acc[" + std::to_string(lme)
                + "][ch] += " + codegen::c_float(term.coefficient)
                + " * eh[" + std::to_string(term.lm1) + "] * r1_eb_r"
                + std::to_string(term.path) + "[ch] * r1_eb_h"
                + std::to_string(term.lm2) + "[ch];");
        }
    const std::string forward_vec = forward_vec_lines.empty()
        ? "                    (void)acc;"
        : join(forward_vec_lines, "\n");
    std::vector<std::string> phi_write_lines;
    for (long long lme = 0; lme < output_count; ++lme)
        phi_write_lines.push_back(
            "                for (int ch = 0; ch < pipeline_r1_channels;"
            " ++ch) packet.phi1[phi_row_" + std::to_string(lme)
            + " + ch] = acc[" + std::to_string(lme) + "][ch];");
    std::vector<std::string> phi_row_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        phi_row_lines.push_back(
            "                const long long phi_row_" + std::to_string(lme)
            + " = pipeline_r1_phi_offset(packet, receiver, "
            + std::to_string(component.l) + ", "
            + std::to_string(component.m) + ", "
            + std::to_string(component.local_path) + ", 0);");
    }
    return "#include <cmath>\n"
           "\n"
        + eb_common_head(path_count, false, program.channels,
                         program.edge_harmonics, program.source_harmonics)
        + "\n"
        + "\n"
        + eb_helper_namespace(program.source_harmonics)
        + "\n"
          "\n"
          "extern \"C\" void symmetrix_foundation_stage_launch_v1(\n"
          "    const SymmetrixFoundationPipelineArgsV1* packet_ptr)\n"
          "{\n"
          "    const SymmetrixFoundationPipelineArgsV1& packet ="
          " *packet_ptr;\n"
          "    const float* h1 = packet.h1;\n"
          "    const long long functions = static_cast<long long>(\n"
          "        pipeline_r1_path_count) * pipeline_r1_channels;\n"
          "    #pragma omp parallel\n"
          "    {\n"
          "        #pragma omp for schedule(dynamic, 1)\n"
          "        for (long long receiver = packet.row_begin;"
          " receiver < packet.row_begin\n"
          "            + packet.row_count; ++receiver) {\n"
          "            const int first ="
          " packet.receiver_offsets[receiver];\n"
          "            const int last ="
          " packet.receiver_offsets[receiver + 1];\n"
          "            Scalar acc["
        + std::to_string(output_count)
        + "][pipeline_r1_channels] = {};\n"
          "            for (int edge = first; edge < last; ++edge) {\n"
          "                // The stream's per-edge views start at the slab"
          " edge origin.\n"
          "                const long long local\n"
          "                    = static_cast<long long>(edge)"
          " - packet.slab_edge_begin;\n"
          "                const long long offset\n"
          "                    = static_cast<long long>(4) * local;\n"
          "                const float ux = packet.geometry[offset];\n"
          "                const float uy = packet.geometry[offset + 1];\n"
          "                const float uz = packet.geometry[offset + 2];\n"
          "                (void)ux; (void)uy;\n"
          "                float eh[pipeline_r1_edge_harmonics];\n"
          "                float s[pipeline_r1_edge_harmonics];\n"
          "                pipeline_r1_solid_harmonics(uz, ux, uy, s);\n"
          "                const float edge_weight = packet.edge_weights\n"
          "                    != nullptr\n"
          "                    ? static_cast<float>(\n"
          "                        packet.edge_weights[local]) : 1.0f;\n"
          "                for (int lm = 0; lm <"
          " pipeline_r1_edge_harmonics; ++lm)\n"
          "                    s[lm] = edge_weight * s[lm];\n"
          "                for (int lm = 0; lm <"
          " pipeline_r1_edge_harmonics; ++lm)\n"
          "                    eh[lm] = pipeline_r1_sn_norm_c[lm]"
          " * s[lm];\n"
          "                const int source_row ="
          " packet.source_rows[local];\n"
          "                const int pair = packet.pair_types[local];\n"
          "                const int interval ="
          " packet.r1_spline_intervals[local];\n"
          "                const float x ="
          " packet.r1_spline_coordinates[local];\n"
          "                const float* cb = packet.r1_coefficients\n"
          "                    + ((static_cast<long long>(pair)\n"
          "                        * packet.r1_intervals + interval) * functions)\n"
          "                        * 4;\n"
        + join(source_base_lines, "\n")
        + "\n                " + join(radial_tile_parts, " ") + " "
        + join(source_tile_parts, " ")
        + "\n"
        + join(radial_eval_lines, "\n")
        + "\n"
        + join(source_load_lines, "\n")
        + "\n"
        + forward_vec
        + "\n"
          "            }\n"
        + join(phi_row_lines, "\n")
        + "\n"
        + join(phi_write_lines, "\n")
        + "\n"
          "        }\n"
          "    }\n"
          "}\n";
}

// The host eb_tiled reverse body and its deterministic sibling. eb_tiled
// accumulates h1_adj under per-row spinlocks, so the addition order inside a
// source row follows thread timing. deterministic keeps every emitted
// arithmetic line and traverses a source-row CSR instead: each row has one
// writer, its edges are added in ascending edge index, and h1_adj is stored
// once per row. The CSR is rebuilt per launch because the packed ABI has no
// prepared-graph slot for it, which keeps the device ABI unchanged.
std::string render_r1_reverse_eb_host_impl(
    const nlohmann::json& model, const bool deterministic)
{
    if (!model.is_object())
        reject("foundation R1 model data must be a mapping");
    const R1Program program = static_program(model);
    const long long path_count =
        static_cast<long long>(program.paths.size());
    const long long output_count =
        static_cast<long long>(program.outputs.size());
    const std::vector<int>& used_source = program.used_source;
    const std::vector<int>& used_paths = program.used_paths;
    std::set<int> lm1_set;
    for (const auto& term : program.terms)
        lm1_set.insert(term.lm1);
    const std::vector<int> harmonic_lm1(lm1_set.begin(), lm1_set.end());
    const std::vector<EbKeyGroup> key_groups = eb_key_groups(program);

    // The deterministic body nests the per-chunk block one level deeper,
    // inside the per-edge loop of the source-row walk, than eb_tiled does.
    const std::string chunk_indent =
        deterministic ? "                    " : "                ";
    const std::string edge_indent = chunk_indent + "    ";

    std::vector<std::string> weight_decl_parts;
    for (const auto& group : key_groups)
        for (const auto& [lm1, chain] : group.chains) {
            (void)chain;
            weight_decl_parts.push_back(
                "Scalar kw_" + std::to_string(group.index) + "_"
                + std::to_string(lm1) + "[pipeline_r1_v];");
        }
    std::vector<std::string> weight_fold_lines;
    for (const auto& group : key_groups)
        for (const auto& [lm1, chain] : group.chains) {
            std::vector<std::string> sums;
            for (const std::size_t term_index : chain)
                sums.push_back(
                    codegen::c_float(
                        program.terms[term_index].coefficient)
                    + " * adj_"
                    + std::to_string(program.terms[term_index].lme)
                    + "[w]");
            weight_fold_lines.push_back(
                edge_indent + "for (int w = 0; w < pipeline_r1_v; ++w) kw_"
                + std::to_string(group.index)
                + "_" + std::to_string(lm1) + "[w] = " + join(sums, " + ")
                + ";");
        }
    std::vector<std::string> adj_tile_parts;
    for (long long lme = 0; lme < output_count; ++lme)
        adj_tile_parts.push_back(
            "Scalar adj_" + std::to_string(lme) + "[pipeline_r1_v];");
    std::vector<std::string> adj_load_lines;
    for (long long lme = 0; lme < output_count; ++lme)
        adj_load_lines.push_back(
            edge_indent + "for (int w = 0; w < pipeline_r1_v; ++w) adj_"
            + std::to_string(lme)
            + "[w] = packet.phi1_adj[phi_row_" + std::to_string(lme)
            + " + w];");
    std::vector<std::string> adj_row_lines;
    for (std::size_t lme = 0; lme < program.outputs.size(); ++lme) {
        const R1Component& component = program.outputs[lme];
        adj_row_lines.push_back(
            chunk_indent + "const long long phi_row_" + std::to_string(lme)
            + " = pipeline_r1_phi_offset(packet, receiver, "
            + std::to_string(component.l) + ", "
            + std::to_string(component.m) + ", "
            + std::to_string(component.local_path)
            + ", c * pipeline_r1_v);");
    }
    std::vector<std::string> radial_tile_parts;
    for (int path : used_paths)
        radial_tile_parts.push_back(
            "Scalar r1_eb_r" + std::to_string(path)
            + "[pipeline_r1_v];");
    std::vector<std::string> radial_scratch_parts;
    for (int path : used_paths)
        radial_scratch_parts.push_back(
            "Scalar r1_eb_rd" + std::to_string(path)
            + "[pipeline_r1_v];");
    std::vector<std::string> radial_eval_lines;
    for (int path : used_paths)
        radial_eval_lines.push_back(
            "                    pipeline_r1_cubic_v(cb, "
            + std::to_string(path) + ", c, x, r1_eb_r"
            + std::to_string(path) + ", r1_eb_rd" + std::to_string(path)
            + ");");
    std::vector<std::string> source_tile_parts;
    for (int lm2 : used_source)
        source_tile_parts.push_back(
            "Scalar r1_eb_h" + std::to_string(lm2)
            + "[pipeline_r1_v];");
    std::vector<std::string> source_base_lines;
    for (int lm2 : used_source)
        source_base_lines.push_back(
            "                    const float* hb" + std::to_string(lm2)
            + " = h1 + pipeline_r1_h1_static(packet, source_row, "
            + std::to_string(lm2) + ") + c * pipeline_r1_v;");
    std::vector<std::string> source_load_lines;
    for (int lm2 : used_source)
        source_load_lines.push_back(
            "                    for (int w = 0; w < pipeline_r1_v; ++w)"
            " r1_eb_h" + std::to_string(lm2) + "[w] = hb"
            + std::to_string(lm2) + "[w];");
    std::vector<std::string> gy_decl_parts;
    for (int lm1 : harmonic_lm1)
        gy_decl_parts.push_back(
            "Scalar gy_" + std::to_string(lm1)
            + "[pipeline_r1_v] = {};");
    std::vector<std::string> group_lines;
    for (const auto& group : key_groups) {
        const std::string index_text = std::to_string(group.index);
        group_lines.push_back(
            "                    Scalar s_" + index_text
            + "[pipeline_r1_v] = {};");
        group_lines.push_back(
            "                    Scalar hs_" + index_text
            + "[pipeline_r1_v] = {};");
        for (const auto& [lm1, chain] : group.chains) {
            (void)chain;
            group_lines.push_back(
                "                    for (int w = 0; w <"
                " pipeline_r1_v; ++w) {");
            group_lines.push_back(
                "                        const float rh_w = r1_eb_r"
                + std::to_string(group.path) + "[w] * r1_eb_h"
                + std::to_string(group.lm2) + "[w];");
            group_lines.push_back(
                "                        s_" + index_text + "[w] += kw_"
                + index_text + "_" + std::to_string(lm1) + "[w] * eh["
                + std::to_string(lm1) + "];");
            group_lines.push_back(
                "                        gy_" + std::to_string(lm1)
                + "[w] += kw_" + index_text + "_" + std::to_string(lm1)
                + "[w] * rh_w;");
            group_lines.push_back("                    }");
        }
        group_lines.push_back(
            "                    for (int w = 0; w < pipeline_r1_v; ++w)"
            " {");
        group_lines.push_back(
            "                        gh_plane[" + std::to_string(group.lm2)
            + "][w] += r1_eb_r" + std::to_string(group.path)
            + "[w] * s_" + index_text + "[w];");
        group_lines.push_back(
            "                        hs_" + index_text
            + "[w] += r1_eb_h" + std::to_string(group.lm2)
            + "[w] * s_" + index_text + "[w];");
        group_lines.push_back(
            "                        radial_grad[w] += r1_eb_rd"
            + std::to_string(group.path) + "[w] * hs_" + index_text
            + "[w];");
        group_lines.push_back("                    }");
    }
    // The per-edge ga staging holds the live angular slots plus one
    // radial slot; below the historical 16-edge bound both the stride
    // and the radial slot follow the declared count.  The default
    // emission stays byte-identical.
    const std::string eb_slots = program.edge_harmonics < 16
        ? "(pipeline_r1_edge_harmonics + 1)"
        : "17";
    const std::string eb_radial_slot = program.edge_harmonics < 16
        ? "pipeline_r1_edge_harmonics"
        : "16";
    // eb_tiled keeps one eb_slots*v angular adjoint block per edge of the
    // receiver (ga, indexed by the local edge) and writes each edge's
    // source-harmonic adjoint into its receiver-local gh; the deterministic
    // body keeps one block per worker (ga_edge, zeroed per edge) on the same
    // slot layout and accumulates the row.
    const std::string ga_store = deterministic
        ? " ga_edge["
        : " ga[(static_cast<long long>(" + eb_slots
          + " * pipeline_r1_v)) * local + ";
    const std::string gh_store = deterministic
        ? " row_adj["
        : " gh[(static_cast<long long>(local) *"
          " pipeline_r1_source_harmonics + ";
    const std::string gh_tail = deterministic
        ? " * pipeline_r1_channels + c * pipeline_r1_v + w] +="
        : ") * pipeline_r1_channels + c * pipeline_r1_v + w] =";
    std::vector<std::string> gy_store_lines;
    for (int lm1 : harmonic_lm1)
        gy_store_lines.push_back(
            "                    for (int w = 0; w < pipeline_r1_v; ++w)"
            + ga_store
            + std::to_string(lm1) + " * pipeline_r1_v + w] += gy_"
            + std::to_string(lm1) + "[w];");
    std::vector<std::string> gh_scatter_lines;
    for (int lm2 = 0; lm2 < program.source_harmonics; ++lm2)
        gh_scatter_lines.push_back(
            "                    for (int w = 0; w < pipeline_r1_v; ++w)"
            + gh_store + std::to_string(lm2) + gh_tail
            + " gh_plane[" + std::to_string(lm2) + "][w];");
    std::vector<std::string> angular_force_parts;
    for (int lm1 : harmonic_lm1)
        angular_force_parts.push_back(
            "                force[0] += gs[" + std::to_string(lm1)
            + "] * gradients[0 * pipeline_r1_edge_harmonics + "
            + std::to_string(lm1) + "];"
            "\n                force[1] += gs[" + std::to_string(lm1)
            + "] * gradients[1 * pipeline_r1_edge_harmonics + "
            + std::to_string(lm1) + "];"
            "\n                force[2] += gs[" + std::to_string(lm1)
            + "] * gradients[2 * pipeline_r1_edge_harmonics + "
            + std::to_string(lm1) + "];");

    if (deterministic) {
        return "#include <cmath>\n"
               "#include <vector>\n"
               "\n"
            + eb_common_head(path_count, true, program.channels,
                             program.edge_harmonics,
                             program.source_harmonics)
            + "\n"
            + "\n"
            + eb_helper_namespace(program.source_harmonics)
            + "\n"
              "\n"
              "extern \"C\" void symmetrix_foundation_stage_launch_v1(\n"
              "    const SymmetrixFoundationPipelineArgsV1* packet_ptr)\n"
              "{\n"
              "    const SymmetrixFoundationPipelineArgsV1& packet ="
              " *packet_ptr;\n"
              "    const float* h1 = packet.h1;\n"
              "    float* h1_adj = packet.h1_adj;\n"
              "    const long long functions = static_cast<long long>(\n"
              "        pipeline_r1_path_count) * pipeline_r1_channels;\n"
              "    // Source-row CSR over edges: every edge names exactly one\n"
              "    // source row, and a row's h1_adj slice has no other writer,\n"
              "    // so the row accumulator below needs neither a lock nor an\n"
              "    // atomic and adds its edges in ascending edge index order\n"
              "    // whatever the thread count or schedule.\n"
              "    // Tile window: only the window's compact edges enter the\n"
              "    // CSR and the row walk below; the clamped owner ranges\n"
              "    // enumerate exactly [edge_begin, edge_begin+edge_count)\n"
              "    // in ascending edge order, so the deterministic property\n"
              "    // is preserved and a row without window edges keeps its\n"
              "    // h1_adj slice untouched. The per-edge stream is\n"
              "    // slab-local, so source_rows is indexed from the slab's\n"
              "    // edge origin.\n"
              "    const long long edge_first = packet.edge_begin;\n"
              "    const long long edge_last = edge_first"
              " + packet.edge_count;\n"
              "    const long long edge_count = edge_last - edge_first;\n"
              "    std::vector<int> row_offsets(\n"
              "        static_cast<std::size_t>(packet.nodes) + 1, 0);\n"
              "    for (long long owner = 0; owner < packet.nodes; ++owner) {\n"
              "        const int first = packet.receiver_offsets[owner]\n"
              "                > edge_first\n"
              "            ? packet.receiver_offsets[owner]\n"
              "            : static_cast<int>(edge_first);\n"
              "        const int last = packet.receiver_offsets[owner + 1]\n"
              "                < edge_last\n"
              "            ? packet.receiver_offsets[owner + 1]\n"
              "            : static_cast<int>(edge_last);\n"
              "        for (int edge = first; edge < last; ++edge)\n"
              "            ++row_offsets[static_cast<std::size_t>("
              "packet.source_rows[edge"
              " - static_cast<int>(packet.slab_edge_begin)])"
              " + 1];\n"
              "    }\n"
              "    for (long long row = 0; row < packet.nodes; ++row)\n"
              "        row_offsets[row + 1] += row_offsets[row];\n"
              "    std::vector<int> row_edges(\n"
              "        static_cast<std::size_t>(edge_count));\n"
              "    std::vector<int> row_receivers(\n"
              "        static_cast<std::size_t>(edge_count));\n"
              "    {\n"
              "        std::vector<int> fill(\n"
              "            row_offsets.begin(), row_offsets.end() - 1);\n"
              "        for (long long owner = 0; owner < packet.nodes;"
              " ++owner) {\n"
              "            const int first =\n"
              "                packet.receiver_offsets[owner] > edge_first\n"
              "                ? packet.receiver_offsets[owner]\n"
              "                : static_cast<int>(edge_first);\n"
              "            const int last =\n"
              "                packet.receiver_offsets[owner + 1] < edge_last\n"
              "                ? packet.receiver_offsets[owner + 1]\n"
              "                : static_cast<int>(edge_last);\n"
              "            for (int edge = first; edge < last; ++edge) {\n"
              "                const int slot ="
              " fill[packet.source_rows[edge - static_cast<int>("
              "packet.slab_edge_begin)]]++;\n"
              "                row_edges[slot] = edge;\n"
              "                row_receivers[slot] = static_cast<int>(owner);\n"
              "            }\n"
              "        }\n"
              "    }\n"
              "    #pragma omp parallel\n"
              "    {\n"
              "        // One row's source-harmonic adjoint slice and one edge's\n"
              "        // angular adjoint per worker, reused across rows and\n"
              "        // edges.\n"
              "        Scalar row_adj[pipeline_r1_source_harmonics"
              " * pipeline_r1_channels];\n"
              "        Scalar ga_edge[" + eb_slots + " * pipeline_r1_v];\n"
              "        #pragma omp for schedule(dynamic, 1)\n"
              "        for (long long row = 0; row < packet.nodes; ++row) {\n"
              "            const int first = row_offsets[row];\n"
              "            const int last = row_offsets[row + 1];\n"
              "            if (first == last) continue;\n"
              "            const int source_row = static_cast<int>(row);\n"
              "            for (int lm2 = 0;\n"
              "                 lm2 < pipeline_r1_source_harmonics; ++lm2)\n"
              "                for (int ch = 0; ch < pipeline_r1_channels; ++ch)\n"
              "                    row_adj[lm2 * pipeline_r1_channels + ch]\n"
              "                        = h1_adj[pipeline_r1_h1_static(\n"
              "                            packet, source_row, lm2) + ch];\n"
              "            for (int slot = first; slot < last; ++slot) {\n"
              "                const int edge = row_edges[slot];\n"
              "                const long long receiver = row_receivers[slot];\n"
              "                // The stream's per-edge views start at the slab"
              " edge origin.\n"
              "                const long long local\n"
              "                    = static_cast<long long>(edge)"
              " - packet.slab_edge_begin;\n"
              "                const long long offset\n"
              "                    = static_cast<long long>(4) * local;\n"
              "                const float ux = packet.geometry[offset];\n"
              "                const float uy = packet.geometry[offset + 1];\n"
              "                const float uz = packet.geometry[offset + 2];\n"
              "                const float r = packet.geometry[offset + 3];\n"
              "                float eh[pipeline_r1_edge_harmonics];\n"
              "                float s[pipeline_r1_edge_harmonics];\n"
              "                pipeline_r1_solid_harmonics(uz, ux, uy, s);\n"
              "                const float edge_weight = packet.edge_weights\n"
              "                    != nullptr\n"
              "                    ? static_cast<float>(\n"
              "                        packet.edge_weights[local]) : 1.0f;\n"
              "                for (int lm = 0; lm <"
              " pipeline_r1_edge_harmonics; ++lm)\n"
              "                    s[lm] = edge_weight * s[lm];\n"
              "                for (int lm = 0; lm <"
              " pipeline_r1_edge_harmonics; ++lm)\n"
              "                    eh[lm] = pipeline_r1_sn_norm_c[lm] * s[lm];\n"
              "                const int pair = packet.pair_types[local];\n"
              "                const int interval ="
              " packet.r1_spline_intervals[local];\n"
              "                const float x ="
              " packet.r1_spline_coordinates[local];\n"
              "                const float* cb = packet.r1_coefficients\n"
              "                    + ((static_cast<long long>(pair)\n"
              "                        * packet.r1_intervals + interval) * functions)\n"
              "                        * 4;\n"
              "                for (int k = 0; k < " + eb_slots
              + " * pipeline_r1_v; ++k)\n"
              "                    ga_edge[k] = Scalar(0);\n"
              "                for (int c = 0; c < pipeline_r1_chunks; ++c) {\n"
            + join(adj_row_lines, "\n")
            + "\n                    " + join(adj_tile_parts, " ")
            + "\n"
            + join(adj_load_lines, "\n")
            + "\n                    " + join(weight_decl_parts, " ")
            + "\n"
            + join(weight_fold_lines, "\n")
            + "\n"
            + join(source_base_lines, "\n")
            + "\n                    " + join(radial_tile_parts, " ") + " "
            + join(radial_scratch_parts, " ") + " "
            + join(source_tile_parts, " ")
            + "\n"
            + join(radial_eval_lines, "\n")
            + "\n"
            + join(source_load_lines, "\n")
            + "\n"
              "                    Scalar gh_plane[pipeline_r1_source_harmonics]\n"
              "                        [pipeline_r1_v] = {};\n"
              "                    Scalar radial_grad[pipeline_r1_v] = {};\n"
              "                    " + join(gy_decl_parts, " ") + "\n"
            + join(group_lines, "\n")
            + "\n"
              "                    for (int w = 0; w < pipeline_r1_v; ++w)\n"
              "                        ga_edge[" + eb_radial_slot
              + " * pipeline_r1_v + w]\n"
              "                            += radial_grad[w];\n"
            + join(gy_store_lines, "\n")
            + "\n"
            + join(gh_scatter_lines, "\n")
            + "\n"
              "                }\n"
              "                float gradients[3 * pipeline_r1_edge_harmonics];\n"
              "                pipeline_r1_staged_gradients(\n"
              "                    ux, uy, uz, 1.0f / r, edge_weight, gradients);\n"
              "                Scalar gs[" + eb_slots + "] = {};\n"
              "                for (int lm = 0; lm < " + eb_slots + "; ++lm)\n"
              "                    for (int w = 0; w < pipeline_r1_v; ++w)\n"
              "                        gs[lm] += ga_edge[\n"
              "                            lm * pipeline_r1_v + w];\n"
              "                Scalar force[3] = { gs[" + eb_radial_slot
              + "] * ux, gs[" + eb_radial_slot + "] * uy,\n"
              "                    gs[" + eb_radial_slot + "] * uz };\n"
            + join(angular_force_parts, "\n")
            + "\n"
              "                for (int d = 0; d < 3; ++d)\n"
              "                    packet.directed_forces[\n"
              "                        3 * local + d]"
              " += -force[d];\n"
              "                (void)r;\n"
              "            }\n"
              "            for (int lm2 = 0;\n"
              "                 lm2 < pipeline_r1_source_harmonics; ++lm2)\n"
              "                for (int ch = 0; ch < pipeline_r1_channels; ++ch)\n"
              "                    h1_adj[pipeline_r1_h1_static(\n"
              "                        packet, source_row, lm2) + ch]\n"
              "                        = row_adj[lm2 * pipeline_r1_channels + ch];\n"
              "        }\n"
              "    }\n"
              "}\n";
    }
    return "#include <atomic>\n"
           "#include <cmath>\n"
           "#include <vector>\n"
           "\n"
        + eb_common_head(path_count, true, program.channels,
                         program.edge_harmonics, program.source_harmonics)
        + "\n"
        + "\n"
        + eb_helper_namespace(program.source_harmonics)
        + "\n"
          "\n"
          "extern \"C\" void symmetrix_foundation_stage_launch_v1(\n"
          "    const SymmetrixFoundationPipelineArgsV1* packet_ptr)\n"
          "{\n"
          "    const SymmetrixFoundationPipelineArgsV1& packet ="
          " *packet_ptr;\n"
          "    const float* h1 = packet.h1;\n"
          "    float* h1_adj = packet.h1_adj;\n"
          "    const long long functions = static_cast<long long>(\n"
          "        pipeline_r1_path_count) * pipeline_r1_channels;\n"
          "    // Per-row spinlocks for the h1_adj scatter: two receivers"
          " may share a\n"
          "    // source row, and each edge's full 128-wide row set moves"
          " under one\n"
          "    // lock acquisition.\n"
          "    std::vector<std::atomic_flag> row_locks(\n"
          "        static_cast<std::size_t>(packet.nodes));\n"
          "    #pragma omp parallel\n"
          "    {\n"
          "        std::vector<Scalar> gh, ga;\n"
          "        std::vector<float> harmonics;\n"
          "        #pragma omp for schedule(dynamic, 1)\n"
          "        for (long long receiver = packet.row_begin;"
          " receiver < packet.row_begin\n"
          "            + packet.row_count; ++receiver) {\n"
          "            const int first ="
          " packet.receiver_offsets[receiver];\n"
          "            const int last ="
          " packet.receiver_offsets[receiver + 1];\n"
          "            const int ne = last - first;\n"
          "            gh.resize(static_cast<std::size_t>(ne)\n"
          "                * pipeline_r1_source_harmonics * pipeline_r1_channels);\n"
          "            ga.assign(static_cast<std::size_t>(ne)\n"
          "                * " + eb_slots + " * pipeline_r1_v, Scalar(0));\n"
          "            harmonics.resize(static_cast<std::size_t>(ne)\n"
          "                * pipeline_r1_edge_harmonics);\n"
          "            for (int local = 0; local < ne; ++local) {\n"
          "                const long long edge = first + local - packet.slab_edge_begin;\n"
          "                const float* u = packet.geometry + 4 * edge;\n"
          "                float s[pipeline_r1_edge_harmonics];\n"
          "                pipeline_r1_solid_harmonics(u[2], u[0], u[1], s);\n"
          "                const float weight = packet.edge_weights != nullptr\n"
          "                    ? static_cast<float>(packet.edge_weights[edge]) : 1.0f;\n"
          "                float* eh = harmonics.data() + static_cast<std::size_t>(local)\n"
          "                    * pipeline_r1_edge_harmonics;\n"
          "                for (int lm = 0; lm < pipeline_r1_edge_harmonics; ++lm)\n"
          "                    eh[lm] = pipeline_r1_sn_norm_c[lm] * (weight * s[lm]);\n"
          "            }\n"
          "            for (int c = 0; c < pipeline_r1_chunks; ++c) {\n"
        + join(adj_row_lines, "\n")
        + "\n                " + join(adj_tile_parts, " ")
        + "\n"
        + join(adj_load_lines, "\n")
        + "\n                " + join(weight_decl_parts, " ")
        + "\n"
        + join(weight_fold_lines, "\n")
        + "\n"
          "                for (int local = 0; local < ne; ++local) {\n"
          "                    const int edge = first + local;\n"
          "                    // The stream's per-edge views start at the"
          " slab edge origin.\n"
          "                    const long long local_edge\n"
          "                        = static_cast<long long>(edge)"
          " - packet.slab_edge_begin;\n"
          "                    const float* eh = harmonics.data()\n"
          "                        + static_cast<std::size_t>(local) * pipeline_r1_edge_harmonics;\n"
          "                    const int source_row ="
          " packet.source_rows[local_edge];\n"
          "                    const int pair ="
          " packet.pair_types[local_edge];\n"
          "                    const int interval ="
          " packet.r1_spline_intervals[local_edge];\n"
          "                    const float x ="
          " packet.r1_spline_coordinates[local_edge];\n"
          "                    const float* cb = packet.r1_coefficients\n"
          "                        + ((static_cast<long long>(pair)\n"
          "                            * packet.r1_intervals + interval)"
          " * functions)\n"
          "                            * 4;\n"
        + join(source_base_lines, "\n")
        + "\n                    " + join(radial_tile_parts, " ") + " "
        + join(radial_scratch_parts, " ") + " "
        + join(source_tile_parts, " ")
        + "\n"
        + join(radial_eval_lines, "\n")
        + "\n"
        + join(source_load_lines, "\n")
        + "\n"
          "                    Scalar gh_plane[pipeline_r1_source_harmonics]\n"
          "                        [pipeline_r1_v] = {};\n"
          "                    Scalar radial_grad[pipeline_r1_v] = {};\n"
          "                    " + join(gy_decl_parts, " ") + "\n"
        + join(group_lines, "\n")
        + "\n"
          "                    for (int w = 0; w < pipeline_r1_v; ++w)\n"
          "                        ga[(static_cast<long long>(" + eb_slots
          + " * pipeline_r1_v))\n"
          "                            * local + " + eb_radial_slot
          + " * pipeline_r1_v + w]\n"
          "                            += radial_grad[w];\n"
        + join(gy_store_lines, "\n")
        + "\n"
        + join(gh_scatter_lines, "\n")
        + "\n"
          "                }\n"
          "            }\n"
          "            for (int local = 0; local < ne; ++local) {\n"
          "                const int edge = first + local;\n"
          "                const long long local_edge\n"
          "                    = static_cast<long long>(edge)"
          " - packet.slab_edge_begin;\n"
          "                const long long offset\n"
          "                    = static_cast<long long>(4) * local_edge;\n"
          "                const float ux = packet.geometry[offset];\n"
          "                const float uy = packet.geometry[offset + 1];\n"
          "                const float uz = packet.geometry[offset + 2];\n"
          "                const float r = packet.geometry[offset + 3];\n"
          "                float gradients[3 * pipeline_r1_edge_harmonics];\n"
          "                const float edge_weight = packet.edge_weights\n"
          "                    != nullptr\n"
          "                    ? static_cast<float>(\n"
          "                        packet.edge_weights[local_edge]) : 1.0f;\n"
          "                pipeline_r1_staged_gradients(\n"
          "                    ux, uy, uz, 1.0f / r, edge_weight, gradients);\n"
          "                Scalar gs[" + eb_slots + "] = {};\n"
          "                for (int lm = 0; lm < " + eb_slots + "; ++lm)\n"
          "                    for (int w = 0; w < pipeline_r1_v; ++w)\n"
          "                        gs[lm] += ga[\n"
          "                            (static_cast<long long>(" + eb_slots + "\n"
          "                                * pipeline_r1_v)) * local\n"
          "                            + lm * pipeline_r1_v + w];\n"
          "                Scalar force[3] = { gs[" + eb_radial_slot
          + "] * ux, gs[" + eb_radial_slot + "] * uy,\n"
          "                    gs[" + eb_radial_slot + "] * uz };\n"
        + join(angular_force_parts, "\n")
        + "\n"
          "                for (int d = 0; d < 3; ++d)\n"
          "                    packet.directed_forces[\n"
          "                        3 * local_edge + d]"
          " += -force[d];\n"
          "                const int source_row ="
          " packet.source_rows[local_edge];\n"
          "                while (row_locks[source_row].test_and_set(\n"
          "                    std::memory_order_acquire)) {\n"
          "                }\n"
          "                for (int lm2 = 0; lm2 <"
          " pipeline_r1_source_harmonics;\n"
          "                     ++lm2) {\n"
          "                    float* dst = h1_adj\n"
          "                        + pipeline_r1_h1_static(packet,"
          " source_row, lm2);\n"
          "                    const Scalar* src = gh.data()\n"
          "                        + (static_cast<long long>(local)\n"
          "                            * pipeline_r1_source_harmonics"
          " + lm2)\n"
          "                            * pipeline_r1_channels;\n"
          "#if defined(_OPENMP)\n"
          "#pragma omp simd\n"
          "#endif\n"
          "                    for (int w = 0; w < pipeline_r1_channels;"
          " ++w)\n"
          "                        dst[w] += src[w];\n"
          "                }\n"
          "                row_locks[source_row].clear("
          "std::memory_order_release);\n"
          "            }\n"
          "        }\n"
          "    }\n"
          "}\n";
}
// The CUDA and HIP renderers share the stage templates. Resolve the
// radial arithmetic after stage slicing, including the V03 and ordered
// reverse variants. The CUDA body is a byte-pinned cache input.
std::string specialize_r1_radial_source(std::string source, bool specialized_radial)
{
    constexpr const char* fused_cubic = R"SRC(    const float b2 = fmaf(c3, x, c2);
    const float b1 = fmaf(b2, x, c1);
    value = fmaf(b1, x, c0);
    derivative = fmaf(fmaf(c3, x, b2), x, b1);)SRC";
    constexpr const char* baseline_cubic = R"SRC(    value = c0 + x * (c1 + x * (c2 + x * c3));
    derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);)SRC";
    source = replace_all(source, "@@R1_CUBIC@@",
        specialized_radial ? fused_cubic : baseline_cubic);
    if (specialized_radial)
        return source;

    // Each BP8 section is a standalone, non-nested template fragment.
    constexpr std::string_view guard = "#if defined(SYMMETRIX_R1_PACKED_BP8)\n";
    constexpr std::string_view end = "#endif\n";
    std::size_t pos = 0;
    while ((pos = source.find(guard, pos)) != std::string::npos) {
        const auto stop = source.find(end, pos + guard.size());
        if (stop == std::string::npos || source.find("#if", pos + guard.size()) < stop)
            reject("invalid R1 BP8 template section");
        source.erase(pos, stop + end.size() - pos);
    }
    return source;
}
} // namespace

// Public entries (declared in jit_stage_render_r1.hpp). The stage slice
// mirrors _stage_body: the other side's variant is reset to baseline and
// the edge tile is the caller's effective value (the registry seam derives
// it through effective_launch_topology; packed_edge renders at 128 and
// upstream_v03 bakes 128 internally regardless).
std::pair<std::size_t, std::size_t> r1_radial_dimensions(
    const nlohmann::json& model)
{
    const R1Program program = static_program(model);
    return {
        static_cast<std::size_t>(program.channels),
        program.paths.size()};
}

std::string render_r1_stage_source(
    const nlohmann::json& model, const std::string& stage,
    const std::string& variant, const long long edge_tile, R1RowSchedule schedule,
    int staging_tile, int unroll,
    R1ReverseSchedule reverse_schedule, bool specialized_radial)
{
    if (stage == "r1_reverse" && variant == "deterministic")
        // The deterministic device reverse is its own emission (the
        // source-row walk takes the evaluator's index as kernel
        // arguments), not a flat-plane variant.
        return specialize_r1_radial_source(
            render_r1_reverse_deterministic_device_impl(model, edge_tile), specialized_radial);
    const std::string reverse_variant =
        stage == "r1_reverse" ? variant : "baseline";
    const std::string forward_variant =
        stage == "r1_forward" ? variant : "baseline";
    return specialize_r1_radial_source(render_r1_stage_kernels_impl(
        model, stage, edge_tile, reverse_variant, forward_variant, schedule,
        staging_tile, unroll, reverse_schedule), specialized_radial);
}

std::string render_r1_forward_host(const nlohmann::json& model)
{
    return render_r1_forward_host_impl(model);
}

std::string render_r1_reverse_host(const nlohmann::json& model)
{
    return render_r1_reverse_host_impl(model);
}

std::string render_r1_forward_eb_host(const nlohmann::json& model)
{
    return render_r1_forward_eb_host_impl(model);
}

std::string render_r1_reverse_eb_host(const nlohmann::json& model)
{
    return render_r1_reverse_eb_host_impl(model, false);
}

std::string render_r1_reverse_deterministic_host(const nlohmann::json& model)
{
    return render_r1_reverse_eb_host_impl(model, true);
}

std::string render_r1_reverse_deterministic_device(
    const nlohmann::json& model, const long long edge_tile)
{
    return specialize_r1_radial_source(
        render_r1_reverse_deterministic_device_impl(model, edge_tile), false);
}

} // namespace symmetrix::render
