#include "foundation_launch_policy.hpp"
#include "jit_mh0_stage_registry.hpp"

#include "foundation_stage_access.hpp"
#include "foundation_pipeline_packet.hpp"
#include "jit_codegen_core.hpp"
#include "jit_artifact_prepare.hpp"
#include "jit_host_policy.hpp"
#include "jit_stage_bundle.hpp"
#include "jit_stage_render_common.hpp"
#include "jit_stage_render_m.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>

namespace symmetrix::mh0 {

namespace {

using nlohmann::json;

bool is_single_layer_model(const json& model);

constexpr const char* kRegistryOrigin = "native-mh0";
constexpr const char* kStageKind = "foundation";

std::string text(const json& value, const char* key, const std::string& fallback = "")
{
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_string())
        return fallback;
    return value.at(key).get<std::string>();
}

std::string require_text(const json& value, const char* key, const char* label)
{
    const std::string result = text(value, key);
    if (result.empty())
        throw std::invalid_argument(std::string(label) + " is missing");
    return result;
}

struct ScalarPolicy {
    unsigned int kind;
    unsigned int size;
};

// The stage-set policy's precision projected onto the module scalar
// vocabulary: the pair a generated source declares and the loader compares.
ScalarPolicy scalar_policy_for_precision(const std::string& precision)
{
    if (precision == "float32")
        return {1u, static_cast<unsigned int>(sizeof(float))};
    if (precision == "float64")
        return {2u, static_cast<unsigned int>(sizeof(double))};
    throw std::invalid_argument(
        "MH0 stage precision must be float32 or float64; got '" + precision
        + "'");
}

std::string canonical_fingerprint(const json& value)
{
    return codegen::sha256_hex(codegen::canonical_json(value));
}

std::string join_lines(const std::vector<std::string>& fragments)
{
    std::string joined;
    for (std::size_t index = 0; index < fragments.size(); ++index) {
        if (index != 0)
            joined += "\n";
        joined += fragments[index];
    }
    return joined;
}

bool is_digest(const std::string& value)
{
    return value.size() == 64
        && std::all_of(value.begin(), value.end(), [](unsigned char c) {
               return std::isxdigit(c) != 0;
           });
}

std::string read_text_file(const std::filesystem::path& path, const char* label)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::invalid_argument(
            std::string(label) + " is missing at " + path.string());
    return std::string(
        (std::istreambuf_iterator<char>(stream)),
        std::istreambuf_iterator<char>());
}

const std::vector<std::string>& packet_fields()
{
    static const std::vector<std::string> fields = {
        "struct_size", "abi_version", "nodes", "edges", "types",
        "active_types", "basis_width", "r0_intervals", "r1_intervals",
        "scalar_size", "row_begin", "row_count", "edge_begin", "edge_count",
        "slab_row_begin", "slab_rows", "slab_edge_begin",
        "row_to_node", "node_to_row", "node_types", "type_to_active",
        "receiver_offsets", "neighbor_offsets", "source_rows",
        "neigh_indices", "pair_types", "original_edges", "geometry",
        "r0_spline_intervals", "r0_spline_coordinates",
        "r1_spline_intervals", "r1_spline_coordinates", "phi_offsets",
        "phi_paths", "r1_term_offsets", "r1_term_lm1", "r1_term_lm2",
        "r1_term_path", "r1_term_coefficients", "r0_basis_coefficients",
        "r1_coefficients", "r0_h", "r0_min", "r1_h", "r1_min", "cutoff",
        "inverse_density0", "inverse_density1", "m0_weights", "m1_weights",
        "readout_m0", "readout_m1", "readout_hidden_m0", "readout_linear",
        "readout_bias", "readout_last", "atomic_energies", "readout_scale",
        "phi0", "a0", "m0", "h1", "phi1", "a1", "m1", "phi0_adj", "a0_adj",
        "m0_adj", "h1_adj", "phi1_adj", "a1_adj", "m1_adj", "m0_scalar_adj",
        "density_dot0", "density_dot1", "node_energies", "directed_forces",
        "edge_weights", "node_weights"};
    return fields;
}

struct AccessLists {
    std::set<std::string> read_only;
    std::set<std::string> overwrite;
    std::set<std::string> read_modify_write;
    std::map<std::string, std::vector<std::string>> aliases;
    std::set<std::string> atomic;
    std::set<std::string> nonzero;
};

json build_access_table(const AccessLists& lists)
{
    const auto& fields = packet_fields();
    std::set<std::string> declared;
    declared.insert(lists.read_only.begin(), lists.read_only.end());
    declared.insert(lists.overwrite.begin(), lists.overwrite.end());
    declared.insert(lists.read_modify_write.begin(), lists.read_modify_write.end());
    for (const auto& field : declared) {
        if (std::find(fields.begin(), fields.end(), field) == fields.end())
            throw std::invalid_argument(
                "native MH0 registry declares unknown packet field " + field);
    }
    for (const auto& [field, _] : lists.aliases) {
        if (std::find(fields.begin(), fields.end(), field) == fields.end())
            throw std::invalid_argument(
                "native MH0 registry aliases unknown packet field " + field);
    }
    json table = json::object();
    for (const auto& field : fields) {
        std::string kind = "unused";
        if (lists.read_modify_write.count(field))
            kind = "read_modify_write";
        else if (lists.overwrite.count(field))
            kind = "overwrite";
        else if (lists.read_only.count(field))
            kind = "read_only";
        std::vector<std::string> aliases;
        if (const auto found = lists.aliases.find(field);
            found != lists.aliases.end())
            aliases = found->second;
        table[field] = {{"kind", kind},
                        {"aliases", aliases},
                        {"atomic", lists.atomic.count(field) != 0},
                        {"nonzero", lists.nonzero.count(field) != 0}};
    }
    return table;
}

std::pair<std::string, std::string> access_identity(const json& table)
{
    const std::string text = codegen::canonical_json(table);
    return {text, codegen::sha256_hex(text)};
}

struct RawSpec {
    const char* name;
    long long launch_id;
    std::vector<std::string> variants;
    json topology;
    json launch;
    std::string access;
    std::string access_sha256;
    std::string abi = "symmetrix.foundation-pipeline/8";
    std::string layout = "angular-slabs-v1";
};

std::map<std::string, RawSpec> raw_specs()
{
    std::map<std::string, RawSpec> specs;
    const auto add = [&specs](
                         const char* name, long long launch_id,
                         std::vector<std::string> variants, json topology,
                         json launch, AccessLists lists) {
        auto [access_text, access_sha] = access_identity(build_access_table(lists));
        specs.emplace(std::string(name),
            RawSpec{name, launch_id, std::move(variants), std::move(topology),
                    std::move(launch), access_text, access_sha});
    };

    AccessLists r0f;
    r0f.read_only = {"nodes", "row_begin", "row_count", "edge_begin",
                     "edge_count", "slab_row_begin", "slab_rows",
                     "slab_edge_begin", "active_types", "basis_width",
                     "neighbor_offsets", "geometry", "r0_spline_intervals",
                     "r0_spline_coordinates", "pair_types", "r0_intervals",
                     "r0_basis_coefficients", "edge_weights"};
    r0f.overwrite = {"phi0"};
    add("r0_forward", 0, {"baseline", "upstream_v03", "autotune"},
        {{"kind", "r0_row_species_basis"}},
        {{"threads", 64}, {"rows_per_block", 2}, {"grid_y_mode", "active_types"},
         {"group_threshold", 1}, {"groups", 1}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "disjoint"},
         {"max_receiver_split", 1}},
        r0f);

    AccessLists r0r = r0f;
    r0r.read_only.insert("phi0_adj");
    r0r.overwrite.clear();
    r0r.read_modify_write = {"directed_forces"};
    r0r.atomic = {"directed_forces"};
    add("r0_reverse", 8, {"baseline", "upstream_v03", "deterministic", "autotune"},
        {{"kind", "r0_row_species_basis"}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "active_types"},
         {"group_threshold", 1}, {"groups", 1}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "disjoint"},
         {"max_receiver_split", 1}},
        r0r);

    AccessLists r1f;
    r1f.read_only = {"nodes", "row_begin", "row_count", "edge_begin",
                     "edge_count", "slab_row_begin", "slab_rows",
                     "slab_edge_begin", "receiver_offsets", "source_rows",
                     "pair_types", "r1_spline_intervals",
                     "r1_spline_coordinates", "geometry", "h1",
                     "r1_coefficients", "r1_intervals", "phi_offsets",
                     "phi_paths", "edge_weights"};
    r1f.overwrite = {"phi1"};
    add("r1_forward", 2,
        {"baseline", "packed_edge", "upstream_v03", "eb_tiled", "warp_rows", "block_rows", "adaptive_rows", "autotune_rows"},
        {{"kind", "r1_receiver_channel"}, {"channels", 128},
         {"edge_tile", 64}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "adaptive_angular"},
         {"group_threshold", 0}, {"groups", 4}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "disjoint"},
         {"max_receiver_split", 1}},
        r1f);

    AccessLists r1r = r1f;
    r1r.read_only.insert("phi1_adj");
    r1r.overwrite.clear();
    r1r.read_modify_write = {"h1_adj", "directed_forces"};
    r1r.atomic = {"h1_adj", "directed_forces"};
    add("r1_reverse", 6,
        {"baseline", "sparse_hoist", "sparse_hoist_v4", "upstream_full",
         "packed_edge", "upstream_v03", "eb_tiled", "deterministic",
         "warp_rows", "block_rows", "adaptive_rows", "autotune_rows"},
        {{"kind", "r1_receiver_channel"}, {"channels", 128},
         {"edge_tile", 64}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "adaptive_angular"},
         {"group_threshold", 0}, {"groups", 4}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "exact_or_disjoint"},
         {"max_receiver_split", 1}},
        r1r);

    AccessLists readout;
    readout.read_only = {"nodes", "row_begin", "row_count", "edge_begin",
                         "edge_count", "slab_row_begin", "slab_rows",
                         "slab_edge_begin", "row_to_node", "node_types",
                         "readout_m0", "readout_m1", "readout_hidden_m0",
                         "readout_last", "readout_bias", "readout_scale",
                         "atomic_energies", "m0", "m1", "node_weights"};
    readout.overwrite = {"m1_adj", "m0_scalar_adj"};
    readout.read_modify_write = {"node_energies"};
    readout.nonzero = {"node_energies"};
    add("readout", 4, {"baseline", "warp_double", "warp_float"},
        {{"kind", "readout_node_channel"}, {"channels", 128}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "one"},
         {"group_threshold", 1}, {"groups", 1}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "disjoint"},
         {"max_receiver_split", 1}},
        readout);

    AccessLists m0f;
    m0f.read_only = {"nodes", "row_begin", "row_count", "edge_begin",
                     "edge_count", "slab_row_begin", "slab_rows",
                     "slab_edge_begin", "row_to_node", "node_types",
                     "inverse_density0", "a0", "m0_weights"};
    m0f.overwrite = {"m0"};
    add("m0_forward", 1, {"baseline"},
        {{"kind", "m_node_channel"}, {"channels", 128},
         // output_components selects the M0 row for l_max/L_max derivation.
         {"output_components", 4}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "one"},
         {"group_threshold", 1}, {"groups", 1}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "disjoint"},
         {"max_receiver_split", 1}},
        m0f);

    AccessLists m0r = m0f;
    m0r.read_only.insert("m0_adj");
    m0r.read_only.insert("m0_scalar_adj");
    m0r.overwrite = {"a0_adj", "density_dot0"};
    m0r.aliases = {{"a0", {"a0_adj"}}, {"a0_adj", {"a0"}}};
    add("m0_reverse", 7, {"baseline", "warp_reduce", "fp32_accum", "warp_reduce_fp32"},
        {{"kind", "m_node_channel"}, {"channels", 128},
         // output_components selects the M0 row for l_max/L_max derivation.
         {"output_components", 4}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "one"},
         {"group_threshold", 1}, {"groups", 1}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "exact_or_disjoint"},
         {"max_receiver_split", 1}},
        m0r);

    AccessLists m1f;
    m1f.read_only = {"nodes", "row_begin", "row_count", "edge_begin",
                     "edge_count", "slab_row_begin", "slab_rows",
                     "slab_edge_begin", "row_to_node", "node_types",
                     "inverse_density1", "a1", "m1_weights"};
    m1f.overwrite = {"m1"};
    add("m1_forward", 3, {"baseline"},
        {{"kind", "m_node_channel"}, {"channels", 128}, {"output_components", 1}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "one"},
         {"group_threshold", 1}, {"groups", 1}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "disjoint"},
         {"max_receiver_split", 1}},
        m1f);

    AccessLists m1r = m1f;
    m1r.read_only.insert("m1_adj");
    m1r.overwrite = {"a1_adj", "density_dot1"};
    m1r.aliases = {{"a1", {"a1_adj"}}, {"a1_adj", {"a1"}}};
    add("m1_reverse", 5, {"baseline", "warp_reduce", "fp32_accum", "warp_reduce_fp32"},
        {{"kind", "m_node_channel"}, {"channels", 128}, {"output_components", 1}},
        {{"threads", 128}, {"rows_per_block", 1}, {"grid_y_mode", "one"},
         {"group_threshold", 1}, {"groups", 1}, {"edge_tile", 64},
         {"shared_bytes", 0}, {"alias_class", "exact_or_disjoint"},
         {"max_receiver_split", 1}},
        m1r);

    return specs;
}

std::map<std::string, std::string> production_variants()
{
    return {{"r0_forward", "baseline"}, {"m0_forward", "baseline"},
            {"r1_forward", "baseline"}, {"m1_forward", "baseline"},
            {"readout", "warp_float"}, {"m1_reverse", "warp_reduce_fp32"},
            {"r1_reverse", "packed_edge"}, {"m0_reverse", "warp_reduce_fp32"},
            {"r0_reverse", "baseline"}};
}

std::map<std::string, std::string> host_variants()
{
    // Task 10B promotion: the recovered eb_tiled R1 pair measured 0.72862x
    // the host direct owner at 5000 atoms with numerical parity. baseline
    // stays admitted through host_variant_allowed for comparisons; this
    // table must match symmetrix HOST_STAGE_VARIANTS exactly.
    std::map<std::string, std::string> values;
    for (const auto& name : stage_order())
        values.emplace(name, "baseline");
    values["r1_forward"] = "eb_tiled";
    values["r1_reverse"] = "eb_tiled";
    return values;
}

json execution_contract(const json& model, const char* interaction)
{
    if (!model.is_object())
        return json();
    const auto contracts = model.find("execution_contracts");
    if (contracts != model.end() && contracts->is_object()) {
        const auto named = contracts->find(interaction);
        if (named != contracts->end() && named->is_object())
            return *named;
        const auto single = contracts->find("interaction");
        if (single != contracts->end() && *single == interaction)
            return *contracts;
    }
    const auto single = model.find("execution_contract");
    if (single != model.end() && single->is_object()) {
        const auto named = single->find("interaction");
        if (named != single->end() && *named == interaction)
            return *single;
    }
    return json();
}

json r1_contract(const json& model)
{
    if (!model.is_object())
        return json();
    for (const char* key : {"execution_contract", "execution_contracts"}) {
        const auto contracts = model.find(key);
        if (contracts != model.end() && contracts->is_object()) {
            const auto r1 = contracts->find("R1");
            if (r1 != contracts->end() && r1->is_object())
                return *r1;
            const auto interaction = contracts->find("interaction");
            if (interaction != contracts->end() && *interaction == "R1")
                return *contracts;
        }
    }
    const auto pipeline = model.find("foundation_pipeline");
    if (pipeline != model.end() && pipeline->is_object()) {
        auto r1 = pipeline->find("R1");
        if (r1 == pipeline->end())
            r1 = pipeline->find("r1");
        if (r1 != pipeline->end() && r1->is_object()) {
            const auto nested = r1->find("contract");
            if (nested != r1->end() && nested->is_object())
                return *nested;
            return *r1;
        }
    }
    return model;
}

long long python_int_value(const json& value)
{
    return render::python_int(value);
}

bool json_int_like(const json& value)
{
    return value.is_number_integer() && !value.is_boolean();
}

std::int64_t r1_spline_points(const json& model)
{
    if (!model.is_object())
        throw std::invalid_argument(
            "foundation R1 render requires compact_radial");
    const auto compact = model.find("compact_radial");
    if (compact == model.end() || !compact->is_object())
        throw std::invalid_argument(
            "foundation R1 render requires compact_radial");
    const auto points = compact->find("num_spline_points");
    if (points == compact->end() || !json_int_like(*points)
        || points->get<long long>() < 4)
        throw std::invalid_argument(
            "foundation R1 render requires compact_radial.num_spline_points >= 4");
    long long value = points->get<long long>();
    const auto overrides = compact->find("num_spline_points_by_interaction");
    if (overrides != compact->end() && !overrides->is_null()) {
        if (!overrides->is_object())
            throw std::invalid_argument(
                "foundation R1 render requires an interaction spline-point mapping");
        const auto first = overrides->find("1");
        if (first != overrides->end()) {
            if (!json_int_like(*first) || first->get<long long>() < 4)
                throw std::invalid_argument(
                    "foundation R1 render requires an interaction-1 spline count >= 4");
            value = first->get<long long>();
        }
    }
    return value;
}

json r1_model_identity(const json& model)
{
    const json contract = r1_contract(model);
    if (!contract.is_object())
        return json::object();
    static const std::array<const char*, 6> keys = {
        "channels", "edge_harmonics", "source_harmonics", "paths", "groups",
        "sparse_coupling"};
    json selected = json::object();
    for (const char* key : keys)
        if (contract.contains(key))
            selected[key] = contract.at(key);
    json identity = {{"contract", std::move(selected)}};
    if (model.is_object()) {
        const auto compact = model.find("compact_radial");
        if (compact != model.end() && compact->is_object()) {
            identity["compact_grid"] = {
                {"num_spline_points", r1_spline_points(model)}};
        }
    }
    return identity;
}

json stage_model_identity(const json& model, const std::string& stage)
{
    if (stage == "readout") {
        if (!is_single_layer_model(model))
            return json::object();
        json identity = stage_model_identity(model, "m1_forward");
        identity["readout_sequence"] = "single-layer-h1-m1-v1";
        return identity;
    }
    if (stage == "r0_forward" || stage == "r0_reverse")
        return json::object();
    if (stage.rfind("r1", 0) == 0)
        return r1_model_identity(model);
    const char* label = stage.rfind("m0", 0) == 0 ? "M0" : "M1";
    const auto pipeline = model.is_object() ? model.find("foundation_pipeline")
                                            : model.end();
    const json* stages = nullptr;
    if (pipeline != model.end() && pipeline->is_object())
        stages = &*pipeline;
    const json* stage_payload = nullptr;
    if (stages != nullptr) {
        const auto found = stages->find("stages");
        if (found != stages->end() && found->is_object()) {
            const auto selected = found->find(label);
            if (selected != found->end())
                stage_payload = &*selected;
        }
    }
    if (stage_payload == nullptr || !stage_payload->is_object())
        return {{"stage", stage_payload == nullptr ? json() : *stage_payload}};
    static const std::array<const char*, 6> keys = {
        "input_components", "output_components", "value_count", "basis",
        "products", "coefficients"};
    json selected = json::object();
    for (const char* key : keys)
        if (stage_payload->contains(key))
            selected[key] = stage_payload->at(key);
    return {{"stage", std::move(selected)}};
}

json derive_topology(const json& model, json topology)
{
    if (model.is_object()) {
        const auto pipeline = model.find("foundation_pipeline");
        if (pipeline != model.end() && pipeline->is_object()) {
            const auto channels = pipeline->find("channels");
            if (topology.contains("channels") && channels != pipeline->end()
                && !channels->is_boolean())
                topology["channels"] = python_int_value(*channels);
            const auto readout_hidden = pipeline->find("readout_hidden");
            if (topology.value("kind", std::string()) == "readout_node_channel"
                && readout_hidden != pipeline->end()
                && !readout_hidden->is_boolean())
                topology["hidden"] = python_int_value(*readout_hidden);
            const auto stages = pipeline->find("stages");
            if (stages != pipeline->end() && stages->is_object()
                && topology.value("kind", std::string()) == "m_node_channel") {
                const bool m0 = topology.value("output_components", 1) != 1;
                // Angular extents derive from the model l_max/L_max when the
                // payload does not declare them: M0 input E, output H;
                // M1 input E, output 1. Payload stages win when present
                // (the exporter canonicalizes them).
                const auto l_max_entry = model.find("l_max");
                if (l_max_entry == model.end() || !json_int_like(*l_max_entry)
                    || l_max_entry->get<long long>() < 0
                    || l_max_entry->get<long long>() > 3)
                    throw std::invalid_argument(
                        "m-node MH0 stage topology requires an edge l_max in "
                        "0..3, got l_max: "
                        + (l_max_entry == model.end()
                               ? std::string("null")
                               : l_max_entry->dump()));
                const long long input = (l_max_entry->get<long long>() + 1)
                    * (l_max_entry->get<long long>() + 1);
                long long output = 1;
                if (m0) {
                    const auto l_hidden_entry = model.find("L_max");
                    if (l_hidden_entry == model.end()
                        || !json_int_like(*l_hidden_entry)
                        || l_hidden_entry->get<long long>() < 0
                        || l_hidden_entry->get<long long>() > 2)
                        throw std::invalid_argument(
                            "m-node MH0 stage topology requires a hidden "
                            "L_max in 0..2, got L_max: "
                            + (l_hidden_entry == model.end()
                                   ? std::string("null")
                                   : l_hidden_entry->dump()));
                    output = (l_hidden_entry->get<long long>() + 1)
                        * (l_hidden_entry->get<long long>() + 1);
                }
                topology["input_components"] = input;
                topology["output_components"] = output;
                topology["value_count"] = std::max(input, output) + 2;
                const auto stage = stages->find(m0 ? "M0" : "M1");
                if (stage != stages->end() && stage->is_object()) {
                    for (const char* key :
                         {"input_components", "output_components", "value_count"})
                        if (stage->contains(key))
                            topology[key] = python_int_value(stage->at(key));
                }
            }
        }
    }
    const std::string kind = topology.value("kind", std::string());
    if (kind == "r1_receiver_channel") {
        const json contract = execution_contract(model, "R1");
        if (!contract.is_object())
            throw std::invalid_argument(
                "r1 MH0 stage topology requires an R1 execution contract "
                "declaring edge_harmonics and source_harmonics");
        // Mirrors foundation_pipeline_shape._static_program: bools are
        // not integers, counts derive from the contract l_max, and the
        // manifest topology cannot diverge from the rendered kernel
        // rules.
        const auto edge = contract.find("edge_harmonics");
        const auto source = contract.find("source_harmonics");
        if (edge == contract.end() || !edge->is_object()
            || source == contract.end() || !source->is_object())
            throw std::invalid_argument(
                "r1 MH0 stage topology requires the R1 execution contract to "
                "declare edge_harmonics and source_harmonics objects");
        long long contract_edge_l_max = 0;
        {
            const auto l_max = edge->find("l_max");
            if (l_max == edge->end() || !json_int_like(*l_max)
                || l_max->get<long long>() < 0)
                throw std::invalid_argument(
                    "foundation R1 edge l_max must be an integer >= 0, got "
                    "edge_harmonics.l_max: "
                    + (l_max == edge->end() ? std::string("null")
                                            : l_max->dump()));
            const long long value = l_max->get<long long>();
            if (value > 3)
                throw std::invalid_argument(
                    "foundation R1 kernel arithmetic requires "
                    "edge_harmonics.l_max at most 3, got "
                    "edge_harmonics.l_max: " + l_max->dump());
            contract_edge_l_max = value;
            topology["edge_harmonics"] = (value + 1) * (value + 1);
        }
        {
            const auto l_max = source->find("l_max");
            if (l_max == source->end() || !json_int_like(*l_max)
                || l_max->get<long long>() < 0)
                throw std::invalid_argument(
                    "foundation R1 source l_max must be an integer >= 0, got "
                    "source_harmonics.l_max: "
                    + (l_max == source->end() ? std::string("null")
                                              : l_max->dump()));
            const long long value = l_max->get<long long>();
            if (value > 2)
                throw std::invalid_argument(
                    "foundation R1 kernel arithmetic requires "
                    "source_harmonics.l_max at most 2, got "
                    "source_harmonics.l_max: " + l_max->dump());
            topology["source_harmonics"] = (value + 1) * (value + 1);
        }
        // Fail-closed A1 layout admission: the rendered R1 kernels bake the
        // per-l phi path counts from the contract groups (outputs), while
        // the phi1 slab and the A1 GEMM derive the same counts from the
        // A1_weights row blocks (one row block per Phi1_l entry). The
        // strict module-load topology comparison carries only channels and
        // harmonic counts, so a contract whose groups disagree with the
        // model layout must refuse here instead of rendering mismatched
        // offsets or writing past the phi1 slab.
        const auto groups = contract.find("groups");
        if (groups == contract.end() || !groups->is_array()
            || groups->empty())
            throw std::invalid_argument(
                "r1 MH0 stage topology requires the R1 execution contract "
                "to declare a groups array");
        const auto phi_l = model.find("Phi1_l");
        if (phi_l == model.end() || !phi_l->is_array() || phi_l->empty())
            throw std::invalid_argument(
                "r1 MH0 stage topology requires the model to declare the "
                "Phi1_l path list");
        std::array<long long, 4> contract_paths = {};
        for (const auto& group : *groups) {
            if (!group.is_object())
                throw std::invalid_argument(
                    "r1 MH0 stage topology requires every R1 contract group "
                    "to be an object");
            const auto group_l = group.find("l");
            const auto path_indices = group.find("path_indices");
            if (group_l == group.end() || !json_int_like(*group_l)
                || path_indices == group.end() || !path_indices->is_array())
                throw std::invalid_argument(
                    "r1 MH0 stage topology requires every R1 contract group "
                    "to declare an integer l and a path_indices array");
            const long long l = group_l->get<long long>();
            if (l < 0 || l > contract_edge_l_max)
                throw std::invalid_argument(
                    "Foundation pipeline requires R1 contract groups within "
                    "the declared edge l_max 0.."
                    + std::to_string(contract_edge_l_max) + ", got group l: "
                    + std::to_string(l));
            const long long count =
                static_cast<long long>(path_indices->size());
            contract_paths[static_cast<std::size_t>(l)] += count;
        }
        std::array<long long, 4> a1_paths = {};
        for (const auto& entry : *phi_l) {
            if (!json_int_like(entry))
                throw std::invalid_argument(
                    "Foundation pipeline requires integer Phi1_l entries, "
                    "got " + entry.dump());
            const long long l = entry.get<long long>();
            if (l < 0 || l > contract_edge_l_max)
                throw std::invalid_argument(
                    "Foundation pipeline requires Phi1_l entries within the "
                    "declared edge l_max 0.."
                    + std::to_string(contract_edge_l_max) + ", got: "
                    + std::to_string(l));
            a1_paths[static_cast<std::size_t>(l)] += 1;
        }
        for (long long l = 0; l <= contract_edge_l_max; ++l) {
            const auto index = static_cast<std::size_t>(l);
            if (contract_paths[index] == a1_paths[index])
                continue;
            throw std::invalid_argument(
                "Foundation pipeline requires the R1 execution contract "
                "path counts to match the A1 layout per output l: contract "
                "has " + std::to_string(contract_paths[index])
                + " paths for output l=" + std::to_string(l)
                + ", the A1 layout has "
                + std::to_string(a1_paths[index]) + ".");
        }
    } else if (kind == "r0_row_species_basis") {
        const json contract = execution_contract(model, "R0");
        if (!contract.is_object())
            throw std::invalid_argument(
                "r0 MH0 stage topology requires an R0 execution contract "
                "declaring edge_harmonics and radial_embedding");
        {
            const auto edge = contract.find("edge_harmonics");
            if (edge == contract.end() || !edge->is_object())
                throw std::invalid_argument(
                    "r0 MH0 stage topology requires the R0 execution contract "
                    "to declare an edge_harmonics object");
            const auto l_max = edge->find("l_max");
            if (l_max == edge->end() || l_max->is_boolean()
                || !json_int_like(*l_max))
                throw std::invalid_argument(
                    "foundation R0 contract edge_harmonics.l_max must "
                    "be an integer, got edge_harmonics.l_max: "
                    + (l_max == edge->end() ? std::string("null")
                                            : l_max->dump()));
            const long long value = l_max->get<long long>();
            if (value < 0)
                throw std::invalid_argument(
                    "foundation R0 kernel arithmetic requires "
                    "edge_harmonics.l_max at least 0, got "
                    "edge_harmonics.l_max: " + l_max->dump());
            if (value > 3)
                throw std::invalid_argument(
                    "foundation R0 kernel arithmetic requires "
                    "edge_harmonics.l_max at most 3 "
                    "(harmonics = (l_max + 1)^2), "
                    "got edge_harmonics.l_max: " + l_max->dump());
            topology["harmonics"] = (value + 1) * (value + 1);
        }
        const auto radial = contract.find("radial_embedding");
        if (radial == contract.end() || !json_int_like(*radial)
            || radial->get<long long>() < 1)
            throw std::invalid_argument(
                "foundation R0 contract must declare radial_embedding (the basis "
                "width); got radial_embedding: "
                + (radial == contract.end() ? std::string("null") : radial->dump()));
        if (radial->get<long long>() > kR0BasisMax)
            throw std::invalid_argument(
                "foundation R0 contract radial_embedding (the basis width) must "
                "be at most " + std::to_string(kR0BasisMax)
                + "; got radial_embedding: " + radial->dump());
        topology["basis_width"] = radial->get<long long>();
    } else if (kind == "readout_node_channel") {
        // The scalar readout hidden width is model state: the model key
        // declares it, the payload key repeats it for the native gate, and
        // the two may not disagree.
        long long hidden = 16;
        if (model.is_object() && model.contains("readout_2_hidden_size")
            && !model["readout_2_hidden_size"].is_null()) {
            if (!json_int_like(model["readout_2_hidden_size"]))
                throw std::invalid_argument(
                    "readout MH0 stage topology requires an integer "
                    "readout_2_hidden_size; got readout_2_hidden_size: "
                    + model["readout_2_hidden_size"].dump());
            hidden = model["readout_2_hidden_size"].get<long long>();
        }
        if (hidden < 1 || hidden > kReadoutHiddenMax)
            throw std::invalid_argument(
                "readout MH0 stage topology requires a scalar readout hidden "
                "width in 1.." + std::to_string(kReadoutHiddenMax)
                + "; got " + std::to_string(hidden));
        if (topology.contains("hidden")
            && topology["hidden"].get<long long>() != hidden)
            throw std::invalid_argument(
                "Foundation pipeline payload readout_hidden ("
                + topology["hidden"].dump()
                + ") must match the model readout_2_hidden_size ("
                + std::to_string(hidden) + ").");
        topology["hidden"] = hidden;
    }
    return topology;
}

struct LaunchDerivation {
    json launch;
    json topology;
    long long edge_tile;
};

LaunchDerivation effective_launch_topology(
    const json& model, const RawSpec& spec, const std::string& stage,
    const std::string& variant, long long edge_tile, const std::string& profile,
    bool cuda_fp32)
{
    if (profile != "generic_abi3" && profile != "v3_segmented_fp32")
        throw std::invalid_argument(
            "unknown foundation stage profile '" + profile + "'");
    if (profile == "generic_abi3" && variant == "upstream_v03")
        throw std::invalid_argument(
            "upstream_v03 requires the v3_segmented_fp32 profile");
    LaunchDerivation result{spec.launch, derive_topology(model, spec.topology),
                            edge_tile};
    const auto channels = result.topology.value("channels", 0LL);
    if (channels > 128)
        result.launch["threads"] = channels;
    if (stage == "r1_forward" || stage == "r1_reverse") {
        const bool forward = stage == "r1_forward";
        const bool rows = execution::FoundationR1Schedule::row_variant(variant);
        const bool packed = variant == "packed_edge" || variant == "upstream_v03"
            || (rows && !forward);
        if (packed)
            result.edge_tile = 128;
        else if (rows)
            result.edge_tile = 64;
        if (!forward && packed)
            result.launch["max_receiver_split"] = 4;
        if (cuda_fp32 && (rows || (forward ? variant == "baseline" && edge_tile == 64
                                           : variant == "packed_edge")))
            result.launch["threads"] = channels;
        result.launch["edge_tile"] = result.edge_tile;
        result.topology["edge_tile"] = result.edge_tile;
    }
    return result;
}

const std::map<std::string, RawSpec>& registry_specs()
{
    static const std::map<std::string, RawSpec> specs = raw_specs();
    return specs;
}

const RawSpec& require_spec(const std::string& stage)
{
    const auto& specs = registry_specs();
    const auto found = specs.find(stage);
    if (found == specs.end())
        throw std::invalid_argument("unknown foundation stage '" + stage + "'");
    return found->second;
}

json compile_identity(const StageSetPolicy& policy)
{
    json identity = {
        {"target", policy.target},
        {"abi", policy.abi},
        {"precision", policy.precision},
        {"jit_generation_version", policy.generation},
        {"build", policy.build_base}};
    if (policy.target == "host") {
        if (!policy.host_policy.is_object() || policy.host_policy.empty())
            throw std::invalid_argument(
                "host MH0 resolution requires the resolved host JIT policy");
        identity["host_policy"] = policy.host_policy;
        // The portability tag is semantic: portable source carries no local
        // CPU identity and can cross hosts; nonportable source contracts the
        // effective CPU identity and cannot.
        const std::string portability =
            hostpolicy::host_policy_portability(policy.host_policy);
        identity["portability"] = portability;
        if (portability != "portable")
            identity["cpu"] = policy.cpu.is_object() && !policy.cpu.empty()
                ? policy.cpu
                : hostpolicy::detect_cpu_identity();
        identity["cxx_flags"] = policy.cxx_flags;
    } else if (stageidentity::is_cuda_target(policy.target)) {
        if (!policy.compute_capability.is_object()
            || policy.compute_capability.empty())
            throw std::invalid_argument(
                "CUDA MH0 resolution requires the fixed compute capability");
        identity["compute_capability"] = policy.compute_capability;
        identity["nvrtc_options"] = policy.nvrtc_options;
    } else {
        const auto hip_target = codegen::hip_target_metadata(policy.runtime_target);
        if (hip_target.at("target_architecture").get<std::string>()
            != policy.target)
            throw std::invalid_argument(
                "gfx MH0 resolution requires the matching runtime HIP target");
        identity["hiprtc_target"] = {
            {"architecture", hip_target.at("target_architecture")},
            {"target_features", hip_target.at("target_features")}};
        identity["hiprtc_options"] = artifactprepare::precision_hiprtc_options(
            policy.hiprtc_options, policy.precision);
    }
    return identity;
}

json metadata_for_policy(const StageSetPolicy& policy)
{
    json metadata = json::object();
    const auto scalar = [&metadata](const char* key, const std::string& value) {
        if (!value.empty())
            metadata[key] = value;
    };
    scalar("source_content_sha256", policy.source_content_sha256);
    scalar("native_source_content_sha256", policy.native_source_content_sha256);
    scalar("generator_closure_sha256", policy.generator_closure_sha256);
    if (policy.git_provenance.is_object()) {
        const auto revision = policy.git_provenance.find("revision");
        if (revision != policy.git_provenance.end() && revision->is_string())
            scalar("source_revision", revision->get<std::string>());
    }
    return metadata;
}

bool host_variant_allowed(const std::string& stage, const std::string& variant)
{
    if (variant == "baseline")
        return true;
    if (stage == "r1_forward")
        return variant == "eb_tiled";
    if (stage == "r1_reverse")
        return variant == "eb_tiled" || variant == "deterministic";
    return stage == "r0_reverse" && variant == "deterministic";
}

bool is_single_layer_model(const json& model)
{
    return model.value("num_interactions", 2LL) == 1;
}

void validate_single_layer_model(const json& model, const StageSetPolicy& policy)
{
    if (model.value("model_type", std::string("MACE")) != "MACE")
        throw std::invalid_argument(
            "Single-layer foundation pipeline model family must be standard MACE");
    const auto single_readout = model.find("single_layer_readout");
    if (single_readout == model.end() || !single_readout->is_boolean()
        || !single_readout->get<bool>())
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires single_layer_readout=true");
    const auto phi1 = model.find("Phi1_l");
    if (phi1 == model.end() || !phi1->is_array() || !phi1->empty())
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires Phi1_l == []");
    const auto l_max_entry = model.find("l_max");
    if (l_max_entry == model.end() || !json_int_like(*l_max_entry)
        || l_max_entry->get<long long>() < 0 || l_max_entry->get<long long>() > 3)
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires an edge l_max in 0..3");
    const long long edge_l_max = l_max_entry->get<long long>();
    const long long edge_components = (edge_l_max + 1) * (edge_l_max + 1);
    // json::value<long long> would raise a raw nlohmann type_error for a
    // bool/string/null L_max (and silently accept 1 for true), so gate the
    // type by name exactly like the edge l_max above.
    const auto l_max_hidden_entry = model.find("L_max");
    if (l_max_hidden_entry == model.end() || !json_int_like(*l_max_hidden_entry))
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires L_max in 0..2");
    const long long l_max_hidden = l_max_hidden_entry->get<long long>();
    if (l_max_hidden < 0 || l_max_hidden > 2)
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires L_max in 0..2");
    const auto channels_found = model.find("num_channels");
    if (channels_found == model.end() || !json_int_like(*channels_found))
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires integer num_channels");
    const long long channels = channels_found->get<long long>();
    if (channels <= 0 || channels > 256 || channels % 32 != 0)
        throw std::invalid_argument(
            "Single-layer foundation pipeline channel topology must be a "
            "multiple of 32 no greater than 256");
    if (model.value("has_field_coupling", false))
        throw std::invalid_argument(
            "Single-layer foundation pipeline does not support MACEField");
    if (model.value("first_interaction_residual", false)
        && !model.contains("H1_first_residual_weights"))
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires first-layer residual weights");
    if (model.value("h1_affine_mode", std::string("legacy")) == "pre_linear_up")
        throw std::invalid_argument(
            "Single-layer foundation pipeline does not support pre_linear_up");
    const long long readout_hidden = model.value("readout_2_hidden_size", 16LL);
    if (readout_hidden < 1 || readout_hidden > kReadoutHiddenMax)
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires a scalar readout hidden "
            "width in 1.." + std::to_string(kReadoutHiddenMax) + "; got "
            + std::to_string(readout_hidden));
    if (policy.sequence_version != "angular-slabs-single-layer-v1")
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires sequence identity "
            "angular-slabs-single-layer-v1");

    const auto pipeline = model.find("foundation_pipeline");
    if (pipeline == model.end() || !pipeline->is_object()
        || pipeline->value("channels", -1LL) != channels)
        throw std::invalid_argument(
            "Single-layer foundation pipeline payload channels must match num_channels");
    const auto stages = pipeline->find("stages");
    if (stages == pipeline->end() || !stages->is_object())
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires canonical M0/readout-M1 stages");
    const auto m0 = stages->find("M0");
    const auto m1 = stages->find("M1");
    const auto expected_components = (l_max_hidden + 1) * (l_max_hidden + 1);
    if (m0 == stages->end() || m1 == stages->end()
        || m0->value("input_components", -1LL) != edge_components
        || m0->value("output_components", -1LL) != expected_components
        || m1->value("input_components", -1LL) != expected_components
        || m1->value("output_components", -1LL) != 1)
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires M0 "
            + std::to_string(edge_components) + "xnum_LM "
            "and readout-M1 num_LMx1");

    const auto compact = model.find("compact_radial");
    if (compact == model.end() || !compact->is_object())
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires compact_radial");
    const auto networks = compact->find("networks");
    if (networks == compact->end() || !networks->is_object())
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires compact radial networks");
    if (networks->contains("R1"))
        throw std::invalid_argument(
            "Single-layer foundation pipeline does not support an R1 network");
    const auto r0 = networks->find("R0");
    if (r0 == networks->end() || !r0->is_object())
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires compact R0");
    if (r0->value("postprocess", false))
        throw std::invalid_argument(
            "Single-layer foundation pipeline does not support R0 postprocessing");
    const auto shape = r0->find("shape");
    // The projected R0 width spans the radial edge orders, (l_max + 1) * C
    // (4*C only at the historical l_max=3); the four spline coefficients
    // are an unrelated dimension.
    const long long expected_r0_width = (edge_l_max + 1) * channels;
    if (shape == r0->end() || !shape->is_array() || shape->size() < 3
        || !json_int_like(shape->at(shape->size()-2))
        || !json_int_like(shape->at(shape->size()-1)))
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires a compact R0 shape "
            "[input, hidden, (edge l_max + 1) * num_channels]");
    // The hidden width is model-derived and shares the registry bound with
    // the two-layer topology derivation; the contract's radial_embedding is
    // the same width and may not disagree with the table it renders for.
    const long long r0_hidden = shape->at(shape->size()-2).get<long long>();
    const long long r0_output = shape->at(shape->size()-1).get<long long>();
    const json r0_contract = execution_contract(model, "R0");
    if (r0_hidden < 1 || r0_hidden > kR0BasisMax
        || (r0_contract.is_object()
            && r0_contract.contains("radial_embedding")
            && (!json_int_like(r0_contract.at("radial_embedding"))
                || r0_contract.at("radial_embedding").get<long long>()
                    != r0_hidden))
        || r0_output != expected_r0_width)
        throw std::invalid_argument(
            "Single-layer foundation pipeline requires compact R0 hidden width "
            "in 1.." + std::to_string(kR0BasisMax) + " equal to the R0 "
            "contract radial_embedding, and projected width "
            "(edge l_max + 1) * num_channels; got hidden width "
            + std::to_string(r0_hidden) + " and projected width "
            + std::to_string(r0_output));
}

} // namespace

const std::vector<std::string>& stage_order()
{
    static const std::vector<std::string> order = {
        "r0_forward", "m0_forward", "r1_forward", "m1_forward", "readout",
        "m1_reverse", "r1_reverse", "m0_reverse", "r0_reverse"};
    return order;
}

const std::vector<std::string>& stage_order_for_model(const json& model)
{
    static const std::vector<std::string> single_layer = {
        "r0_forward", "m0_forward", "readout", "m0_reverse", "r0_reverse"};
    return is_single_layer_model(model) ? single_layer : stage_order();
}

StageSetPolicy stage_set_policy_from_json(const json& value)
{
    if (!value.is_object())
        throw std::invalid_argument("MH0 stage-set policy must be an object");
    StageSetPolicy policy;
    policy.target = text(value, "target", "host");
    policy.precision = text(value, "precision", "float32");
    policy.profile = text(value, "profile", "generic_abi3");
    policy.edge_tile = value.value("edge_tile", 64LL);
    if (value.contains("variants")) {
        if (!value.at("variants").is_object())
            throw std::invalid_argument("MH0 stage-set variants must be an object");
        for (auto iterator = value.at("variants").begin();
             iterator != value.at("variants").end(); ++iterator) {
            if (!iterator.value().is_string())
                throw std::invalid_argument(
                    "MH0 stage-set variant for " + iterator.key()
                    + " must be a string");
            policy.variants[iterator.key()] = iterator.value().get<std::string>();
        }
    }
    policy.abi_header_path = text(value, "abi_header_path");
    policy.abi = value.value("abi", json::object());
    policy.build_base = value.value("build_base", json::object());
    policy.generation = value.value("jit_generation_version", 20LL);
    policy.sequence_version = text(value, "sequence_version", "angular-slabs-v1");
    policy.source_content_sha256 = text(value, "source_content_sha256");
    policy.native_source_content_sha256 =
        text(value, "native_source_content_sha256");
    policy.generator_closure_sha256 = text(value, "generator_closure_sha256");
    policy.git_provenance = value.value("git_provenance", json::object());
    policy.model_sha256 = text(value, "model_sha256");
    policy.model_file_sha256 = text(value, "model_file_sha256");
    policy.host_policy = value.value("host_policy", json());
    policy.cpu = value.value("cpu", json::object());
    if (value.contains("cxx_flags")) {
        if (!value.at("cxx_flags").is_array())
            throw std::invalid_argument("MH0 stage-set cxx_flags must be an array");
        for (const auto& flag : value.at("cxx_flags"))
            policy.cxx_flags.push_back(flag.get<std::string>());
    }
    policy.compute_capability = value.value("compute_capability", json());
    policy.runtime_target = value.value("runtime_target", json());
    if (value.contains("nvrtc_options")) {
        if (!value.at("nvrtc_options").is_array())
            throw std::invalid_argument("MH0 stage-set nvrtc_options must be an array");
        for (const auto& option : value.at("nvrtc_options"))
            policy.nvrtc_options.push_back(option.get<std::string>());
    }
    if (value.contains("hiprtc_options")) {
        if (!value.at("hiprtc_options").is_array())
            throw std::invalid_argument("MH0 stage-set hiprtc_options must be an array");
        for (const auto& option : value.at("hiprtc_options"))
            policy.hiprtc_options.push_back(option.get<std::string>());
    }
    return policy;
}

StageSetResolution resolve_mh0_stage_set(
    std::shared_ptr<const json> model, const StageSetPolicy& policy)
{
    if (!model || !model->is_object())
        throw std::invalid_argument("MH0 resolution requires a model object");
    const bool single_layer = is_single_layer_model(*model);
    if (single_layer)
        validate_single_layer_model(*model, policy);
    else if (policy.sequence_version == "angular-slabs-single-layer-v1")
        throw std::invalid_argument(
            "Two-layer foundation pipeline cannot use the single-layer sequence identity");
    if (!stageidentity::is_supported_target(policy.target))
        throw std::invalid_argument(
            "unsupported MH0 stage-set target '" + policy.target + "'");
    if (policy.edge_tile != 64 && policy.edge_tile != 128)
        throw std::invalid_argument("foundation stage requires edge_tile 64 or 128");
    if (policy.profile != "generic_abi3" && policy.profile != "v3_segmented_fp32")
        throw std::invalid_argument(
            "unknown foundation stage profile '" + policy.profile + "'");
    if (policy.abi_header_path.empty())
        throw std::invalid_argument("MH0 resolution requires the ABI header path");
    const ScalarPolicy scalar = scalar_policy_for_precision(policy.precision);
    const std::string header = foundation_pipeline::foundation_stage_abi_header(
        read_text_file(policy.abi_header_path, "Foundation stage ABI header"),
        scalar.size);
    const json compile = compile_identity(policy);
    const json metadata = metadata_for_policy(policy);
    const auto defaults = policy.target == "host" ? host_variants()
                                                   : production_variants();

    StageSetResolution resolution;
    resolution.target = policy.target;
    resolution.precision = policy.precision;
    resolution.profile = policy.profile;
    resolution.sequence_version = policy.sequence_version;
    if (single_layer)
        resolution.layout = policy.sequence_version;
    resolution.model_sha256 = policy.model_sha256;
    resolution.model_file_sha256 = policy.model_file_sha256;

    for (const auto& stage_name : stage_order_for_model(*model)) {
        RawSpec raw = require_spec(stage_name);
        if (single_layer && stage_name == "readout") {
            json access = json::parse(raw.access);
            for (const auto& [field, kind] : std::map<std::string, std::string>{
                     {"h1", "read_only"}, {"h1_adj", "overwrite"},
                     {"m1_weights", "read_only"}, {"m1", "unused"},
                     {"m1_adj", "unused"}})
                access[field]["kind"] = kind;
            const auto identity = access_identity(access);
            raw.access = identity.first;
            raw.access_sha256 = identity.second;
        }
        const auto variant_found = policy.variants.find(stage_name);
        const std::string variant = variant_found != policy.variants.end()
            ? variant_found->second
            : defaults.at(stage_name);
        if (std::find(raw.variants.begin(), raw.variants.end(), variant)
            == raw.variants.end())
            throw std::invalid_argument(
                "foundation stage " + stage_name + " does not support variant '"
                + variant + "'");
        if (variant == "autotune" && (single_layer || scalar.kind != 1u
                || scalar.size != 4u || !stageidentity::is_cuda_target(policy.target)))
            throw std::invalid_argument(
                "R0 autotune requires a two-layer CUDA float32 model");
        if (policy.target == "host"
            && !host_variant_allowed(stage_name, variant))
            throw std::invalid_argument(
                "the host stage target has no body for variant '" + variant
                + "'");
        // eb_tiled is host-only; the r1_reverse deterministic variant has
        // a device body (the source-row walk over the evaluator's index)
        // and a host body, so a device target admits it.
        const bool host_only =
            (stage_name == "r1_forward" || stage_name == "r1_reverse")
            && variant == "eb_tiled";
        if (policy.target != "host" && host_only)
            throw std::invalid_argument(
                "foundation stage " + stage_name + " variant '" + variant
                + "' is host-only; request it on the host target");
        const LaunchDerivation launch = effective_launch_topology(
            *model, raw, stage_name, variant, policy.edge_tile, policy.profile,
            scalar.kind == 1u && scalar.size == 4u
                && stageidentity::is_cuda_target(policy.target));
        const json model_identity = stage_model_identity(*model, stage_name);
        const std::string model_digest = canonical_fingerprint(model_identity);

        json fingerprint_payload = {
            {"stage", stage_name}, {"variant", variant}, {"abi", raw.abi},
            {"scalar_kind", scalar.kind}, {"scalar_size", scalar.size},
            {"layout", raw.layout}, {"topology", launch.topology},
            {"launch", launch.launch}, {"model", model_digest}};
        if (!policy.profile.empty())
            fingerprint_payload["profile"] = policy.profile;
        const std::string stage_fingerprint =
            canonical_fingerprint(fingerprint_payload);

        stagebundle::StageSymbolRequest symbols;
        symbols.pipeline = "mh0";
        symbols.stage = stage_name;
        symbols.kind = kStageKind;
        symbols.direction = stage_name.ends_with("reverse") ? "reverse" : "forward";
        symbols.variant = variant;
        symbols.artifact_id = stage_name + ":" + variant;
        symbols.stage_fingerprint = stage_fingerprint;
        symbols.target = policy.target;
        symbols.layout = raw.layout;
        symbols.abi = raw.abi;
        symbols.scalar_kind = scalar.kind;
        symbols.scalar_size = scalar.size;
        symbols.launch_id = raw.launch_id;
        symbols.profile = policy.profile;
        symbols.entry_points = {policy.target == "host"
                                    ? "symmetrix_foundation_stage_launch_v1"
                                    : std::string("symmetrix_foundation_")
                                          + stage_name};
        const auto rows = execution::FoundationR1Schedule::derive(
            stage_name == "r1_forward", variant, policy.target, launch.edge_tile);
        for (unsigned i = 1; i < rows.entry_count(); ++i)
            symbols.entry_points.push_back(
                rows.entry(symbols.entry_points.front(), i));
        const auto r0 = execution::FoundationR0Schedule::derive(variant);
        for (unsigned i = 1; i < r0.entry_count(); ++i)
            symbols.entry_points.push_back(
                r0.entry(symbols.entry_points.front(), i));
        symbols.topology = launch.topology;
        symbols.launch = launch.launch;
        symbols.sequence_version = policy.sequence_version;
        symbols.compile_identity = compile;
        // Exactly the deterministic r1_reverse device body declares the
        // evaluator's source-row index: its kernel takes the two index
        // pointers after the packet, so the descriptor carries the key and
        // the driver picks the indexed launch. The host body takes the
        // packet alone, so a host target never declares it.
        symbols.source_row_index =
            stage_name == "r1_reverse" && variant == "deterministic"
            && policy.target != "host";

        std::vector<std::string> body_parts;
        if (stage_name.rfind("m", 0) == 0
            || (single_layer && stage_name == "readout")) {
            std::optional<long long> channels;
            if (launch.topology.contains("channels"))
                channels = launch.topology.at("channels").get<long long>();
            body_parts.push_back(
                render::render_pipeline_addressing(policy.target, channels));
        }
        body_parts.push_back(render::render_stage_source(
            stage_name, variant, *model, policy.target, launch.edge_tile,
            scalar.kind, scalar.size));
        const std::string render_body = join_lines(body_parts);
        const std::string semantic =
            join_lines({header, stagebundle::stage_symbols_text(symbols)})
            + "\n" + render_body;
        const std::string full = stageidentity::append_stage_metadata(
            semantic, metadata, policy.target);

        ResolvedStage stage;
        stage.spec.name = stage_name;
        stage.spec.launch_id = raw.launch_id;
        stage.spec.variants = raw.variants;
        stage.spec.entry_points = symbols.entry_points;
        stage.spec.topology = launch.topology;
        stage.spec.abi = raw.abi;
        stage.spec.layout = raw.layout;
        stage.spec.launch = launch.launch;
        stage.spec.access = raw.access;
        stage.spec.access_sha256 = raw.access_sha256;
        stage.variant = variant;
        stage.direction = symbols.direction;
        stage.layout = raw.layout;
        stage.artifact_id = symbols.artifact_id;
        stage.launch_id = raw.launch_id;
        stage.edge_tile = launch.edge_tile;
        stage.profile = policy.profile;
        stage.entry_points = symbols.entry_points;
        stage.topology = launch.topology;
        stage.launch = launch.launch;
        stage.model_identity = model_identity;
        stage.model_digest = model_digest;
        stage.stage_fingerprint = stage_fingerprint;
        stage.model_sha256 = policy.model_sha256;
        stage.model_file_sha256 = policy.model_file_sha256;
        stage.artifact_name =
            "foundation_stage_" + stage_name + "_" + variant
            + (policy.profile == "v3_segmented_fp32" ? "_v3segmented" : "")
            + (policy.target == "host" ? "_host" : "");
        stage.source = full;
        stage.identity = stageidentity::source_identity(full);
        stage.render_body = render_body;
        stage.access = raw.access;
        stage.access_sha256 = raw.access_sha256;
        stage.registry_identity = {
            {"origin", kRegistryOrigin},
            {"stage", stage_name},
            {"variant", variant},
            {"model_sha256", policy.model_sha256},
            {"model_file_sha256", policy.model_file_sha256},
            {"model", model_digest},
            {"scalar_kind", scalar.kind},
            {"scalar_size", scalar.size},
            {"canonical_model", model_identity}};
        stage.registry_digest = canonical_fingerprint(stage.registry_identity);
        resolution.stages.push_back(std::move(stage));
        ++resolution.render_count;
    }
    return resolution;
}

StageSetResolution retarget_mh0_stage_set(
    const StageSetResolution& resolution, const StageSetPolicy& policy)
{
    if (resolution.pipeline != "mh0")
        throw std::invalid_argument(
            "MH0 retarget requires an MH0 stage-set resolution");
    if (resolution.target != policy.target)
        throw std::invalid_argument(
            "stage-set retarget must keep the resolved target");
    if (policy.target != "host")
        throw std::invalid_argument(
            "stage-set retarget is a CPU portability candidate only");
    // A retarget re-emits the ABI header, the identity symbols and the
    // metadata but retains every render body verbatim. The body's scalar
    // spelling is fixed at render time, so a precision change here would
    // publish a header declaring one scalar width over arithmetic written
    // for the other. Re-rendering is the only correct response; name it
    // rather than emit a mismatched module.
    if (policy.precision != resolution.precision)
        throw std::invalid_argument(
            "stage-set retarget cannot change precision from "
            + resolution.precision + " to " + policy.precision
            + ": the retained render bodies keep the resolution's scalar "
              "spelling, so a precision change requires a re-render");
    if (resolution.stages.empty())
        throw std::invalid_argument("stage-set retarget requires stages");
    if (policy.abi_header_path.empty())
        throw std::invalid_argument("MH0 retarget requires the ABI header path");
    const ScalarPolicy scalar = scalar_policy_for_precision(policy.precision);
    const std::string header = foundation_pipeline::foundation_stage_abi_header(
        read_text_file(policy.abi_header_path, "Foundation stage ABI header"),
        scalar.size);
    const json compile = compile_identity(policy);
    const json metadata = metadata_for_policy(policy);

    StageSetResolution retargeted = resolution;
    retargeted.precision = policy.precision;
    retargeted.profile = policy.profile;
    retargeted.sequence_version = policy.sequence_version;
    retargeted.body_reuse_count = 0;
    for (ResolvedStage& stage : retargeted.stages) {
        if (stage.render_body.empty())
            throw std::invalid_argument(
                "stage-set resolution has no retained render body; it cannot "
                "be retargeted without rerendering");
        stagebundle::StageSymbolRequest symbols;
        symbols.pipeline = "mh0";
        symbols.stage = stage.spec.name;
        symbols.kind = stage.kind;
        symbols.direction = stage.direction;
        symbols.variant = stage.variant;
        symbols.artifact_id = stage.artifact_id;
        symbols.stage_fingerprint = stage.stage_fingerprint;
        symbols.target = policy.target;
        symbols.layout = stage.layout;
        symbols.abi = stage.spec.abi;
        symbols.scalar_kind = scalar.kind;
        symbols.scalar_size = scalar.size;
        symbols.launch_id = stage.launch_id;
        symbols.profile = stage.profile;
        symbols.entry_points = stage.entry_points;
        symbols.topology = stage.topology;
        symbols.launch = stage.launch;
        symbols.sequence_version = policy.sequence_version;
        symbols.compile_identity = compile;
        const std::string semantic =
            join_lines({header, stagebundle::stage_symbols_text(symbols)})
            + "\n" + stage.render_body;
        stage.source = stageidentity::append_stage_metadata(
            semantic, metadata, policy.target);
        stage.identity = stageidentity::source_identity(stage.source);
        ++retargeted.body_reuse_count;
    }
    return retargeted;
}

nlohmann::json resolution_json(const StageSetResolution& resolution)
{
    json stages = json::array();
    for (const auto& stage : resolution.stages) {
        stages.push_back({
            {"stage", stage.spec.name},
            {"variant", stage.variant},
            {"kind", stage.kind},
            {"direction", stage.direction},
            {"layout", stage.layout},
            {"abi", stage.spec.abi},
            {"artifact_id", stage.artifact_id},
            {"launch_id", stage.launch_id},
            {"profile", stage.profile},
            {"entry_points", stage.entry_points},
            {"topology", stage.topology},
            {"launch", stage.launch},
            {"edge_tile", stage.edge_tile},
            {"model_identity", stage.model_identity},
            {"model_digest", stage.model_digest},
            {"stage_fingerprint", stage.stage_fingerprint},
            {"model_sha256", stage.model_sha256},
            {"model_file_sha256", stage.model_file_sha256},
            {"artifact_name", stage.artifact_name},
            {"access", stage.access},
            {"access_sha256", stage.access_sha256},
            {"registry_origin", kRegistryOrigin},
            {"registry_identity", stage.registry_identity},
            {"registry_digest", stage.registry_digest},
            {"source", stage.source},
            {"render_body", stage.render_body},
            {"stage_key", stage.identity.stage_key},
            {"semantic_size", stage.identity.semantic_size},
            {"full_sha256", stage.identity.full_sha256}});
    }
    return {{"pipeline", resolution.pipeline},
            {"layout", resolution.layout},
            {"target", resolution.target},
            {"precision", resolution.precision},
            {"profile", resolution.profile},
            {"sequence_version", resolution.sequence_version},
            {"model_sha256", resolution.model_sha256},
            {"model_file_sha256", resolution.model_file_sha256},
            {"parse_count", resolution.parse_count},
            {"render_count", resolution.render_count},
            {"body_reuse_count", resolution.body_reuse_count},
            {"stages", std::move(stages)}};
}

RegistryEntry admit_stage_cache_entry(
    const ResolvedStage& stage, const nlohmann::json& manifest,
    const std::filesystem::path& entry_path, bool require_source)
{
    stageidentity::validate_source_manifest(manifest);
    const json& identity = manifest.at("source_identity");
    if (identity.at("stage_key").get<std::string>() != stage.identity.stage_key)
        throw codegen::JitManifestError(
            "MH0 registry stage digest does not match the resolved source key");
    // The full-source digest includes the excluded metadata block, so a
    // metadata-only rebuild legitimately reuses a semantic-key entry with a
    // different full digest. The semantic key and semantic size are identity.
    if (identity.at("semantic_size").get<std::uint64_t>()
        != stage.identity.semantic_size)
        throw codegen::JitManifestError(
            "MH0 registry source identity does not match the resolved source");

    const json& artifact = manifest.at("artifact");
    const std::uint64_t artifact_size =
        artifact.at("size").get<std::uint64_t>();
    if (artifact_size == 0)
        throw codegen::JitManifestError(
            "MH0 registry artifact size must be positive");
    if (!is_digest(artifact.at("sha256").get<std::string>()))
        throw codegen::JitManifestError(
            "MH0 registry artifact digest is invalid");

    const json& provenance = manifest.at("provenance");
    for (const char* forbidden : {"cache_key", "key_inputs", "request_sha256",
                                  "request_key", "bundle_key", "render_payload"}) {
        if (provenance.contains(forbidden) || manifest.contains(forbidden))
            throw codegen::JitManifestError(
                std::string("MH0 registry entry carries forbidden prepare field ")
                + forbidden);
    }
    if (!provenance.contains("access") || !provenance.contains("access_sha256"))
        throw codegen::JitManifestError(
            "MH0 registry entry is missing its access digest");
    if (!provenance.at("access").is_string()
        || !provenance.at("access_sha256").is_string())
        throw codegen::JitManifestError(
            "MH0 registry access declaration is malformed");
    const std::string access = provenance.at("access").get<std::string>();
    const std::string access_sha256 =
        provenance.at("access_sha256").get<std::string>();
    if (access.empty() || !is_digest(access_sha256))
        throw codegen::JitManifestError(
            "MH0 registry access digest is missing or malformed");
    if (codegen::sha256_hex(access) != access_sha256)
        throw codegen::JitManifestError(
            "MH0 registry access hash does not match its content");
    if (access_sha256 != stage.access_sha256 || access != stage.access)
        throw codegen::JitManifestError(
            "MH0 registry access declaration does not match the resolved stage");
    json access_json;
    try {
        access_json = json::parse(access);
    } catch (const std::exception&) {
        throw codegen::JitManifestError(
            "MH0 registry access declaration is not valid JSON");
    }
    (void)symmetrix::foundation_pipeline::parse_stage_access(access_json);
    if (codegen::canonical_json(access_json) != access)
        throw codegen::JitManifestError(
            "MH0 registry access declaration is not canonical");

    for (const char* key : {"stage", "variant"}) {
        if (!provenance.contains(key))
            continue;
        const std::string expected =
            key == std::string("stage") ? stage.spec.name : stage.variant;
        if (!provenance.at(key).is_string()
            || provenance.at(key).get<std::string>() != expected)
            throw codegen::JitManifestError(
                std::string("MH0 registry ") + key
                + " does not match the resolved stage");
    }
    // The semantic source key excludes the publication metadata block, so
    // models with different metadata that render identical stage source
    // intentionally share one entry. Cached provenance therefore records the
    // first publisher's model hashes and is not an admission binding; only
    // its shape is validated. The admitted entry and the current response
    // keep the resolved stage's model identity.
    for (const char* key : {"model_sha256", "model_file_sha256"}) {
        if (!provenance.contains(key))
            continue;
        if (!provenance.at(key).is_string())
            throw codegen::JitManifestError(
                std::string("MH0 registry ") + key + " metadata is malformed");
        const std::string& digest =
            provenance.at(key).get_ref<const std::string&>();
        if (!digest.empty() && !is_digest(digest))
            throw codegen::JitManifestError(
                std::string("MH0 registry ") + key
                + " metadata is not a digest");
    }

    RegistryEntry entry;
    entry.stage = stage;
    entry.manifest = manifest;
    entry.entry_path = entry_path;
    entry.artifact_size = artifact_size;
    entry.artifact_sha256 = artifact.at("sha256").get<std::string>();
    if (!entry_path.empty()) {
        const std::string name = entry_path.filename().string();
        if (name != stage.identity.stage_key)
            throw codegen::JitManifestError(
                "MH0 registry entry is not addressed by its stage digest");
        if (require_source) {
            const auto local = stageidentity::validate_local_entry(
                entry_path, stage.identity.stage_key);
            entry.source_path = local.source_path;
            entry.artifact_path = local.artifact_path;
        } else {
            // Installed package entries carry artifact + per-stage manifest
            // only. The recorded source hash is trusted release provenance;
            // validate the manifest structurally and the artifact bytes.
            const std::string artifact_name =
                artifact.at("name").get<std::string>();
            if (artifact_name.empty() || artifact_name == "."
                || artifact_name == ".."
                || artifact_name.find('/') != std::string::npos
                || artifact_name.find('\\') != std::string::npos)
                throw codegen::JitManifestError(
                    "MH0 registry artifact name is not a plain file name");
            entry.artifact_path = entry_path / artifact_name;
            std::error_code error;
            if (std::filesystem::is_symlink(entry.artifact_path, error)
                || !std::filesystem::is_regular_file(entry.artifact_path, error)
                || error)
                throw codegen::JitManifestError(
                    "MH0 registry artifact is missing");
            std::ifstream stream(entry.artifact_path, std::ios::binary);
            if (!stream)
                throw codegen::JitManifestError(
                    "MH0 registry artifact could not be read");
            const std::string bytes(
                (std::istreambuf_iterator<char>(stream)),
                std::istreambuf_iterator<char>());
            if (bytes.empty())
                throw codegen::JitManifestError(
                    "MH0 registry artifact is missing or empty");
            if (codegen::sha256_hex(bytes)
                != artifact.at("sha256").get<std::string>())
                throw codegen::JitManifestError(
                    "MH0 registry artifact digest does not match its manifest");
            entry.source_path.clear();
        }
        std::error_code error;
        const auto size = std::filesystem::file_size(
            entry.artifact_path, error);
        if (error || size == 0)
            throw codegen::JitManifestError(
                "MH0 registry artifact is missing or empty");
        entry.artifact_size = static_cast<std::uint64_t>(size);
        entry.artifact_sha256 =
            artifact.at("sha256").get<std::string>();
    }
    return entry;
}

void admit_native_registry_row(
    const nlohmann::json& row, const StageSetPolicy& policy)
{
    if (!row.is_object())
        throw std::invalid_argument("MH0 registry rows must be objects");
    if (text(row, "registry_origin") != kRegistryOrigin)
        throw std::invalid_argument(
            "MH0 registry admission rejects non-native rows; derive rows from "
            "the shared native model");
    for (const char* field : {"render_payload", "topology", "launch",
                              "entry_points", "access", "access_sha256",
                              "stage_key", "semantic_size", "full_sha256"}) {
        if (row.contains(field))
            throw std::invalid_argument(
                std::string("MH0 registry row must not supply per-stage field ")
                + field);
    }
    const std::string stage = require_text(row, "stage", "MH0 registry row stage");
    const std::string variant =
        require_text(row, "variant", "MH0 registry row variant");
    const auto& specs = registry_specs();
    const auto found = specs.find(stage);
    if (found == specs.end())
        throw std::invalid_argument(
            "MH0 registry row names an unknown stage '" + stage + "'");
    if (std::find(found->second.variants.begin(), found->second.variants.end(),
                  variant)
        == found->second.variants.end())
        throw std::invalid_argument(
            "MH0 registry row names an unsupported variant '" + variant + "'");
    if (require_text(row, "model_sha256", "MH0 registry row model hash")
            != policy.model_sha256
        || require_text(row, "model_file_sha256",
                        "MH0 registry row model-file hash")
            != policy.model_file_sha256)
        throw std::invalid_argument(
            "MH0 registry row model identity does not match the policy");
    if (text(row, "stage") != stage)
        throw std::invalid_argument("MH0 registry row stage identity is invalid");
}

} // namespace symmetrix::mh0
