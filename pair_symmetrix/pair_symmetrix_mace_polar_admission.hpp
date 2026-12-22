#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace symmetrix::lammps {

struct PolarAdmissionRequest {
  int rank_count = 0;
  std::int64_t local_atoms = 0;
  std::int64_t global_atoms = 0;
  bool per_atom_energy_requested = false;
  bool per_atom_virial_requested = false;
  bool domain_decomposition_requested = false;
  bool hybrid_substyle = false;
  bool complete_type_mapping = true;
  bool model_is_polar = true;
  bool atom_count_fits_native_index = true;
};

inline bool polar_atom_count_fits_native_index(const std::int64_t atoms)
{
  // Three Cartesian force lanes are addressed through the native signed-index
  // path.  Bound the atom count before flattening so 3*N cannot overflow it.
  return atoms >= 0 && atoms <= std::numeric_limits<int>::max() / 3;
}

template <typename View>
inline void ensure_polar_scalar_view_allocated(View &view, const char *label)
{
  if (view.data() == nullptr) view = View(std::string(label));
}

inline void admit_polar_pair_style(const PolarAdmissionRequest &request)
{
  if (!request.domain_decomposition_requested && request.rank_count != 1)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk requires exactly one MPI rank");
  if (request.local_atoms < 0 || request.global_atoms < 0 ||
      request.local_atoms > request.global_atoms ||
      (!request.domain_decomposition_requested && request.local_atoms != request.global_atoms))
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk requires the complete system on its one rank");
  if (request.per_atom_energy_requested)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk does not support per-atom energy");
  if (request.per_atom_virial_requested)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk does not support per-atom virial");
  if (request.domain_decomposition_requested && request.rank_count < 2)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk domain decomposition requires multiple ranks");
  if (request.hybrid_substyle)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk cannot be used as a hybrid substyle");
  if (!request.complete_type_mapping)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk requires a complete type mapping");
  if (!request.model_is_polar)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk requires a MACE_Polar model");
  if (!request.atom_count_fits_native_index)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk atom count exceeds native index capacity");
}

inline std::array<double, 6> polar_stress_to_lammps_virial(
  const std::array<double, 6> &stress, const double volume, const bool periodic)
{
  if (!periodic) return {};
  return {-volume * stress[0], -volume * stress[1], -volume * stress[2],
          -volume * stress[5], -volume * stress[4], -volume * stress[3]};
}

inline std::size_t polar_pair_input_h2d_bytes(
  const std::size_t evaluator_bytes, const std::size_t type_metadata_bytes)
{
  constexpr std::size_t cell_pbc_bytes =
    9 * sizeof(double) + 3 * sizeof(int);
  if (evaluator_bytes > std::numeric_limits<std::size_t>::max() - cell_pbc_bytes ||
      evaluator_bytes + cell_pbc_bytes >
        std::numeric_limits<std::size_t>::max() - type_metadata_bytes)
    throw std::overflow_error(
      "MACE Polar pair input host-to-device byte count overflows size_t");
  return evaluator_bytes + cell_pbc_bytes + type_metadata_bytes;
}

inline void add_polar_forces_to_owned_atoms(
  const std::vector<double> &model_forces, const std::vector<int> &node_indices,
  const int owned_atoms, std::vector<double> &lammps_forces)
{
  if (owned_atoms < 0 ||
      node_indices.size() > std::numeric_limits<std::size_t>::max() / 3 ||
      model_forces.size() != std::size_t{3} * node_indices.size() ||
      lammps_forces.size() < std::size_t{3} * static_cast<std::size_t>(owned_atoms))
    throw std::invalid_argument("MACE Polar force mapping extents are inconsistent");
  std::vector<bool> visited(static_cast<std::size_t>(owned_atoms), false);
  for (std::size_t node = 0; node < node_indices.size(); ++node) {
    const int atom = node_indices[node];
    if (atom < 0 || atom >= owned_atoms || visited[static_cast<std::size_t>(atom)])
      throw std::invalid_argument(
        "MACE Polar node mapping must cover each owned atom exactly once");
    visited[static_cast<std::size_t>(atom)] = true;
    for (int component = 0; component < 3; ++component)
      lammps_forces[3 * atom + component] += model_forces[3 * node + component];
  }
  for (const bool mapped : visited)
    if (!mapped)
      throw std::invalid_argument(
        "MACE Polar node mapping must cover each owned atom exactly once");
}

struct PolarGraphSettings {
  double total_charge = 0.0;
  double total_spin = 0.0;
  double fermi_level = 0.0;
  std::array<double, 3> electric_field{0.0, 0.0, 0.0};
  std::string electrostatics = "auto";
  std::array<std::int64_t, 3> pme_mesh{64, 64, 64};
  std::int64_t pme_order = 6;
  bool mesh_set = false;
  bool order_set = false;
  bool report_dipole = false;
};

// One generated product (M0 or M1) module of the prepared backbone: the
// interaction layer it serves, its file, and the persistent blocks per compute
// unit it is launched with.
struct PolarJitProductArtifact {
  int layer = 0;
  std::string path;
  int blocks_per_compute_unit = 0;
};

struct PolarJitArtifactSelection {
  std::string target;
  std::string path;
  // One module per interaction layer, in layer order once validated.
  std::vector<PolarJitProductArtifact> products;
};

inline void select_polar_jit_artifact(
  PolarJitArtifactSelection &selection, const std::string &setting,
  const std::string &path)
{
  if (setting != "jit_host_artifact" && setting != "jit_device_artifact")
    throw std::invalid_argument("Unknown MACE Polar JIT artifact setting");
  if (path.empty())
    throw std::invalid_argument("MACE Polar JIT artifact path must not be empty");
  if (!selection.path.empty())
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk accepts at most one JIT artifact setting");
  selection.target = setting == "jit_host_artifact" ? "host" : "device";
  selection.path = path;
}

inline void select_polar_jit_product_artifact(
  PolarJitArtifactSelection &selection, const std::string &layer,
  const std::string &path, const std::string &blocks)
{
  const auto integer = [](const std::string &text, const int minimum, const int maximum) {
    int value = 0;
    const char *const end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < minimum || value > maximum)
      throw std::invalid_argument(
        "pair_style symmetrix/mace/polar/kk jit_product_artifact requires a "
        "non-negative layer index, a path, and a blocks-per-compute-unit count "
        "in [1, 32]");
    return value;
  };
  const PolarJitProductArtifact product{
    integer(layer, 0, std::numeric_limits<int>::max()), path, integer(blocks, 1, 32)};
  if (path.empty())
    throw std::invalid_argument(
      "MACE Polar JIT product artifact path must not be empty");
  for (const auto &selected : selection.products)
    if (selected.layer == product.layer)
      throw std::invalid_argument(
        "pair_style symmetrix/mace/polar/kk accepts one jit_product_artifact "
        "per interaction layer");
  selection.products.push_back(product);
}

inline void validate_polar_jit_artifact_selection(PolarJitArtifactSelection &selection)
{
  if (selection.path.empty() && !selection.products.empty())
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk jit_product_artifact requires "
      "jit_host_artifact or jit_device_artifact");
  std::sort(selection.products.begin(), selection.products.end(),
            [](const auto &left, const auto &right) { return left.layer < right.layer; });
  // A gap can never be a complete set: the model's layers count from 0.
  for (std::size_t index = 0; index < selection.products.size(); ++index)
    if (static_cast<std::size_t>(selection.products[index].layer) != index)
      throw std::invalid_argument(
        "pair_style symmetrix/mace/polar/kk jit_product_artifact layers must "
        "be consecutive from 0");
}

inline double parse_finite_polar_setting(
  const std::string &token, const std::string &name)
{
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(token, &consumed);
  } catch (const std::exception &) {
    throw std::invalid_argument("MACE Polar " + name + " must be numeric");
  }
  if (consumed != token.size() || !std::isfinite(value))
    throw std::invalid_argument("MACE Polar " + name + " must be finite numeric text");
  return value;
}

struct PolarStagePipelineSettings {
  std::string execution_stage_pipeline = "whole-module";
  bool execution_stage_pipeline_set = false;
  bool use_tiled_execution = false;
  bool use_tiled_execution_set = false;
  std::string tile_mode = "untiled";
  bool tile_mode_set = false;
  std::int64_t tile_atoms = 0;
  bool tile_atoms_set = false;
  std::size_t memory_budget_bytes = 0;
  bool memory_budget_bytes_set = false;
  int tile_rows = 0;
  std::string stage_compile_policy = "prepare-on-miss";
  bool stage_compile_on_miss_set = false;
  std::string stage_prepare_request;
  bool stage_prepare_request_set = false;
  std::vector<std::string> stage_package_roots;
  bool stage_package_roots_set = false;
};

inline void validate_polar_stage_pipeline_settings(
  const PolarStagePipelineSettings &staged,
  const PolarJitArtifactSelection &artifacts)
{
  if (staged.execution_stage_pipeline != "whole-module" &&
      staged.execution_stage_pipeline != "staged")
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk execution_stage_pipeline requires "
      "staged or whole-module");
  if (staged.tile_mode != "untiled" && staged.tile_mode != "tiled" &&
      staged.tile_mode != "tile-v4")
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk tile_mode requires untiled, tiled, "
      "or tile-v4");
  if (staged.tile_mode == "tile-v4") {
    if (staged.execution_stage_pipeline != "staged")
      throw std::invalid_argument(
        "Polar tile_mode tile-v4 requires execution_stage_pipeline staged");
    if (staged.use_tiled_execution)
      throw std::invalid_argument(
        "Polar tile_mode tile-v4 conflicts with use_tiled_execution yes");
    if (staged.tile_rows != 0)
      throw std::invalid_argument(
        "Polar tile_mode tile-v4 conflicts with polar_tile_rows");
  }
  if (staged.tile_mode == "tiled" && staged.execution_stage_pipeline != "staged")
    throw std::invalid_argument(
      "Polar tile_mode tiled requires execution_stage_pipeline staged");
  if (staged.tile_mode_set && staged.tile_mode == "untiled" &&
      staged.use_tiled_execution)
    throw std::invalid_argument(
      "Polar tile_mode untiled conflicts with use_tiled_execution yes");
  if ((staged.tile_atoms_set || staged.memory_budget_bytes_set) &&
      staged.tile_mode != "tile-v4")
    throw std::invalid_argument(
      "Polar tile_atoms and memory_budget_bytes require tile_mode tile-v4");
  if (staged.tile_atoms_set && staged.tile_atoms <= 0)
    throw std::invalid_argument("Polar tile_atoms must be a positive integer");
  if (staged.memory_budget_bytes_set && staged.memory_budget_bytes == 0)
    throw std::invalid_argument(
      "Polar memory_budget_bytes must be a positive integer");
  const bool node_grid_tiled =
    staged.use_tiled_execution || staged.tile_mode == "tiled";
  if (node_grid_tiled && staged.execution_stage_pipeline != "staged")
    throw std::invalid_argument(
      "Polar use_tiled_execution yes requires execution_stage_pipeline staged");
  if (staged.tile_rows < 0 || (staged.tile_rows && !node_grid_tiled))
    throw std::invalid_argument(
      "polar_tile_rows requires use_tiled_execution yes or tile_mode tiled "
      "and a nonnegative row count");
  if ((staged.stage_prepare_request_set || staged.stage_package_roots_set ||
       staged.stage_compile_on_miss_set) &&
      staged.execution_stage_pipeline != "staged")
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk stage_prepare_request, "
      "stage_package_root, and stage_compile_on_miss require "
      "execution_stage_pipeline staged");
  if (staged.execution_stage_pipeline == "staged" &&
      (!artifacts.path.empty() || !artifacts.products.empty()))
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk execution_stage_pipeline staged "
      "cannot be combined with jit_host_artifact, jit_device_artifact, or "
      "jit_product_artifact");
}

inline void admit_polar_staged_layer_count(const int interaction_count)
{
  if (interaction_count < 1 || interaction_count > 3)
    throw std::invalid_argument(
      "pair_style symmetrix/mace/polar/kk execution_stage_pipeline staged "
      "requires one to three interaction layers");
}

inline void validate_polar_graph_settings(const PolarGraphSettings &settings)
{
  if (!std::isfinite(settings.total_charge) || !std::isfinite(settings.total_spin) ||
      !std::isfinite(settings.fermi_level) ||
      !std::isfinite(settings.electric_field[0]) ||
      !std::isfinite(settings.electric_field[1]) ||
      !std::isfinite(settings.electric_field[2]))
    throw std::invalid_argument("MACE Polar graph settings must be finite");
  if (settings.mesh_set && settings.electrostatics != "pme")
    throw std::invalid_argument("polar_pme_mesh requires polar_electrostatics pme");
  if (settings.order_set && settings.electrostatics != "pme" &&
      settings.electrostatics != "auto")
    throw std::invalid_argument("polar_pme_order requires polar_electrostatics pme or auto");
  if (settings.pme_order < 2 || settings.pme_order > 6)
    throw std::invalid_argument("polar_pme_order must be between 2 and 6");
  for (const auto extent : settings.pme_mesh)
    if (extent < settings.pme_order)
      throw std::invalid_argument("each polar_pme_mesh extent must be at least polar_pme_order");
  if (settings.electrostatics != "auto" && settings.electrostatics != "realspace" &&
      settings.electrostatics != "periodic" &&
      settings.electrostatics != "direct_reciprocal" &&
      settings.electrostatics != "pme")
    throw std::invalid_argument(
      "MACE Polar electrostatics must be auto, realspace, periodic, "
      "direct_reciprocal, or pme");
}

}    // namespace symmetrix::lammps
