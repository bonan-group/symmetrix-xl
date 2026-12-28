/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

// Contributing author: Chuck Witt

#include "pair_symmetrix_mace_kokkos.h"
#include "model_metadata.hpp"

#include "device_backend.hpp"
#include "jit_host_policy.hpp"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "polar_mesh_mpi.hpp"
#include "kokkos_base.h"
#include "memory.h"
#include "memory_kokkos.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "neighbor_kokkos.h"
#include "platform.h"
#include "update.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <vector>
#include "foundation_pipeline_cursor.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "jit_bundle_lookup.hpp"
#include "jit_codegen_core.hpp"
#include "jit_stage_bundle.hpp"

using namespace LAMMPS_NS;

// The bundle compile policy state is parsed by the shared table in
// jit_bundle_lookup.hpp (symmetrix::jitbundle::compile_policy_from_literal):
// the keyword and the environment variable accept the same literals, and an
// unknown literal is a setup error, never a silent default.

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
PairSymmetrixMACEKokkos<DeviceType, Precision>::PairSymmetrixMACEKokkos(LAMMPS *lmp)
  : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;
  comm_forward = 0;  // possibly changed below
  comm_reverse = 0;  // possibly changed below
  electric_field_set = false;
  streamed_edges = "auto";
  jit_host_artifact.clear();
  jit_device_artifact.clear();
  jit_m0_device_artifact.clear();
  jit_r0_device_artifact.clear();
  jit_m0_device_schedule = "chunk32";
  jit_m0_device_schedule_set = false;
  jit_device_blocks_per_compute_unit = 8;
  jit_device_blocks_per_compute_unit_set = false;
  jit_m0_device_blocks_per_compute_unit = 0;
  jit_r0_device_blocks_per_compute_unit = 0;
  jit_r0_device_schedule.clear();

  kokkosable = 1;
  reverse_comm_device = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | TYPE_MASK | TAG_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
  //host_flag = (execution_space == Host);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
PairSymmetrixMACEKokkos<DeviceType, Precision>::~PairSymmetrixMACEKokkos()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(cutghost);
    memoryKK->destroy_kokkos(k_eatom,eatom);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute(int eflag, int vflag)
{
  const bool time_pair = execution_timing_enabled != 0.0;
  if (time_pair) Kokkos::fence("Symmetrix timing pair begin");
  const double pair_start = time_pair ? platform::walltime() : 0.0;
  execution_pair_evaluation_count += 1.0;
  if (tile_mode == "tile-v4") {
    if (mh1_model)
      compute_tile_v4_mh1(eflag, vflag);
    else
      compute_tile_v4_mh0(eflag, vflag);
  } else if (mh1_model) {
    compute_mh1(eflag, vflag);
  } else if (mode == "no_domain_decomposition") {
    compute_no_domain_decomposition(eflag, vflag);
  } else if (mode == "mpi_message_passing") {
    if (comm->nprocs == 1 && mace->direct_foundation_pipeline_requested()
        && !mace->single_layer_readout)
      // One rank needs no decomposition, and the distributed path has no H1
      // exchange for a staged two-layer model: the serial path serves it.
      compute_no_domain_decomposition(eflag, vflag);
    else
      compute_mpi_message_passing(eflag, vflag);
  }
  // The correction is additive and independent of how the model was evaluated.
  if (dispersion_d3) compute_dispersion_d3(eflag, vflag);
  if (eflag || vflag) atomKK->modified(execution_space,datamask_modify);
  else atomKK->modified(execution_space,F_MASK);
  if (time_pair) {
    Kokkos::fence("Symmetrix timing pair end");
    execution_pair_seconds += platform::walltime() - pair_start;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::finish()
{
  // The run-end counters the staged-route cells assert on: how many pair
  // evaluations ran, how many rebuilt the topology, and how many steps
  // refreshed geometry only (the explicit-edge fallback between rebuilds).
  if (comm->me == 0)
    utils::logmesg(
      lmp,
      "Symmetrix route counters: evaluations {} rebuilds {} "
      "geometry_refreshes {} geometry_only_updates {}\n",
      execution_pair_evaluation_count, execution_graph_rebuild_count,
      execution_geometry_refresh_count,
      execution_geometry_only_update_count);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void *PairSymmetrixMACEKokkos<DeviceType, Precision>::extract(const char *name, int &dim)
{
  dim = 0;
  if (std::strcmp(name,"symmetrix_pair_evaluation_count") == 0)
    return static_cast<void *>(&execution_pair_evaluation_count);
  if (std::strcmp(name,"symmetrix_pair_seconds") == 0)
    return static_cast<void *>(&execution_pair_seconds);
  if (std::strcmp(name,"symmetrix_timing_enabled") == 0)
    return static_cast<void *>(&execution_timing_enabled);
  if (std::strcmp(name,"symmetrix_mpi_hidden_state_forward_seconds") == 0)
    return static_cast<void *>(&execution_mpi_hidden_state_forward_seconds);
  if (std::strcmp(name,"symmetrix_mpi_hidden_state_reverse_seconds") == 0)
    return static_cast<void *>(&execution_mpi_hidden_state_reverse_seconds);
  if (std::strcmp(name,"symmetrix_mpi_hidden_state_seconds") == 0)
    return static_cast<void *>(&execution_mpi_hidden_state_seconds);
  if (std::strcmp(name,"symmetrix_mpi_hidden_state_forward_calls") == 0)
    return static_cast<void *>(&execution_mpi_hidden_state_forward_calls);
  if (std::strcmp(name,"symmetrix_mpi_hidden_state_reverse_calls") == 0)
    return static_cast<void *>(&execution_mpi_hidden_state_reverse_calls);
  if (std::strcmp(name,"symmetrix_graph_rebuild_count") == 0)
    return static_cast<void *>(&execution_graph_rebuild_count);
  if (std::strcmp(name,"symmetrix_geometry_refresh_count") == 0)
    return static_cast<void *>(&execution_geometry_refresh_count);
  if (std::strcmp(name,"symmetrix_geometry_only_update_count") == 0)
    return static_cast<void *>(&execution_geometry_only_update_count);
  if (std::strcmp(name,"symmetrix_h1_allocation_count") == 0)
    return static_cast<void *>(&execution_h1_allocation_count);
  if (std::strcmp(name,"symmetrix_mpi_staged_packet_d2h_bytes") == 0)
    return static_cast<void *>(&execution_mpi_staged_packet_d2h_bytes);
  if (std::strcmp(name,"symmetrix_mpi_staged_packet_h2d_bytes") == 0)
    return static_cast<void *>(&execution_mpi_staged_packet_h2d_bytes);
  if (std::strcmp(name,"symmetrix_mpi_staged_index_h2d_bytes") == 0)
    return static_cast<void *>(&execution_mpi_staged_index_h2d_bytes);
  return nullptr;
}

/* ----------------------------------------------------------------------
   allocate all arrays
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::allocate()
{
  allocated = 1;

  memory->create(setflag, atom->ntypes+1, atom->ntypes+1, "pair:setflag");
  for (int i=1; i<atom->ntypes+1; ++i)
    for (int j=i; j<atom->ntypes+1; ++j)
      setflag[i][j] = 0;

  memory->create(cutsq, atom->ntypes+1, atom->ntypes+1, "pair:cutsq");
  memory->create(cutghost, atom->ntypes+1, atom->ntypes+1, "pair:cutghost");
}

/* ----------------------------------------------------------------------
   global settings
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::settings(int narg, char **arg)
{
  mode = (comm->nprocs == 1) ? "no_domain_decomposition" : "mpi_message_passing";
  electric_field_set = false;
  electric_field_host = {0.0, 0.0, 0.0};
  dispersion_d3 = false;
  dispersion_functional = "pbe";
  dispersion_damping = "bj";
  dispersion_pair_cutoff = 0.0;
  dispersion_coordination_cutoff = 0.0;
  streamed_edges = "auto";
  execution_profile = "capacity";
  execution_profile_set = false;
  low_memory_alias_set = false;
  low_memory_alias_value = false;
  use_tiled_execution = false;
  use_tiled_execution_set = false;
  tile_mode = "untiled";
  tile_mode_set = false;
  tile_atoms = 0;
  tile_atoms_set = false;
  memory_budget_bytes = 0;
  memory_budget_bytes_set = false;
  debug_execution_plan.clear();
  debug_single_layer_workspace_receivers = 0;
  debug_dual_layer_workspace_receivers = 0;
  prediction_head.clear();
  jit_host_artifact.clear();
  jit_device_artifact.clear();
  jit_m0_device_artifact.clear();
  jit_r0_device_artifact.clear();
  jit_m0_device_schedule = "chunk32";
  jit_m0_device_schedule_set = false;
  jit_device_blocks_per_compute_unit = 8;
  jit_device_blocks_per_compute_unit_set = false;
  jit_m0_device_blocks_per_compute_unit = 0;
  jit_r0_device_blocks_per_compute_unit = 0;
  jit_r0_device_schedule.clear();
  execution_stage_pipeline = "whole-module";
  execution_stage_pipeline_set = false;
  execution_deterministic = false;
  mh1_walk = "auto";
  mh1_walk_set = false;
  stage_prepare_request.clear();
  stage_prepare_request_set = false;
  stage_compile_on_miss_set = false;
  stage_package_roots_set = false;
  // Compile-on-miss is ON by default. The environment switch selects the
  // state: off/none is the opt-out for sites that only run prepared stages,
  // package-only forbids RTC on this node; the pair-style keyword overrides
  // it.
  stage_compile_policy = "prepare-on-miss";
  if (const char *flag = std::getenv("SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS")) {
    const std::string text(flag);
    std::string policy;
    if (text.empty())
      stage_compile_policy = "none";  // the historical opt-out spelling
    else if (symmetrix::jitbundle::compile_policy_from_literal(text, policy))
      stage_compile_policy = policy;
    else
      error->all(FLERR,
                 "SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS='{}' is not a compile "
                 "policy; use prepare-on-miss, package-only, none, or the "
                 "yes/no spelling (a misspelled state must not silently "
                 "compile)", text);
  }
  stage_package_roots.clear();
  if (const char *roots = std::getenv("SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS")) {
    const std::string text(roots);
    std::size_t start = 0;
    while (start <= text.size()) {
      const std::size_t separator = text.find(':', start);
      const std::string entry = text.substr(
        start, separator == std::string::npos ? std::string::npos
                                              : separator - start);
      if (!entry.empty())
        stage_package_roots.push_back(entry);
      if (separator == std::string::npos)
        break;
      start = separator + 1;
    }
  }
  for (const auto &root : symmetrix::jitbundle::package_roots_from_environment())
    stage_package_roots.push_back(root.string());

  for (int i=0; i<narg; ++i) {
    const std::string token(arg[i]);
    if (token == "no_domain_decomposition" || token == "mpi_message_passing") {
      mode = token;
    } else if (token == "no_mpi_message_passing") {
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk no_mpi_message_passing is retired; use "
        "no_domain_decomposition on one rank or mpi_message_passing with every "
        "type pair kept");
    } else if (token == "electric_field") {
      if (i+3 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk electric_field requires three components");
      std::array<double,3> field_values;
      try {
        field_values[0] = std::stod(arg[i+1]);
        field_values[1] = std::stod(arg[i+2]);
        field_values[2] = std::stod(arg[i+3]);
      } catch (const std::exception&) {
        error->all(FLERR, "pair_style symmetrix/mace/kk electric_field components must be numeric");
      }
      electric_field = Kokkos::View<double*>("symmetrix_mace_electric_field", 3);
      auto h_electric_field = Kokkos::create_mirror_view(electric_field);
      h_electric_field(0) = field_values[0];
      h_electric_field(1) = field_values[1];
      h_electric_field(2) = field_values[2];
      Kokkos::deep_copy(electric_field, h_electric_field);
      electric_field_host = field_values;
      electric_field_set = true;
      i += 3;
    } else if (token == "dispersion") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion requires d3 <functional> <damping> <pair_cutoff> <coordination_cutoff>");
      const std::string dispersion_form(arg[++i]);
      if (dispersion_form != "d3")
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion supports only d3; FourierD3 has no pair-style route (got '{}')", dispersion_form);
      if (i+4 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 requires <functional> <damping> <pair_cutoff> <coordination_cutoff>");
      dispersion_functional = arg[++i];
      dispersion_damping = arg[++i];
      if (dispersion_damping != "zero" && dispersion_damping != "bj"
          && dispersion_damping != "zerom" && dispersion_damping != "bjm")
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 damping must be zero, bj, zerom, or bjm (got '{}')", dispersion_damping);
      try {
        dispersion_pair_cutoff = std::stod(arg[++i]);
        dispersion_coordination_cutoff = std::stod(arg[++i]);
      } catch (const std::exception&) {
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 cutoffs must be numeric");
      }
      if (!(dispersion_pair_cutoff > 0.0) || !std::isfinite(dispersion_pair_cutoff))
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 pair cutoff must be finite and positive");
      if (!(dispersion_coordination_cutoff > 0.0) || !std::isfinite(dispersion_coordination_cutoff))
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 coordination cutoff must be finite and positive");
      if (dispersion_coordination_cutoff > dispersion_pair_cutoff)
        error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 coordination cutoff must not exceed the pair cutoff");
      // The evaluator owns the parameters above, so a re-parsed line drops it
      // and the next setup rebuilds it from the new numbers.
      dispersion.reset();
      dispersion_num_nodes = -1;
      dispersion_d3 = true;
    } else if (token == "streamed_edges") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk streamed_edges requires auto or direct");
      streamed_edges = arg[++i];
      if (streamed_edges != "auto" && streamed_edges != "direct")
        error->all(FLERR, "pair_style symmetrix/mace/kk streamed_edges requires auto or direct");
    } else if (token == "profile") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk profile requires capacity or speed");
      execution_profile = arg[++i];
      execution_profile_set = true;
      if (execution_profile != "capacity" && execution_profile != "speed")
        error->all(FLERR, "pair_style symmetrix/mace/kk profile requires capacity or speed");
    } else if (token == "low_memory") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk low_memory requires yes or no");
      const std::string value(arg[++i]);
      low_memory_alias_set = true;
      if (value == "yes")
        low_memory_alias_value = true;
      else if (value == "no")
        low_memory_alias_value = false;
      else
        error->all(FLERR, "pair_style symmetrix/mace/kk low_memory requires yes or no");
    } else if (token == "use_tiled_execution") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk use_tiled_execution requires yes or no");
      const std::string value(arg[++i]);
      use_tiled_execution_set = true;
      if (value == "yes")
        use_tiled_execution = true;
      else if (value == "no")
        use_tiled_execution = false;
      else
        error->all(FLERR, "pair_style symmetrix/mace/kk use_tiled_execution requires yes or no");
    } else if (token == "tile_mode") {
      if (i+1 >= narg)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk tile_mode requires untiled, tiled, "
          "tile-v3, or tile-v4");
      tile_mode = arg[++i];
      tile_mode_set = true;
      if (tile_mode != "untiled" && tile_mode != "tiled"
          && tile_mode != "tile-v3" && tile_mode != "tile-v4")
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk tile_mode requires untiled, tiled, "
          "tile-v3, or tile-v4 (got '{}')", tile_mode);
    } else if (token == "tile_atoms") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk tile_atoms requires a positive integer");
      const std::string value(arg[++i]);
      bool invalid_value = false;
      try {
        std::size_t consumed = 0;
        tile_atoms = std::stoll(value, &consumed);
        invalid_value = consumed != value.size();
      } catch (const std::exception&) {
        invalid_value = true;
      }
      if (invalid_value || tile_atoms <= 0)
        error->all(FLERR, "pair_style symmetrix/mace/kk tile_atoms requires a positive integer");
      tile_atoms_set = true;
    } else if (token == "memory_budget_bytes") {
      if (i+1 >= narg)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk memory_budget_bytes requires a positive integer");
      const std::string value(arg[++i]);
      bool invalid_value = false;
      long long parsed = 0;
      try {
        std::size_t consumed = 0;
        parsed = std::stoll(value, &consumed);
        invalid_value = consumed != value.size();
      } catch (const std::exception&) {
        invalid_value = true;
      }
      if (invalid_value || parsed <= 0)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk memory_budget_bytes requires a positive integer");
      memory_budget_bytes = static_cast<std::size_t>(parsed);
      memory_budget_bytes_set = true;
    } else if (token == "_debug_execution_plan") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk _debug_execution_plan requires a plan ID");
      debug_execution_plan = arg[++i];
    } else if (token == "_debug_explicit_edge_geometry") {
      if (i+1 >= narg)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk _debug_explicit_edge_geometry requires yes or no");
      const std::string value(arg[++i]);
      if (value == "yes")
        debug_explicit_edge_geometry = true;
      else if (value == "no")
        debug_explicit_edge_geometry = false;
      else
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk _debug_explicit_edge_geometry requires yes or no");
    } else if (token == "_debug_single_layer_workspace_receivers") {
      if (i+1 >= narg)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk _debug_single_layer_workspace_receivers requires a positive integer");
      const std::string value(arg[++i]);
      bool invalid_value = false;
      try {
        std::size_t consumed = 0;
        debug_single_layer_workspace_receivers = std::stoi(value, &consumed);
        invalid_value = consumed != value.size();
      } catch (const std::exception&) {
        invalid_value = true;
      }
      if (invalid_value || debug_single_layer_workspace_receivers <= 0)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk _debug_single_layer_workspace_receivers requires a positive integer");
    } else if (token == "_debug_dual_layer_workspace_receivers") {
      if (i+1 >= narg)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk _debug_dual_layer_workspace_receivers requires a positive integer");
      const std::string value(arg[++i]);
      bool invalid_value = false;
      try {
        std::size_t consumed = 0;
        debug_dual_layer_workspace_receivers = std::stoi(value, &consumed);
        invalid_value = consumed != value.size();
      } catch (const std::exception&) {
        invalid_value = true;
      }
      if (invalid_value || debug_dual_layer_workspace_receivers <= 0)
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk _debug_dual_layer_workspace_receivers requires a positive integer");
    } else if (token == "head") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk head requires a name");
      prediction_head = arg[++i];
    } else if (token == "jit_host_artifact") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_host_artifact requires a path");
      jit_host_artifact = arg[++i];
    } else if (token == "jit_device_artifact") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_device_artifact requires a path");
      jit_device_artifact = arg[++i];
    } else if (token == "jit_m0_device_artifact") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_m0_device_artifact requires a path");
      jit_m0_device_artifact = arg[++i];
    } else if (token == "jit_r0_device_artifact") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_r0_device_artifact requires a path");
      jit_r0_device_artifact = arg[++i];
    } else if (token == "jit_m0_device_schedule") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_m0_device_schedule requires chunk32 or table");
      jit_m0_device_schedule = arg[++i];
      jit_m0_device_schedule_set = true;
      if (jit_m0_device_schedule != "chunk32" && jit_m0_device_schedule != "table")
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_m0_device_schedule requires chunk32 or table");
    } else if (token == "jit_device_blocks_per_compute_unit") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_device_blocks_per_compute_unit requires an integer in [1, 32]");
      const std::string value(arg[++i]);
      bool invalid_value = false;
      try {
        std::size_t consumed = 0;
        jit_device_blocks_per_compute_unit = std::stoi(value, &consumed);
        invalid_value = consumed != value.size();
      } catch (const std::exception&) {
        invalid_value = true;
      }
      if (invalid_value || jit_device_blocks_per_compute_unit < 1
          || jit_device_blocks_per_compute_unit > 32)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_device_blocks_per_compute_unit requires an integer in [1, 32]");
      jit_device_blocks_per_compute_unit_set = true;
    } else if (token == "jit_m0_device_blocks_per_compute_unit"
               || token == "jit_r0_device_blocks_per_compute_unit") {
      // The M0 or R0 module's own persistent blocks per compute unit: the generated R0 schedule requires its own count,
      // which need not equal R1's common one.
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk {} requires an integer in [1, 32]", token);
      const std::string value(arg[++i]);
      int blocks = 0;
      bool invalid_value = false;
      try {
        std::size_t consumed = 0;
        blocks = std::stoi(value, &consumed);
        invalid_value = consumed != value.size();
      } catch (const std::exception&) {
        invalid_value = true;
      }
      if (invalid_value || blocks < 1 || blocks > 32)
        error->all(FLERR, "pair_style symmetrix/mace/kk {} requires an integer in [1, 32]", token);
      if (token == "jit_m0_device_blocks_per_compute_unit")
        jit_m0_device_blocks_per_compute_unit = blocks;
      else
        jit_r0_device_blocks_per_compute_unit = blocks;
    } else if (token == "jit_r0_device_schedule") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_r0_device_schedule requires receiver-edge16 or receiver-edge32");
      jit_r0_device_schedule = arg[++i];
      if (jit_r0_device_schedule != "receiver-edge16" && jit_r0_device_schedule != "receiver-edge32")
        error->all(FLERR, "pair_style symmetrix/mace/kk jit_r0_device_schedule requires receiver-edge16 or receiver-edge32");
    } else if (token == "execution_stage_pipeline") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk execution_stage_pipeline requires staged or whole-module");
      execution_stage_pipeline = arg[++i];
      execution_stage_pipeline_set = true;
      if (execution_stage_pipeline != "staged" && execution_stage_pipeline != "whole-module")
        error->all(FLERR, "pair_style symmetrix/mace/kk execution_stage_pipeline requires staged or whole-module");
    } else if (token == "execution_deterministic") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk execution_deterministic requires yes or no");
      const std::string value(arg[++i]);
      if (value == "yes")
        execution_deterministic = true;
      else if (value == "no")
        execution_deterministic = false;
      else
        error->all(FLERR, "pair_style symmetrix/mace/kk execution_deterministic requires yes or no");
    } else if (token == "stage_compile_on_miss") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk stage_compile_on_miss requires yes, no, or package-only");
      const std::string value(arg[++i]);
      std::string policy;
      if (!symmetrix::jitbundle::compile_policy_from_literal(value, policy))
        error->all(FLERR, "pair_style symmetrix/mace/kk stage_compile_on_miss requires yes, no, or package-only");
      stage_compile_policy = policy;
      stage_compile_on_miss_set = true;
    } else if (token == "stage_prepare_request") {
      if (i+1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk stage_prepare_request requires a path");
      stage_prepare_request = arg[++i];
      stage_prepare_request_set = true;
    } else if (token == "stage_package_root") {
      if (i + 1 >= narg)
        error->all(FLERR, "pair_style symmetrix/mace/kk stage_package_root requires a directory");
      stage_package_roots.emplace_back(arg[++i]);
      stage_package_roots_set = true;
    } else if (token == "mh1_walk") {
      if (i + 1 >= narg)
        error->all(FLERR,
          "pair_style symmetrix/mace/kk mh1_walk requires auto, native, or whole-module");
      mh1_walk = arg[++i];
      mh1_walk_set = true;
      if (mh1_walk != "auto" && mh1_walk != "native"
          && mh1_walk != "whole-module")
        error->all(FLERR,
          "pair_style symmetrix/mace/kk mh1_walk requires auto, native, or whole-module");
    } else {
      error->all(FLERR, "The command \'pair_style symmetrix/mace/kk {}\' is invalid", token);
    }
  }

  if (mode == "no_domain_decomposition" and comm->nprocs != 1)
    error->all(FLERR, "Cannot use no_domain_decomposition with multiple MPI processes");
  // The deterministic stage variants are qualified for single-rank staged
  // execution only; the pair style knows the rank count here, before any
  // model is loaded or stage resolved.
  if (execution_deterministic && comm->nprocs != 1)
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk execution_deterministic yes requires "
      "one rank: the deterministic staged walk is qualified for single-rank "
      "execution only (this run has {} MPI ranks); use one rank or leave "
      "execution_deterministic unset",
      comm->nprocs);

  // Plain hybrid wrappers may give a many-body sub-style a type-filtered
  // neighbor list.  MPI message passing and spatial tile-v4 both require
  // complete ownership of all atom pairs (tile-v4 builds its own spatial cell
  // list over all atoms rather than reading LAMMPS's filtered pair list);
  // hybrid/overlay/kk preserves that invariant because one_coeff maps this
  // style to every type pair.
  if ((mode == "mpi_message_passing" || tile_mode == "tile-v4")
      and force->pair != this
      and !utils::strmatch(force->pair_style, "^hybrid/overlay/kk$"))
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk {} is supported under hybrid/overlay/kk only",
      tile_mode == "tile-v4" ? "tile_mode tile-v4" : "mpi_message_passing");

  // A D3 correction spans every element pair, so it cannot share the style
  // with a hybrid sub-style that owns only part of the type map.
  if (dispersion_d3 && force->pair != this)
    error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 requires this style to own every type pair; do not use it as a hybrid sub-style");

  // D3 needs coordination numbers for every node it evaluates, including the
  // ghost sources of owned atoms, so its neighbour list carries ghost rows.
  ghostneigh = dispersion_d3;
  if (low_memory_alias_set) {
    const std::string alias_profile =
      low_memory_alias_value ? "capacity" : "speed";
    if (execution_profile_set && execution_profile != alias_profile)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk profile conflicts with deprecated low_memory setting");
    execution_profile = alias_profile;
    if (comm->me == 0)
      error->warning(
        FLERR,
        "pair_style symmetrix/mace/kk low_memory is deprecated; use profile capacity or profile speed");
  }
  if (execution_deterministic && execution_stage_pipeline != "staged")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk execution_deterministic yes requires "
      "execution_stage_pipeline staged: the deterministic stage variants "
      "are the staged route's opt-in selection; pass "
      "execution_stage_pipeline staged or leave execution_deterministic "
      "unset");
  // Only explicitly supplied keywords form a staged request. Environment
  // configuration (package roots, compile policy) is consumed when staged
  // execution is actually selected, so it never changes another route.
  if ((stage_prepare_request_set || stage_package_roots_set
       || stage_compile_on_miss_set || mh1_walk_set)
      && execution_stage_pipeline != "staged")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk stage_prepare_request, "
      "stage_package_root, stage_compile_on_miss, and mh1_walk require "
      "execution_stage_pipeline staged");
  if (!jit_host_artifact.empty() && !jit_device_artifact.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk accepts exactly one of jit_host_artifact "
      "or jit_device_artifact");
  const bool has_operator_artifact =
    !jit_m0_device_artifact.empty() || !jit_r0_device_artifact.empty();
  if (jit_m0_device_schedule_set && jit_m0_device_artifact.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk jit_m0_device_schedule requires "
      "jit_m0_device_artifact");
  if (jit_m0_device_blocks_per_compute_unit != 0 && jit_m0_device_artifact.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk jit_m0_device_blocks_per_compute_unit requires "
      "jit_m0_device_artifact");
  if ((jit_r0_device_blocks_per_compute_unit != 0 || !jit_r0_device_schedule.empty())
      && jit_r0_device_artifact.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk jit_r0_device_blocks_per_compute_unit and "
      "jit_r0_device_schedule require jit_r0_device_artifact");
  // The M0/R0 keywords predate host low-memory execution. They must pair
  // with the R1 artifact of the same execution space: a device build loads
  // device modules from jit_device_artifact, and a host build loads the
  // generated host plugins from jit_host_artifact. A staged request defers
  // that pairing to `coeff()`, where the model shape decides it: a
  // single-interaction model has no R1 contract, so only a two-interaction
  // model is held to it, and that decision cannot be made before the model
  // file is read.
  constexpr bool operator_host_execution =
    symmetrix::execution::host_execution_space<DeviceType>;
  if (has_operator_artifact && jit_device_artifact.empty()
      && !(operator_host_execution && !jit_host_artifact.empty())
      && execution_stage_pipeline != "staged")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk M0/R0 artifacts require the R1 artifact "
      "of their execution space: jit_device_artifact on a device build or "
      "jit_host_artifact on a host build");
  if (has_operator_artifact && execution_profile != "capacity"
      && execution_stage_pipeline != "whole-module")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk M0/R0 device artifacts require profile capacity");
  if ((tile_atoms_set || memory_budget_bytes_set) && tile_mode != "tile-v4")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk tile_atoms and memory_budget_bytes require "
      "tile_mode tile-v4");
  if (tile_mode == "tile-v4") {
    if (execution_stage_pipeline != "staged")
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v4 requires "
        "execution_stage_pipeline staged");
    if (use_tiled_execution)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v4 conflicts with "
        "use_tiled_execution yes");
    if (execution_deterministic)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v4 conflicts with "
        "execution_deterministic yes");
    if (debug_execution_plan == "mh0-single-layer-tiled-v1"
        || debug_execution_plan == "mh0-dual-layer-tiled-v1"
        || debug_execution_plan == "foundation-pipeline-v3-tiled")
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v4 conflicts with "
        "_debug_execution_plan {}", debug_execution_plan);
  }
  if (tile_mode == "tile-v3") {
    if (execution_stage_pipeline != "staged")
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v3 requires "
        "execution_stage_pipeline staged");
    if (use_tiled_execution_set && !use_tiled_execution)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v3 conflicts with "
        "use_tiled_execution no");
    use_tiled_execution = true;
  }
  if (tile_mode == "tiled") {
    if (execution_stage_pipeline != "staged")
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tiled requires "
        "execution_stage_pipeline staged");
    if (use_tiled_execution_set && !use_tiled_execution)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tiled conflicts with "
        "use_tiled_execution no");
  }
  if (tile_mode_set && tile_mode == "untiled" && use_tiled_execution)
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk tile_mode untiled conflicts with "
      "use_tiled_execution yes");
  if (use_tiled_execution && execution_profile != "capacity")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk use_tiled_execution yes requires profile capacity");
  if (execution_deterministic
      && (use_tiled_execution
          || debug_execution_plan == "mh0-single-layer-tiled-v1"
          || debug_execution_plan == "mh0-dual-layer-tiled-v1"))
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk execution_deterministic yes does not "
      "take a fixed-workspace tiled plan (use_tiled_execution yes or a "
      "tiled _debug_execution_plan): the deterministic staged route runs "
      "untiled with retained harmonics; leave use_tiled_execution unset "
      "and clear the tiled _debug_execution_plan, or leave "
      "execution_deterministic unset");
  // A tiled plan keeps per-edge forces for one tile only, while no_domain_decomposition
  // reduces per-edge forces over the whole graph; mpi_message_passing reads per-atom forces.
  // The staged pipeline's tiled request is the one tiled plan this mode serves:
  // its walk folds the per-tile forces itself, and the whole-module tiled plans
  // stay refused here.
  if (mode == "no_domain_decomposition"
      && ((use_tiled_execution && execution_stage_pipeline != "staged")
          || debug_execution_plan == "mh0-single-layer-tiled-v1"
          || debug_execution_plan == "mh0-dual-layer-tiled-v1"))
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk fixed-workspace tiled plans (use_tiled_execution yes or a "
      "tiled _debug_execution_plan) are not supported with no_domain_decomposition; "
      "use mpi_message_passing");
  if (debug_single_layer_workspace_receivers != 0
      && !(debug_execution_plan == "mh0-single-layer-tiled-v1"
           || (execution_stage_pipeline == "staged" && use_tiled_execution)))
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk _debug_single_layer_workspace_receivers requires "
      "_debug_execution_plan mh0-single-layer-tiled-v1, or "
      "execution_stage_pipeline staged with use_tiled_execution yes");
  if (debug_dual_layer_workspace_receivers != 0
      && debug_execution_plan != "mh0-dual-layer-tiled-v1")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk _debug_dual_layer_workspace_receivers requires "
      "_debug_execution_plan mh0-dual-layer-tiled-v1");

  // coeff() applies these options when it loads the model. LAMMPS passes a
  // re-issued pair_style line with the same style to settings() of this
  // instance and keeps the loaded model, so init_style() compares the options
  // with the ones the model was loaded with. The electric field components are
  // read at every compute and may change without a new pair_coeff.
  settings_key.clear();
  for (const std::string &value : {
         mode, streamed_edges, execution_profile,
         std::string(use_tiled_execution ? "1" : "0"), tile_mode,
         std::to_string(tile_atoms), std::to_string(memory_budget_bytes),
         debug_execution_plan,
         std::to_string(debug_single_layer_workspace_receivers),
         std::to_string(debug_dual_layer_workspace_receivers), prediction_head,
         jit_host_artifact, jit_device_artifact, jit_m0_device_artifact,
         jit_r0_device_artifact, jit_m0_device_schedule,
         std::to_string(jit_device_blocks_per_compute_unit),
         std::string(jit_device_blocks_per_compute_unit_set ? "1" : "0"),
         std::to_string(jit_m0_device_blocks_per_compute_unit),
         std::to_string(jit_r0_device_blocks_per_compute_unit),
         jit_r0_device_schedule, execution_stage_pipeline, mh1_walk,
        std::string(execution_deterministic ? "1" : "0"),
         stage_compile_policy, stage_prepare_request,
         std::string(dispersion_d3 ? "1" : "0"), dispersion_functional,
         dispersion_damping,
         std::to_string(dispersion_pair_cutoff),
         std::to_string(dispersion_coordination_cutoff),
         std::string(electric_field_set ? "1" : "0")}) {
    settings_key += value;
    settings_key += '\n';
  }
  for (const std::string &root : stage_package_roots) {
    settings_key += root;
    settings_key += '\n';
  }
}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  if (narg != atom->ntypes + 3)
    error->all(FLERR, "Incorrect args for pair coefficients");

  // The loader reports an unreadable file, a malformed model or an unknown
  // head as a C++ exception, which LAMMPS does not catch; report it as a
  // LAMMPS error so that the input stops cleanly. The failure can be local to
  // one rank (a file it cannot read), so stop that rank rather than wait in a
  // collective error for ranks that loaded the model; when every rank fails,
  // each prints its own line.
  bool nonlinear_model = false;
  try {
    nonlinear_model = symmetrix_is_nonlinear_model(arg[2]);
    if (execution_deterministic
        && symmetrix_model_type(std::string(arg[2])) == "MACELES")
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_deterministic yes is not "
        "available for MACELES models: this pair style loads no MACELES "
        "document (the dedicated LES evaluator is calculator-only); use a "
        "served model family");
    if (!nonlinear_model) {
      utils::logmesg(lmp, "Loading MACEKokkos model from \'{}\' ... ", arg[2]);
      mace = std::make_unique<MACEKokkos<Precision>>(arg[2], prediction_head);
      mace->set_use_tiled_execution(use_tiled_execution);
      if (debug_single_layer_workspace_receivers != 0)
        mace->set_single_layer_workspace_receiver_limit_for_testing(
          debug_single_layer_workspace_receivers);
      if (debug_dual_layer_workspace_receivers != 0)
        mace->set_dual_layer_workspace_receiver_limit_for_testing(
          debug_dual_layer_workspace_receivers);
    }
  } catch (const std::exception& exception) {
    error->one(FLERR, "pair_style symmetrix/mace/kk could not load model '{}': {}", arg[2], exception.what());
  }
  if (nonlinear_model) {
    coeff_mh1(narg, arg);
    return;
  }
  // `execution_stage_pipeline` applies to both families; `mh1_walk` names the
  // MH1 sequence walk and is refused for a foundation model.
  if (mh1_walk_set)
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk mh1_walk applies to MACE_Nonlinear "
      "models only");
  if (tile_mode == "tiled")
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk tile_mode tiled applies to MACE_Nonlinear "
      "(MH-1) models only; use tile_mode tile-v3 or tile-v4 for MH-0 models");
  utils::logmesg(lmp, "success\n");
  const std::string requested_streamed_edges = streamed_edges;
  if (streamed_edges == "auto")
    streamed_edges = "direct";
  try {
    mace->set_streamed_edges(streamed_edges);
  } catch (const std::exception& exception) {
    error->all(FLERR, "pair_style symmetrix/mace/kk streamed_edges is incompatible with this model: {}", exception.what());
  }
  if (comm->me == 0)
    utils::logmesg(
      lmp,
      "Symmetrix streamed_edges requested='{}' resolved='{}'\n",
      requested_streamed_edges, mace->streamed_edges_mode());
  if (execution_stage_pipeline == "staged") {
    // The staged tiled walk runs its rendered stages on a CUDA device: the
    // host (and every other accelerator backend) has no served tiled route,
    // so the request is refused here by name, before any stage is resolved.
#if defined(KOKKOS_ENABLE_CUDA)
    constexpr bool cuda_execution_space =
      std::is_same_v<DeviceType, Kokkos::Cuda>;
#else
    constexpr bool cuda_execution_space = false;
#endif
    if (use_tiled_execution && !cuda_execution_space)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk use_tiled_execution yes under "
        "execution_stage_pipeline staged requires a CUDA build: the staged "
        "tiled walk runs on a CUDA device only; leave use_tiled_execution "
        "unset on this build");
    // Foundation staged execution replaces *stage execution*, not the direct
    // graph admission. A two-layer model admits that graph through the
    // generated whole-model R1 artifact. A single-interaction model has no R1
    // contract at all, so it admits the graph with no whole-model artifact;
    // its capacity direct plan still executes state-free M0/R0 operators, and
    // those are generated from the M0/R0 payloads every admitted model
    // carries. Nothing here falls back to whole-module execution.
    if (execution_deterministic && mace->has_field_coupling)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_deterministic yes is not "
        "available for MACEField models: the field-coupled staged route has "
        "no qualified deterministic stage variants in this release; use "
        "execution_deterministic no, or select execution_stage_pipeline "
        "whole-module");
    if (!std::is_same_v<Precision, float>)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_stage_pipeline staged "
        "requires the FP32 evaluator; use pair_style "
        "symmetrix/mace/float32/kk");
    if (!uses_direct_execution(mace->streamed_edges))
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_stage_pipeline staged "
        "requires streamed_edges direct");
    const bool mh0_tile_v4 = (tile_mode == "tile-v4");
    if (!mh0_tile_v4 && !mace->single_layer_readout
        && jit_host_artifact.empty() && jit_device_artifact.empty())
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_stage_pipeline staged for a "
        "foundation model also needs the generated whole-model direct "
        "artifact (jit_host_artifact or jit_device_artifact): the staged "
        "modules replace stage execution, not the direct graph admission");
    if (!mh0_tile_v4
        && (jit_m0_device_artifact.empty() || jit_r0_device_artifact.empty()))
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_stage_pipeline staged for a "
        "foundation model requires the state-free M0 and R0 artifacts "
        "(jit_m0_device_artifact, jit_r0_device_artifact) the capacity direct "
        "plan admits; the pair-style fragment printed by "
        "`prepare_jit_device_artifact --lammps-arguments` carries them, and a "
        "host build loads the generated host plugins from the same paths");
    if (!mh0_tile_v4 && mode == "mpi_message_passing" && mace->has_field_coupling)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_stage_pipeline staged does "
        "not support MACEField models under mpi_message_passing: the staged "
        "walk has no hidden-state exchange for the field-coupled H1 pass; "
        "use tile_mode tile-v4 or execution_stage_pipeline whole-module");
    try {
      mace->set_direct_foundation(true);
      mace->set_direct_foundation_pipeline(true);
      if (mh0_tile_v4)
        mace->set_tile_v4_options(true, tile_atoms, memory_budget_bytes);
    } catch (const std::exception& exception) {
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_stage_pipeline staged is not "
        "supported by this model: {}", exception.what());
    }
    if (use_tiled_execution) {
      // The tiled walk advances one tile at a time and cannot keep an adjoint
      // rebound onto primal storage, so it refuses adjoint reuse by name. The
      // staged route otherwise reads an unpinned request as reuse; the tiled
      // request pins the retained layout here, before any plan or graph
      // exists, exactly as the Python route does.
      try {
        mace->set_mh0_state_policy("full-retention-v1", true);
      } catch (const std::exception& exception) {
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk use_tiled_execution yes under "
          "execution_stage_pipeline staged is not supported by this model: {}",
          exception.what());
      }
    }
  }
  if (use_tiled_execution && !uses_direct_execution(mace->streamed_edges))
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk use_tiled_execution yes requires streamed_edges direct");
  if (uses_direct_execution(mace->streamed_edges)) {
    if (!jit_host_artifact.empty()) {
      try {
        mace->load_jit_host_plugin(jit_host_artifact);
      } catch (const std::exception& exception) {
        error->all(
          FLERR,
          "Failed to load Execution host artifact '{}': {}",
          jit_host_artifact, exception.what());
      }
      if (!mace->jit_host_plugin_ready())
        error->all(FLERR, "Execution host artifact loaded without activating a JIT executor");
      utils::logmesg(
        lmp,
        "Activated Execution JIT host artifact '{}'\n",
        mace->jit_host_plugin_artifact_id());
    } else if (!jit_device_artifact.empty()) {
      try {
        mace->load_jit_device_plugin(
          jit_device_artifact, jit_device_blocks_per_compute_unit);
      } catch (const std::exception& exception) {
        error->all(
          FLERR,
          "Failed to load Execution device artifact '{}': {}",
          jit_device_artifact, exception.what());
      }
      if (!mace->jit_device_plugin_ready())
        error->all(FLERR, "Execution device artifact loaded without activating a JIT executor");
      utils::logmesg(
        lmp,
        "Activated Execution JIT device artifact '{}'\n",
        mace->jit_device_plugin_artifact_id());
#ifdef KOKKOS_ENABLE_HIP
      // The HIP R1 plugin takes its launch policy from the artifact descriptor
      // and ignores this keyword; M0 and R0 device modules without their own
      // keyword still honor it.
      if (jit_device_blocks_per_compute_unit_set && comm->me == 0) {
        const int artifact_blocks =
          mace->jit_device_plugin->persistent_blocks_per_compute_unit();
        if (jit_device_blocks_per_compute_unit != artifact_blocks)
          error->warning(
            FLERR,
            "pair_style symmetrix/mace/kk jit_device_blocks_per_compute_unit {} differs from "
            "the HIP R1 device artifact's own {} blocks per compute unit; the R1 artifact keeps "
            "its value, and the setting applies only to M0 and R0 device modules without "
            "their own jit_m0/jit_r0_device_blocks_per_compute_unit",
            jit_device_blocks_per_compute_unit, artifact_blocks);
      }
#endif
    } else if (!mace->single_layer_readout
               && execution_stage_pipeline != "staged"
               && execution_stage_pipeline != "whole-module") {
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk streamed_edges direct requires "
        "jit_host_artifact or jit_device_artifact; direct execution does not "
        "fall back to another algorithm");
    }
    if (!jit_m0_device_artifact.empty()) {
      try {
        // The keyword names predate host low-memory execution: a host build
        // loads the generated state-free M0 host plugin from the same
        // artifact path, a device build loads the device module. The
        // artifact's own embedded identity is what admits either.
        if constexpr (symmetrix::execution::host_execution_space<DeviceType>)
          mace->load_m0_host_plugin(jit_m0_device_artifact);
        else
          mace->load_m0_device_module(
            jit_m0_device_artifact, jit_m0_device_schedule,
            jit_m0_device_blocks_per_compute_unit != 0
              ? jit_m0_device_blocks_per_compute_unit
              : jit_device_blocks_per_compute_unit);
      } catch (const std::exception& exception) {
        error->all(
          FLERR,
          "Failed to load Execution M0 artifact '{}': {}",
          jit_m0_device_artifact, exception.what());
      }
      if (!mace->m0_device_module_ready() && !mace->m0_host_plugin_ready())
        error->all(FLERR, "Execution M0 artifact loaded without activating an M0 executor");
      utils::logmesg(
        lmp,
        "Activated Execution M0 device artifact '{}' with schedule '{}'\n",
        mace->m0_device_module_artifact_id(),
        mace->m0_device_module_schedule_name());
    }
    if (!jit_r0_device_artifact.empty()) {
      try {
        // Same keyword history as M0: a host build loads the generated R0
        // host plugin, a device build the device module. R0 takes the common
        // block count and the loader's default schedule when it has no
        // keywords of its own.
        if constexpr (symmetrix::execution::host_execution_space<DeviceType>) {
          // The generated R0 host plugin's identity includes the host JIT
          // policy's effective target, the same compiler-free resolution the
          // stage set uses. The keyword names the artifact, not its target.
          const auto candidates =
            symmetrix::hostpolicy::host_policy_candidates();
          if (candidates.empty())
            error->all(
              FLERR,
              "pair_style symmetrix/mace/kk could not resolve a host JIT "
              "policy for the R0 host plugin");
          mace->load_r0_host_plugin(
            jit_r0_device_artifact, false, candidates.front().effective_target);
        } else
          mace->load_r0_device_module(
            jit_r0_device_artifact,
            jit_r0_device_blocks_per_compute_unit != 0
              ? jit_r0_device_blocks_per_compute_unit
              : jit_device_blocks_per_compute_unit,
            false,
            jit_r0_device_schedule.empty() ? "receiver-edge16" : jit_r0_device_schedule);
      } catch (const std::exception& exception) {
        error->all(
          FLERR,
          "Failed to load Execution R0 artifact '{}': {}",
          jit_r0_device_artifact, exception.what());
      }
      if (!mace->r0_device_module_ready() && !mace->r0_host_plugin_ready())
        error->all(FLERR, "Execution R0 artifact loaded without activating an R0 executor");
      utils::logmesg(
        lmp,
        "Activated Execution R0 device artifact '{}'\n",
        mace->r0_device_module_artifact_id());
    }
  } else if (!jit_host_artifact.empty() || !jit_device_artifact.empty()) {
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk JIT artifacts require streamed_edges direct");
  }
  // Staged foundation execution runs the capacity direct plan: its compact
  // edge geometry is what the foundation admission requires, and the
  // whole-model direct artifact loaded above supplies the generated RTC
  // execution that plan needs. An explicit `profile` is honored as given.
  const std::string plan_profile = execution_profile;
  try {
    mace->set_execution_plan_request(
      mace->streamed_edges_mode(), plan_profile, debug_execution_plan);
  } catch (const std::exception& exception) {
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk could not resolve profile '{}': {}",
      plan_profile, exception.what());
  }
  if (execution_stage_pipeline == "staged") {
    // The direct-pipeline policy and its artifact are already fixed above;
    // resolve the stage set and hand it to the evaluator.
    auto staged = prepare_staged_set(std::string(arg[2]));
    load_foundation_stage_set(staged);
    if (!mace->foundation_pipeline_ready())
      error->all(
        FLERR,
        "the foundation stage set loaded without becoming ready; refusing to "
        "continue");
  }
  if (tile_mode != "tile-v4") {
    try {
      mace->resolve_execution_plan();
    } catch (const std::exception& exception) {
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk could not resolve profile '{}': {}",
        execution_profile, exception.what());
    }
  }
  if (comm->me == 0) {
    utils::logmesg(
      lmp, "Symmetrix execution profile='{}'\n", execution_profile);
    if (use_tiled_execution)
      utils::logmesg(lmp, "Allowed fixed-workspace execution\n");
  }
  execution_graph_generation = 0;
  staged_tiled_plan_logged = false;
  execution_num_nodes = 0;
  execution_num_feature_nodes = 0;
  execution_num_edges = 0;
  execution_topology_fingerprint = 0;
  execution_pair_evaluation_count = 0.0;
  execution_pair_seconds = 0.0;
  execution_mpi_hidden_state_forward_seconds = 0.0;
  execution_mpi_hidden_state_reverse_seconds = 0.0;
  execution_mpi_hidden_state_seconds = 0.0;
  execution_mpi_hidden_state_forward_calls = 0.0;
  execution_mpi_hidden_state_reverse_calls = 0.0;
  execution_graph_rebuild_count = 0.0;
  execution_geometry_refresh_count = 0.0;
  execution_geometry_only_update_count = 0.0;
  execution_h1_allocation_count = 0.0;
  execution_mpi_staged_packet_d2h_bytes = 0.0;
  execution_mpi_staged_packet_h2d_bytes = 0.0;
  execution_mpi_staged_index_h2d_bytes = 0.0;
  if (mace->has_field_coupling && !electric_field_set)
    error->all(FLERR, "MACEField models require pair_style symmetrix/mace/kk electric_field Ex Ey Ez");

  // extract atomic numbers from pair_coeff
  mace_types = Kokkos::View<int*>("mace_types", atom->ntypes);
  auto h_mace_types = Kokkos::create_mirror_view(mace_types);
  auto h_mace_atomic_numbers = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mace->atomic_numbers);
  auto active_mace_types = std::vector<int>();
  active_mace_types.reserve(atom->ntypes);
  for (int i=3; i<narg; ++i) {
    // find atomic number for element in arg[i]
    auto iter1 = std::find(periodic_table.begin(), periodic_table.end(), arg[i]);
    if (iter1 == periodic_table.end())
      error->all(FLERR, "{} does not appear in the periodic table", arg[i]);
    int atomic_number = std::distance(periodic_table.begin(), iter1) + 1;
    // find mace index corresponding to this element
    int mace_index = -1;
    for (int j=0; j<mace->atomic_numbers.size(); ++j)
        if (h_mace_atomic_numbers(j) == atomic_number)
            mace_index = j;
    if (mace_index < 0)
      error->all(FLERR, "Problem matching LAMMPS types to MACEKokkos types.");
    utils::logmesg(lmp, "  mapping LAMMPS type {} ({}) to MACEKokkos type {}\n",
                   i-2, arg[i], mace_index);
    h_mace_types(i-3) = mace_index;
    active_mace_types.push_back(mace_index);
  }
  mace->prepare_active_types(active_mace_types);
  Kokkos::deep_copy(mace_types, h_mace_types);
  host_mace_types.assign(h_mace_types.data(), h_mace_types.data() + atom->ntypes);

  // set message size
  // D3 needs each node's atomic number. Record the LAMMPS-type map here so the
  // correction never re-derives it from pair_coeff arguments.
  type_atomic_number.assign(atom->ntypes+1, 0);
  for (int i=3; i<narg; ++i) {
    auto number = std::find(periodic_table.begin(), periodic_table.end(), arg[i]);
    type_atomic_number[i-2] =
        static_cast<int>(std::distance(periodic_table.begin(), number)) + 1;
  }
  if (dispersion_d3 && mace->has_field_coupling)
    error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 is not supported with MACEField models");
  mh1_halo_.invalidate();
  mh1_collective_.reset();
  if (mode == "mpi_message_passing") {
    if (mace->single_layer_readout || tile_mode == "tile-v4") {
      comm_forward = 0;
      comm_reverse = 0;
    } else {
      const char* transport_env = std::getenv("SYMMETRIX_MPI_TRANSPORT");
      const bool force_legacy_lammps_comm =
        transport_env && std::string_view(transport_env) == "lammps-comm";
      // Default ON on HIP (RCCL P2P / FP32 direct halo); opt-in on CUDA and CPU
      // via SYMMETRIX_FOUNDATION_DIRECT_HALO=1 so existing CUDA/CPU MPI paths
      // remain unchanged by default.
      const char* direct_halo_env = std::getenv("SYMMETRIX_FOUNDATION_DIRECT_HALO");
#ifdef KOKKOS_ENABLE_HIP
      const bool direct_halo_enabled =
        !force_legacy_lammps_comm
        && (!direct_halo_env || std::string_view(direct_halo_env) != "0");
#else
      const bool direct_halo_enabled =
        !force_legacy_lammps_comm
        && direct_halo_env && std::string_view(direct_halo_env) == "1";
#endif
      const bool want_direct_halo =
        direct_halo_enabled
        && std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>
        && std::is_same_v<Precision, float>
        && comm->nprocs > 1
        && uses_prepared_execution(mace->streamed_edges)
        && mace->direct_foundation_pipeline_requested()
        && !use_tiled_execution
        && !mace->has_field_coupling;
      if (want_direct_halo) {
#ifndef MPI_STUBS
        try {
          auto transport = std::make_shared<PolarMeshMPI<Precision>>(
            world, lmp->kokkos && lmp->kokkos->gpu_aware_flag);
          if (comm->me == 0)
            utils::logmesg(lmp, "Foundation H1 halo transport {} ({})\n",
                           transport->transport_name(), transport->transport_reason());
#ifdef KOKKOS_ENABLE_HIP
          const char *setting = std::getenv("SYMMETRIX_HIP_H1_OVERLAP");
          const std::string_view overlap = setting ? setting : "0";
          if (overlap != "0" && std::string_view(transport->transport_name()) != "nccl")
            throw std::invalid_argument("HIP H1 overlap requires direct RCCL");
          mh1_halo_.configure_overlap(overlap);
          mace->foundation_partition_halo = overlap != "0";
          if (comm->me == 0 && mace->foundation_partition_halo)
            utils::logmesg(lmp, "Foundation HIP H1 overlap {}\n",setting);
#endif
          mh1_collective_ = std::move(transport);
        } catch (const std::exception &exception) {
          error->one(FLERR, "Foundation MPI transport initialization failed: {}", exception.what());
        }
#endif
      }
      if (mh1_collective_) {
        comm_forward = 0;
        comm_reverse = 0;
      } else {
        comm_forward = checked_comm_value_count(1, "per-atom");
        comm_reverse = comm_forward;
      }
    }
  } else {
    comm_forward = 0;
    comm_reverse = 0;
  }

  for (int i=1; i<atom->ntypes+1; i++)
    for (int j=i; j<atom->ntypes+1; j++)
      setflag[i][j] = 1;
  coeff_settings_key = settings_key;
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
double PairSymmetrixMACEKokkos<DeviceType, Precision>::init_one(int i, int j)
{
  if (setflag[i][j] == 0) error->all(FLERR, "All pair coeffs are not set");

  const double model_cutoff = mh1_model ? mace_nonlinear->r_cut : mace->r_cut;
  // The force cutoff sizes the local neighbour rows, the ghost halo, and the
  // cutoff LAMMPS reports for communication, so D3 raises it to the widest range
  // it reads: its pair term and its coordination shells.
  const double dispersion_cutoff = dispersion_d3
      ? std::max(dispersion_pair_cutoff, dispersion_coordination_cutoff) : 0.0;
  const double cutoff = dispersion_d3
      ? std::max(model_cutoff, dispersion_cutoff) : model_cutoff;
  if (ghostneigh)
    cutghost[i][j] = cutghost[j][i] = cutoff;
  return cutoff;
}

/* ----------------------------------------------------------------------
   MACE_Nonlinear (MH1) pair coefficients: bundle-path loading
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::coeff_mh1(int narg, char **arg)
{
  if (!std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>)
    error->all(
      FLERR,
      "MACE_Nonlinear models require the pair_style symmetrix/mace/kk variant "
      "whose Kokkos device matches the Symmetrix execution space");
  if (dispersion_d3)
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk dispersion d3 does not support "
      "MACE_Nonlinear (MH-1) models");
  if (!jit_host_artifact.empty() || !jit_device_artifact.empty()
      || !jit_m0_device_artifact.empty() || !jit_r0_device_artifact.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk JIT artifact keywords do not apply to "
      "MACE_Nonlinear models; use execution_stage_pipeline staged for the "
      "staged route");

  utils::logmesg(lmp, "Loading MACE_Nonlinear model from \'{}\' ... ", arg[2]);
  try {
    mace_nonlinear = std::make_unique<MaceNonlinearKokkosT<Precision>>(
      arg[2], prediction_head);
  } catch (const std::exception &exception) {
    error->all(
      FLERR, "Failed to load MACE_Nonlinear model \'{}\': {}",
      arg[2], exception.what());
  }
  if (!mace_nonlinear->is_mh1_family())
    error->all(
      FLERR,
      "The MACE_Nonlinear model \'{}\' is not an MH-1 family model: {}",
      arg[2], mace_nonlinear->mh1_family_rejection_reason());
  if (mace_nonlinear->has_field_coupling)
    error->all(
      FLERR,
      "MACEField nonlinear models are not supported by pair_style "
      "symmetrix/mace/kk");
  mh1_model = true;
  utils::logmesg(lmp, "success (MH1, r_cut {})\n", mace_nonlinear->r_cut);

  // The whole-module monolith is this release's default. Staged execution is
  // an explicit opt-in and the only path that loads stage modules here;
  // neither owner silently falls back to the other.
  if (execution_stage_pipeline == "staged") {
    // One native resolution derived from the loaded model, then the ordered
    // per-stage lookup (requested roots -> package roots -> user cache ->
    // compile-on-miss). A miss under a no-compile policy fails loudly; the
    // staged path never falls back to another execution path.
    if (execution_deterministic)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk execution_deterministic yes is not "
        "available for MACE_Nonlinear models: the MH-1 staged route has no "
        "deterministic stage variants in this release; use "
        "execution_deterministic no, or select execution_stage_pipeline "
        "whole-module");
    if (tile_mode == "tile-v3")
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v3 applies to MH-0 "
        "models only; use tile_mode untiled, tiled, or tile-v4 for MH-1");
    auto staged = prepare_staged_set(std::string(arg[2]));
    load_mh1_stage_set(staged);
    // `auto` (the default) resolves to the native staged walk on host and
    // SM120 builds. An explicit `whole-module` keeps the loaded stage set for
    // inspection but evaluates through the monolith.
    std::string walk = mh1_walk;
    if (walk == "auto")
      walk = "native";
    if ((tile_mode == "tile-v4" || tile_mode == "tiled") && walk == "whole-module")
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode {} conflicts with "
        "mh1_walk whole-module", tile_mode);
    if (comm->me == 0)
      utils::logmesg(
        lmp,
        "Symmetrix MH1 walk selection: {} (requested {})\n", walk, mh1_walk);
    try {
      mace_nonlinear->set_mh1_pipeline_walk(walk);
      if (tile_mode == "tile-v4") {
        mace_nonlinear->set_mh1_tile_v4_options(
          true, tile_atoms, memory_budget_bytes);
      } else if (tile_mode == "tiled") {
        mace_nonlinear->configure_mh1_walk_tiling(0, "recompute-v1");
      }
    } catch (const std::exception &exception) {
      error->all(FLERR, "MH1 walk selection failed: {}", exception.what());
    }
  } else {
    try {
      mace_nonlinear->set_mh1_pipeline_walk("whole-module");
    } catch (const std::exception &exception) {
      error->all(FLERR, "MH1 walk selection failed: {}", exception.what());
    }
    if (comm->me == 0)
      utils::logmesg(
        lmp,
        "Symmetrix MH1 execution pipeline='whole-module' (native monolith "
        "evaluator; no stage set loaded)\n");
  }

  // extract atomic numbers from pair_coeff
  mace_types = Kokkos::View<int*>("mace_types", atom->ntypes);
  auto h_mace_types = Kokkos::create_mirror_view(mace_types);
  auto h_mace_atomic_numbers = Kokkos::create_mirror_view_and_copy(
    Kokkos::HostSpace(), mace_nonlinear->atomic_numbers);
  for (int i=3; i<narg; ++i) {
    auto iter1 = std::find(periodic_table.begin(), periodic_table.end(), arg[i]);
    if (iter1 == periodic_table.end())
      error->all(FLERR, "{} does not appear in the periodic table", arg[i]);
    int atomic_number = std::distance(periodic_table.begin(), iter1) + 1;
    int mace_index = -1;
    for (int j=0; j<mace_nonlinear->atomic_numbers.extent(0); ++j)
      if (h_mace_atomic_numbers(j) == atomic_number)
        mace_index = j;
    if (mace_index < 0)
      error->all(FLERR, "Problem matching LAMMPS types to MACE_Nonlinear types.");
    utils::logmesg(lmp, "  mapping LAMMPS type {} ({}) to MACE_Nonlinear type {}\n",
                   i-2, arg[i], mace_index);
    h_mace_types(i-3) = mace_index;
  }
  Kokkos::deep_copy(mace_types, h_mace_types);
  host_mace_types.assign(h_mace_types.data(), h_mace_types.data() + atom->ntypes);

  comm_forward = comm_reverse = 0;
  mh1_halo_.invalidate();
  mh1_collective_.reset();
  if (tile_mode != "tile-v4" && mode == "mpi_message_passing" && comm->nprocs > 1) {
#ifndef MPI_STUBS
    try {
      auto transport = std::make_shared<PolarMeshMPI<Precision>>(
        world, lmp->kokkos && lmp->kokkos->gpu_aware_flag);
      if (comm->me == 0)
        utils::logmesg(lmp, "MH-1 halo transport {} ({})\n",
                       transport->transport_name(), transport->transport_reason());
      mh1_collective_ = std::move(transport);
    } catch (const std::exception &exception) {
      error->one(FLERR, "MH-1 MPI transport initialization failed: {}", exception.what());
    }
#else
    error->all(FLERR, "MH-1 mpi_message_passing requires an MPI build");
#endif
  }

  for (int i=1; i<atom->ntypes+1; i++)
    for (int j=i; j<atom->ntypes+1; j++)
      setflag[i][j] = 1;
  coeff_settings_key = settings_key;
}


namespace {

// The high-level policy a staged request may supply as data. It carries only
// fields the native resolver consumes from the calling environment: nothing
// here selects or identifies an artifact.
struct StagePolicyDocument {
  std::string target;
  std::string precision;
  std::string profile;
  long long edge_tile = 64;
  int stage_jobs = 0;
  std::map<std::string, std::string> variants;
};

// A staged request consumes the native model resolution. Anything that would
// smuggle in a bundle manifest, a prepare request, or an expanded stage list
// is refused by name rather than ignored.
StagePolicyDocument read_stage_policy_document(const std::string &path)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::invalid_argument("'" + path + "' could not be opened");
  nlohmann::json value;
  try {
    stream >> value;
  } catch (const std::exception &exception) {
    throw std::invalid_argument(
      "'" + path + "' is not valid JSON: " + std::string(exception.what()));
  }
  if (!value.is_object())
    throw std::invalid_argument("'" + path + "' must be a JSON object");
  for (const char *forbidden : {"format", "manifest", "manifest_path",
                                "bundle", "request_sha256", "request",
                                "stages", "pipeline", "sequence_version",
                                "model_sha256", "model_file_sha256", "abi",
                                "build_base", "host_policy", "cxx_flags"})
    if (value.contains(forbidden))
      throw std::invalid_argument(
        std::string("'") + path + "' carries the unsupported field '"
        + forbidden + "'; a staged request consumes the native high-level "
        "model resolution and ordered stage keys, never a bundle manifest, "
        "prepare request, or expanded stage list");
  StagePolicyDocument document;
  const auto text = [&value, &path](const char *key) -> std::string {
    const auto found = value.find(key);
    if (found == value.end())
      return {};
    if (!found->is_string())
      throw std::invalid_argument(
        std::string("'") + path + "' field '" + key + "' must be a string");
    return found->get<std::string>();
  };
  document.target = text("target");
  document.precision = text("precision");
  document.profile = text("profile");
  if (value.contains("edge_tile")) {
    if (!value.at("edge_tile").is_number_integer())
      throw std::invalid_argument(
        "'" + path + "' field 'edge_tile' must be an integer");
    document.edge_tile = value.at("edge_tile").get<long long>();
  }
  if (value.contains("stage_jobs")) {
    if (!value.at("stage_jobs").is_number_integer())
      throw std::invalid_argument(
        "'" + path + "' field 'stage_jobs' must be an integer");
    document.stage_jobs = value.at("stage_jobs").get<int>();
  }
  if (value.contains("variants")) {
    if (!value.at("variants").is_object())
      throw std::invalid_argument(
        "'" + path + "' field 'variants' must be an object");
    for (const auto &item : value.at("variants").items()) {
      if (!item.value().is_string())
        throw std::invalid_argument(
          "'" + path + "' variant '" + item.key() + "' must be a string");
      document.variants[item.key()] = item.value().get<std::string>();
    }
  }
  for (const auto &item : value.items()) {
    const std::string &key = item.key();
    if (key == "target" || key == "precision" || key == "profile"
        || key == "edge_tile" || key == "stage_jobs" || key == "variants")
      continue;
    throw std::invalid_argument(
      "'" + path + "' carries the unsupported field '" + key
      + "'; admitted fields are target, precision, profile, edge_tile, "
        "stage_jobs, and variants");
  }
  return document;
}

} // namespace

/* ----------------------------------------------------------------------
   resolve and prepare the staged set: native model resolution plus the
   ordered per-stage lookup (requested roots -> package roots -> user cache ->
   compile-on-miss)
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
symmetrix::stagebundle::NativeStageSet
PairSymmetrixMACEKokkos<DeviceType, Precision>::prepare_staged_set(
    const std::string &model_path)
{
  symmetrix::stagebundle::NativeStageSetRequest request;
  request.model_path = model_path;
  request.pipeline = mh1_model ? "mh1" : "mh0";
#if defined(KOKKOS_ENABLE_HIP)
  // The loaded device's gfx target is the staged target on a HIP build; the
  // same native environment feeds the stage resolver's runtime check so this
  // admission cannot drift from it.
  const auto environment = execution_device_execution_environment();
  if (!environment.available || environment.backend != "hip"
      || environment.architecture.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk execution_stage_pipeline staged could "
      "not resolve the loaded HIP device target; request "
      "execution_stage_pipeline whole-module explicitly instead");
  request.target = environment.architecture;
#else
  request.target = "host";
#if defined(KOKKOS_ENABLE_CUDA)
  const int capability = mh1_model
    ? mace_nonlinear->execution_cuda_compute_capability()
    : mace->execution_cuda_compute_capability();
  if (capability <= 0)
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk execution_stage_pipeline staged could "
      "not resolve the loaded CUDA device compute capability; request "
      "execution_stage_pipeline whole-module explicitly instead");
  request.target = "sm_" + std::to_string(capability);
  request.compute_capability = {
    {"available", true},
    {"compute_capability",
     std::to_string(capability / 10) + "." + std::to_string(capability % 10)},
    {"compute_capability_code", capability}};
#endif
#endif
  request.precision = mh1_model && std::is_same_v<Precision, double>
    ? "float64" : "float32";
  request.profile = "generic_abi3";
  request.edge_tile = 64;
  request.deterministic = execution_deterministic;
  // Package-only and none both probe caches without probing a compiler; a
  // miss under either is a loud failure (no uncompiled fallback).
  request.compile_on_miss = stage_compile_policy == "prepare-on-miss";
  request.stage_jobs = request.compile_on_miss ? 4 : 0;
  request.allow_uncompiled_fallback = false;
  const std::string cache_root =
    symmetrix::jitbundle::user_cache_root_from_environment();
  if (cache_root.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk execution_stage_pipeline staged requires "
      "a user stage cache root; set SYMMETRIX_JIT_CACHE or XDG_CACHE_HOME");
  request.cache_root = cache_root;
  for (const std::string &root : stage_package_roots)
    request.package_roots.emplace_back(root);
  if (!stage_prepare_request.empty()) {
    StagePolicyDocument document;
    try {
      document = read_stage_policy_document(stage_prepare_request);
    } catch (const std::exception &exception) {
      error->all(
        FLERR, "pair_style symmetrix/mace/kk stage_prepare_request: {}",
        exception.what());
    }
    if (!document.target.empty() && document.target != request.target)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk stage_prepare_request target '{}' "
        "disagrees with this backend's '{}'", document.target, request.target);
    if (!document.precision.empty() && document.precision != request.precision)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk stage_prepare_request precision '{}' "
        "disagrees with the staged FP32 evaluator", document.precision);
    if (!document.profile.empty())
      request.profile = document.profile;
    request.edge_tile = document.edge_tile;
    request.variants = document.variants;
    if (document.stage_jobs > 0)
      request.stage_jobs = document.stage_jobs;
  }

  symmetrix::stagebundle::NativeStageSet staged;
  try {
    staged = symmetrix::stagebundle::prepare_native_stage_set(request);
  } catch (const std::exception &exception) {
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk staged {} resolution failed for '{}': {}",
      request.pipeline, model_path, exception.what());
  }
  if (staged.prepared.status != "ready") {
    std::string detail = staged.prepared.reason;
    if (detail.empty())
      detail = "no stage artifact could be resolved";
    for (std::size_t index = 0;
         index < staged.prepared.diagnostics.size() && index < 3; ++index)
      detail += " [" + staged.prepared.diagnostics[index] + "]";
    error->all(
      FLERR,
      "No staged {} set could be prepared for model '{}' under policy '{}' "
      "and target '{}': {} (compile failures and misses never fall back to "
      "whole-module execution)",
      request.pipeline, model_path, stage_compile_policy, request.target,
      detail);
  }
  if (comm->me == 0)
    utils::logmesg(
      lmp,
      "Prepared staged {} set for '{}': {} stages, source: {} compiled, {} "
      "user-cache, {} package, {} requested (target {}, policy {})\n",
      request.pipeline, model_path, staged.prepared.outcomes.size(),
      staged.prepared.compiled, staged.prepared.cache_hits,
      staged.prepared.package_hits, staged.prepared.requested_hits,
      request.target, stage_compile_policy);
  return staged;
}

/* ----------------------------------------------------------------------
   load the nine foundation stage modules (MH0)
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::load_foundation_stage_set(
    symmetrix::stagebundle::NativeStageSet &staged)
{
  const bool host_target = staged.resolution.target == "host";
  const std::string artifact_field = host_target ? "so_sha256" : "cubin_sha256";
  std::vector<symmetrix::execution::FoundationStageModuleRequest> requests;
  requests.reserve(staged.prepared.outcomes.size());
  for (const auto &outcome : staged.prepared.outcomes) {
    const auto &record = outcome.record;
    symmetrix::execution::FoundationStageModuleRequest request;
    request.stage = outcome.stage;
    request.path = record.value("path", std::string());
    request.artifact_id = record.value("artifact_id", std::string());
    request.stage_fingerprint =
      record.value("stage_fingerprint", std::string());
    // The pair requests the artifact by its ordered stage key.
    request.cache_key = outcome.source_sha256;
    request.cubin_sha256 = record.value(artifact_field, std::string());
    request.variant = record.value("variant", std::string());
    request.layout = record.value("layout", std::string());
    request.target = record.value("target", std::string());
    request.native_source_content_sha256 =
      record.value("native_source_content_sha256", std::string());
    request.model_sha256 = record.value("model_sha256", std::string());
    request.model_file_sha256 =
      record.value("model_file_sha256", std::string());
    request.access = record.value("access", std::string());
    request.access_sha256 = record.value("access_sha256", std::string());
    request.profile = record.value("profile", std::string());
    request.stage_key = outcome.source_sha256;
    request.source_free = outcome.source_free;
    requests.push_back(std::move(request));
  }
  try {
    mace->load_foundation_pipeline_bundle(requests);
  } catch (const std::exception &exception) {
    error->all(
      FLERR,
      "Failed to load the foundation stage set: {}; the staged path does not "
      "fall back to whole-module execution", exception.what());
  }
  if (comm->me == 0)
    utils::logmesg(
      lmp,
      "Activated {} foundation stages ({} source-free package entries)\n",
      requests.size(),
      std::count_if(
        staged.prepared.outcomes.begin(), staged.prepared.outcomes.end(),
        [](const symmetrix::stagebundle::StageOutcome &outcome) {
          return outcome.source_free;
        }));
}

/* ----------------------------------------------------------------------
   load the seventeen MH1 stage modules
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::load_mh1_stage_set(
    symmetrix::stagebundle::NativeStageSet &staged)
{
  const bool host_target = staged.resolution.target == "host";
  const std::string artifact_field = host_target ? "so_sha256" : "cubin_sha256";
  nlohmann::json stages = nlohmann::json::array();
  for (const auto &outcome : staged.prepared.outcomes) {
    const auto &record = outcome.record;
    stages.push_back({
      {"stage", outcome.stage},
      {"kind", record.value("kind", std::string())},
      {"layer", record.value("layer", 0LL)},
      {"variant", record.value("variant", std::string())},
      {"artifact_id", record.value("artifact_id", std::string())},
      {"path", record.value("path", std::string())},
      {"cache_key", outcome.source_sha256},
      {"stage_fingerprint", record.value("stage_fingerprint", std::string())},
      {"access", record.value("access", std::string())},
      {"access_sha256", record.value("access_sha256", std::string())},
      {"target", record.value("target", std::string())},
      {"artifact_sha256", record.value(artifact_field, std::string())},
      {"topology", record.contains("topology")
        ? record.at("topology") : nlohmann::json::object()},
      {"source_free", outcome.source_free}});
  }
  // The declared topology is the projection this pair derived from the model
  // file it loaded; the evaluator's own packet/model admission and the
  // artifact-embedded identity checks run inside the loader. No bundle
  // manifest is read, so nothing can declare a foreign model's shape.
  const nlohmann::json bundle = {
    {"sequence_version", staged.resolution.sequence_version},
    {"topology", staged.resolution.packet_extents},
    {"stages", stages}};
  try {
    mace_nonlinear->load_mh1_pipeline_bundle(
      bundle, staged.resolution.packet_extents,
      staged.resolution.packet_extents);
  } catch (const std::exception &exception) {
    error->all(
      FLERR,
      "Failed to load the MH1 stage set: {}; the staged path does not fall "
      "back to whole-module execution", exception.what());
  }
  if (!mace_nonlinear->mh1_pipeline_bundle_ready())
    error->all(
      FLERR,
      "the MH1 stage set loaded without becoming ready; refusing to continue");
  if (comm->me == 0)
    utils::logmesg(
      lmp,
      "Activated MH1 stage set '{}' ({} stages, {} source-free package "
      "entries, table generation {})\n",
      staged.resolution.sequence_version,
      mace_nonlinear->mh1_pipeline_module_count(),
      std::count_if(
        staged.prepared.outcomes.begin(), staged.prepared.outcomes.end(),
        [](const symmetrix::stagebundle::StageOutcome &outcome) {
          return outcome.source_free;
        }),
      mace_nonlinear->mh1_pipeline_table_generation());
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::init_style()
{
  // Compute initialization follows pair initialization, so rebuild the number
  // of active symmetrix/timing computes for every full LAMMPS initialization.
  execution_timing_enabled = 0.0;
  staged_tiled_plan_logged = false;
  if (atom->map_user == atom->MAP_NONE) error->all(FLERR, "symmetrix/mace/kk requires \'atom_modify map [yes|array|hash]\'");
  if (force->newton_pair == 0) error->all(FLERR, "symmetrix/mace/kk requires newton pair on");
  // The models take positions in Angstrom and return energies in eV; the unit
  // style is final once the box exists.
  if (strcmp(update->unit_style, "metal") != 0)
    error->all(FLERR, "symmetrix/mace/kk requires \'units metal\'");
  if (coeff_settings_key != settings_key)
    error->all(FLERR, "pair_style symmetrix/mace/kk options changed after pair_coeff; issue pair_coeff again");

  // Under pair_style hybrid or hybrid/overlay, Comm::init sizes the host
  // communication buffers from the wrapper's comm_forward and comm_reverse.
  // The wrapper took its sub-styles' sizes in settings(), before coeff() set
  // this style's from the model, so raise them here: the pair styles are
  // initialized before Comm::init runs.
  if (force->pair != this) {
    force->pair->comm_forward = std::max(force->pair->comm_forward, comm_forward);
    force->pair->comm_reverse = std::max(force->pair->comm_reverse, comm_reverse);
  }

  // D3 needs ghost rows only when the box is not fully periodic: it then
  // reads the pair's own list instead of the native periodic graph, and a
  // ghost source still needs its own coordination number from its own shell. A
  // source inside the coordination cutoff of an owned atom can sit that far
  // again from its own neighbours, so that halo spans twice the D3 range. A
  // fully periodic box needs neither.
  const bool fully_periodic = domain->periodicity[0] && domain->periodicity[1]
      && domain->periodicity[2];
  // The native periodic graph stands in for the whole edge set only when one
  // rank owns every atom; anything else reads the pair's own list, which needs
  // ghost rows for the same reasons.
  const bool dispersion_needs_ghost_rows =
      dispersion_d3 && !(fully_periodic && comm->nprocs == 1);
  const bool request_ghost_rows = dispersion_needs_ghost_rows;
  if (fully_periodic && !dispersion_needs_ghost_rows)
    ghostneigh = 0;

  double required_comm_cutoff = 0.0;
  if (tile_mode == "tile-v4" && comm->nprocs > 1) {
    const int depth = mh1_model
      ? mace_nonlinear->mh1_interaction_count()
      : (mace->single_layer_readout ? 1 : mace->num_interactions);
    const double model_cut = mh1_model ? mace_nonlinear->r_cut : mace->r_cut;
    required_comm_cutoff = std::max(
      required_comm_cutoff,
      static_cast<double>(depth) * model_cut + neighbor->skin);
  }
  if (dispersion_needs_ghost_rows)
    required_comm_cutoff = std::max(
        required_comm_cutoff,
        2*std::max(dispersion_pair_cutoff, dispersion_coordination_cutoff)
            + neighbor->skin);
  if (required_comm_cutoff > 0.0 && comm->get_comm_cutoff() < required_comm_cutoff) {
    std::string cutoff_val = fmt::format("{:.17g}", required_comm_cutoff);
    char *args[2];
    args[0] = (char *)"cutoff";
    args[1] = const_cast<char *>(cutoff_val.c_str());
    comm->modify_params(2, args);
    comm->cutghostuser = std::max(comm->cutghostuser, required_comm_cutoff);
    if (comm->me == 0)
      error->warning(FLERR, "symmetrix/mace/kk is setting the communication cutoff to {}", cutoff_val);
  }
  if (dispersion_d3) {
    // The native D3 kernels take stress from the cell, and a wrapped image
    // needs a cell to wrap into, so a collinear box is refused here rather
    // than at whichever step it first appears. The functional table lives in
    // the native package; resolving it now keeps an unsupported functional an
    // input error instead of a first-evaluation failure.
    const double cell[9] = {
        domain->xprd, 0.0, 0.0,
        domain->xy, domain->yprd, 0.0,
        domain->xz, domain->yz, domain->zprd};
    const double determinant =
        cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
        -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
        +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
    if (!(std::abs(determinant) > 0.0))
      error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 requires a non-degenerate cell with a non-zero volume");
    ensure_dispersion_evaluator();
  }
  auto request = neighbor->add_request(this,
      request_ghost_rows
          ? (NeighConst::REQ_FULL | NeighConst::REQ_GHOST)
          : NeighConst::REQ_FULL);
  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::ensure_legacy_comm_capacity(
    std::size_t num_indices,
    std::size_t num_values)
{
  if (legacy_comm_indices.extent(0) < num_indices)
    Kokkos::realloc(legacy_comm_indices, num_indices);
  if (legacy_comm_packet.extent(0) < num_values)
    Kokkos::realloc(legacy_comm_packet, num_values);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
int PairSymmetrixMACEKokkos<DeviceType, Precision>::checked_comm_value_count(
    std::size_t num_atoms,
    const char *operation)
{
  const auto num_LM = static_cast<std::size_t>(mace->num_LM);
  const auto num_channels = static_cast<std::size_t>(mace->num_channels);
  const auto int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (num_LM == 0 || num_channels == 0 || num_LM > int_max/num_channels) {
    error->one(FLERR,
      "pair_style symmetrix/mace/kk {} communication width exceeds the LAMMPS int-count ABI",
      operation);
    return 0;
  }
  const auto values_per_atom = num_LM*num_channels;
  if (num_atoms > int_max/values_per_atom) {
    error->one(FLERR,
      "pair_style symmetrix/mace/kk {} communication packet exceeds the LAMMPS int-count ABI",
      operation);
    return 0;
  }
  return static_cast<int>(num_atoms*values_per_atom);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
bool PairSymmetrixMACEKokkos<DeviceType, Precision>::
staged_distributed_h1_exchange() const
{
  return mace && execution_stage_pipeline == "staged"
    && mace->direct_foundation_pipeline_requested()
    && !mace->single_layer_readout;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::
log_staged_tiled_plan()
{
  if (comm->me != 0 || staged_tiled_plan_logged) return;
  const auto report = mace->foundation_pipeline_report();
  utils::logmesg(
    lmp,
    "Symmetrix staged tiled plan: plan={} workspace_nodes={} "
    "workspace_edges={} tile_row_capacity={} tile_edge_capacity={} "
    "workspace_estimate_bytes={} measured_workspace_bytes={}\n",
    report.at("plan"), report.at("workspace_nodes"),
    report.at("workspace_edges"),
    mace->foundation_pipeline_tile_row_capacity,
    mace->foundation_pipeline_tile_edge_capacity,
    report.at("workspace_estimate_bytes"),
    report.at("measured_workspace_bytes"));
  staged_tiled_plan_logged = true;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
int PairSymmetrixMACEKokkos<DeviceType, Precision>::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/, int * /*pbc*/)
{
  const auto num_indices = static_cast<std::size_t>(n);
  const auto value_count = checked_comm_value_count(num_indices, "forward-pack");
  const auto num_values = static_cast<std::size_t>(value_count);
  ensure_legacy_comm_capacity(num_indices, num_values);

  using unmanaged_host_indices = Kokkos::View<
      const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using unmanaged_host_packet = Kokkos::View<
      double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const unmanaged_host_indices host_indices(list, num_indices);
  const unmanaged_host_packet host_packet(buf, num_values);
  const auto device_indices = Kokkos::subview(
      legacy_comm_indices, std::pair<std::size_t,std::size_t>{0, num_indices});
  const auto device_packet = Kokkos::subview(
      legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
  Kokkos::deep_copy(device_indices, host_indices);

  const auto H1 = this->H1;
  const int channels = mace->num_channels;
  const int row = mace->num_LM*channels;
  Kokkos::parallel_for(
    "PairSymmetrixMACEKokkos::pack_forward_comm_host_staged",
    Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, value_count),
    KOKKOS_LAMBDA (const int offset) {
      const int atom = offset/row;
      const int feature = offset%row;
      device_packet(offset) = H1(device_indices(atom), feature/channels, feature%channels);
    });
  Kokkos::deep_copy(host_packet, device_packet);
  execution_mpi_staged_index_h2d_bytes += num_indices * sizeof(int);
  execution_mpi_staged_packet_d2h_bytes += num_values * sizeof(double);
  return value_count;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
int PairSymmetrixMACEKokkos<DeviceType, Precision>::pack_forward_comm_kokkos(
    int n, DAT::tdual_int_1d k_sendlist, DAT::tdual_double_1d &buf, int /*pbc_flag*/, int * /*pbc*/)
{
  const auto d_sendlist = k_sendlist.view<DeviceType>();
  auto d_buf = buf.view<DeviceType>();
  const auto H1 = this->H1;
  const auto value_count = checked_comm_value_count(
    static_cast<std::size_t>(n), "forward-pack");
  // The checked packet length permits 32-bit indices with channels fastest.
  const int channels = mace->num_channels;
  const int row = mace->num_LM*channels;
  Kokkos::parallel_for(
    "PairSymmetrixMACEKokkos::pack_forward_comm_kokkos",
    Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, value_count),
    KOKKOS_LAMBDA (const int offset) {
      const int atom = offset/row;
      const int feature = offset%row;
      d_buf(offset) = H1(d_sendlist(atom), feature/channels, feature%channels);
    });
  return value_count;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::unpack_forward_comm(int n, int first, double *buf)
{
  const auto value_count = checked_comm_value_count(
    static_cast<std::size_t>(n), "forward-unpack");
  const auto num_values = static_cast<std::size_t>(value_count);
  ensure_legacy_comm_capacity(0, num_values);

  using unmanaged_host_packet = Kokkos::View<
      const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const unmanaged_host_packet host_packet(buf, num_values);
  const auto device_packet = Kokkos::subview(
      legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
  Kokkos::deep_copy(device_packet, host_packet);

  auto H1 = this->H1;
  const int channels = mace->num_channels;
  const int row = mace->num_LM*channels;
  Kokkos::parallel_for(
    "PairSymmetrixMACEKokkos::unpack_forward_comm_host_staged",
    Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, static_cast<int>(num_values)),
    KOKKOS_LAMBDA (const int offset) {
      const int atom = offset/row;
      const int feature = offset%row;
      H1(first+atom, feature/channels, feature%channels) = device_packet(offset);
    });
  execution_mpi_staged_packet_h2d_bytes += num_values * sizeof(double);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::unpack_forward_comm_kokkos(int n, int first, DAT::tdual_double_1d &buf)
{
  auto H1 = this->H1;
  const auto num_values = static_cast<std::size_t>(
    checked_comm_value_count(static_cast<std::size_t>(n), "forward-unpack"));
  const auto d_buf = buf.view<DeviceType>();
  const auto destination = H1.data()
    + static_cast<std::size_t>(first)*H1.stride(0);
  // LAMMPS packets are double-valued, so FP32 still needs scalar conversion.
  if constexpr (std::is_same_v<Precision, double>) {
    using h1_view_type = std::remove_cv_t<decltype(H1)>;
    using buffer_view_type = std::remove_cv_t<decltype(d_buf)>;
    using unmanaged_source = Kokkos::View<
      const double*, typename buffer_view_type::device_type,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using unmanaged_destination = Kokkos::View<
      double*, typename h1_view_type::device_type,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const unmanaged_source source(d_buf.data(), num_values);
    const unmanaged_destination target(destination, num_values);
    Kokkos::deep_copy(target, source);
  } else {
    const auto source = d_buf.data();
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::unpack_forward_comm_convert",
      Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, static_cast<int>(num_values)),
      KOKKOS_LAMBDA (const int index) {
        destination[index] = static_cast<Precision>(source[index]);
      });
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
int PairSymmetrixMACEKokkos<DeviceType, Precision>::pack_reverse_comm(int n, int first, double *buf)
{
  const auto value_count = checked_comm_value_count(
    static_cast<std::size_t>(n), "reverse-pack");
  const auto num_values = static_cast<std::size_t>(value_count);
  ensure_legacy_comm_capacity(0, num_values);
  if (staged_distributed_h1_exchange()) {
    // Batched device pack of ghost adjoint rows into one contiguous D2H transfer.
    using unmanaged_host_packet = Kokkos::View<
        double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const unmanaged_host_packet host_packet(buf, num_values);
    const auto device_packet = Kokkos::subview(
        legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
    mace->pack_foundation_h1_adj_range(first, n, device_packet);
    Kokkos::deep_copy(host_packet, device_packet);
    execution_mpi_staged_packet_d2h_bytes += num_values * sizeof(double);
    return value_count;
  }

  using unmanaged_host_packet = Kokkos::View<
      double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const unmanaged_host_packet host_packet(buf, num_values);
  const auto device_packet = Kokkos::subview(
      legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
  const auto H1_adj = this->H1_adj;
  const int channels = mace->num_channels;
  const int row = mace->num_LM*channels;
  Kokkos::parallel_for(
    "PairSymmetrixMACEKokkos::pack_reverse_comm_host_staged",
    Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, static_cast<int>(num_values)),
    KOKKOS_LAMBDA (const int offset) {
      const int atom = offset/row;
      const int feature = offset%row;
      device_packet(offset) = H1_adj(first+atom, feature/channels, feature%channels);
    });
  Kokkos::deep_copy(host_packet, device_packet);
  execution_mpi_staged_packet_d2h_bytes += num_values * sizeof(double);
  return value_count;
}

/* ---------------------------------------------------------------------- */
template<class DeviceType, typename Precision>
int PairSymmetrixMACEKokkos<DeviceType, Precision>::pack_reverse_comm_kokkos(
    int n, int first, DAT::tdual_double_1d &buf)
{
  auto d_buf = buf.view<DeviceType>();
  const auto H1_adj = this->H1_adj;
  const auto value_count = checked_comm_value_count(
    static_cast<std::size_t>(n), "reverse-pack");
  const auto num_values = static_cast<std::size_t>(value_count);
  if (staged_distributed_h1_exchange()) {
    if constexpr (std::is_same_v<
            typename DeviceType::memory_space,
            typename Kokkos::DefaultExecutionSpace::memory_space>) {
      const auto device_packet = Kokkos::subview(
          d_buf, std::pair<std::size_t,std::size_t>{0, num_values});
      mace->pack_foundation_h1_adj_range(first, n, device_packet);
    } else {
      ensure_legacy_comm_capacity(0, num_values);
      const auto device_packet = Kokkos::subview(
          legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
      const auto dst_packet = Kokkos::subview(
          d_buf, std::pair<std::size_t,std::size_t>{0, num_values});
      mace->pack_foundation_h1_adj_range(first, n, device_packet);
      Kokkos::deep_copy(dst_packet, device_packet);
      execution_mpi_staged_packet_d2h_bytes += num_values * sizeof(double);
    }
    return value_count;
  }
  const auto source = H1_adj.data()
    + static_cast<std::size_t>(first)*H1_adj.stride(0);
  // LAMMPS packets are double-valued, so FP32 still needs scalar conversion.
  if constexpr (std::is_same_v<Precision, double>) {
    using h1_view_type = std::remove_cv_t<decltype(H1_adj)>;
    using buffer_view_type = std::remove_cv_t<decltype(d_buf)>;
    using unmanaged_source = Kokkos::View<
      const double*, typename h1_view_type::device_type,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using unmanaged_destination = Kokkos::View<
      double*, typename buffer_view_type::device_type,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const unmanaged_source input(source, num_values);
    const unmanaged_destination output(d_buf.data(), num_values);
    Kokkos::deep_copy(output, input);
  } else {
    auto destination = d_buf.data();
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::pack_reverse_comm_convert",
      Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, static_cast<int>(num_values)),
      KOKKOS_LAMBDA (const int index) {
        destination[index] = static_cast<double>(source[index]);
      });
  }
  return value_count;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::unpack_reverse_comm(int n, int *list, double *buf)
{
  const auto num_indices = static_cast<std::size_t>(n);
  const auto value_count = checked_comm_value_count(num_indices, "reverse-unpack");
  const auto num_values = static_cast<std::size_t>(value_count);
  ensure_legacy_comm_capacity(num_indices, num_values);
  if (staged_distributed_h1_exchange()) {
    // Batched H2D transfer + device-side atomic accumulation into H1 adjoint slab.
    using unmanaged_host_indices = Kokkos::View<
        const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using unmanaged_host_packet = Kokkos::View<
        const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const unmanaged_host_indices host_indices(list, num_indices);
    const unmanaged_host_packet host_packet(buf, num_values);
    const auto device_indices = Kokkos::subview(
        legacy_comm_indices, std::pair<std::size_t,std::size_t>{0, num_indices});
    const auto device_packet = Kokkos::subview(
        legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
    Kokkos::deep_copy(device_indices, host_indices);
    Kokkos::deep_copy(device_packet, host_packet);
    mace->add_foundation_h1_adj_indexed(n, device_indices, device_packet);
    execution_mpi_staged_index_h2d_bytes += num_indices * sizeof(int);
    execution_mpi_staged_packet_h2d_bytes += num_values * sizeof(double);
    return;
  }

  using unmanaged_host_indices = Kokkos::View<
      const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using unmanaged_host_packet = Kokkos::View<
      const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const unmanaged_host_indices host_indices(list, num_indices);
  const unmanaged_host_packet host_packet(buf, num_values);
  const auto device_indices = Kokkos::subview(
      legacy_comm_indices, std::pair<std::size_t,std::size_t>{0, num_indices});
  const auto device_packet = Kokkos::subview(
      legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
  Kokkos::deep_copy(device_indices, host_indices);
  Kokkos::deep_copy(device_packet, host_packet);

  auto H1_adj = this->H1_adj;
  const int channels = mace->num_channels;
  const int row = mace->num_LM*channels;
  // Each atom appears once in this swap, so each destination has one writer.
  Kokkos::parallel_for(
    "PairSymmetrixMACEKokkos::unpack_reverse_comm_host_staged",
    Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, static_cast<int>(num_values)),
    KOKKOS_LAMBDA (const int offset) {
      const int atom = offset/row;
      const int feature = offset%row;
      auto& value = H1_adj(device_indices(atom), feature/channels, feature%channels);
      value = value + static_cast<Precision>(device_packet(offset));
    });
  execution_mpi_staged_index_h2d_bytes += num_indices * sizeof(int);
  execution_mpi_staged_packet_h2d_bytes += num_values * sizeof(double);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::unpack_reverse_comm_kokkos(
    int n, DAT::tdual_int_1d k_sendlist, DAT::tdual_double_1d& buf)
{
  const auto d_sendlist = k_sendlist.view<DeviceType>();
  const auto d_buf = buf.view<DeviceType>();
  auto H1_adj = this->H1_adj;
  const auto num_values = static_cast<std::size_t>(
    checked_comm_value_count(static_cast<std::size_t>(n), "reverse-unpack"));
  if (staged_distributed_h1_exchange()) {
    const auto num_indices = static_cast<std::size_t>(n);
    if constexpr (std::is_same_v<
            typename DeviceType::memory_space,
            typename Kokkos::DefaultExecutionSpace::memory_space>) {
      const auto device_indices = Kokkos::subview(
          d_sendlist, std::pair<std::size_t,std::size_t>{0, num_indices});
      const auto device_packet = Kokkos::subview(
          d_buf, std::pair<std::size_t,std::size_t>{0, num_values});
      mace->add_foundation_h1_adj_indexed(n, device_indices, device_packet);
    } else {
      ensure_legacy_comm_capacity(num_indices, num_values);
      const auto src_indices = Kokkos::subview(
          d_sendlist, std::pair<std::size_t,std::size_t>{0, num_indices});
      const auto src_packet = Kokkos::subview(
          d_buf, std::pair<std::size_t,std::size_t>{0, num_values});
      const auto device_indices = Kokkos::subview(
          legacy_comm_indices, std::pair<std::size_t,std::size_t>{0, num_indices});
      const auto device_packet = Kokkos::subview(
          legacy_comm_packet, std::pair<std::size_t,std::size_t>{0, num_values});
      Kokkos::deep_copy(device_indices, src_indices);
      Kokkos::deep_copy(device_packet, src_packet);
      mace->add_foundation_h1_adj_indexed(n, device_indices, device_packet);
      execution_mpi_staged_index_h2d_bytes += num_indices * sizeof(int);
      execution_mpi_staged_packet_h2d_bytes += num_values * sizeof(double);
    }
    return;
  }
  const int channels = mace->num_channels;
  const int row = mace->num_LM*channels;
  // Each atom appears once in this swap, so each destination has one writer.
  Kokkos::parallel_for(
    "PairSymmetrixMACEKokkos::unpack_reverse_comm_kokkos",
    Kokkos::RangePolicy<Kokkos::IndexType<int>>(0, static_cast<int>(num_values)),
    KOKKOS_LAMBDA (const int offset) {
      const int atom = offset/row;
      const int feature = offset%row;
      auto& value = H1_adj(d_sendlist(atom), feature/channels, feature%channels);
      value = value + static_cast<Precision>(d_buf(offset));
    });
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute_no_domain_decomposition(int eflag, int vflag)
{
  ev_init(eflag, vflag, 0);

  if (eflag_atom && k_eatom.view<DeviceType>().extent(0)<maxeatom) {
     memoryKK->destroy_kokkos(k_eatom,eatom);
     memoryKK->create_kokkos(k_eatom,eatom,maxeatom,"pair:eatom");
  }
  if (eflag_atom)
    Kokkos::deep_copy(k_eatom.template view<DeviceType>(), 0.0);

  const double r_cut = mace->r_cut;
  const double r_cut_squared = r_cut*r_cut;
  const bool stable_execution =
    uses_prepared_execution(mace->streamed_edges);
  const bool foundation_pipeline = mace->direct_foundation_pipeline_requested();
  // The staged tiled request runs the one-call tiled walk: the graph it
  // prepares carries only the arrays that walk reads, so every evaluation
  // must drive it (the untiled entries refuse that graph by name).
  const bool staged_tiled_execution =
    use_tiled_execution && foundation_pipeline;
  const bool direct_foundation_halo =
    std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>
    && std::is_same_v<Precision, float>
    && stable_execution
    && foundation_pipeline
    && !staged_tiled_execution
    && !mace->single_layer_readout
    && !mace->has_field_coupling
    && mh1_collective_ != nullptr;
  if (staged_tiled_execution && !stable_execution)
    error->all(
      FLERR,
      "pair_style symmetrix/mace/kk use_tiled_execution yes requires "
      "prepared direct execution");

  NeighListKokkos<DeviceType>* k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  auto d_ilist = k_list->d_ilist;

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK|TAG_MASK);
  auto x = atomKK->k_x.view<DeviceType>();
  auto f = atomKK->k_f.view<DeviceType>();
  auto tag = atomKK->k_tag.view<DeviceType>();
  auto type = atomKK->k_type.view<DeviceType>();

  auto map_style = atom->map_style;
  auto k_map_array = atomKK->k_map_array;
  auto k_map_hash = atomKK->k_map_hash;

  // node_indices, node_types, and num_neigh
  const int num_nodes = k_list->inum;
  // The foundation pipeline rebuilds its compact geometry from the retained
  // reference vectors and the wrapped per-node displacements, so the pair
  // style refreshes that state instead of rewriting every candidate edge
  // vector. The route needs the pipeline, a prepared graph, an orthogonal
  // cell (the native cell layout is exercised for orthogonal boxes only), and
  // the compact fp32 edge geometry; anything else keeps the explicit route.
  // Field-coupled models keep the explicit route as well: this path evaluates
  // through the field-free entry. A tiled request keeps it too: the tiled walk
  // consumes the explicit edge vectors. A box that changed since the last
  // topology rebuild also falls back, because the retained reference vectors
  // carry the rebuild-time image offsets.
  const bool positions_route_eligible = stable_execution
    && !debug_explicit_edge_geometry
    && mace->direct_foundation_pipeline_requested()
    && !mace->has_field_coupling
    && !staged_tiled_execution
    && domain->triclinic == 0
    && mace->edge_geometry_policy_name() == "unit-f32-radius-f64-v1";
  bool rebuild_topology = !stable_execution || execution_graph_generation == 0
    || neighbor->ago == 0 || num_nodes != execution_num_nodes;
  const bool positions_route = positions_route_eligible
    && (rebuild_topology
      || (prepared_box[0] == domain->xprd && prepared_box[1] == domain->yprd
        && prepared_box[2] == domain->zprd));
  if (node_indices.size() < num_nodes) Kokkos::realloc(node_indices, num_nodes);
  if (node_types.size() < num_nodes) Kokkos::realloc(node_types, num_nodes);
  if (num_neigh.size() < num_nodes) Kokkos::realloc(num_neigh, num_nodes);
  if (node_of_atom.size() < static_cast<std::size_t>(atom->nlocal))
    Kokkos::realloc(node_of_atom, atom->nlocal);
  auto node_indices = Kokkos::subview(this->node_indices, Kokkos::make_pair(0,num_nodes));
  auto node_types = Kokkos::subview(this->node_types, Kokkos::make_pair(0,num_nodes));
  auto num_neigh = Kokkos::subview(this->num_neigh, Kokkos::make_pair(0,num_nodes));
  // Neighbors are indexed by their receiver row, not by their local atom
  // index: under pair_style hybrid a type-filtered list (atoms of some type
  // given to another sub-style) skips atoms, so the two differ. A kept
  // neighbor is always a receiver, since the list keeps a pair only when both
  // of its types belong to this style.
  auto node_of_atom = this->node_of_atom;
  auto mace_types = this->mace_types;
  if (!rebuild_topology) {
    // An atom type can change without a neighbor list build (`set`,
    // `fix sgcmc`, and `fix atom/swap` rewrite a species in place), and the
    // prepared graph keeps the types it was built with.  The scan compares
    // the rebuild-time node table with the host atom types: a species-changing
    // command writes the host array, which a device mirror need not have
    // synced yet, and the host loop needs neither a launch nor a
    // device-to-host read.  It stops at the first changed node.
    const int mapped_types = static_cast<int>(scan_mace_types.size());
    for (int ii = 0; ii < num_nodes; ++ii) {
      const int lammps_type = atom->type[scan_node_indices[ii]] - 1;
      if (lammps_type < 0 || lammps_type >= mapped_types
          || scan_node_types[ii] != scan_mace_types[lammps_type]) {
        rebuild_topology = true;
        break;
      }
    }
  }
  int num_edges = execution_num_edges;
  if (rebuild_topology) {
    // sync the map the atom style uses.  a hash filled on the host (legacy
    // atom map, e.g. pair/only or atom/map no) is otherwise never copied to
    // the device and every lookup below returns -1.  sync the atom's own
    // member, since dual_hash_type keeps its modified flags by value, and
    // take the copy afterwards, since the sync may reallocate the views
    if (map_style == Atom::MAP_HASH) {
      atomKK->k_map_hash.template sync<DeviceType>();
      k_map_hash = atomKK->k_map_hash;
    } else
      k_map_array.template sync<DeviceType>();
    Kokkos::deep_copy(num_neigh, 0);
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::set_node_based_views",
      Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
      KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
        const int ii = team_member.league_rank();
        const int i = d_ilist(ii);
        node_indices(ii) = i;
        node_of_atom(i) = ii;
        node_types(ii) = mace_types(type(i)-1);
        const double x_i = x(i,0);
        const double y_i = x(i,1);
        const double z_i = x(i,2);
        Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(team_member, d_numneigh(i)),
          [&] (const int jj, int& num_neigh_ii) {
            const int j = (d_neighbors(i,jj) & NEIGHMASK);
            const double dx = x(j,0) - x_i;
            const double dy = x(j,1) - y_i;
            const double dz = x(j,2) - z_i;
            const double r_squared = dx*dx + dy*dy + dz*dz;
            if (stable_execution || r_squared < r_cut_squared) {
              num_neigh_ii += 1;
            }
          }, num_neigh(ii));
      });

    Kokkos::parallel_reduce("PairSymmetrixMACEKokkos::count_edges",
      num_nodes,
      KOKKOS_LAMBDA (const int ii, int& edge_count) {
        edge_count += num_neigh(ii);
      }, num_edges);
    // Host copies of the rebuild-time node table: the per-step species scan
    // compares them against the host atom types without a device read.
    const auto copy_to_host = [](std::vector<int>& destination, const auto& source) {
      const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), source);
      destination.assign(host.data(), host.data()+host.extent(0));
    };
    copy_to_host(scan_node_indices, node_indices);
    copy_to_host(scan_node_types, node_types);
    copy_to_host(scan_mace_types, mace_types);
  }

  // first neighbor
  if (first_neigh.size() < num_nodes) Kokkos::realloc(first_neigh, num_nodes);
  auto first_neigh = Kokkos::subview(this->first_neigh, Kokkos::make_pair(0,num_nodes));
  if (rebuild_topology)
    Kokkos::parallel_scan("PairSymmetrixMACEKokkos::populate_first_neigh",
      num_nodes,
      KOKKOS_LAMBDA (const int ii, int& first_neigh_ii, const bool final) {
          if (final) first_neigh(ii) = first_neigh_ii;
          first_neigh_ii += num_neigh(ii);
      });

  // neigh_indices, neigh_types, xyz, and r
  const auto xyz_extent = std::size_t(3)*static_cast<std::size_t>(num_edges);
  if (neigh_indices.size() < num_edges) Kokkos::realloc(neigh_indices, num_edges);
  if (neigh_types.size() < num_edges) Kokkos::realloc(neigh_types, num_edges);
  if (xyz.size() < xyz_extent) Kokkos::realloc(xyz, xyz_extent);
  if (r.size() < num_edges) Kokkos::realloc(r, num_edges);
  auto neigh_indices = Kokkos::subview(this->neigh_indices, Kokkos::make_pair(0,num_edges));
  auto neigh_types = Kokkos::subview(this->neigh_types, Kokkos::make_pair(0,num_edges));
  auto xyz = Kokkos::subview(this->xyz, Kokkos::make_pair(std::size_t(0),xyz_extent));
  auto r = Kokkos::subview(this->r, Kokkos::make_pair(0,num_edges));
  const char* edge_kernel_label = rebuild_topology
    ? "PairSymmetrixMACEKokkos::set_edge_topology_geometry"
    : "PairSymmetrixMACEKokkos::update_edge_geometry";
  // The retained-geometry route needs the reference vectors once per topology
  // rebuild and never again; a stable topology skips the kernel entirely.
  if (!positions_route || rebuild_topology) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  if (stable_execution && num_nodes > 0) {
    // Warp-per-atom (4 atoms/block, 32 lanes/atom) builder when every
    // candidate neighbor is retained unconditionally under stable_execution.
    using EdgeTeamPolicy = Kokkos::TeamPolicy<DeviceType>;
    using EdgeTeamMember = typename EdgeTeamPolicy::member_type;
    const int num_teams = (num_nodes + 3) / 4;
    Kokkos::parallel_for(edge_kernel_label,
      EdgeTeamPolicy(num_teams, 128),
      KOKKOS_LAMBDA (const EdgeTeamMember& team) {
        const int tid = team.team_rank();
        const int ii = team.league_rank() * 4 + (tid >> 5);
        const int lane = tid & 31;
        if (ii >= num_nodes)
          return;
        const int i = d_ilist(ii);
        const double x_i = x(i,0);
        const double y_i = x(i,1);
        const double z_i = x(i,2);
        const int jnum = d_numneigh(i);
        const int base = first_neigh(ii);
        for (int jj = lane; jj < jnum; jj += 32) {
          const int ij = base + jj;
          const int j = (d_neighbors(i,jj) & NEIGHMASK);
          const double dx = x(j,0) - x_i;
          const double dy = x(j,1) - y_i;
          const double dz = x(j,2) - z_i;
          const double r_squared = dx*dx + dy*dy + dz*dz;
          const double distance = std::sqrt(r_squared);
          const double scale =
            !positions_route && distance >= r_cut
            ? r_cut/distance : 1.0;
          if (rebuild_topology) {
            const int j_local = AtomKokkos::map_kokkos<DeviceType>(
              tag(j),map_style,k_map_array,k_map_hash);
            neigh_indices(ij) = node_of_atom(j_local);
            neigh_types(ij) = mace_types(type(j)-1);
          }
          xyz(3*ij) = scale*dx;
          xyz(3*ij+1) = scale*dy;
          xyz(3*ij+2) = scale*dz;
          r(ij) = scale*distance;
        }
    });
  } else
#endif
  Kokkos::parallel_for(edge_kernel_label,
    num_nodes,
    KOKKOS_LAMBDA (const int ii) {
      const int i = d_ilist(ii);
      const double x_i = x(i,0);
      const double y_i = x(i,1);
      const double z_i = x(i,2);
      int ij = first_neigh(ii);
      for (int jj=0; jj<d_numneigh(i); ++jj) {
        const int j = (d_neighbors(i,jj) & NEIGHMASK);
        const double dx = x(j,0) - x_i;
        const double dy = x(j,1) - y_i;
        const double dz = x(j,2) - z_i;
        const double r_squared = dx*dx + dy*dy + dz*dz;
        if (stable_execution || r_squared < r_cut_squared) {
          const double distance = std::sqrt(r_squared);
          const double scale =
            stable_execution && !positions_route && distance >= r_cut
            ? r_cut/distance : 1.0;
          if (rebuild_topology) {
            const int j_local = AtomKokkos::map_kokkos<DeviceType>(
              tag(j),map_style,k_map_array,k_map_hash);
            neigh_indices(ij) = node_of_atom(j_local);
            neigh_types(ij) = mace_types(type(j)-1);
          }
          xyz(3*ij) = scale*dx;
          xyz(3*ij+1) = scale*dy;
          xyz(3*ij+2) = scale*dz;
          r(ij) = scale*distance;
          ij += 1;
        }
      }
  });
  if (stable_execution)
    execution_geometry_refresh_count += 1.0;
  if (stable_execution && !rebuild_topology)
    execution_geometry_only_update_count += 1.0;
  }

  if (stable_execution) {
    if (rebuild_topology) {
      if (staged_tiled_execution) {
        // A tiled graph the native planner refuses (an unservable model, a
        // failed admission) is a first-evaluation failure: name the request
        // and the native reason instead of letting the exception escape.
        try {
          execution_graph_generation = mace->prepare_factorized_graph_device(
            num_nodes, node_types, num_neigh, neigh_indices, neigh_types);
        } catch (const std::exception& exception) {
          error->all(
            FLERR,
            "pair_style symmetrix/mace/kk staged tiled execution failed: {}",
            exception.what());
        }
      } else
        execution_graph_generation = mace->prepare_factorized_graph_device(
          num_nodes, node_types, num_neigh, neigh_indices, neigh_types);
      execution_num_nodes = num_nodes;
      execution_num_edges = num_edges;
      execution_graph_rebuild_count += 1.0;
    }
    if (staged_tiled_execution) {
      // The one-call staged tiled walk: the pair style's explicit edge
      // vectors feed the cursor, which carves the prepared graph into the
      // plan's row tiles, runs every rendered stage once per tile and folds
      // the per-tile forces and stress once. The tile size is the plan's own
      // recorded limit, and the walk leaves unit-volume stress. A native
      // refusal (an unservable model, a stale graph, a bad window) is a
      // first-evaluation failure named by its reason.
      try {
        mace->run_tiled_foundation_pipeline_evaluation(
          xyz, r,
          static_cast<std::int64_t>(
            mace->single_layer_workspace_receiver_limit),
          1.0);
      } catch (const std::exception& exception) {
        error->all(
          FLERR,
          "pair_style symmetrix/mace/kk staged tiled execution failed: {}",
          exception.what());
      }
      log_staged_tiled_plan();
    } else if (positions_route) {
      // Node-ordered positions and the current cell feed the native
      // prepared-positions geometry; the retained reference vectors come from
      // the topology rebuild's edge kernel above.
      if (node_positions.size() < 3*static_cast<std::size_t>(num_nodes))
        Kokkos::realloc(node_positions, 3*static_cast<std::size_t>(num_nodes));
      auto node_positions =
        Kokkos::subview(this->node_positions,
          Kokkos::make_pair(std::size_t(0), 3*static_cast<std::size_t>(num_nodes)));
      Kokkos::parallel_for(
        "PairSymmetrixMACEKokkos::gather_node_positions", num_nodes,
        KOKKOS_LAMBDA (const int ii) {
          const int i = node_indices(ii);
          node_positions(3*ii) = x(i,0);
          node_positions(3*ii+1) = x(i,1);
          node_positions(3*ii+2) = x(i,2);
        });
      if (rebuild_topology) {
        if (prepared_cell.size() != 9) {
          Kokkos::realloc(prepared_cell, 9);
          Kokkos::realloc(prepared_inverse_cell, 9);
          Kokkos::realloc(prepared_pbc, 3);
        }
        const double cell_host[9] = {
          domain->xprd, 0.0, 0.0, 0.0, domain->yprd, 0.0, 0.0, 0.0, domain->zprd};
        const double inverse_host[9] = {
          1.0/domain->xprd, 0.0, 0.0,
          0.0, 1.0/domain->yprd, 0.0,
          0.0, 0.0, 1.0/domain->zprd};
        const int pbc_host[3] = {
          domain->periodicity[0], domain->periodicity[1], domain->periodicity[2]};
        const auto cell_source = Kokkos::View<
          const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            cell_host, 9);
        const auto inverse_source = Kokkos::View<
          const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            inverse_host, 9);
        const auto pbc_source = Kokkos::View<
          const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(pbc_host, 3);
        Kokkos::deep_copy(prepared_cell, cell_source);
        Kokkos::deep_copy(prepared_inverse_cell, inverse_source);
        Kokkos::deep_copy(prepared_pbc, pbc_source);
        mace->prepare_factorized_geometry_device(
          execution_graph_generation, node_positions, xyz,
          prepared_cell, prepared_inverse_cell, prepared_pbc);
        prepared_box[0] = domain->xprd;
        prepared_box[1] = domain->yprd;
        prepared_box[2] = domain->zprd;
      }
      mace->foundation_pipeline_positions_geometry_generation = 0;
      mace->update_prepared_factorized_positions_geometry_device(
        execution_graph_generation, node_positions);
      mace->foundation_pipeline_positions_geometry_generation =
        execution_graph_generation;
      // The route is selected for the compact fp32 edge geometry only, so the
      // native extent checks read the retained geometry rather than the
      // explicit edge views this path does not materialize.
      mace->compact_edge_geometry_active = true;
      try {
        mace->compute_node_energies_forces(
          num_nodes,
          Kokkos::View<const int*>(), Kokkos::View<const int*>(),
          Kokkos::View<const int*>(), Kokkos::View<const int*>(),
          mace->execution_prepared_xyz, Kokkos::View<const double*>(),
          execution_graph_generation);
      } catch (...) {
        mace->compact_edge_geometry_active = false;
        throw;
      }
      mace->compact_edge_geometry_active = false;
    } else if (mace->has_field_coupling) {
      mace->compute_node_energies_forces_field(
        num_nodes,
        Kokkos::View<const int*>(), Kokkos::View<const int*>(),
        Kokkos::View<const int*>(), Kokkos::View<const int*>(),
        xyz, r, electric_field, execution_graph_generation);
    } else
      mace->compute_node_energies_forces(
        num_nodes,
        Kokkos::View<const int*>(), Kokkos::View<const int*>(),
        Kokkos::View<const int*>(), Kokkos::View<const int*>(),
        xyz, r, execution_graph_generation);
  } else if (mace->has_field_coupling) {
    mace->compute_node_energies_forces_field(
      num_nodes, node_types, num_neigh, neigh_indices, neigh_types, xyz, r, electric_field);
  } else {
    mace->compute_node_energies_forces(
      num_nodes, node_types, num_neigh, neigh_indices, neigh_types, xyz, r);
  }

  if (eflag_global) {
    auto node_energies = mace->node_energies;
    double energy;
    Kokkos::parallel_reduce("PairSymmetrixMACEKokkos::energy_reduction",
      num_nodes,
      KOKKOS_LAMBDA (const int i, double& energy) {
        energy += node_energies(i);
      }, energy);
    eng_vdwl += energy;
  }

  if (eflag_atom) {
    auto d_eatom = k_eatom.template view<DeviceType>();
    auto node_energies = mace->node_energies;
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::extract_atomic_energies", num_nodes, KOKKOS_LAMBDA (const int ii) {
        d_eatom(node_indices(ii)) += node_energies(ii);
    });
    k_eatom.modify<DeviceType>();
    k_eatom.sync_host();
  }

  // The direct foundation pipeline publishes one per-atom force and a native
  // stress tensor: its compact directed-force stream is receiver-major over
  // cutoff-active edges only, so it does not share the pair's candidate-edge
  // ordering and `node_forces` is intentionally empty on that path. Read the
  // reduced per-atom forces instead of indexing the empty view. The tiled
  // walk has already folded every tile's directed forces into `atom_forces`
  // on the same execution space, so only the untiled route reduces here.
  auto mace_node_forces = mace->node_forces;
  if (foundation_pipeline) {
    if (!staged_tiled_execution)
      mace->reduce_forces(execution_graph_generation);
    const auto mace_atom_forces = mace->atom_forces;
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::foundation_force_reduction",
      num_nodes,
      KOKKOS_LAMBDA (const int ii) {
        const int i = node_indices(ii);
        Kokkos::atomic_add(&f(i,0), mace_atom_forces(3*ii));
        Kokkos::atomic_add(&f(i,1), mace_atom_forces(3*ii+1));
        Kokkos::atomic_add(&f(i,2), mace_atom_forces(3*ii+2));
      });
  } else {
  Kokkos::parallel_for("PairSymmetrixMACEKokkos::force_reduction",
    Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
    KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
      const int ii = team_member.league_rank();
      const int i = node_indices(ii);
      double f_x, f_y, f_z;
      Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team_member, num_neigh(ii)),
        [&] (const int jj, double& f_x, double& f_y, double& f_z) {
          const int ij = first_neigh(ii) + jj;
          const int j = node_indices(neigh_indices(ij));
          f_x += mace_node_forces(3*ij);
          f_y += mace_node_forces(3*ij+1);
          f_z += mace_node_forces(3*ij+2);
          Kokkos::atomic_add(&f(j,0), mace_node_forces(3*ij));
          Kokkos::atomic_add(&f(j,1), mace_node_forces(3*ij+1));
          Kokkos::atomic_add(&f(j,2), mace_node_forces(3*ij+2));
        }, f_x, f_y, f_z);
        Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
          Kokkos::atomic_add(&f(i,0), -f_x);
          Kokkos::atomic_add(&f(i,1), -f_y);
          Kokkos::atomic_add(&f(i,2), -f_z);
        });
    });
  }

  if (vflag_global) {
    if (foundation_pipeline) {
      // The pipeline stress tensor is the unit-volume tensor
      // `s[f][v] = -sum_e directed_force_f * displacement_v`, the MH1 walk's
      // contract; LAMMPS virial sums are its negated symmetric combinations.
      // The tiled walk folded its tiles' stress into `stress_tensor`; the
      // untiled route reduces its compact stream here.
      if (!staged_tiled_execution)
        mace->reduce_prepared_stress(1.0, execution_graph_generation);
      else
        mace->factorized_execution_space.fence("Staged tiled walk stress");
      const auto h_stress = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), mace->stress_tensor);
      virial[0] -= h_stress(0);
      virial[1] -= h_stress(4);
      virial[2] -= h_stress(8);
      virial[3] -= 0.5*(h_stress(1)+h_stress(3));
      virial[4] -= 0.5*(h_stress(2)+h_stress(6));
      virial[5] -= 0.5*(h_stress(5)+h_stress(7));
    } else {
    Kokkos::View<double*,Kokkos::LayoutRight> v("v", 6);
    Kokkos::deep_copy(v, 0.0);
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::virial_reduction",
      Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
      KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
        const int ii = team_member.league_rank();
        const int i = node_indices(ii);
        double v_0, v_1, v_2, v_3, v_4, v_5;
        Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(team_member, num_neigh(ii)),
          [&] (const int jj, double& v_0, double& v_1, double& v_2,
                             double& v_3, double& v_4, double& v_5) {
            const int ij = first_neigh(ii) + jj;
            const double x = xyz(3*ij);
            const double y = xyz(3*ij+1);
            const double z = xyz(3*ij+2);
            const double f_x = mace_node_forces(3*ij);
            const double f_y = mace_node_forces(3*ij+1);
            const double f_z = mace_node_forces(3*ij+2);
            v_0 += x*f_x;
            v_1 += y*f_y;
            v_2 += z*f_z;
            v_3 += 0.5*(x*f_y + y*f_x);
            v_4 += 0.5*(x*f_z + z*f_x);
            v_5 += 0.5*(y*f_z + z*f_y);
          }, v_0, v_1, v_2, v_3, v_4, v_5);
        Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
          Kokkos::atomic_add(&v(0), v_0);
          Kokkos::atomic_add(&v(1), v_1);
          Kokkos::atomic_add(&v(2), v_2);
          Kokkos::atomic_add(&v(3), v_3);
          Kokkos::atomic_add(&v(4), v_4);
          Kokkos::atomic_add(&v(5), v_5);
        });
      });
    auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    virial[0] += h_v(0);
    virial[1] += h_v(1);
    virial[2] += h_v(2);
    virial[3] += h_v(3);
    virial[4] += h_v(4);
    virial[5] += h_v(5);
    }
  }

  if (vflag_atom)
    error->all(FLERR, "Atomic virials not yet supported by pair_style symmetrix/mace/kk.");
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute_mpi_message_passing(int eflag, int vflag)
{
  ev_init(eflag, vflag, 0);
  // A tiled plan reduces its virial per tile; it is read only for a global virial.
  mace->tiled_virial_requested = vflag_global != 0;

  if (eflag_atom && k_eatom.view<DeviceType>().extent(0)<maxeatom) {
     memoryKK->destroy_kokkos(k_eatom,eatom);
     memoryKK->create_kokkos(k_eatom,eatom,maxeatom,"pair:eatom");
  }
  if (eflag_atom)
    Kokkos::deep_copy(k_eatom.template view<DeviceType>(), 0.0);

  NeighListKokkos<DeviceType>* k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  auto d_ilist = k_list->d_ilist;

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK|TAG_MASK);
  auto x = atomKK->k_x.view<DeviceType>();
  auto f = atomKK->k_f.view<DeviceType>();
  auto type = atomKK->k_type.view<DeviceType>();
  auto tag = atomKK->k_tag.view<DeviceType>();

  const bool stable_execution =
    uses_prepared_execution(mace->streamed_edges);
  const bool foundation_pipeline = mace->direct_foundation_pipeline_requested();
  // The staged tiled request runs the walk on the prepared graph: a
  // single-layer rank drives the one-call walk over its owned rows, and a
  // two-layer run braces that walk's prefix and suffix with the H1 exchange
  // on every rank, a rank that owns no row included.
  const bool staged_tiled_execution =
    use_tiled_execution && foundation_pipeline;
  const bool direct_foundation_halo =
    std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>
    && std::is_same_v<Precision, float>
    && stable_execution
    && foundation_pipeline
    && !staged_tiled_execution
    && !mace->single_layer_readout
    && !mace->has_field_coupling
    && mh1_collective_ != nullptr;

  // node_indices, node_types, and num_neigh
  const double r_cut = mace->r_cut;
  const double r_cut_squared = r_cut*r_cut;
  const int num_nodes = k_list->inum;
  const auto num_feature_nodes_size = static_cast<std::size_t>(atom->nlocal)
    + static_cast<std::size_t>(atom->nghost);
  if (num_feature_nodes_size
      > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    error->one(FLERR,
      "pair_style symmetrix/mace/kk local feature-node count exceeds INT_MAX");
  const int num_feature_nodes = static_cast<int>(num_feature_nodes_size);
  // The per-atom message passing indexes receivers by local atom. The
  // condition is rank-local, so stop this rank: a collective error would wait
  // for ranks whose lists are full.
  if (num_nodes != atom->nlocal)
    error->one(FLERR,
      "pair_style symmetrix/mace/kk mpi_message_passing requires every owned "
      "atom in its neighbor list; a hybrid pair_coeff assignment removed atoms "
      "of some type. Use no_domain_decomposition on one rank, or "
      "mpi_message_passing with every type pair kept.");
  bool rebuild_topology = !stable_execution
    || execution_graph_generation == 0 || neighbor->ago == 0
    || num_nodes != execution_num_nodes
    || num_feature_nodes != execution_num_feature_nodes;
  std::uint64_t feature_fingerprint = 0;
  std::uint64_t receiver_fingerprint = 0;
  if (stable_execution) {
    Kokkos::parallel_reduce(
      "PairSymmetrixMACEKokkos::fingerprint_feature_nodes",
      num_feature_nodes,
      KOKKOS_LAMBDA (const int i, std::uint64_t &value) {
        std::uint64_t item = static_cast<std::uint64_t>(tag(i));
        item ^= static_cast<std::uint64_t>(type(i))*0x9e3779b97f4a7c15ULL;
        item ^= static_cast<std::uint64_t>(i)*0xbf58476d1ce4e5b9ULL;
        value += item*0x94d049bb133111ebULL;
      }, feature_fingerprint);
    Kokkos::parallel_reduce(
      "PairSymmetrixMACEKokkos::fingerprint_receivers",
      num_nodes,
      KOKKOS_LAMBDA (const int ii, std::uint64_t &value) {
        const int i = d_ilist(ii);
        std::uint64_t item = static_cast<std::uint64_t>(tag(i));
        item ^= static_cast<std::uint64_t>(type(i))*0x9e3779b97f4a7c15ULL;
        item ^= static_cast<std::uint64_t>(i)*0xbf58476d1ce4e5b9ULL;
        item ^= static_cast<std::uint64_t>(ii)*0x94d049bb133111ebULL;
        value += item*0xd6e8feb86659fd93ULL;
      }, receiver_fingerprint);
    feature_fingerprint ^= receiver_fingerprint
      +0x9e3779b97f4a7c15ULL+(feature_fingerprint<<6)+(feature_fingerprint>>2);
    rebuild_topology = rebuild_topology
      || feature_fingerprint != execution_topology_fingerprint;
  }
  if (direct_foundation_halo) {
    int local_rebuild = (rebuild_topology || !mh1_halo_.source_index().data()) ? 1 : 0;
    int any_rebuild = 0;
    MPI_Allreduce(&local_rebuild, &any_rebuild, 1, MPI_INT, MPI_MAX, world);
    rebuild_topology = any_rebuild != 0;
  }
  int active_feature_nodes = num_feature_nodes;
  if (direct_foundation_halo) {
    const bool first_graph = !mh1_halo_.source_index().data();
    try {
      active_feature_nodes = mh1_halo_.prepare(
        comm, world, *mh1_collective_, num_nodes, atom->nghost, rebuild_topology);
    } catch (const std::exception& exception) {
      error->one(FLERR, "Foundation H1 halo preparation failed: {}", exception.what());
    }
    if (first_graph && comm->me == 0)
      utils::logmesg(lmp, "Foundation H1 graph receivers {} features {} ghosts {}\n",
                     num_nodes, active_feature_nodes, atom->nghost);
  }
  if (!mace->single_layer_readout && !direct_foundation_halo
      && (execution_graph_generation == 0 || neighbor->ago == 0)) {
    int max_ghost_atoms = 0;
    const int local_ghost_atoms = atom->nghost;
    MPI_Allreduce(
      &local_ghost_atoms, &max_ghost_atoms, 1, MPI_INT, MPI_MAX, world);
    // A swap's receive count is bounded by the destination's total ghosts;
    // its matching send count has the same bound on another rank.
    checked_comm_value_count(
      static_cast<std::size_t>(max_ghost_atoms),
      "per-message ghost upper bound");
  }
  if (node_indices.size() < num_nodes) Kokkos::realloc(node_indices, num_nodes);
  if (node_types.size() < num_nodes) Kokkos::realloc(node_types, num_nodes);
  if (feature_types.size() < active_feature_nodes)
    Kokkos::realloc(feature_types, active_feature_nodes);
  if (num_neigh.size() < num_nodes) Kokkos::realloc(num_neigh, num_nodes);
  auto node_indices = Kokkos::subview(this->node_indices, Kokkos::make_pair(0,num_nodes));
  auto node_types = Kokkos::subview(this->node_types, Kokkos::make_pair(0,num_nodes));
  auto feature_types = Kokkos::subview(
    this->feature_types, Kokkos::make_pair(0,active_feature_nodes));
  auto num_neigh = Kokkos::subview(this->num_neigh, Kokkos::make_pair(0,num_nodes));
  auto mace_types = this->mace_types;
  std::uint64_t num_edges_wide = static_cast<std::uint64_t>(execution_num_edges);
  if (rebuild_topology) {
    if constexpr (std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>) {
      if (direct_foundation_halo) {
        const auto representative = mh1_halo_.representative();
        Kokkos::parallel_for(
          "PairSymmetrixMACEKokkos::set_mpi_compact_feature_types",
          active_feature_nodes,
          KOKKOS_LAMBDA (const int k) {
            feature_types(k) = mace_types(type(representative(k))-1);
          });
      } else {
        Kokkos::parallel_for(
          "PairSymmetrixMACEKokkos::set_mpi_feature_types",
          num_feature_nodes,
          KOKKOS_LAMBDA (const int i) {
            feature_types(i) = mace_types(type(i)-1);
          });
      }
    } else {
      Kokkos::parallel_for(
        "PairSymmetrixMACEKokkos::set_mpi_feature_types",
        num_feature_nodes,
        KOKKOS_LAMBDA (const int i) {
          feature_types(i) = mace_types(type(i)-1);
        });
    }
    Kokkos::deep_copy(num_neigh, 0);
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::set_mpi_node_views",
      Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
      KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
        const int ii = team_member.league_rank();
        const int i = d_ilist(ii);
        node_indices(ii) = i;
        node_types(ii) = mace_types(type(i)-1);
        const double x_i = x(i,0);
        const double y_i = x(i,1);
        const double z_i = x(i,2);
        Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(team_member, d_numneigh(i)),
          [&] (const int jj, int& num_neigh_ii) {
            const int j = (d_neighbors(i,jj) & NEIGHMASK);
            const double dx = x(j,0) - x_i;
            const double dy = x(j,1) - y_i;
            const double dz = x(j,2) - z_i;
            const double r_squared = dx*dx + dy*dy + dz*dz;
            if (stable_execution || r_squared < r_cut_squared)
              num_neigh_ii += 1;
          }, num_neigh(ii));
      });

    Kokkos::parallel_reduce("PairSymmetrixMACEKokkos::count_mpi_edges",
      num_nodes,
      KOKKOS_LAMBDA (const int ii, std::uint64_t& edge_count) {
        edge_count += static_cast<std::uint64_t>(num_neigh(ii));
      }, num_edges_wide);
    if (num_edges_wide
        > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
      error->one(
        FLERR,
        "pair_style symmetrix/mace/kk rank-local edge count exceeds INT_MAX");
  }
  const int num_edges = static_cast<int>(num_edges_wide);

  // first neighbor
  if (first_neigh.size() < num_nodes) Kokkos::realloc(first_neigh, num_nodes);
  auto first_neigh = Kokkos::subview(this->first_neigh, Kokkos::make_pair(0,num_nodes));
  if (rebuild_topology)
    Kokkos::parallel_scan("PairSymmetrixMACEKokkos::set_mpi_first_neighbor",
      num_nodes,
      KOKKOS_LAMBDA (const int ii, int& first_neigh_ii, const bool final) {
          if (final) first_neigh(ii) = first_neigh_ii;
          first_neigh_ii += num_neigh(ii);
      });

  // Prepare topology before choosing whether geometry is retained or tiled.
  if (neigh_indices.size() < num_edges) Kokkos::realloc(neigh_indices, num_edges);
  if (neigh_types.size() < num_edges) Kokkos::realloc(neigh_types, num_edges);
  auto neigh_indices = Kokkos::subview(this->neigh_indices, Kokkos::make_pair(0,num_edges));
  auto neigh_types = Kokkos::subview(this->neigh_types, Kokkos::make_pair(0,num_edges));
  if (rebuild_topology) {
    if constexpr (std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>) {
      if (direct_foundation_halo) {
        const auto source_index = mh1_halo_.source_index();
        Kokkos::parallel_for(
          "PairSymmetrixMACEKokkos::set_mpi_compact_edge_topology",
          num_nodes,
          KOKKOS_LAMBDA (const int ii) {
            const int i = d_ilist(ii);
            int ij = first_neigh(ii);
            for (int jj=0; jj<d_numneigh(i); ++jj) {
              const int j = (d_neighbors(i,jj) & NEIGHMASK);
              neigh_indices(ij) = source_index(j);
              neigh_types(ij) = mace_types(type(j)-1);
              ij += 1;
            }
          });
      } else {
        Kokkos::parallel_for(
          "PairSymmetrixMACEKokkos::set_mpi_edge_topology",
          num_nodes,
          KOKKOS_LAMBDA (const int ii) {
            const int i = d_ilist(ii);
            int ij = first_neigh(ii);
            for (int jj=0; jj<d_numneigh(i); ++jj) {
              const int j = (d_neighbors(i,jj) & NEIGHMASK);
              bool include_edge = stable_execution;
              if (!stable_execution) {
                const double dx = x(j,0) - x(i,0);
                const double dy = x(j,1) - x(i,1);
                const double dz = x(j,2) - x(i,2);
                include_edge = dx*dx + dy*dy + dz*dz < r_cut_squared;
              }
              if (include_edge) {
                neigh_indices(ij) = j;
                neigh_types(ij) = mace_types(type(j)-1);
                ij += 1;
              }
            }
          });
      }
    } else {
      Kokkos::parallel_for(
        "PairSymmetrixMACEKokkos::set_mpi_edge_topology",
        num_nodes,
        KOKKOS_LAMBDA (const int ii) {
          const int i = d_ilist(ii);
          int ij = first_neigh(ii);
          for (int jj=0; jj<d_numneigh(i); ++jj) {
            const int j = (d_neighbors(i,jj) & NEIGHMASK);
            bool include_edge = stable_execution;
            if (!stable_execution) {
              const double dx = x(j,0) - x(i,0);
              const double dy = x(j,1) - x(i,1);
              const double dz = x(j,2) - x(i,2);
              include_edge = dx*dx + dy*dy + dz*dz < r_cut_squared;
            }
            if (include_edge) {
              neigh_indices(ij) = j;
              neigh_types(ij) = mace_types(type(j)-1);
              ij += 1;
            }
          }
        });
    }
  }

  if (stable_execution) {
    if (rebuild_topology) {
      if (staged_tiled_execution) {
        // A tiled graph the native planner refuses (an unservable model, a
        // failed admission) is a first-evaluation failure: name the request
        // and the native reason instead of letting the exception escape.
        try {
          execution_graph_generation = mace->prepare_factorized_graph_device(
            num_nodes, active_feature_nodes,
            node_indices, node_types, feature_types,
            num_neigh, neigh_indices, neigh_types);
        } catch (const std::exception& exception) {
          error->one(
            FLERR,
            "pair_style symmetrix/mace/kk staged tiled execution failed: {}",
            exception.what());
        }
      } else
        execution_graph_generation = mace->prepare_factorized_graph_device(
          num_nodes, active_feature_nodes,
          node_indices, node_types, feature_types,
          num_neigh, neigh_indices, neigh_types);
      execution_num_nodes = num_nodes;
      execution_num_feature_nodes = num_feature_nodes;
      execution_num_edges = num_edges;
      execution_topology_fingerprint = feature_fingerprint;
      execution_graph_rebuild_count += 1.0;
    }
  }

  const bool single_layer_tiled = stable_execution
    && mace->single_layer_readout
    && mace->execution_plan_report().selected_id == "mh0-single-layer-tiled-v1";
  const bool dual_layer_tiled = stable_execution
    && !mace->single_layer_readout
    && mace->execution_plan_report().selected_id == "mh0-dual-layer-tiled-v1";
  const bool fixed_workspace_tiled = single_layer_tiled || dual_layer_tiled;
  Kokkos::View<double*> xyz;
  Kokkos::View<double*> r;
  if (fixed_workspace_tiled) {
    if (this->xyz.extent(0) != 0 || this->r.extent(0) != 0) {
      Kokkos::fence("Release retained MPI edge geometry");
      this->xyz = {};
      this->r = {};
    }
    const auto position_extent = std::size_t(3)
      * static_cast<std::size_t>(num_feature_nodes);
    if (feature_positions.extent(0) < position_extent)
      Kokkos::realloc(feature_positions, position_extent);
    auto active_feature_positions = Kokkos::subview(
      feature_positions, Kokkos::make_pair(std::size_t(0), position_extent));
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::set_mpi_feature_positions",
      num_feature_nodes,
      KOKKOS_LAMBDA (const int i) {
        active_feature_positions(3*i) = x(i,0);
        active_feature_positions(3*i+1) = x(i,1);
        active_feature_positions(3*i+2) = x(i,2);
      });
    if (single_layer_tiled)
      mace->compute_factorized_single_layer_distributed_positions_evaluation(
        num_nodes, num_feature_nodes, active_feature_positions,
        execution_graph_generation);
    else
      mace->begin_factorized_distributed_positions_evaluation(
        num_nodes, num_feature_nodes, active_feature_positions,
        execution_graph_generation);
  } else {
    if (feature_positions.extent(0) != 0) {
      Kokkos::fence("Release MPI feature positions");
      feature_positions = {};
    }
    const auto xyz_extent = std::size_t(3)
      * static_cast<std::size_t>(num_edges);
    if (this->xyz.extent(0) < xyz_extent)
      Kokkos::realloc(this->xyz, xyz_extent);
    if (this->r.extent(0) < static_cast<std::size_t>(num_edges))
      Kokkos::realloc(this->r, static_cast<std::size_t>(num_edges));
    xyz = Kokkos::subview(
      this->xyz, Kokkos::make_pair(std::size_t(0), xyz_extent));
    r = Kokkos::subview(
      this->r,
      Kokkos::make_pair(
        std::size_t(0), static_cast<std::size_t>(num_edges)));
    Kokkos::parallel_for(
      rebuild_topology
        ? "PairSymmetrixMACEKokkos::set_mpi_edge_geometry"
        : "PairSymmetrixMACEKokkos::update_mpi_edge_geometry",
      num_nodes,
      KOKKOS_LAMBDA (const int ii) {
        const int i = d_ilist(ii);
        const double x_i = x(i,0);
        const double y_i = x(i,1);
        const double z_i = x(i,2);
        int ij = first_neigh(ii);
        for (int jj=0; jj<d_numneigh(i); ++jj) {
          const int j = (d_neighbors(i,jj) & NEIGHMASK);
          const double dx = x(j,0) - x_i;
          const double dy = x(j,1) - y_i;
          const double dz = x(j,2) - z_i;
          const double r_squared = dx*dx + dy*dy + dz*dz;
          if (stable_execution || r_squared < r_cut_squared) {
            const double distance = std::sqrt(r_squared);
            const double scale = stable_execution && distance >= r_cut
              ? r_cut/distance : 1.0;
            xyz(3*ij) = scale*dx;
            xyz(3*ij+1) = scale*dy;
            xyz(3*ij+2) = scale*dz;
            r(ij) = scale*distance;
            ij += 1;
          }
        }
      });

    if (stable_execution) {
      const bool single_layer = mace->single_layer_readout;
      if (foundation_pipeline) {
        // The staged walk evaluates the distributed graph in place: the owned
        // atoms are its receivers, the ghosts extend them to feature nodes.
        // A single-layer model has no hidden state to exchange; a two-layer
        // model runs the prefix here and exchanges H1 below.
        if (mace->has_field_coupling)
          error->all(
            FLERR,
            "pair_style symmetrix/mace/kk execution_stage_pipeline staged "
            "does not support MACEField models under mpi_message_passing: "
            "the staged walk has no hidden-state exchange for the "
            "field-coupled H1 pass; use execution_stage_pipeline "
            "whole-module");
        if (staged_tiled_execution) {
          // The tile size is the plan's own recorded limit, and the walk
          // leaves unit-volume stress. A native refusal is a first
          // evaluation failure named by its reason. A single-layer rank that
          // owns no row drives no walk (the walk requires a nonempty graph);
          // the two-layer protocol's empty begin/finish arm is entered on
          // every rank, so no collective depends on a rank-local count.
          if (single_layer) {
            if (num_nodes > 0) {
              try {
                mace->run_tiled_foundation_pipeline_evaluation(
                  xyz, r,
                  static_cast<std::int64_t>(
                    mace->single_layer_workspace_receiver_limit),
                  1.0);
              } catch (const std::exception& exception) {
                error->one(
                  FLERR,
                  "pair_style symmetrix/mace/kk staged tiled execution "
                  "failed: {}",
                  exception.what());
              }
            }
            log_staged_tiled_plan();
          } else {
            try {
              mace->begin_tiled_foundation_pipeline_evaluation(
                xyz, r,
                static_cast<std::int64_t>(
                  mace->single_layer_workspace_receiver_limit),
                1.0);
            } catch (const std::exception& exception) {
              error->one(
                FLERR,
                "pair_style symmetrix/mace/kk staged tiled execution failed: "
                "{}",
                exception.what());
            }
          }
        } else if (mace->single_layer_readout)
          mace->compute_node_energies_forces(
            num_nodes,
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            xyz, r, execution_graph_generation);
        else
          mace->begin_foundation_distributed_evaluation(
            xyz, r, execution_graph_generation);
      } else if (single_layer)
        mace->compute_factorized_single_layer_distributed_evaluation(
          num_nodes, num_feature_nodes, xyz, r, execution_graph_generation);
      else
        mace->begin_factorized_distributed_evaluation(
          num_nodes, num_feature_nodes, xyz, r, execution_graph_generation);
    }
  }

  if (stable_execution) {
    execution_geometry_refresh_count += 1.0;
    if (!rebuild_topology)
      execution_geometry_only_update_count += 1.0;

    const bool single_layer = mace->single_layer_readout;
    if (!single_layer && !direct_foundation_halo) {
      if (dual_layer_tiled) {
        H1 = mace->H1;
      } else {
        const int h1_capacity = std::max(
          num_feature_nodes, mace->execution_planned_feature_node_capacity());
        if (H1.extent(0) < static_cast<std::size_t>(h1_capacity)
            || H1.extent(1) != static_cast<std::size_t>(mace->num_LM)
            || H1.extent(2) != static_cast<std::size_t>(mace->num_channels)) {
          Kokkos::fence("Replace Pair Symmetrix communicated H1 capacity");
          if (H1_adj.data() == H1.data()) H1_adj = {};
          H1 = {};
          H1 = decltype(H1)(
            Kokkos::view_alloc(
              "Pair Symmetrix communicated H1", Kokkos::WithoutInitializing),
            h1_capacity, mace->num_LM, mace->num_channels);
          execution_h1_allocation_count += 1.0;
        }
      }
    }
    if (rebuild_topology) {
      std::ostringstream capacity_message;
      capacity_message
        << "Symmetrix rank " << comm->me
        << " graph capacity: active receivers="
        << mace->execution_active_receiver_count()
        << ", features=" << mace->execution_active_feature_node_count()
        << ", edges=" << mace->execution_active_edge_count()
        << "; planned receivers=" << mace->execution_planned_receiver_capacity()
        << ", features=" << mace->execution_planned_feature_node_capacity()
        << ", edges=" << mace->execution_planned_edge_capacity()
        << "; planned bytes=" << mace->execution_planned_capacity_bytes()
        << "; policy=" << mace->low_memory_policy_name()
        << "; profile=" << execution_profile
        << "; plan=" << mace->execution_plan_report().selected_id
        << "; fixed workspace=" << (use_tiled_execution ? "allowed" : "disabled")
        << "; workspace receivers="
        << (dual_layer_tiled ? mace->dual_layer_workspace_active_receivers()
                             : mace->single_layer_workspace_active_receivers())
        << ", edges="
        << (dual_layer_tiled ? mace->dual_layer_workspace_active_edges()
                             : mace->single_layer_workspace_active_edges())
        << ", bytes="
        << (dual_layer_tiled ? mace->dual_layer_workspace_bytes()
                             : mace->single_layer_workspace_bytes())
        << ", batches="
        << (dual_layer_tiled ? mace->dual_layer_workspace_batch_count()
                             : mace->single_layer_workspace_batch_count())
        << "; pair edge geometry bytes="
        << sizeof(double)*(this->xyz.extent(0)+this->r.extent(0))
        << ", feature position bytes="
        << sizeof(double)*feature_positions.extent(0)
        << "; graph replacements=" << mace->factorized_graph_device_replacement_count
        << ", graph updates=" << mace->factorized_graph_device_update_count
        << ", geometry allocations=" << mace->execution_geometry_allocation_count
        << ", result allocations=" << mace->execution_result_allocation_count_value()
        << ", M0 replacements=" << mace->mh0_m0_forward_replacement_count_value()
        << ", M0 adjoint allocations="
        << mace->mh0_m0_adjoint_allocation_count_value()
        << ", M0 alias detaches=" << mace->mh0_m0_alias_detach_count_value()
        << ", M0 alias active="
        << (mace->mh0_m0_adjoint_alias_active() ? 1 : 0)
        << ", communicated H1 allocations=" << execution_h1_allocation_count
        << '\n';
      constexpr int capacity_message_bytes = 2048;
      std::array<char,capacity_message_bytes> local_capacity_message{};
      const std::string local_capacity_text = capacity_message.str();
      if (local_capacity_text.size() >= local_capacity_message.size())
        error->all(FLERR, "Symmetrix rank-local capacity diagnostic is too large");
      std::copy(
        local_capacity_text.begin(), local_capacity_text.end(),
        local_capacity_message.begin());
      std::vector<char> capacity_messages;
      if (comm->me == 0)
        capacity_messages.resize(
          static_cast<std::size_t>(comm->nprocs)*capacity_message_bytes);
      MPI_Gather(
        local_capacity_message.data(), capacity_message_bytes, MPI_CHAR,
        comm->me == 0 ? capacity_messages.data() : nullptr,
        capacity_message_bytes, MPI_CHAR, 0, world);
      if (comm->me == 0) {
        for (int rank = 0; rank < comm->nprocs; ++rank)
          utils::logmesg(
            lmp, std::string(
              capacity_messages.data()
              +static_cast<std::size_t>(rank)*capacity_message_bytes));
      }
    }
    if (!single_layer) {
      if (direct_foundation_halo) {
        if constexpr (std::is_same_v<Precision, float>
            && std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>) {
          const bool timed = execution_timing_enabled != 0.0;
#ifdef KOKKOS_ENABLE_HIP
          // Synchronized SxH1Comm diagnostics need isolated exchange times.
          // Unsplit ranks still participate in both transfers, in order.
          const int interior = mace->foundation_interior_rows;
          const bool split = mace->foundation_partition_halo && !timed
            && interior > 0 && interior < num_nodes;
          if (mace->foundation_partition_halo && rebuild_topology && comm->me == 0)
            utils::logmesg(lmp, "Foundation R1 interior {} boundary {} split {}\n",
                           interior,num_nodes-interior,split ? 1 : 0);
          if (split) {
            mace->foundation_halo_exchange = [this](
                bool reverse, const std::function<void()>& launch_interior) {
              mh1_halo_.exchange_foundation_h1(*mh1_collective_,
                mace->factorized_execution_space, *mace, reverse, launch_interior);
            };
            try {
              mace->continue_foundation_distributed_evaluation_in_place();
              mace->foundation_halo_exchange = {};
            } catch (const std::exception& exception) {
              mace->foundation_halo_exchange = {};
              error->one(FLERR,"Foundation R1 overlap failed: {}",exception.what());
            }
            execution_mpi_hidden_state_forward_calls += 1.0;
          } else
#endif
          {
            if (timed)
              mace->factorized_execution_space.fence(
                "Foundation before forward H1 halo");
            const double forward_start = timed ? platform::walltime() : 0.0;
            mh1_halo_.exchange_foundation_h1(
              *mh1_collective_, mace->factorized_execution_space, *mace, false);
            if (timed) {
              mace->factorized_execution_space.fence(
                "Foundation after forward H1 halo");
              const double forward_seconds = platform::walltime() - forward_start;
              execution_mpi_hidden_state_forward_seconds += forward_seconds;
              execution_mpi_hidden_state_seconds += forward_seconds;
            }
            execution_mpi_hidden_state_forward_calls += 1.0;
            try {
              mace->continue_foundation_distributed_evaluation_in_place();
            } catch (const std::exception& exception) {
              error->one(
                FLERR,
                "pair_style symmetrix/mace/kk staged distributed evaluation "
                "failed: {}",
                exception.what());
            }
            if (timed)
              mace->factorized_execution_space.fence(
                "Foundation before reverse H1 halo");
            const double reverse_start = timed ? platform::walltime() : 0.0;
            mh1_halo_.exchange_foundation_h1(
              *mh1_collective_, mace->factorized_execution_space, *mace, true);
            if (timed) {
              mace->factorized_execution_space.fence(
                "Foundation after reverse H1 halo");
              const double reverse_seconds = platform::walltime() - reverse_start;
              execution_mpi_hidden_state_reverse_seconds += reverse_seconds;
              execution_mpi_hidden_state_seconds += reverse_seconds;
            }
          }
          execution_mpi_hidden_state_reverse_calls += 1.0;
          try {
            mace->finish_foundation_distributed_evaluation();
          } catch (const std::exception& exception) {
            error->one(
              FLERR,
              "pair_style symmetrix/mace/kk staged distributed finish failed: "
              "{}",
              exception.what());
          }
        }
      } else {
      if (!dual_layer_tiled) {
        if (!foundation_pipeline) {
          Kokkos::deep_copy(H1, Precision(0));
          const auto num_LM = mace->num_LM;
          const auto num_channels = mace->num_channels;
          const auto mace_H1 = mace->H1;
          const auto communicated_H1 = H1;
          Kokkos::parallel_for(
            "PairSymmetrixMACEKokkos::scatter_factorized_H1",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>(
              {0,0,0}, {num_nodes,num_LM,num_channels}),
            KOKKOS_LAMBDA (const int ii, const int LM, const int k) {
              communicated_H1(node_indices(ii),LM,k) = mace_H1(ii,LM,k);
            });
        } else {
          // Batched device scatter of owned rows from the native angular slab
          // into the communicated H1 buffer (zero host staging).
          mace->scatter_foundation_h1_to_comm(num_nodes, H1);
        }
      }
      Kokkos::fence();
      const double forward_start = platform::walltime();
      comm->forward_comm(this);
      Kokkos::fence();
      const double forward_seconds = platform::walltime() - forward_start;
      execution_mpi_hidden_state_forward_seconds += forward_seconds;
      execution_mpi_hidden_state_seconds += forward_seconds;
      execution_mpi_hidden_state_forward_calls += 1.0;
      if (foundation_pipeline) {
        if constexpr (std::is_same_v<Precision, float>) {
          // `continue` reads the ghost local rows of the communicated buffer
          // by local feature id and keeps the owned rows from its own prefix.
          const auto communicated = Kokkos::subview(
            H1,
            Kokkos::make_pair(0, num_feature_nodes),
            Kokkos::ALL(), Kokkos::ALL());
          // The tiled protocol braces the same exchange with its own phase
          // entries: the prefix ran in the geometry branch on every rank, the
          // middle reads the received ghost rows here, and the suffix runs
          // after the reverse exchange. The exchange itself is unchanged, and
          // an empty rank's entries only advance the protocol.
          try {
            if (staged_tiled_execution)
              mace->continue_tiled_foundation_pipeline_evaluation(
                communicated);
            else
              mace->continue_foundation_distributed_evaluation(communicated);
          } catch (const std::exception& exception) {
            error->one(
              FLERR,
              "pair_style symmetrix/mace/kk staged tiled execution failed: {}",
              exception.what());
          }
          Kokkos::fence();
          const double reverse_start = platform::walltime();
          comm->reverse_comm(this);
          Kokkos::fence();
          const double reverse_seconds = platform::walltime() - reverse_start;
          execution_mpi_hidden_state_reverse_seconds += reverse_seconds;
          execution_mpi_hidden_state_seconds += reverse_seconds;
          execution_mpi_hidden_state_reverse_calls += 1.0;
          try {
            if (staged_tiled_execution) {
              mace->finish_tiled_foundation_pipeline_evaluation();
              log_staged_tiled_plan();
            } else
              mace->finish_foundation_distributed_evaluation();
          } catch (const std::exception& exception) {
            error->one(
              FLERR,
              "pair_style symmetrix/mace/kk staged tiled execution failed: {}",
              exception.what());
          }
        } else {
          error->all(
            FLERR,
            "pair_style symmetrix/mace/kk execution_stage_pipeline staged "
            "requires the FP32 evaluator");
        }
      } else {
        mace->continue_factorized_distributed_evaluation(
          H1,
          mace->has_field_coupling
            ? Kokkos::View<const double*>(electric_field)
            : Kokkos::View<const double*>());
        H1_adj = mace->H1_adj;
        Kokkos::fence();
        const double reverse_start = platform::walltime();
        comm->reverse_comm(this);
        Kokkos::fence();
        const double reverse_seconds = platform::walltime() - reverse_start;
        execution_mpi_hidden_state_reverse_seconds += reverse_seconds;
        execution_mpi_hidden_state_seconds += reverse_seconds;
        execution_mpi_hidden_state_reverse_calls += 1.0;
        H1_adj = {};
        mace->finish_factorized_distributed_evaluation();
      }
      }
    }
  }

  if (eflag_global) {
    auto node_energies = mace->node_energies;
    double energy;
    Kokkos::parallel_reduce("Energy Reduction",
      num_nodes,
      KOKKOS_LAMBDA (const int i, double& energy) {
        energy += node_energies(i);
      }, energy);
    eng_vdwl += energy;
  }

  if (eflag_atom) {
    auto d_eatom = k_eatom.template view<DeviceType>();
    auto node_energies = mace->node_energies;
    Kokkos::parallel_for("Extract Atomic Energies", num_nodes, KOKKOS_LAMBDA (const int ii) {
        d_eatom(node_indices(ii)) += node_energies(ii);
    });
    k_eatom.modify<DeviceType>();
    k_eatom.sync_host();
  }

  auto mace_node_forces = mace->node_forces;
  // The direct foundation pipeline publishes per-atom forces and a native
  // stress tensor; its compact directed-force stream does not share the
  // pair's candidate-edge ordering and `node_forces` is empty on that path.
  if (foundation_pipeline) {
    // The staged tiled walk folds every tile's directed forces into
    // `atom_forces` on the same execution space, so only the untiled route
    // reduces here. A single-layer rank that owns no row drove no walk and
    // must not read the result views: a rank that owned rows on an earlier
    // step would add its stale forces.
    const bool empty_single_layer_rank = staged_tiled_execution
      && mace->single_layer_readout && num_nodes == 0;
    if (!staged_tiled_execution)
      mace->reduce_forces(execution_graph_generation);
    const auto reduced_forces = mace->atom_forces;
    // The staged walk indexes per-atom forces by feature node, which here is
    // the local atom of the same index: an owned row holds the full force, a
    // ghost row holds the source terms of the edges it feeds, and LAMMPS's own
    // force reverse communication returns the ghost rows to their owners.
    if (!empty_single_layer_rank) {
      if constexpr (std::is_same_v<DeviceType, Kokkos::DefaultExecutionSpace>) {
        if (direct_foundation_halo) {
          const auto representative = mh1_halo_.representative();
          const int force_nodes = static_cast<int>(representative.extent(0));
          Kokkos::parallel_for(
            "Extract Foundation Pipeline Forces (direct halo)", force_nodes,
            KOKKOS_LAMBDA (const int k) {
              const int lam_idx = representative(k);
              f(lam_idx,0) += reduced_forces(3*k);
              f(lam_idx,1) += reduced_forces(3*k+1);
              f(lam_idx,2) += reduced_forces(3*k+2);
            });
        } else {
          Kokkos::parallel_for(
            "Extract Foundation Pipeline Forces", num_feature_nodes,
            KOKKOS_LAMBDA (const int i) {
              f(i,0) += reduced_forces(3*i);
              f(i,1) += reduced_forces(3*i+1);
              f(i,2) += reduced_forces(3*i+2);
            });
        }
      } else {
        Kokkos::parallel_for(
          "Extract Foundation Pipeline Forces", num_feature_nodes,
          KOKKOS_LAMBDA (const int i) {
            f(i,0) += reduced_forces(3*i);
            f(i,1) += reduced_forces(3*i+1);
            f(i,2) += reduced_forces(3*i+2);
          });
      }
    }
  } else if (fixed_workspace_tiled) {
    const auto reduced_forces = mace->atom_forces;
    Kokkos::parallel_for(
      "Extract Fixed-Workspace Reduced Forces", num_feature_nodes,
      KOKKOS_LAMBDA (const int i) {
        Kokkos::atomic_add(&f(i,0), reduced_forces(3*i));
        Kokkos::atomic_add(&f(i,1), reduced_forces(3*i+1));
        Kokkos::atomic_add(&f(i,2), reduced_forces(3*i+2));
      });
  } else {
    Kokkos::parallel_for("Force Reduction",
      Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
      KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
        const int ii = team_member.league_rank();
        const int i = node_indices(ii);
        double f_x, f_y, f_z;
        Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(team_member, num_neigh(ii)),
          [&] (const int jj, double& f_x, double& f_y, double& f_z) {
            const int ij = first_neigh(ii) + jj;
            const int j = neigh_indices(ij);
            f_x += mace_node_forces(3*ij);
            f_y += mace_node_forces(3*ij+1);
            f_z += mace_node_forces(3*ij+2);
            Kokkos::atomic_add(&f(j,0), mace_node_forces(3*ij));
            Kokkos::atomic_add(&f(j,1), mace_node_forces(3*ij+1));
            Kokkos::atomic_add(&f(j,2), mace_node_forces(3*ij+2));
          }, f_x, f_y, f_z);
          Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
            Kokkos::atomic_add(&f(i,0), -f_x);
            Kokkos::atomic_add(&f(i,1), -f_y);
            Kokkos::atomic_add(&f(i,2), -f_z);
          });
      });
  }

  if (vflag_global) {
    if (foundation_pipeline || fixed_workspace_tiled) {
      // The staged tiled walk folded its tiles' stress into `stress_tensor`;
      // the untiled routes reduce their compact stream here. A single-layer
      // rank that owns no row drove no walk and leaves its virial untouched,
      // so a stale tensor is never subtracted; a two-layer empty rank walks
      // the protocol's empty arm, which zeroes the tensor.
      const bool empty_single_layer_rank = staged_tiled_execution
        && mace->single_layer_readout && num_nodes == 0;
      if (!empty_single_layer_rank) {
        if (staged_tiled_execution)
          mace->factorized_execution_space.fence("Staged tiled walk stress");
        else
          mace->reduce_prepared_stress(1.0, execution_graph_generation);
        const auto h_stress = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), mace->stress_tensor);
        virial[0] -= h_stress(0);
        virial[1] -= h_stress(4);
        virial[2] -= h_stress(8);
        virial[3] -= 0.5*(h_stress(1)+h_stress(3));
        virial[4] -= 0.5*(h_stress(2)+h_stress(6));
        virial[5] -= 0.5*(h_stress(5)+h_stress(7));
      }
    } else {
    Kokkos::View<double*,Kokkos::LayoutRight> v("v", 6);
    Kokkos::deep_copy(v, 0.0);
    Kokkos::parallel_for("Virial Reduction",
      Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
      KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
        const int ii = team_member.league_rank();
        const int i = node_indices(ii);
        double v_0, v_1, v_2, v_3, v_4, v_5;
        Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(team_member, num_neigh(ii)),
          [&] (const int jj, double& v_0, double& v_1, double& v_2,
                             double& v_3, double& v_4, double& v_5) {
            const int ij = first_neigh(ii) + jj;
            const double x = xyz(3*ij);
            const double y = xyz(3*ij+1);
            const double z = xyz(3*ij+2);
            const double f_x = mace_node_forces(3*ij);
            const double f_y = mace_node_forces(3*ij+1);
            const double f_z = mace_node_forces(3*ij+2);
            v_0 += x*f_x;
            v_1 += y*f_y;
            v_2 += z*f_z;
            v_3 += 0.5*(x*f_y + y*f_x);
            v_4 += 0.5*(x*f_z + z*f_x);
            v_5 += 0.5*(y*f_z + z*f_y);
          }, v_0, v_1, v_2, v_3, v_4, v_5);
        Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
          Kokkos::atomic_add(&v(0), v_0);
          Kokkos::atomic_add(&v(1), v_1);
          Kokkos::atomic_add(&v(2), v_2);
          Kokkos::atomic_add(&v(3), v_3);
          Kokkos::atomic_add(&v(4), v_4);
          Kokkos::atomic_add(&v(5), v_5);
        });
      });
    auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    virial[0] += h_v(0);
    virial[1] += h_v(1);
    virial[2] += h_v(2);
    virial[3] += h_v(3);
    virial[4] += h_v(4);
    virial[5] += h_v(5);
    }
  }

  if (vflag_atom)
    error->all(FLERR, "Atomic virials not yet supported by pair_style symmetrix/mace/kk.");
}



/* ---------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   The distributed graph uses LAMMPS atom indices directly. Only owned
   atoms receive messages. Ghost atoms supply hidden rows and participate
   in the reverse force scatter via Newton communication.
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute_mh1(int eflag, int vflag)
{
  ev_init(eflag, vflag, 0);

  if (eflag_atom && k_eatom.view<DeviceType>().extent(0)<maxeatom) {
     memoryKK->destroy_kokkos(k_eatom,eatom);
     memoryKK->create_kokkos(k_eatom,eatom,maxeatom,"pair:eatom");
  }
  if (eflag_atom)
    Kokkos::deep_copy(k_eatom.template view<DeviceType>(), 0.0);

  const double r_cut = mace_nonlinear->r_cut;
  const double r_cut_squared = r_cut*r_cut;
  // The native staged walk compacts on device and owns the strict `r < r_cut`
  // classification, so it receives every LAMMPS skin candidate with raw
  // geometry: a pair entering the cutoff between neighbor rebuilds stays in
  // the candidate set. The whole-module evaluator has no compaction and keeps
  // the model-faithful strict prefilter.
  // coeff_mh1 always sets an explicit walk mode, so `native` is exactly the
  // walk selection here.
  const bool retain_candidates = mace_nonlinear->mh1_pipeline_walk() == "native";
  const bool rebuild_for_route = retain_candidates != execution_mh1_retains_candidates;

  NeighListKokkos<DeviceType>* k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  auto d_ilist = k_list->d_ilist;

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK|TAG_MASK);
  auto x = atomKK->k_x.view<DeviceType>();
  auto f = atomKK->k_f.view<DeviceType>();
  auto tag = atomKK->k_tag.view<DeviceType>();
  auto type = atomKK->k_type.view<DeviceType>();

  auto map_style = atom->map_style;
  auto k_map_array = atomKK->k_map_array;
  auto k_map_hash = atomKK->k_map_hash;

  const bool distributed = mode == "mpi_message_passing" && comm->nprocs > 1;
  const int owned = k_list->inum;
  if (distributed && (owned != atom->nlocal || !owned))
    error->one(FLERR, "MACE_Nonlinear mpi_message_passing requires a nonempty "
      "full list of owned atoms on every rank");
  int num_nodes = owned;
  if (distributed) {
    const bool first_graph = !mh1_halo_.source_index().data();
    try {
      if (!mh1_collective_) throw std::logic_error("Missing MH-1 halo transport");
      num_nodes = mh1_halo_.prepare(comm, world, *mh1_collective_, owned, atom->nghost,
                                    neighbor->ago == 0);
    } catch (const std::exception& exception) {
      error->one(FLERR, "MH-1 halo preparation failed: {}", exception.what());
    }
    if (first_graph && comm->me == 0)
      utils::logmesg(lmp, "MH-1 graph receivers {} features {} ghosts {}\n",
                     owned, num_nodes, atom->nghost);
  }
  const auto source_index = mh1_halo_.source_index();
  const auto representative = mh1_halo_.representative();
  // A prefiltered graph can change size even between LAMMPS rebuilds.
  // Only a complete skin candidate list can reuse its receiver offsets.
  const bool rebuild_topology =
    !retain_candidates || neighbor->ago == 0 ||
    execution_num_nodes != num_nodes || rebuild_for_route;
  if (rebuild_topology) ++execution_graph_rebuild_count;
  else ++execution_geometry_refresh_count;
  if (node_indices.size() < num_nodes) Kokkos::realloc(node_indices, num_nodes);
  if (node_types.size() < num_nodes) Kokkos::realloc(node_types, num_nodes);
  if (num_neigh.size() < num_nodes) Kokkos::realloc(num_neigh, num_nodes);
  auto node_indices = Kokkos::subview(this->node_indices, Kokkos::make_pair(0,num_nodes));
  auto node_types = Kokkos::subview(this->node_types, Kokkos::make_pair(0,num_nodes));
  auto num_neigh = Kokkos::subview(this->num_neigh, Kokkos::make_pair(0,num_nodes));
  auto mace_types = this->mace_types;
  int num_edges = execution_num_edges;
  if (rebuild_topology) {
    if (!distributed && map_style == Atom::MAP_HASH) {
      atomKK->k_map_hash.template sync<DeviceType>();
      k_map_hash = atomKK->k_map_hash;
    } else if (!distributed)
      k_map_array.template sync<DeviceType>();
    Kokkos::deep_copy(num_neigh, 0);
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::mh1_set_node_based_views",
      Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
      KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
        const int ii = team_member.league_rank();
        const int i = distributed ? representative(ii) : d_ilist(ii);
        node_indices(ii) = i;
        node_types(ii) = mace_types(type(i)-1);
        if (ii >= owned) return;
        const double x_i = x(i,0);
        const double y_i = x(i,1);
        const double z_i = x(i,2);
        Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(team_member, d_numneigh(i)),
          [&] (const int jj, int& num_neigh_ii) {
            const int j = (d_neighbors(i,jj) & NEIGHMASK);
            const double dx = x(j,0) - x_i;
            const double dy = x(j,1) - y_i;
            const double dz = x(j,2) - z_i;
            const double r_squared = dx*dx + dy*dy + dz*dz;
            if (retain_candidates || r_squared < r_cut_squared)
              num_neigh_ii += 1;
          }, num_neigh(ii));
      });

    Kokkos::parallel_reduce("PairSymmetrixMACEKokkos::mh1_count_edges",
      num_nodes,
      KOKKOS_LAMBDA (const int ii, int& edge_count) {
        edge_count += num_neigh(ii);
      }, num_edges);
    execution_num_nodes = num_nodes;
    execution_num_edges = num_edges;
    execution_mh1_retains_candidates = retain_candidates;
  }

  // first neighbor
  if (first_neigh.size() < num_nodes) Kokkos::realloc(first_neigh, num_nodes);
  auto first_neigh = Kokkos::subview(this->first_neigh, Kokkos::make_pair(0,num_nodes));
  if (rebuild_topology)
    Kokkos::parallel_scan("PairSymmetrixMACEKokkos::mh1_populate_first_neigh",
      num_nodes,
      KOKKOS_LAMBDA (const int ii, int& first_neigh_ii, const bool final) {
          if (final) first_neigh(ii) = first_neigh_ii;
          first_neigh_ii += num_neigh(ii);
      });

  const auto xyz_extent = std::size_t(3)*static_cast<std::size_t>(num_edges);
  if (neigh_indices.size() < num_edges) Kokkos::realloc(neigh_indices, num_edges);
  if (neigh_types.size() < num_edges) Kokkos::realloc(neigh_types, num_edges);
  if (xyz.size() < xyz_extent) Kokkos::realloc(xyz, xyz_extent);
  if (r.size() < num_edges) Kokkos::realloc(r, num_edges);
  auto neigh_indices = Kokkos::subview(this->neigh_indices, Kokkos::make_pair(0,num_edges));
  auto neigh_types = Kokkos::subview(this->neigh_types, Kokkos::make_pair(0,num_edges));
  auto xyz = Kokkos::subview(this->xyz, Kokkos::make_pair(std::size_t(0),xyz_extent));
  auto r = Kokkos::subview(this->r, Kokkos::make_pair(0,num_edges));
  Kokkos::parallel_for("PairSymmetrixMACEKokkos::mh1_set_edge_topology_geometry",
    owned,
    KOKKOS_LAMBDA (const int ii) {
      const int i = distributed ? ii : d_ilist(ii);
      const double x_i = x(i,0);
      const double y_i = x(i,1);
      const double z_i = x(i,2);
      int ij = first_neigh(ii);
      for (int jj=0; jj<d_numneigh(i); ++jj) {
        const int j = (d_neighbors(i,jj) & NEIGHMASK);
        const double dx = x(j,0) - x_i;
        const double dy = x(j,1) - y_i;
        const double dz = x(j,2) - z_i;
        const double r_squared = dx*dx + dy*dy + dz*dz;
        if (retain_candidates || r_squared < r_cut_squared) {
          const double distance = std::sqrt(r_squared);
          if (rebuild_topology) {
            const int j_local = distributed ? source_index(j) : AtomKokkos::map_kokkos<DeviceType>(
              tag(j),map_style,k_map_array,k_map_hash);
            neigh_indices(ij) = j_local;
            neigh_types(ij) = mace_types(type(j)-1);
          }
          xyz(3*ij) = dx;
          xyz(3*ij+1) = dy;
          xyz(3*ij+2) = dz;
          r(ij) = distance;
          ij += 1;
        }
      }
  });

  if (distributed) {
    mace_nonlinear->set_mh1_halo(owned, [this](bool reverse, auto rows) {
      if (!mh1_collective_) throw std::logic_error("Missing MH-1 halo transport");
      const bool timed = execution_timing_enabled != 0.0;
      if (timed) Kokkos::fence("MH1 before halo exchange");
      const double start = timed ? platform::walltime() : 0.0;
      mh1_halo_.exchange(*mh1_collective_, reverse, rows);
      if (reverse) ++execution_mpi_hidden_state_reverse_calls;
      else ++execution_mpi_hidden_state_forward_calls;
      if (timed) {
        Kokkos::fence("MH1 after halo exchange");
        const double elapsed = platform::walltime() - start;
        execution_mpi_hidden_state_seconds += elapsed;
        if (reverse) execution_mpi_hidden_state_reverse_seconds += elapsed;
        else execution_mpi_hidden_state_forward_seconds += elapsed;
      }
    });
  }
  try {
    mace_nonlinear->compute_node_energies_forces(
      num_nodes, node_types, num_neigh, neigh_indices, neigh_types, xyz, r);
  } catch (const std::exception &exception) {
    error->one(
      FLERR, "MACE_Nonlinear evaluation failed: {}", exception.what());
  }

  if (eflag_global) {
    auto node_energies = mace_nonlinear->node_energies;
    double energy;
    Kokkos::parallel_reduce("PairSymmetrixMACEKokkos::mh1_energy_reduction",
      owned,
      KOKKOS_LAMBDA (const int i, double& energy) {
        energy += node_energies(i);
      }, energy);
    eng_vdwl += energy;
  }

  if (eflag_atom) {
    auto d_eatom = k_eatom.template view<DeviceType>();
    auto node_energies = mace_nonlinear->node_energies;
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::mh1_extract_atomic_energies", owned, KOKKOS_LAMBDA (const int ii) {
        d_eatom(node_indices(ii)) += node_energies(ii);
    });
    k_eatom.modify<DeviceType>();
    k_eatom.sync_host();
  }

  // M5 Task-7: when the bundle walk ran, the evaluator published its own
  // per-atom force merge (R-M5.11(4)); the pair style has no legacy
  // association to preserve, so it consumes that reduction directly instead
  // of re-merging the directed edge forces.
  const bool mh1_walk = mace_nonlinear->mh1_last_evaluation_ran_walk();
  if (mh1_walk) {
    auto walk_forces = mace_nonlinear->mh1_walk_node_forces();
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::mh1_walk_force_reduction",
      num_nodes, KOKKOS_LAMBDA (const int ii) {
        const int i = node_indices(ii);
        Kokkos::atomic_add(&f(i,0), walk_forces(3*ii));
        Kokkos::atomic_add(&f(i,1), walk_forces(3*ii+1));
        Kokkos::atomic_add(&f(i,2), walk_forces(3*ii+2));
      });
  } else {
  auto mace_node_forces = mace_nonlinear->node_forces;
  Kokkos::parallel_for("PairSymmetrixMACEKokkos::mh1_force_reduction",
    Kokkos::TeamPolicy<>(owned, Kokkos::AUTO),
    KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
      const int ii = team_member.league_rank();
      const int i = node_indices(ii);
      double f_x, f_y, f_z;
      Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team_member, num_neigh(ii)),
        [&] (const int jj, double& f_x, double& f_y, double& f_z) {
          const int ij = first_neigh(ii) + jj;
          const int j = distributed ? node_indices(neigh_indices(ij)) : neigh_indices(ij);
          f_x += mace_node_forces(3*ij);
          f_y += mace_node_forces(3*ij+1);
          f_z += mace_node_forces(3*ij+2);
          Kokkos::atomic_add(&f(j,0), mace_node_forces(3*ij));
          Kokkos::atomic_add(&f(j,1), mace_node_forces(3*ij+1));
          Kokkos::atomic_add(&f(j,2), mace_node_forces(3*ij+2));
        }, f_x, f_y, f_z);
        Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
          Kokkos::atomic_add(&f(i,0), -f_x);
          Kokkos::atomic_add(&f(i,1), -f_y);
          Kokkos::atomic_add(&f(i,2), -f_z);
        });
    });
  }

  if (vflag_global) {
    if (mh1_walk) {
      // The walk's native stress reduction, at its unit denominator: the
      // tensor is `s[f][v] = -sum_e directed_f * xyz_v`, so the LAMMPS
      // virial sums are its negated symmetric combinations.
      const double *tensor = mace_nonlinear->mh1_walk_stress_tensor();
      virial[0] += -tensor[0];
      virial[1] += -tensor[4];
      virial[2] += -tensor[8];
      virial[3] += -0.5*(tensor[3] + tensor[1]);
      virial[4] += -0.5*(tensor[6] + tensor[2]);
      virial[5] += -0.5*(tensor[7] + tensor[5]);
    } else {
    auto mace_node_forces = mace_nonlinear->node_forces;
    Kokkos::View<double*,Kokkos::LayoutRight> v("mh1_v", 6);
    Kokkos::deep_copy(v, 0.0);
    Kokkos::parallel_for("PairSymmetrixMACEKokkos::mh1_virial_reduction",
      Kokkos::TeamPolicy<>(owned, Kokkos::AUTO),
      KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
        const int ii = team_member.league_rank();
        double v_0, v_1, v_2, v_3, v_4, v_5;
        Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(team_member, num_neigh(ii)),
          [&] (const int jj, double& v_0, double& v_1, double& v_2,
                             double& v_3, double& v_4, double& v_5) {
            const int ij = first_neigh(ii) + jj;
            const double x = xyz(3*ij);
            const double y = xyz(3*ij+1);
            const double z = xyz(3*ij+2);
            const double f_x = mace_node_forces(3*ij);
            const double f_y = mace_node_forces(3*ij+1);
            const double f_z = mace_node_forces(3*ij+2);
            v_0 += x*f_x;
            v_1 += y*f_y;
            v_2 += z*f_z;
            v_3 += 0.5*(x*f_y + y*f_x);
            v_4 += 0.5*(x*f_z + z*f_x);
            v_5 += 0.5*(y*f_z + z*f_y);
          }, v_0, v_1, v_2, v_3, v_4, v_5);
        Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
          Kokkos::atomic_add(&v(0), v_0);
          Kokkos::atomic_add(&v(1), v_1);
          Kokkos::atomic_add(&v(2), v_2);
          Kokkos::atomic_add(&v(3), v_3);
          Kokkos::atomic_add(&v(4), v_4);
          Kokkos::atomic_add(&v(5), v_5);
        });
      });
    auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    virial[0] += h_v(0);
    virial[1] += h_v(1);
    virial[2] += h_v(2);
    virial[3] += h_v(3);
    virial[4] += h_v(4);
    virial[5] += h_v(5);
    }
  }

  if (vflag_atom)
    error->all(FLERR, "Atomic virials not yet supported by pair_style symmetrix/mace/kk.");
}
/* ----------------------------------------------------------------------
   Additive two-body D3 dispersion.

   The correction reads no model state: it needs atomic numbers, the widest
   range it covers (the pair term and the coordination shells), and the cell.

   A fully periodic box owned by one rank uses the native periodic graph, which
   enumerates the images itself. That path reads owned atoms only, so there is
   no ghost state and no reverse communication. Between reneighbour rebuilds
   the graph topology is reused and only its coordinates are refreshed.

   The native graph wraps whatever nodes it is handed, so it cannot stand in
   for the whole system once the box is distributed; a non-periodic box has no
   images to enumerate either. Both cases read the pair's own full list of
   owned plus ghost atoms, where a ghost source's shell must still be complete,
   which is what the widened halo in init_style provides. Owned rows are the
   only ones summed either way.
------------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::ensure_dispersion_evaluator()
{
  // `settings()` drops the evaluator whenever it parses dispersion parameters,
  // so reaching here with one already present means the parameters are current.
  // The functional table lives in the native package, so an unsupported
  // functional can only be rejected by the constructor; calling this at setup
  // makes that refusal an input error rather than a first-step failure.
  if (dispersion) return;
  try {
    dispersion = std::make_unique<symmetrix::dispersion::D3Kokkos<Precision>>(
        dispersion_damping, dispersion_functional, dispersion_pair_cutoff,
        dispersion_coordination_cutoff);
  } catch (const std::exception &failure) {
    error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3: {}", failure.what());
  }
}

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute_dispersion_d3(
    int /*eflag*/, int /*vflag*/)
{
  if (mh1_model)
    error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 does not support MACE_Nonlinear models");

  atomKK->sync(execution_space, X_MASK|F_MASK|TYPE_MASK);

  const int nlocal = atom->nlocal;
  const bool fully_periodic = domain->periodicity[0] && domain->periodicity[1]
      && domain->periodicity[2];
  // The native periodic graph wraps whatever nodes it is given, so it can only
  // stand in for the whole system when this rank owns every atom. Under domain
  // decomposition the pair's own full neighbour list is the only complete edge
  // set: it carries the ghost partners of owned atoms, and each rank then
  // contributes only its owned rows.
  const bool use_periodic_graph = fully_periodic && comm->nprocs == 1;
  const int num_nodes = use_periodic_graph ? nlocal : nlocal + atom->nghost;

  auto h_x = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), atomKK->k_x.template view<DeviceType>());
  auto h_type = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), atomKK->k_type.template view<DeviceType>());

  std::vector<int> numbers(static_cast<std::size_t>(num_nodes));
  std::vector<double> positions(3*static_cast<std::size_t>(num_nodes));
  for (int atom_index=0; atom_index<num_nodes; ++atom_index) {
    // The Kokkos type view carries the 1-based LAMMPS type.
    const int lammps_type = h_type(atom_index);
    if (lammps_type < 1
        || lammps_type >= static_cast<int>(type_atomic_number.size()))
      error->one(FLERR, "pair_style symmetrix/mace/kk dispersion d3 has no element for LAMMPS atom type {}", lammps_type);
    numbers[static_cast<std::size_t>(atom_index)] =
        type_atomic_number[static_cast<std::size_t>(lammps_type)];
    for (int axis=0; axis<3; ++axis)
      positions[3*static_cast<std::size_t>(atom_index)+static_cast<std::size_t>(axis)] =
          h_x(atom_index,axis);
  }

  const double cell[9] = {
      domain->xprd, 0.0, 0.0,
      domain->xy, domain->yprd, 0.0,
      domain->xz, domain->yz, domain->zprd};
  const double determinant =
      cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
      -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
      +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
  if (!(std::abs(determinant) > 0.0))
    error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 requires a non-degenerate cell");
  double inverse_cell[9];
  const double inverse_determinant = 1.0/determinant;
  inverse_cell[0] = (cell[4]*cell[8]-cell[5]*cell[7])*inverse_determinant;
  inverse_cell[1] = (cell[2]*cell[7]-cell[1]*cell[8])*inverse_determinant;
  inverse_cell[2] = (cell[1]*cell[5]-cell[2]*cell[4])*inverse_determinant;
  inverse_cell[3] = (cell[5]*cell[6]-cell[3]*cell[8])*inverse_determinant;
  inverse_cell[4] = (cell[0]*cell[8]-cell[2]*cell[6])*inverse_determinant;
  inverse_cell[5] = (cell[2]*cell[3]-cell[0]*cell[5])*inverse_determinant;
  inverse_cell[6] = (cell[3]*cell[7]-cell[4]*cell[6])*inverse_determinant;
  inverse_cell[7] = (cell[1]*cell[6]-cell[0]*cell[7])*inverse_determinant;
  inverse_cell[8] = (cell[0]*cell[4]-cell[1]*cell[3])*inverse_determinant;

  ensure_dispersion_evaluator();

  // The graph is built at the widest D3 range plus the skin, so an edge that
  // drifts into range before the next reneighbour is already listed. The native
  // kernels apply their own pair and coordination cutoffs to it.
  const double build_cutoff =
      std::max(dispersion_pair_cutoff, dispersion_coordination_cutoff)
      + neighbor->skin;
  // A reneighbour rebuild can add or drop rows and edges, and a changed node
  // count forces it; between rebuilds only the coordinates move.
  const bool rebuild = neighbor->ago == 0 || dispersion_num_nodes != num_nodes;
  // Checked before the guarded block so the message is not re-wrapped by the
  // handler below.
  if (!use_periodic_graph && list == nullptr)
    error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 requires a neighbour list");
  try {
    if (use_periodic_graph) {
      if (rebuild) {
        dispersion->prepare_periodic_graph(
            numbers, positions, cell, inverse_cell, build_cutoff);
        dispersion_num_nodes = num_nodes;
      } else {
        dispersion->update_geometry(positions, cell, inverse_cell);
      }
    } else if (!rebuild) {
      // Only the coordinates moved, so the edge set is still valid and the
      // list arrays below are not read at all.
      dispersion->update_geometry(positions, cell, inverse_cell);
    } else {
      auto k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
      auto h_ilist = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), k_list->d_ilist);
      auto h_numneigh = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), k_list->d_numneigh);
      auto h_neighbors = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), k_list->d_neighbors);
      // The Kokkos list keeps one row per atom index, and a ghost request fills
      // the ghost rows too. Those rows are load-bearing rather than spare: the
      // c6 weight of an owned-ghost pair needs the ghost's own coordination
      // number, which only its row can produce, so a ghost left with an empty
      // row silently evaluates the pair as if it were uncoordinated. Pairs
      // beyond the build cutoff are dropped here: the native graph treats its
      // edge list as already bounded.
      const double build_cutoff_squared = build_cutoff*build_cutoff;
      std::vector<int> counts(static_cast<std::size_t>(num_nodes), 0);
      for (int entry=0; entry<k_list->inum + k_list->gnum; ++entry) {
        const int atom_index = h_ilist(entry);
        int count = 0;
        for (int neighbour=0; neighbour<h_numneigh(atom_index); ++neighbour) {
          const int source = h_neighbors(atom_index,neighbour) & NEIGHMASK;
          const double dx = h_x(source,0)-h_x(atom_index,0);
          const double dy = h_x(source,1)-h_x(atom_index,1);
          const double dz = h_x(source,2)-h_x(atom_index,2);
          if (dx*dx+dy*dy+dz*dz < build_cutoff_squared) ++count;
        }
        counts[static_cast<std::size_t>(atom_index)] = count;
      }

      std::vector<int> offsets(static_cast<std::size_t>(num_nodes)+1, 0);
      std::int64_t total_edges = 0;
      for (int atom_index=0; atom_index<num_nodes; ++atom_index) {
        total_edges += counts[static_cast<std::size_t>(atom_index)];
        // The native edge list is int-indexed, so the count is checked before
        // it is narrowed rather than after it has wrapped.
        if (total_edges > std::numeric_limits<int>::max())
          error->all(FLERR, "pair_style symmetrix/mace/kk dispersion d3 has too many edges on one rank");
        offsets[static_cast<std::size_t>(atom_index)+1] =
            static_cast<int>(total_edges);
      }
      const std::size_t num_edges = static_cast<std::size_t>(total_edges);
      std::vector<int> sources(num_edges, 0);
      // LAMMPS places a ghost at its image coordinate, so an edge displacement
      // needs no shift term here.
      std::vector<int> shifts(3*num_edges, 0);
      for (int entry=0; entry<k_list->inum + k_list->gnum; ++entry) {
        const int atom_index = h_ilist(entry);
        std::size_t edge = static_cast<std::size_t>(offsets[atom_index]);
        for (int neighbour=0; neighbour<h_numneigh(atom_index); ++neighbour) {
          const int source = h_neighbors(atom_index,neighbour) & NEIGHMASK;
          const double dx = h_x(source,0)-h_x(atom_index,0);
          const double dy = h_x(source,1)-h_x(atom_index,1);
          const double dz = h_x(source,2)-h_x(atom_index,2);
          if (dx*dx+dy*dy+dz*dz < build_cutoff_squared) sources[edge++] = source;
        }
      }
      dispersion->prepare_host_graph(
          numbers, offsets, sources, shifts, positions, cell, build_cutoff);
      dispersion_num_nodes = num_nodes;
    }
    dispersion->compute(true, vflag_global != 0);
  } catch (const std::exception &failure) {
    error->one(FLERR, "pair_style symmetrix/mace/kk dispersion d3: {}", failure.what());
  }

  auto d3_atomic_energies = dispersion->atomic_energies_diagnostics();
  auto h_atomic_energies = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), d3_atomic_energies);
  double local_energy = 0.0;
  for (int atom_index=0; atom_index<nlocal; ++atom_index)
    local_energy += h_atomic_energies(atom_index);
  if (eflag_global) eng_vdwl += local_energy;

  if (eflag_atom) {
    auto d_eatom = k_eatom.template view<DeviceType>();
    if constexpr (std::is_same_v<DeviceType,LMPDeviceType>) {
      Kokkos::parallel_for(
          "PairSymmetrixMACEKokkos::d3_atomic_energies", nlocal,
          KOKKOS_LAMBDA (const int i) { d_eatom(i) += d3_atomic_energies(i); });
    } else {
      for (int atom_index=0; atom_index<nlocal; ++atom_index)
        d_eatom(atom_index) += h_atomic_energies(atom_index);
    }
    k_eatom.modify<DeviceType>();
    k_eatom.sync_host();
  }

  auto d3_forces = dispersion->result().forces;
  if constexpr (std::is_same_v<DeviceType,LMPDeviceType>) {
    auto f = atomKK->k_f.template view<DeviceType>();
    Kokkos::parallel_for(
        "PairSymmetrixMACEKokkos::d3_forces", nlocal,
        KOKKOS_LAMBDA (const int i) {
          f(i,0) += d3_forces(i,0);
          f(i,1) += d3_forces(i,1);
          f(i,2) += d3_forces(i,2);
        });
  } else {
    auto h_forces = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), d3_forces);
    auto f = atomKK->k_f.template view<DeviceType>();
    for (int atom_index=0; atom_index<nlocal; ++atom_index)
      for (int axis=0; axis<3; ++axis)
        f(atom_index,axis) += h_forces(atom_index,axis);
  }

  if (vflag_global) {
    auto h_virial = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), dispersion->virial_diagnostics());
    // The native node virial is half the summed displacement-force product with
    // the opposite sign to the LAMMPS r.f convention. Owned rows only, so ranks
    // partition the tensor without double counting.
    for (int atom_index=0; atom_index<nlocal; ++atom_index)
      for (int component=0; component<6; ++component)
        virial[component] -= h_virial(atom_index,component);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute_tile_v4_mh0(
  int eflag, int vflag)
{
  ev_init(eflag, vflag, 0);
  if (vflag_atom)
    error->all(FLERR, "Atomic virials not yet supported by pair_style symmetrix/mace/kk.");
  if (eflag_atom && k_eatom.view<DeviceType>().extent(0) < maxeatom) {
    memoryKK->destroy_kokkos(k_eatom, eatom);
    memoryKK->create_kokkos(k_eatom, eatom, maxeatom, "pair:eatom");
  }
  if (eflag_atom)
    Kokkos::deep_copy(k_eatom.template view<DeviceType>(), 0.0);

  const bool multi_rank = comm->nprocs > 1;
  const int depth = mace->single_layer_readout ? 1 : mace->num_interactions;
  if (multi_rank) {
    const double min_required =
      static_cast<double>(depth) * mace->r_cut + neighbor->skin;
    if (comm->get_comm_cutoff() < min_required - 1.0e-12)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v4 MPI requires comm "
        "cutoff >= {} (T * r_cut + skin), got {}", min_required, comm->get_comm_cutoff());
    if (atom->nghost > std::numeric_limits<int>::max() - atom->nlocal)
      error->one(FLERR, "pair_style symmetrix/mace/kk tile_mode tile-v4 local+ghost count overflow");
  }

  const int n_owned = atom->nlocal;
  const int n_total = multi_rank ? (atom->nlocal + atom->nghost) : atom->nlocal;
  if (n_total < 0
      || static_cast<std::size_t>(n_total)
          > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3))
    error->one(FLERR, "pair_style symmetrix/mace/kk tile_mode tile-v4 atom count exceeds native index capacity");

  atomKK->sync(Host, X_MASK | TYPE_MASK);
  const auto h_x = atomKK->k_x.view_host();
  const auto h_type = atomKK->k_type.view_host();
  tile_v4_positions_host.resize(std::size_t{3} * static_cast<std::size_t>(n_total));
  tile_v4_types_host.resize(static_cast<std::size_t>(n_total));
  for (int i = 0; i < n_total; ++i) {
    tile_v4_positions_host[std::size_t{3} * static_cast<std::size_t>(i)] = h_x(i, 0);
    tile_v4_positions_host[std::size_t{3} * static_cast<std::size_t>(i) + 1] = h_x(i, 1);
    tile_v4_positions_host[std::size_t{3} * static_cast<std::size_t>(i) + 2] = h_x(i, 2);
    const int lmp_type = h_type(i) - 1;
    if (lmp_type < 0 || static_cast<std::size_t>(lmp_type) >= host_mace_types.size())
      error->one(FLERR, "pair_style symmetrix/mace/kk tile-v4 encountered an unmapped LAMMPS type");
    tile_v4_types_host[static_cast<std::size_t>(i)] =
      host_mace_types[static_cast<std::size_t>(lmp_type)];
  }

  const std::array<double, 9> host_cell{
    domain->xprd, 0.0, 0.0,
    domain->xy, domain->yprd, 0.0,
    domain->xz, domain->yz, domain->zprd};
  const std::array<int, 3> host_pbc = multi_rank
    ? std::array<int, 3>{0, 0, 0}
    : std::array<int, 3>{domain->xperiodic, domain->yperiodic, domain->zperiodic};

  typename MACEKokkos<Precision>::TileV4EvaluationOptions options;
  options.num_owned_atoms = multi_rank ? n_owned : -1;
  if (mace->has_field_coupling) {
    options.electric_field = electric_field_host;
    const double cell_vol = domain->xprd * domain->yprd * domain->zprd;
    options.field_volume = (cell_vol > 0.0) ? cell_vol : 1.0;
  }

  symmetrix::foundation_pipeline::FoundationPipelineReducedResult result;
  try {
    result = mace->compute_tile_v4_foundation_pipeline_evaluation(
      tile_v4_positions_host, tile_v4_types_host, host_cell, host_pbc,
      tile_atoms, /*volume=*/1.0, memory_budget_bytes, options);
  } catch (const std::exception& exception) {
    error->one(FLERR, "pair_style symmetrix/mace/kk tile-v4 MH0 evaluation failed: {}", exception.what());
  }

  if (eflag_global) {
    double energy = 0.0;
    for (const double e : result.node_energies) energy += e;
    eng_vdwl += energy;
  }
  if (eflag_atom && n_owned > 0) {
    const std::size_t ne = static_cast<std::size_t>(n_owned);
    if (tile_v4_energies_dev.extent(0) < ne)
      Kokkos::realloc(Kokkos::WithoutInitializing, tile_v4_energies_dev, ne);
    auto e_sub = Kokkos::subview(tile_v4_energies_dev, Kokkos::make_pair(std::size_t(0), ne));
    Kokkos::deep_copy(e_sub, Kokkos::View<const double*, Kokkos::HostSpace,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>(result.node_energies.data(), ne));
    auto d_eatom = k_eatom.template view<DeviceType>();
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::tile_v4_mh0_eatom",
      Kokkos::RangePolicy<DeviceType>(0, n_owned),
      KOKKOS_LAMBDA(const int i) { d_eatom(i) += e_sub(i); });
    k_eatom.modify<DeviceType>();
    k_eatom.sync_host();
  }
  if (n_total > 0 && result.atom_forces.size() == std::size_t{3} * static_cast<std::size_t>(n_total)) {
    atomKK->sync(execution_space, F_MASK);
    const std::size_t nf = result.atom_forces.size();
    if (tile_v4_forces_dev.extent(0) < nf)
      Kokkos::realloc(Kokkos::WithoutInitializing, tile_v4_forces_dev, nf);
    auto f_sub = Kokkos::subview(tile_v4_forces_dev, Kokkos::make_pair(std::size_t(0), nf));
    Kokkos::deep_copy(f_sub, Kokkos::View<const double*, Kokkos::HostSpace,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>(result.atom_forces.data(), nf));
    auto f = atomKK->k_f.template view<DeviceType>();
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::tile_v4_mh0_forces",
      Kokkos::RangePolicy<DeviceType>(0, n_total),
      KOKKOS_LAMBDA(const int i) {
        const std::size_t i3 = std::size_t{3} * static_cast<std::size_t>(i);
        f(i, 0) += f_sub(i3);
        f(i, 1) += f_sub(i3 + 1);
        f(i, 2) += f_sub(i3 + 2);
      });
  }
  if (vflag_global && result.stress.size() == 9) {
    virial[0] -= result.stress[0];
    virial[1] -= result.stress[4];
    virial[2] -= result.stress[8];
    virial[3] -= 0.5 * (result.stress[1] + result.stress[3]);
    virial[4] -= 0.5 * (result.stress[2] + result.stress[6]);
    virial[5] -= 0.5 * (result.stress[5] + result.stress[7]);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType, typename Precision>
void PairSymmetrixMACEKokkos<DeviceType, Precision>::compute_tile_v4_mh1(
  int eflag, int vflag)
{
  ev_init(eflag, vflag, 0);
  if (vflag_atom)
    error->all(FLERR, "Atomic virials not yet supported by pair_style symmetrix/mace/kk.");
  if (eflag_atom && k_eatom.view<DeviceType>().extent(0) < maxeatom) {
    memoryKK->destroy_kokkos(k_eatom, eatom);
    memoryKK->create_kokkos(k_eatom, eatom, maxeatom, "pair:eatom");
  }
  if (eflag_atom)
    Kokkos::deep_copy(k_eatom.template view<DeviceType>(), 0.0);

  const bool multi_rank = comm->nprocs > 1;
  const int depth = mace_nonlinear->mh1_interaction_count();
  if (multi_rank) {
    const double min_required =
      static_cast<double>(depth) * mace_nonlinear->r_cut + neighbor->skin;
    if (comm->get_comm_cutoff() < min_required - 1.0e-12)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/kk tile_mode tile-v4 MPI requires comm "
        "cutoff >= {} (T * r_cut + skin), got {}", min_required, comm->get_comm_cutoff());
    if (atom->nghost > std::numeric_limits<int>::max() - atom->nlocal)
      error->one(FLERR, "pair_style symmetrix/mace/kk tile_mode tile-v4 local+ghost count overflow");
  }

  const int n_owned = atom->nlocal;
  const int n_total = multi_rank ? (atom->nlocal + atom->nghost) : atom->nlocal;
  if (n_total < 0
      || static_cast<std::size_t>(n_total)
          > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3))
    error->one(FLERR, "pair_style symmetrix/mace/kk tile_mode tile-v4 atom count exceeds native index capacity");

  atomKK->sync(Host, X_MASK | TYPE_MASK);
  const auto h_x = atomKK->k_x.view_host();
  const auto h_type = atomKK->k_type.view_host();
  tile_v4_positions_host.resize(std::size_t{3} * static_cast<std::size_t>(n_total));
  tile_v4_types_host.resize(static_cast<std::size_t>(n_total));
  for (int i = 0; i < n_total; ++i) {
    tile_v4_positions_host[std::size_t{3} * static_cast<std::size_t>(i)] = h_x(i, 0);
    tile_v4_positions_host[std::size_t{3} * static_cast<std::size_t>(i) + 1] = h_x(i, 1);
    tile_v4_positions_host[std::size_t{3} * static_cast<std::size_t>(i) + 2] = h_x(i, 2);
    const int lmp_type = h_type(i) - 1;
    if (lmp_type < 0 || static_cast<std::size_t>(lmp_type) >= host_mace_types.size())
      error->one(FLERR, "pair_style symmetrix/mace/kk tile-v4 encountered an unmapped LAMMPS type");
    tile_v4_types_host[static_cast<std::size_t>(i)] =
      host_mace_types[static_cast<std::size_t>(lmp_type)];
  }

  const std::array<double, 9> host_cell{
    domain->xprd, 0.0, 0.0,
    domain->xy, domain->yprd, 0.0,
    domain->xz, domain->yz, domain->zprd};
  const std::array<int, 3> host_pbc = multi_rank
    ? std::array<int, 3>{0, 0, 0}
    : std::array<int, 3>{domain->xperiodic, domain->yperiodic, domain->zperiodic};

  symmetrix::mh1_pipeline::Mh1TileV4Result result;
  try {
    result = mace_nonlinear->compute_mh1_tile_v4_evaluation(
      tile_v4_positions_host, tile_v4_types_host, host_cell, host_pbc,
      tile_atoms, /*volume=*/1.0, memory_budget_bytes,
      /*include_forces=*/true, /*include_stress=*/vflag_global != 0,
      multi_rank ? n_owned : -1);
  } catch (const std::exception& exception) {
    error->one(FLERR, "pair_style symmetrix/mace/kk tile-v4 MH1 evaluation failed: {}", exception.what());
  }

  if (eflag_global) {
    double energy = 0.0;
    for (const double e : result.node_energies) energy += e;
    eng_vdwl += energy;
  }
  if (eflag_atom && n_owned > 0) {
    const std::size_t ne = static_cast<std::size_t>(n_owned);
    if (tile_v4_energies_dev.extent(0) < ne)
      Kokkos::realloc(Kokkos::WithoutInitializing, tile_v4_energies_dev, ne);
    auto e_sub = Kokkos::subview(tile_v4_energies_dev, Kokkos::make_pair(std::size_t(0), ne));
    Kokkos::deep_copy(e_sub, Kokkos::View<const double*, Kokkos::HostSpace,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>(result.node_energies.data(), ne));
    auto d_eatom = k_eatom.template view<DeviceType>();
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::tile_v4_mh1_eatom",
      Kokkos::RangePolicy<DeviceType>(0, n_owned),
      KOKKOS_LAMBDA(const int i) { d_eatom(i) += e_sub(i); });
    k_eatom.modify<DeviceType>();
    k_eatom.sync_host();
  }
  if (n_total > 0 && result.atom_forces.size() == std::size_t{3} * static_cast<std::size_t>(n_total)) {
    atomKK->sync(execution_space, F_MASK);
    const std::size_t nf = result.atom_forces.size();
    if (tile_v4_forces_dev.extent(0) < nf)
      Kokkos::realloc(Kokkos::WithoutInitializing, tile_v4_forces_dev, nf);
    auto f_sub = Kokkos::subview(tile_v4_forces_dev, Kokkos::make_pair(std::size_t(0), nf));
    Kokkos::deep_copy(f_sub, Kokkos::View<const double*, Kokkos::HostSpace,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>(result.atom_forces.data(), nf));
    auto f = atomKK->k_f.template view<DeviceType>();
    Kokkos::parallel_for(
      "PairSymmetrixMACEKokkos::tile_v4_mh1_forces",
      Kokkos::RangePolicy<DeviceType>(0, n_total),
      KOKKOS_LAMBDA(const int i) {
        const std::size_t i3 = std::size_t{3} * static_cast<std::size_t>(i);
        f(i, 0) += f_sub(i3);
        f(i, 1) += f_sub(i3 + 1);
        f(i, 2) += f_sub(i3 + 2);
      });
  }
  if (vflag_global && result.stress.size() == 9) {
    virial[0] -= result.stress[0];
    virial[1] -= result.stress[4];
    virial[2] -= result.stress[8];
    virial[3] -= 0.5 * (result.stress[1] + result.stress[3]);
    virial[4] -= 0.5 * (result.stress[2] + result.stress[6]);
    virial[5] -= 0.5 * (result.stress[5] + result.stress[7]);
  }
}


namespace LAMMPS_NS {
template class PairSymmetrixMACEKokkos<LMPDeviceType,double>;
template class PairSymmetrixMACEKokkos<LMPDeviceType,float>;
#ifdef LMP_KOKKOS_GPU
template class PairSymmetrixMACEKokkos<LMPHostType,double>;
template class PairSymmetrixMACEKokkos<LMPHostType,float>;
#endif
}
