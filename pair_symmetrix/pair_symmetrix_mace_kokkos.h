/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
#define PairSymmetrixMACEKokkosDeviceDouble PairSymmetrixMACEKokkos<LMPDeviceType,double>
#define PairSymmetrixMACEKokkosHostDouble PairSymmetrixMACEKokkos<LMPHostType,double>
#define PairSymmetrixMACEKokkosDeviceFloat PairSymmetrixMACEKokkos<LMPDeviceType,float>
#define PairSymmetrixMACEKokkosHostFloat PairSymmetrixMACEKokkos<LMPHostType,float>

PairStyle(symmetrix/mace/kk,PairSymmetrixMACEKokkosDeviceDouble);
PairStyle(symmetrix/mace/kk/device,PairSymmetrixMACEKokkosDeviceDouble);
PairStyle(symmetrix/mace/kk/host,PairSymmetrixMACEKokkosHostDouble);
PairStyle(symmetrix/mace/float32/kk,PairSymmetrixMACEKokkosDeviceFloat);
PairStyle(symmetrix/mace/float32/kk/device,PairSymmetrixMACEKokkosDeviceFloat);
PairStyle(symmetrix/mace/float32/kk/host,PairSymmetrixMACEKokkosHostFloat);

#undef PairSymmetrixMACEKokkosDeviceDouble
#undef PairSymmetrixMACEKokkosHostDouble
#undef PairSymmetrixMACEKokkosDeviceFloat
#undef PairSymmetrixMACEKokkosHostFloat
// clang-format on
#else

#ifndef LMP_PAIR_SYMMETRIX_MACE_KOKKOS_H
#define LMP_PAIR_SYMMETRIX_MACE_KOKKOS_H

#include "kokkos_base.h"
#include "pair_kokkos.h"
#include "neigh_list_kokkos.h"

#include "mace_kokkos.hpp"

#include "jit_stage_set_native.hpp"

#include "mace_nonlinear_kokkos.hpp"
#include "mh1_halo_plan.hpp"
#include "d3_kokkos.hpp"

namespace LAMMPS_NS {

template<class DeviceType, typename Precision = double>
class PairSymmetrixMACEKokkos : public Pair, public KokkosBase {

 public:
  PairSymmetrixMACEKokkos(class LAMMPS *);
  ~PairSymmetrixMACEKokkos() override;

  void compute(int, int) override;
  void finish() override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  double init_one(int, int) override;
  void init_style() override;
  void *extract(const char *, int &) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  int pack_forward_comm_kokkos(int, DAT::tdual_int_1d, DAT::tdual_double_1d&, int, int*) override;
  void unpack_forward_comm(int, int, double *) override;
  void unpack_forward_comm_kokkos(int, int, DAT::tdual_double_1d&) override;
  int pack_reverse_comm(int, int, double *) override;
  int pack_reverse_comm_kokkos(int, int, DAT::tdual_double_1d&) override;
  void unpack_reverse_comm(int, int *, double *) override;
  void unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d, DAT::tdual_double_1d&) override;
  void compute_no_domain_decomposition(int, int);
  void compute_mpi_message_passing(int, int);
  void compute_tile_v4_mh0(int, int);
  void compute_tile_v4_mh1(int, int);
  // True on the staged two-layer `mpi_message_passing` arm: the angular H1
  // slabs are exchanged through LAMMPS's forward/reverse communication using
  // the native row helpers, not the legacy per-atom buffers.
  bool staged_distributed_h1_exchange() const;
  // The once-per-run staged tiled plan line, printed on rank 0 after the
  // first tiled evaluation; the serial and multi-rank arms share it.
  void log_staged_tiled_plan();
  // Additive two-body D3 dispersion, evaluated from the same local+ghost
  // neighbour list the model uses and summed over owned atoms only.
  void compute_dispersion_d3(int, int);
  // Build the D3 evaluator, or rebuild it when a re-issued pair_style line
  // changed its parameters. Called at setup and per evaluation.
  void ensure_dispersion_evaluator();
  // MACE_Nonlinear (MH1) branch.
  void coeff_mh1(int, char **);
  // Staged execution (MH0 and MH1): native model resolution plus the ordered
  // per-stage lookup (requested roots -> installed package roots -> user cache
  // -> compile-on-miss). No bundle manifest or request key participates.
  symmetrix::stagebundle::NativeStageSet prepare_staged_set(
    const std::string &model_path);
  void load_foundation_stage_set(
    symmetrix::stagebundle::NativeStageSet &staged);
  void load_mh1_stage_set(symmetrix::stagebundle::NativeStageSet &staged);
  void compute_mh1(int, int);

 protected:
  std::string mode;
  std::string prediction_head;
  std::string streamed_edges;
  std::string execution_profile = "capacity";
  bool execution_profile_set = false;
  bool low_memory_alias_set = false;
  bool low_memory_alias_value = false;
  bool use_tiled_execution = false;
  bool use_tiled_execution_set = false;
  std::string tile_mode = "untiled";
  bool tile_mode_set = false;
  std::int64_t tile_atoms = 0;
  bool tile_atoms_set = false;
  std::size_t memory_budget_bytes = 0;
  bool memory_budget_bytes_set = false;
  std::string debug_execution_plan;
  // Whether this run command already printed the staged tiled plan line; the
  // first tiled evaluation prints it once on rank 0.
  bool staged_tiled_plan_logged = false;
  // Escape hatch: rebuild every candidate edge vector each step instead of
  // refreshing the native prepared-positions geometry.
  bool debug_explicit_edge_geometry = false;
  int debug_single_layer_workspace_receivers = 0;
  int debug_dual_layer_workspace_receivers = 0;
  std::string jit_host_artifact;
  std::string jit_device_artifact;
  std::string jit_m0_device_artifact;
  std::string jit_r0_device_artifact;
  std::string jit_m0_device_schedule = "chunk32";
  bool jit_m0_device_schedule_set = false;
  bool jit_device_blocks_per_compute_unit_set = false;
  int jit_device_blocks_per_compute_unit = 8;
  // Each operator module's own launch policy, as the preparation CLI prints it.  A count of 0 takes the common count
  // above; an empty schedule takes the loader's default, receiver-edge16.
  int jit_m0_device_blocks_per_compute_unit = 0;
  int jit_r0_device_blocks_per_compute_unit = 0;
  std::string jit_r0_device_schedule;
  // The options of the last settings() call and of the one the model was
  // loaded with in coeff().
  std::string settings_key;
  std::string coeff_settings_key;
  std::uint64_t execution_graph_generation = 0;
  int execution_num_nodes = 0;
  int execution_num_feature_nodes = 0;
  int execution_num_edges = 0;
  // Whether the current MH1 topology holds every skin candidate (native walk)
  // or only strict-cutoff edges (whole-module evaluator).
  bool execution_mh1_retains_candidates = false;
  std::uint64_t execution_topology_fingerprint = 0;
  double execution_pair_evaluation_count = 0.0;
  double execution_pair_seconds = 0.0;
  double execution_timing_enabled = 0.0;
  double execution_mpi_hidden_state_forward_seconds = 0.0;
  double execution_mpi_hidden_state_reverse_seconds = 0.0;
  double execution_mpi_hidden_state_seconds = 0.0;
  double execution_mpi_hidden_state_forward_calls = 0.0;
  double execution_mpi_hidden_state_reverse_calls = 0.0;
  double execution_graph_rebuild_count = 0.0;
  double execution_geometry_refresh_count = 0.0;
  // Staged owner selection, for MH0 (foundation stages) and MH1 alike. The
  // whole-module monolith is this release's default; staged execution is an
  // explicit opt-in through `execution_stage_pipeline staged`.
  std::string execution_stage_pipeline = "whole-module";
  bool execution_stage_pipeline_set = false;
  // The staged route's deterministic selection modifier: `yes` asks the
  // native stage-set resolver to overlay the `deterministic` variant of
  // every reverse radial stage the model's stage order declares. `no` (the
  // default) changes no variant, number, pin, or message.
  bool execution_deterministic = false;
  // The MH1 walk: `auto` resolves to the native staged walk (host and SM120);
  // `whole-module` keeps the loaded stage set for inspection but evaluates
  // through the monolith. Nothing falls back silently.
  std::string mh1_walk = "auto";
  bool mh1_walk_set = false;
  // Optional high-level policy document consumed by the native resolver:
  // target/precision/profile/edge_tile/variants only. A bundle manifest,
  // prepare request, or stage list is refused.
  std::string stage_prepare_request;
  // Explicit-keyword presence, tracked separately from environment-seeded
  // lookup configuration: a global package-root or compile-policy variable
  // must not turn an unrelated route into a staged request.
  bool stage_prepare_request_set = false;
  bool stage_compile_on_miss_set = false;
  bool stage_package_roots_set = false;
  // The staged compile policy: prepare-on-miss is ON by default; package-only
  // never compiles on this node (a miss is a loud failure naming the model and
  // target); none switches compile-on-miss off explicitly.
  std::string stage_compile_policy = "prepare-on-miss";
  // Read-only installed stage package roots, probed before the user cache.
  std::vector<std::string> stage_package_roots;
  bool mh1_model = false;
  Mh1HaloPlan<Precision> mh1_halo_;
  std::shared_ptr<symmetrix::particle_mesh::MeshCollective<Precision>> mh1_collective_;
  double execution_geometry_only_update_count = 0.0;
  double execution_h1_allocation_count = 0.0;
  double execution_mpi_staged_packet_d2h_bytes = 0.0;
  double execution_mpi_staged_packet_h2d_bytes = 0.0;
  double execution_mpi_staged_index_h2d_bytes = 0.0;
  bool electric_field_set;
  std::array<double, 3> electric_field_host{0.0, 0.0, 0.0};
  std::unique_ptr<MACEKokkos<Precision>> mace;
  Kokkos::View<int*> mace_types;
  std::vector<int> host_mace_types;
  std::vector<double> tile_v4_positions_host;
  std::vector<int> tile_v4_types_host;
  Kokkos::View<double*, typename DeviceType::memory_space> tile_v4_forces_dev;
  Kokkos::View<double*, typename DeviceType::memory_space> tile_v4_energies_dev;
  Kokkos::View<double*> electric_field;
  Kokkos::View<Precision***,Kokkos::LayoutRight> H1, H1_adj;
  std::unique_ptr<MaceNonlinearKokkosT<Precision>> mace_nonlinear;
  // Two-body DFT-D3 dispersion: an additive correction evaluated after the
  // model. Standard D3 only; FourierD3 has no pair-style route.
  bool dispersion_d3 = false;
  std::string dispersion_functional = "pbe";
  std::string dispersion_damping = "bj";
  double dispersion_pair_cutoff = 0.0;
  double dispersion_coordination_cutoff = 0.0;
  // LAMMPS type (1-based index) -> atomic number, for the D3 element pair.
  std::vector<int> type_atomic_number;
  std::unique_ptr<symmetrix::dispersion::D3Kokkos<Precision>> dispersion;
  int dispersion_num_nodes = -1;

  // neighbor list variables
  Kokkos::View<int*> node_indices;
  Kokkos::View<int*> node_of_atom;
  Kokkos::View<int*> node_types;
  // Host copies of the rebuild-time node table, read by the per-step
  // species-change scan: a species-changing command writes the host atom
  // types, which the device mirror need not have synced.
  std::vector<int> scan_node_indices;
  std::vector<int> scan_node_types;
  std::vector<int> scan_mace_types;
  Kokkos::View<int*> feature_types;
  Kokkos::View<int*> num_neigh;
  Kokkos::View<int*> first_neigh;
  Kokkos::View<int*> neigh_types;
  Kokkos::View<int*> neigh_indices;
  Kokkos::View<int*> neigh_ii_indices;
  Kokkos::View<double*> xyz;
  Kokkos::View<double*> r;
  // Node-ordered positions and the cell the native prepared-positions
  // geometry refreshes from; retained across steps that keep the topology.
  Kokkos::View<double*> node_positions;
  Kokkos::View<double*> prepared_cell;
  Kokkos::View<double*> prepared_inverse_cell;
  Kokkos::View<int*> prepared_pbc;
  // Box lengths the retained reference vectors were captured for.
  std::array<double, 3> prepared_box{0.0, 0.0, 0.0};
  Kokkos::View<double*> feature_positions;
  Kokkos::View<int*> legacy_comm_indices;
  Kokkos::View<double*> legacy_comm_packet;

  const std::array<std::string,118> periodic_table =
    { "H", "He",
     "Li", "Be",                                                              "B",  "C",  "N",  "O",  "F", "Ne",
     "Na", "Mg",                                                             "Al", "Si",  "P",  "S", "Cl", "Ar",
     "K",  "Ca", "Sc", "Ti",  "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
     "Rb", "Sr",  "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te",  "I", "Xe",
     "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
                       "Hf", "Ta",  "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
     "Fr", "Ra", "Ac", "Th", "Pa",  "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
                       "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

  virtual void allocate();
  void ensure_legacy_comm_capacity(std::size_t, std::size_t);
  int checked_comm_value_count(std::size_t, const char *);

 private:
  DAT::ttransform_kkacc_1d k_eatom;

};

using PairSymmetrixMACEKokkosDeviceDouble =
    PairSymmetrixMACEKokkos<LMPDeviceType, double>;
using PairSymmetrixMACEKokkosHostDouble =
    PairSymmetrixMACEKokkos<LMPHostType, double>;
using PairSymmetrixMACEKokkosDeviceFloat =
    PairSymmetrixMACEKokkos<LMPDeviceType, float>;
using PairSymmetrixMACEKokkosHostFloat =
    PairSymmetrixMACEKokkos<LMPHostType, float>;

}    // namespace LAMMPS_NS

#endif
#endif
