/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
#define PairSymmetrixMACEPolarKokkosDeviceDouble PairSymmetrixMACEPolarKokkos<LMPDeviceType,double>
#define PairSymmetrixMACEPolarKokkosDeviceFloat PairSymmetrixMACEPolarKokkos<LMPDeviceType,float>

PairStyle(symmetrix/mace/polar/kk,PairSymmetrixMACEPolarKokkosDeviceDouble);
PairStyle(symmetrix/mace/polar/kk/device,PairSymmetrixMACEPolarKokkosDeviceDouble);
PairStyle(symmetrix/mace/polar/float32/kk,PairSymmetrixMACEPolarKokkosDeviceFloat);
PairStyle(symmetrix/mace/polar/float32/kk/device,PairSymmetrixMACEPolarKokkosDeviceFloat);

#undef PairSymmetrixMACEPolarKokkosDeviceDouble
#undef PairSymmetrixMACEPolarKokkosDeviceFloat
// clang-format on
#else

#ifndef LMP_PAIR_SYMMETRIX_MACE_POLAR_KOKKOS_H
#define LMP_PAIR_SYMMETRIX_MACE_POLAR_KOKKOS_H

#include "kokkos_base.h"
#include "neigh_list_kokkos.h"
#include "pair_kokkos.h"

#include "jit_stage_set_native.hpp"
#include "mace_polar_consumer.hpp"
#include "pair_symmetrix_mace_polar_admission.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace LAMMPS_NS {

template<class DeviceType,typename Precision=double>
class PairSymmetrixMACEPolarKokkos : public Pair, public KokkosBase {
 public:
  explicit PairSymmetrixMACEPolarKokkos(class LAMMPS *);
  ~PairSymmetrixMACEPolarKokkos() override;

  int pack_forward_comm(int,int*,double*,int,int*) override;
  int pack_forward_comm_kokkos(int,DAT::tdual_int_1d,DAT::tdual_double_1d&,int,int*) override;
  void unpack_forward_comm(int,int,double*) override;
  void unpack_forward_comm_kokkos(int,int,DAT::tdual_double_1d&) override;
  int pack_reverse_comm(int,int,double*) override;
  int pack_reverse_comm_kokkos(int,int,DAT::tdual_double_1d&) override;
  void unpack_reverse_comm(int,int*,double*) override;
  void unpack_reverse_comm_kokkos(int,DAT::tdual_int_1d,DAT::tdual_double_1d&) override;
  // NVCC requires public access to the enclosing extended-lambda method.
  int halo_packet(int n,int first,const int *list,double *buf,bool pack,bool host);
  void compute(int,int) override;
  void settings(int,char **) override;
  void coeff(int,char **) override;
  double init_one(int,int) override;
  void init_style() override;
  void *extract(const char *,int &) override;

 protected:
  void allocate();

 private:
  using HaloRows=Kokkos::View<Precision***,Kokkos::LayoutRight>;
  HaloRows halo_rows_;
  bool distributed_=false;
  std::shared_ptr<symmetrix::particle_mesh::MeshCollective<Precision>> collective_;
  void exchange_mh1_halo(bool reverse,HaloRows rows);
  using Consumer=symmetrix::mace_polar::MacePolarConsumerT<Precision>;

  symmetrix::stagebundle::NativeStageSet prepare_staged_set(
    const std::string &model_path);
  void load_staged_mh1_set(symmetrix::stagebundle::NativeStageSet &staged);

  symmetrix::lammps::PolarGraphSettings graph_settings_;
  symmetrix::lammps::PolarStagePipelineSettings stage_settings_;
  std::string prediction_head_;
  std::string jit_artifact_;
  std::vector<symmetrix::lammps::PolarJitProductArtifact> jit_product_artifacts_;
  bool jit_execution_reported_=false;
  symmetrix::execution::long_range::LongRangeSolver last_solver_=
    symmetrix::execution::long_range::LongRangeSolver::unresolved;
  std::array<std::int64_t,3> last_mesh_{};
  bool staged_execution_reported_=false;
  std::string jit_target_="host";
  // The head and artifact of the last settings() call and of the one the
  // model was loaded with in coeff().
  std::string settings_key_;
  std::string coeff_settings_key_;
  std::unique_ptr<Consumer> consumer_;
  Kokkos::View<int*,typename DeviceType::memory_space> atomic_numbers_;
  Kokkos::View<int*,typename DeviceType::memory_space> node_indices_;
  Kokkos::View<int*,typename DeviceType::memory_space> atom_to_node_;
  Kokkos::View<int*,typename DeviceType::memory_space> num_neigh_;
  Kokkos::View<int*,typename DeviceType::memory_space> first_neigh_;
  Kokkos::View<int*,typename DeviceType::memory_space> sources_;
  Kokkos::View<int*,typename DeviceType::memory_space> source_types_;
  Kokkos::View<int*,typename DeviceType::memory_space> pbc_;
  Kokkos::View<double*,typename DeviceType::memory_space> positions_;
  Kokkos::View<double*,typename DeviceType::memory_space> cell_;
  Kokkos::View<double*,typename DeviceType::memory_space> reference_xyz_;
  Kokkos::View<Precision*,typename DeviceType::memory_space> forces_;
  Kokkos::View<Precision*,typename DeviceType::memory_space> stress_;
  Kokkos::View<Precision*,typename DeviceType::memory_space> dipole_;
  Kokkos::View<double*,typename DeviceType::memory_space> virial_device_;
  Kokkos::View<int*,typename DeviceType::memory_space> type_atomic_numbers_;
  Kokkos::View<int,typename DeviceType::memory_space> invalid_mapping_;
  int prepared_nodes_=0;
  int prepared_edges_=0;
  bool prepared_graph_valid_=false;
  std::array<double,9> prepared_cell_{};
  std::array<int,3> prepared_pbc_{};
  double transaction_count_=0.0;
  double reverse_count_=0.0;
  double graph_rebuild_count_=0.0;
  double graph_reuse_count_=0.0;
  double fallback_count_=0.0;
  double backbone_fallback_count_=0.0;
  double polar_fallback_count_=0.0;
  double input_d2h_bytes_=0.0;
  double input_h2d_bytes_=0.0;
  double type_metadata_h2d_bytes_=0.0;
  std::size_t type_metadata_h2d_bytes_count_=0;
  bool type_metadata_upload_pending_=false;
  double public_output_d2h_bytes_=0.0;
  double force_output_d2h_bytes_=0.0;
  double output_h2d_bytes_=0.0;
  double topology_input_d2h_bytes_=0.0;
  double metadata_d2h_bytes_=0.0;
  double scalar_output_d2h_bytes_=0.0;
  double virial_output_d2h_bytes_=0.0;
  double geometry_publish_count_=0.0;
  double geometry_update_count_=0.0;
  double geometry_reuse_count_=0.0;
  double geometry_allocation_count_=0.0;
  double geometry_allocation_bytes_=0.0;
  double public_output_allocation_count_=0.0;
  double reciprocal_table_elements_=0.0;
  double active_nodes_=0.0;
  double active_edges_=0.0;
  double staged_active_=0.0;
  double mh1_walk_evaluation_count_=0.0;
  double mh1_walk_stage_launch_count_=0.0;
  double mh1_factored_r0_launches_=0.0;
  double mh1_factored_r0_reverse_launches_=0.0;
};

using PairSymmetrixMACEPolarKokkosDeviceDouble =
    PairSymmetrixMACEPolarKokkos<LMPDeviceType, double>;
using PairSymmetrixMACEPolarKokkosDeviceFloat =
    PairSymmetrixMACEPolarKokkos<LMPDeviceType, float>;

}    // namespace LAMMPS_NS

#endif
#endif
