/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#include "pair_symmetrix_mace_polar_kokkos.h"

#include "atom_kokkos.h"
#include "atom.h"
#include "atom_masks.h"
#include "comm.h"
#include "polar_mesh_mpi.hpp"
#include "device_backend.hpp"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "jit_bundle_lookup.hpp"
#include "jit_stage_bundle.hpp"
#include "kokkos.h"
#include "phase_timer.hpp"
#include "memory.h"
#include "memory_kokkos.h"
#include "model_metadata.hpp"
#include "neighbor.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>

using namespace LAMMPS_NS;

namespace {

const std::array<std::string,118> periodic_table={
  "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
  "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr",
  "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe",
  "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
  "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn",
  "Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr",
  "Rf","Db","Sg","Bh","Hs","Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og"};

bool polar_hybrid_substyle(const LAMMPS *lmp)
{
  return lmp->force->pair_style
      &&utils::strmatch(lmp->force->pair_style,"^hybrid");
}

struct PolarStagePolicyDocument {
  std::string target;
  std::string precision;
  std::string profile;
  long long edge_tile=64;
  int stage_jobs=0;
  std::map<std::string,std::string> variants;
};

PolarStagePolicyDocument read_polar_stage_policy_document(const std::string &path)
{
  std::ifstream stream(path,std::ios::binary);
  if(!stream)
    throw std::invalid_argument("'"+path+"' could not be opened");
  nlohmann::json value;
  try {
    stream>>value;
  } catch(const std::exception &exception) {
    throw std::invalid_argument(
      "'"+path+"' is not valid JSON: "+std::string(exception.what()));
  }
  if(!value.is_object())
    throw std::invalid_argument("'"+path+"' must be a JSON object");
  for(const char *forbidden:{"format","manifest","manifest_path",
                             "bundle","request_sha256","request",
                             "stages","pipeline","sequence_version",
                             "model_sha256","model_file_sha256","abi",
                             "build_base","host_policy","cxx_flags"})
    if(value.contains(forbidden))
      throw std::invalid_argument(
        std::string("'")+path+"' carries the unsupported field '"
        +forbidden+"'; a staged request consumes the native high-level "
        "model resolution and ordered stage keys, never a bundle manifest, "
        "prepare request, or expanded stage list");
  PolarStagePolicyDocument document;
  const auto text=[&value,&path](const char *key) -> std::string {
    const auto found=value.find(key);
    if(found==value.end())return {};
    if(!found->is_string())
      throw std::invalid_argument(
        std::string("'")+path+"' field '"+key+"' must be a string");
    return found->get<std::string>();
  };
  document.target=text("target");
  document.precision=text("precision");
  document.profile=text("profile");
  if(value.contains("edge_tile")) {
    if(!value.at("edge_tile").is_number_integer())
      throw std::invalid_argument(
        "'"+path+"' field 'edge_tile' must be an integer");
    document.edge_tile=value.at("edge_tile").get<long long>();
  }
  if(value.contains("stage_jobs")) {
    if(!value.at("stage_jobs").is_number_integer())
      throw std::invalid_argument(
        "'"+path+"' field 'stage_jobs' must be an integer");
    document.stage_jobs=value.at("stage_jobs").get<int>();
  }
  if(value.contains("variants")) {
    if(!value.at("variants").is_object())
      throw std::invalid_argument(
        "'"+path+"' field 'variants' must be an object");
    for(const auto &item:value.at("variants").items()) {
      if(!item.value().is_string())
        throw std::invalid_argument(
          "'"+path+"' variant '"+item.key()+"' must be a string");
      document.variants[item.key()]=item.value().get<std::string>();
    }
  }
  for(const auto &item:value.items()) {
    const std::string &key=item.key();
    if(key=="target"||key=="precision"||key=="profile"
        ||key=="edge_tile"||key=="stage_jobs"||key=="variants")
      continue;
    throw std::invalid_argument(
      "'"+path+"' carries the unsupported field '"+key
      +"'; admitted fields are target, precision, profile, edge_tile, "
      "stage_jobs, and variants");
  }
  return document;
}

}    // namespace

template<class DeviceType,typename Precision>
PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::
PairSymmetrixMACEPolarKokkos(LAMMPS *lmp) : Pair(lmp)
{
  single_enable=0;
  restartinfo=0;
  one_coeff=1;
  manybody_flag=1;
  no_virial_fdotr_compute=1;
  kokkosable=1;
  reverse_comm_device=1;
  atomKK=static_cast<AtomKokkos *>(atom);
  execution_space=ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read=X_MASK|TYPE_MASK;
  datamask_modify=F_MASK|ENERGY_MASK|VIRIAL_MASK;
}

template<class DeviceType,typename Precision>
PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::
~PairSymmetrixMACEPolarKokkos()
{
  consumer_.reset();
  if(allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

template<class DeviceType,typename Precision>
void PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::allocate()
{
  allocated=1;
  memory->create(setflag,atom->ntypes+1,atom->ntypes+1,"pair:setflag");
  memory->create(cutsq,atom->ntypes+1,atom->ntypes+1,"pair:cutsq");
  for(int i=1;i<=atom->ntypes;++i)
    for(int j=i;j<=atom->ntypes;++j)setflag[i][j]=0;
}

template<class DeviceType,typename Precision>
void PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::settings(
  int narg,char **arg)
{
  distributed_=false;
  bool mode_set=false;
  graph_settings_={};
  stage_settings_={};
  prediction_head_.clear();
  jit_artifact_.clear();
  jit_target_="host";
  if(const char *flag=std::getenv("SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS")) {
    const std::string text(flag);
    std::string policy;
    if(text.empty())
      stage_settings_.stage_compile_policy="none";
    else if(symmetrix::jitbundle::compile_policy_from_literal(text,policy))
      stage_settings_.stage_compile_policy=policy;
    else
      error->all(
        FLERR,
        "SYMMETRIX_LAMMPS_STAGE_COMPILE_ON_MISS='{}' is not a compile "
        "policy; use prepare-on-miss, package-only, none, or the yes/no "
        "spelling (a misspelled state must not silently compile)",text);
  }
  if(const char *roots=std::getenv("SYMMETRIX_LAMMPS_STAGE_PACKAGE_ROOTS")) {
    const std::string text(roots);
    std::size_t start=0;
    while(start<=text.size()) {
      const std::size_t separator=text.find(':',start);
      const std::string entry=text.substr(
        start,separator==std::string::npos?std::string::npos:separator-start);
      if(!entry.empty())
        stage_settings_.stage_package_roots.push_back(entry);
      if(separator==std::string::npos)break;
      start=separator+1;
    }
  }
  for(const auto &root:symmetrix::jitbundle::package_roots_from_environment())
    stage_settings_.stage_package_roots.push_back(root.string());
  symmetrix::lammps::PolarJitArtifactSelection artifact_selection;
  for(int i=0;i<narg;++i) {
    const std::string token(arg[i]);
    if(token=="mpi_message_passing"||token=="no_domain_decomposition") {
      if(mode_set)error->all(FLERR,"Specify only one Polar domain decomposition mode");
      mode_set=true;
      distributed_=token=="mpi_message_passing";
      continue;
    }
    const auto scalar=[&](double& value,const char *name) {
      if(i+1>=narg)error->all(FLERR,"pair_style symmetrix/mace/polar/kk {} requires a value",name);
      try {value=symmetrix::lammps::parse_finite_polar_setting(arg[++i],name);}
      catch(const std::exception&) {
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk {} must be numeric",name);
      }
    };
    if(token=="total_charge")scalar(graph_settings_.total_charge,"total_charge");
    else if(token=="total_spin")scalar(graph_settings_.total_spin,"total_spin");
    else if(token=="fermi_level")scalar(graph_settings_.fermi_level,"fermi_level");
    else if(token=="electric_field") {
      if(i+3>=narg)error->all(FLERR,"pair_style symmetrix/mace/polar/kk electric_field requires three values");
      try {
        for(int component=0;component<3;++component)
          graph_settings_.electric_field[component]=
            symmetrix::lammps::parse_finite_polar_setting(
              arg[++i],"electric_field");
      } catch(const std::exception&) {
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk electric_field must be numeric");
      }
    } else if(token=="polar_pme_mesh") {
      if(i+3>=narg||graph_settings_.mesh_set)
        error->all(FLERR,"polar_pme_mesh requires three integers and may appear only once");
      for(auto &extent:graph_settings_.pme_mesh)
        extent=utils::inumeric(FLERR,arg[++i],false,lmp);
      graph_settings_.mesh_set=true;
    } else if(token=="polar_pme_order") {
      if(i+1>=narg||graph_settings_.order_set)
        error->all(FLERR,"polar_pme_order requires one integer and may appear only once");
      graph_settings_.pme_order=utils::inumeric(FLERR,arg[++i],false,lmp);
      graph_settings_.order_set=true;
    } else if(token=="use_tiled_execution") {
      if(i+1>=narg)error->all(FLERR,"use_tiled_execution requires yes or no");
      stage_settings_.use_tiled_execution=utils::logical(FLERR,arg[++i],false,lmp);
      stage_settings_.use_tiled_execution_set=true;
    } else if(token=="tile_mode") {
      if(i+1>=narg)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk tile_mode requires untiled, tiled, or tile-v4");
      stage_settings_.tile_mode=arg[++i];
      stage_settings_.tile_mode_set=true;
    } else if(token=="tile_atoms") {
      if(i+1>=narg)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk tile_atoms requires a positive integer");
      stage_settings_.tile_atoms=utils::bnumeric(FLERR,arg[++i],false,lmp);
      stage_settings_.tile_atoms_set=true;
    } else if(token=="memory_budget_bytes") {
      if(i+1>=narg)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk memory_budget_bytes requires a positive integer");
      const auto parsed=utils::bnumeric(FLERR,arg[++i],false,lmp);
      if(parsed<=0)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk memory_budget_bytes must be a positive integer");
      stage_settings_.memory_budget_bytes=static_cast<std::size_t>(parsed);
      stage_settings_.memory_budget_bytes_set=true;
    } else if(token=="polar_tile_rows") {
      if(i+1>=narg)error->all(FLERR,"polar_tile_rows requires one integer");
      stage_settings_.tile_rows=utils::inumeric(FLERR,arg[++i],false,lmp);
    } else if(token=="polar_dipole") {
      if(i+1>=narg)error->all(FLERR,"polar_dipole requires yes or no");
      graph_settings_.report_dipole=utils::logical(FLERR,arg[++i],false,lmp);
    } else if(token=="polar_electrostatics") {
      if(i+1>=narg)error->all(FLERR,"pair_style symmetrix/mace/polar/kk polar_electrostatics requires a value");
      graph_settings_.electrostatics=arg[++i];
    } else if(token=="head") {
      if(i+1>=narg)error->all(FLERR,"pair_style symmetrix/mace/polar/kk head requires a value");
      prediction_head_=arg[++i];
    } else if(token=="jit_host_artifact"||token=="jit_device_artifact") {
      if(i+1>=narg)error->all(FLERR,"pair_style symmetrix/mace/polar/kk {} requires a value",token);
      try {
        symmetrix::lammps::select_polar_jit_artifact(
          artifact_selection,token,arg[++i]);
      } catch(const std::exception& exception) {
        error->all(FLERR,"{}",exception.what());
      }
      jit_target_=artifact_selection.target;
      jit_artifact_=artifact_selection.path;
    } else if(token=="jit_product_artifact") {
      if(i+3>=narg)error->all(FLERR,"pair_style symmetrix/mace/polar/kk jit_product_artifact requires a layer, a path and a blocks-per-compute-unit count");
      try {
        symmetrix::lammps::select_polar_jit_product_artifact(
          artifact_selection,arg[i+1],arg[i+2],arg[i+3]);
      } catch(const std::exception& exception) {
        error->all(FLERR,"{}",exception.what());
      }
      i+=3;
    } else if(token=="execution_stage_pipeline") {
      if(i+1>=narg)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk execution_stage_pipeline requires staged or whole-module");
      stage_settings_.execution_stage_pipeline=arg[++i];
      stage_settings_.execution_stage_pipeline_set=true;
      if(stage_settings_.execution_stage_pipeline!="staged"
          &&stage_settings_.execution_stage_pipeline!="whole-module")
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk execution_stage_pipeline requires staged or whole-module");
    } else if(token=="stage_compile_on_miss") {
      if(i+1>=narg)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk stage_compile_on_miss requires yes, no, or package-only");
      const std::string value(arg[++i]);
      std::string policy;
      if(!symmetrix::jitbundle::compile_policy_from_literal(value,policy))
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk stage_compile_on_miss requires yes, no, or package-only");
      stage_settings_.stage_compile_policy=policy;
      stage_settings_.stage_compile_on_miss_set=true;
    } else if(token=="stage_prepare_request") {
      if(i+1>=narg)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk stage_prepare_request requires a path");
      stage_settings_.stage_prepare_request=arg[++i];
      stage_settings_.stage_prepare_request_set=true;
    } else if(token=="stage_package_root") {
      if(i+1>=narg)
        error->all(FLERR,"pair_style symmetrix/mace/polar/kk stage_package_root requires a directory");
      stage_settings_.stage_package_roots.emplace_back(arg[++i]);
      stage_settings_.stage_package_roots_set=true;
    } else {
      error->all(FLERR,"Invalid pair_style symmetrix/mace/polar/kk setting: {}",token);
    }
  }
  try {
    symmetrix::lammps::PolarAdmissionRequest admission{
      comm->nprocs,atom->nlocal,static_cast<std::int64_t>(atom->natoms)};
    admission.domain_decomposition_requested=distributed_;
    admission.hybrid_substyle=polar_hybrid_substyle(lmp);
    admission.atom_count_fits_native_index=
      symmetrix::lammps::polar_atom_count_fits_native_index(
        static_cast<std::int64_t>(atom->natoms));
    symmetrix::lammps::admit_polar_pair_style(admission);
  } catch(const std::exception& exception) {
    error->all(FLERR,"{}",exception.what());
  }
  try {
    symmetrix::lammps::validate_polar_graph_settings(graph_settings_);
    if(stage_settings_.tile_mode_set&&stage_settings_.tile_mode=="tiled"
        &&stage_settings_.use_tiled_execution_set&&!stage_settings_.use_tiled_execution)
      throw std::invalid_argument(
        "Polar tile_mode tiled conflicts with use_tiled_execution no");
    const bool node_grid_tiled=
      stage_settings_.use_tiled_execution||stage_settings_.tile_mode=="tiled";
    if(distributed_&&node_grid_tiled)
      throw std::invalid_argument("Tiled Polar (tile_mode tiled / use_tiled_execution yes) requires single-rank execution");
    if(distributed_&&graph_settings_.electrostatics!="pme")
      throw std::invalid_argument("Polar mpi_message_passing requires polar_electrostatics pme");
    if(distributed_&&!jit_artifact_.empty())
      throw std::invalid_argument("Polar mpi_message_passing does not support whole-module JIT artifacts");
    symmetrix::lammps::validate_polar_jit_artifact_selection(artifact_selection);
    symmetrix::lammps::validate_polar_stage_pipeline_settings(
      stage_settings_,artifact_selection);
  }
  catch(const std::exception& exception) {error->all(FLERR,"{}",exception.what());}
  // coeff() loads the model with the head, execution pipeline, and artifacts;
  // the graph settings are read at every compute. LAMMPS passes a re-issued
  // pair_style line with the same style to settings() of this instance and
  // keeps the loaded model, so init_style() compares the two.
  settings_key_=prediction_head_+'\n'+jit_target_+'\n'+jit_artifact_
    +'\n'+stage_settings_.execution_stage_pipeline
    +'\n'+std::to_string(stage_settings_.use_tiled_execution)
    +'\n'+stage_settings_.tile_mode
    +'\n'+std::to_string(stage_settings_.tile_atoms)
    +'\n'+std::to_string(stage_settings_.memory_budget_bytes)
    +'\n'+std::to_string(stage_settings_.tile_rows)
    +'\n'+stage_settings_.stage_compile_policy
    +'\n'+stage_settings_.stage_prepare_request;
  for(const std::string &root:stage_settings_.stage_package_roots)
    settings_key_+='\n'+root;
  jit_product_artifacts_=artifact_selection.products;
  for(const auto& product:jit_product_artifacts_)
    settings_key_+='\n'+std::to_string(product.layer)+'\n'+product.path
      +'\n'+std::to_string(product.blocks_per_compute_unit);
}

template<class DeviceType,typename Precision>
void PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::coeff(
  int narg,char **arg)
{
  symmetrix::lammps::PolarAdmissionRequest preflight{
    comm->nprocs,atom->nlocal,static_cast<std::int64_t>(atom->natoms)};
  preflight.domain_decomposition_requested=distributed_;
  preflight.hybrid_substyle=polar_hybrid_substyle(lmp);
  preflight.atom_count_fits_native_index=
    symmetrix::lammps::polar_atom_count_fits_native_index(
      static_cast<std::int64_t>(atom->natoms));
  try {symmetrix::lammps::admit_polar_pair_style(preflight);}
  catch(const std::exception& exception) {error->all(FLERR,"{}",exception.what());}
  if(narg!=atom->ntypes+3)error->all(FLERR,"Incorrect args for pair coefficients");
  auto atomic_numbers=std::vector<int>(atom->ntypes);
  for(int type=0;type<atom->ntypes;++type) {
    const auto found=std::find(periodic_table.begin(),periodic_table.end(),arg[type+3]);
    if(found==periodic_table.end())error->all(FLERR,"Unknown element {}",arg[type+3]);
    atomic_numbers[type]=static_cast<int>(found-periodic_table.begin())+1;
  }
  const bool model_is_polar=symmetrix_model_type(arg[2])=="MACE_Polar";
  symmetrix::lammps::PolarAdmissionRequest admission{
    comm->nprocs,atom->nlocal,static_cast<std::int64_t>(atom->natoms)};
  admission.domain_decomposition_requested=distributed_;
  admission.hybrid_substyle=polar_hybrid_substyle(lmp);
  admission.atom_count_fits_native_index=
    symmetrix::lammps::polar_atom_count_fits_native_index(
      static_cast<std::int64_t>(atom->natoms));
  admission.model_is_polar=model_is_polar;
  admission.atom_count_fits_native_index=
    symmetrix::lammps::polar_atom_count_fits_native_index(
      static_cast<std::int64_t>(atom->natoms));
  try {symmetrix::lammps::admit_polar_pair_style(admission);}
  catch(const std::exception& exception) {error->all(FLERR,"{}",exception.what());}
  if(!allocated)allocate();
  try {
    consumer_=std::make_unique<Consumer>(arg[2],prediction_head_);
    jit_execution_reported_=false;
    staged_execution_reported_=false;
    staged_active_=0.0;
    mh1_walk_evaluation_count_=0.0;
    mh1_walk_stage_launch_count_=0.0;
    mh1_factored_r0_launches_=0.0;
    mh1_factored_r0_reverse_launches_=0.0;
    if(stage_settings_.execution_stage_pipeline=="staged") {
      if(!std::is_same_v<DeviceType,Kokkos::DefaultExecutionSpace>)
        throw std::invalid_argument(
          "pair_style symmetrix/mace/polar/kk execution_stage_pipeline staged "
          "requires the Kokkos device matching the Symmetrix execution space");
      symmetrix::lammps::admit_polar_staged_layer_count(
        consumer_->interaction_count());
      consumer_->set_streamed_edges("direct_streamed");
      auto staged=prepare_staged_set(std::string(arg[2]));
      load_staged_mh1_set(staged);
      consumer_->set_mh1_pipeline_walk("native");
      if(stage_settings_.tile_mode=="tile-v4") {
        consumer_->set_mh1_tile_v4_options(
          true,stage_settings_.tile_atoms,stage_settings_.memory_budget_bytes);
      } else if(stage_settings_.use_tiled_execution
                ||stage_settings_.tile_mode=="tiled") {
        consumer_->configure_mh1_walk_tiling(stage_settings_.tile_rows);
      }
      if(!consumer_->mh1_staged_walk_active())
        throw std::invalid_argument(
          "MACE Polar staged MH1 walk did not activate after loading the stage "
          "set; refusing to fall back to whole-module execution");
      staged_active_=1.0;
    } else {
      consumer_->set_mh1_pipeline_walk("whole-module");
      if(jit_artifact_.empty()) {
        consumer_->set_streamed_edges("direct_streamed");
      } else {
        // jit_device_artifact names the accelerator backend of this build.
        const std::string target=jit_target_=="device"
          ?consumer_->artifact_backend():jit_target_;
        if(jit_target_=="device"&&target=="host")
          throw std::invalid_argument(
            "jit_device_artifact requires a CUDA or HIP build; a CPU build "
            "takes jit_host_artifact");
        if(!consumer_->load_artifact(jit_artifact_,target))
          throw std::invalid_argument("MACE Polar JIT artifact was not admitted");
        consumer_->set_streamed_edges("direct");
        // The generated backbone holds no product contraction: every layer runs
        // its own M0 or M1 module, and an incomplete set never falls back to the
        // portable product.
        for(const auto& product:jit_product_artifacts_)
          if(!consumer_->load_published_product_artifact(
              product.layer,product.path,product.blocks_per_compute_unit))
            throw std::invalid_argument(
              "MACE Polar JIT product artifact was not admitted: "+product.path);
        if(!consumer_->product_artifacts_ready())
          throw std::invalid_argument(
            "a MACE Polar JIT artifact requires one jit_product_artifact per "
            "interaction layer; direct execution does not fall back to another "
            "algorithm");
      }
    }
  } catch(const std::exception& exception) {
    error->all(FLERR,"Failed to load MACE Polar model: {}",exception.what());
  }
  type_atomic_numbers_host_=atomic_numbers;
  type_atomic_numbers_=decltype(type_atomic_numbers_)(
    "polar LAMMPS atomic numbers",atom->ntypes);
  const Kokkos::View<const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>
    host(atomic_numbers.data(),atomic_numbers.size());
  Kokkos::deep_copy(type_atomic_numbers_,host);
  type_metadata_h2d_bytes_count_=atomic_numbers.size()*sizeof(int);
  type_metadata_h2d_bytes_=static_cast<double>(type_metadata_h2d_bytes_count_);
  type_metadata_upload_pending_=true;
  for(int i=1;i<=atom->ntypes;++i)
    for(int j=i;j<=atom->ntypes;++j)setflag[i][j]=1;
  if(distributed_) {
#ifndef MPI_STUBS
    try {
      auto transport=std::make_shared<PolarMeshMPI<Precision>>(world,
        lmp->kokkos && lmp->kokkos->gpu_aware_flag);
      if(comm->me==0)utils::logmesg(lmp,"MACE Polar PME transport {} ({})\n",
        transport->transport_name(),transport->transport_reason());
      collective_=std::move(transport);
    } catch(const std::exception& exception) {
      error->one(FLERR,"Polar MPI transport initialization failed: {}",exception.what());
    }
    comm_forward=comm_reverse=0;
    halo_plan_.invalidate();
#else
    error->all(FLERR,"Polar mpi_message_passing requires an MPI build");
#endif
  }
  coeff_settings_key_=settings_key_;
}

template<class DeviceType,typename Precision>
double PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::init_one(int,int)
{
  return consumer_?consumer_->cutoff():0.0;
}

template<class DeviceType,typename Precision>
void PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::init_style()
{
  // The models take positions in Angstrom and return energies in eV; the unit
  // style is final once the box exists.
  if(strcmp(update->unit_style,"metal")!=0)
    error->all(FLERR,"symmetrix/mace/polar/kk requires 'units metal'");
  symmetrix::lammps::PolarAdmissionRequest admission{
    comm->nprocs,atom->nlocal,static_cast<std::int64_t>(atom->natoms)};
  admission.domain_decomposition_requested=distributed_;
  admission.hybrid_substyle=polar_hybrid_substyle(lmp);
  try {symmetrix::lammps::admit_polar_pair_style(admission);}
  catch(const std::exception& exception) {error->all(FLERR,"{}",exception.what());}
  if(!consumer_)error->all(FLERR,"Pair coefficients are not set for symmetrix/mace/polar/kk");
  if(coeff_settings_key_!=settings_key_)
    error->all(FLERR,"pair_style symmetrix/mace/polar/kk options changed after pair_coeff; issue pair_coeff again");
  if(distributed_&&!force->newton_pair)
    error->all(FLERR,"Polar mpi_message_passing requires newton pair on");
  if(distributed_&&stage_settings_.tile_mode=="tile-v4") {
    const int depth=consumer_->interaction_count();
    const double required_comm_cutoff=
      static_cast<double>(depth)*consumer_->cutoff()+neighbor->skin;
    if(comm->get_comm_cutoff()<required_comm_cutoff) {
      std::string cutoff_val=fmt::format("{:.17g}",required_comm_cutoff);
      char *args[2];
      args[0]=const_cast<char *>("cutoff");
      args[1]=const_cast<char *>(cutoff_val.c_str());
      comm->modify_params(2,args);
      comm->cutghostuser=std::max(comm->cutghostuser,required_comm_cutoff);
    }
    if(comm->me==0)
      utils::logmesg(
        lmp,
        "MACE Polar tile-v4 MPI ghost cutoff set to {:.6g} (depth={} * r_cut={:.6g} + skin={:.6g})\n",
        comm->get_comm_cutoff(),depth,consumer_->cutoff(),neighbor->skin);
  }
  if(atom->map_style==Atom::MAP_NONE) {
    atom->map_user=Atom::MAP_YES;
    atom->map_style=Atom::MAP_YES;
    atom->map_init();
    atom->map_set();
  }
  auto request=neighbor->add_request(this,NeighConst::REQ_FULL);
  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType>
    &&!std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
}

template<class DeviceType,typename Precision>
void PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::compute(
  int eflag,int vflag)
{
  ev_init(eflag,vflag,0);
  try {
    symmetrix::lammps::PolarAdmissionRequest admission{
      comm->nprocs,atom->nlocal,static_cast<std::int64_t>(atom->natoms)};
    admission.per_atom_energy_requested=eflag_atom;
    admission.per_atom_virial_requested=vflag_atom;
    admission.domain_decomposition_requested=distributed_;
    admission.hybrid_substyle=polar_hybrid_substyle(lmp);
    admission.atom_count_fits_native_index=
      symmetrix::lammps::polar_atom_count_fits_native_index(
        static_cast<std::int64_t>(atom->natoms));
    symmetrix::lammps::admit_polar_pair_style(admission);
  } catch(const std::exception& exception) {error->all(FLERR,"{}",exception.what());}
  if(!consumer_)error->all(FLERR,"Pair coefficients are not set for symmetrix/mace/polar/kk");

  if(stage_settings_.tile_mode=="tile-v4") {
    const int owned_nodes=atom->nlocal;
    const bool distributed=distributed_;
    if(distributed) {
      int min_owned=0;
      MPI_Allreduce(&owned_nodes,&min_owned,1,MPI_INT,MPI_MIN,world);
      if(min_owned<=0)
        error->all(FLERR,"Polar mpi_message_passing requires at least one owned atom per rank");
      if(atom->nghost>std::numeric_limits<int>::max()-owned_nodes)
        error->one(FLERR,"Polar halo exceeds local index capacity");
      const double min_required=
        static_cast<double>(consumer_->interaction_count())*consumer_->cutoff()
        +neighbor->skin;
      if(comm->get_comm_cutoff()<min_required-1.0e-12)
        error->all(
          FLERR,
          "MACE Polar tile-v4 MPI requires comm cutoff >= {} (T * r_cut + skin), got {}",
          min_required,comm->get_comm_cutoff());
    }
    const int total_nodes=distributed?(owned_nodes+atom->nghost):owned_nodes;
    if(total_nodes<0||static_cast<std::size_t>(total_nodes)
        >static_cast<std::size_t>(std::numeric_limits<int>::max()/3))
      error->all(FLERR,"MACE Polar atom count exceeds native index capacity");

    const std::array<double,9> host_cell{
      domain->xprd,0.0,0.0,domain->xy,domain->yprd,0.0,
      domain->xz,domain->yz,domain->zprd};
    const std::array<int,3> host_pbc{
      domain->xperiodic,domain->yperiodic,domain->zperiodic};
    const auto solver=symmetrix::execution::long_range::
      parse_long_range_solver_request(graph_settings_.electrostatics);
    try {consumer_->preflight_solver(solver,host_pbc);}
    catch(const std::exception& exception) {
      error->all(FLERR,"MACE Polar solver request rejected: {}",exception.what());
    }

    atomKK->sync(Host,X_MASK|TYPE_MASK);
    const auto h_x=atomKK->k_x.view_host();
    const auto h_type=atomKK->k_type.view_host();
    tile_v4_positions_host_.resize(std::size_t{3}*static_cast<std::size_t>(total_nodes));
    tile_v4_atomic_numbers_host_.resize(static_cast<std::size_t>(total_nodes));
    for(int i=0;i<total_nodes;++i) {
      tile_v4_positions_host_[std::size_t{3}*static_cast<std::size_t>(i)]=h_x(i,0);
      tile_v4_positions_host_[std::size_t{3}*static_cast<std::size_t>(i)+1]=h_x(i,1);
      tile_v4_positions_host_[std::size_t{3}*static_cast<std::size_t>(i)+2]=h_x(i,2);
      const int lmp_type=h_type(i)-1;
      if(lmp_type<0||static_cast<std::size_t>(lmp_type)>=type_atomic_numbers_host_.size())
        error->one(FLERR,"MACE Polar tile-v4 encountered an unmapped LAMMPS atom type");
      tile_v4_atomic_numbers_host_[static_cast<std::size_t>(i)]=
        type_atomic_numbers_host_[static_cast<std::size_t>(lmp_type)];
    }

    const bool need_forces=true;
    const bool need_stress=vflag_global;
    symmetrix::mace_polar::ConsumerResult result;
    try {
      if(distributed) {
        if(!collective_)throw std::logic_error("Missing Polar PME collective");
        consumer_->set_tile_v4_partition(
          owned_nodes,static_cast<int>(atom->natoms),collective_);
      }
      result=consumer_->evaluate_tile_v4_host(
        tile_v4_atomic_numbers_host_,tile_v4_positions_host_,host_cell,host_pbc,
        distributed?owned_nodes:-1,
        graph_settings_.total_charge,graph_settings_.total_spin,
        graph_settings_.fermi_level,graph_settings_.electric_field,
        solver,need_forces,need_stress,graph_settings_.report_dipole,
        graph_settings_.pme_mesh,graph_settings_.pme_order,
        stage_settings_.tile_atoms,stage_settings_.memory_budget_bytes);
    } catch(const std::exception& exception) {
      if(distributed)error->one(FLERR,"MACE Polar tile-v4 evaluation failed: {}",exception.what());
      error->all(FLERR,"MACE Polar tile-v4 evaluation failed: {}",exception.what());
    }

    const auto &evaluation=result.diagnostics.evaluation;
    if(!prepared_graph_valid_||evaluation.resolved_solver!=last_solver_
        ||evaluation.particle_mesh_shape!=last_mesh_) {
      last_solver_=evaluation.resolved_solver;
      last_mesh_=evaluation.particle_mesh_shape;
      if(comm->me==0)utils::logmesg(lmp,"MACE Polar solver {} ({}) mesh {} {} {} order {}\n",
        symmetrix::execution::long_range::to_string(last_solver_),
        evaluation.solver_reason,last_mesh_[0],last_mesh_[1],last_mesh_[2],
        evaluation.particle_mesh_volume?graph_settings_.pme_order:0);
    }
    if(graph_settings_.report_dipole&&result.dipole.size()==3) {
      if(dipole_.extent(0)!=3)Kokkos::realloc(dipole_,3);
      std::array<Precision,3> dip_p{
        static_cast<Precision>(result.dipole[0]),
        static_cast<Precision>(result.dipole[1]),
        static_cast<Precision>(result.dipole[2])};
      Kokkos::deep_copy(dipole_,Kokkos::View<const Precision*,Kokkos::HostSpace,
        Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dip_p.data(),3));
      if(distributed)collective_->sum_device(Kokkos::DefaultExecutionSpace{},dipole_.data(),3);
      if(comm->me==0) {
        const auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),dipole_);
        utils::logmesg(lmp,"MACE Polar dipole {:.17g} {:.17g} {:.17g}\n",
          host(0),host(1),host(2));
      }
    }
    if(eflag_global)eng_vdwl+=result.energy;
    if(total_nodes>0&&result.forces.size()==std::size_t{3}*static_cast<std::size_t>(total_nodes)) {
      atomKK->sync(execution_space,F_MASK);
      const std::size_t nf=result.forces.size();
      if(tile_v4_forces_dev_.extent(0)<nf)
        Kokkos::realloc(Kokkos::WithoutInitializing,tile_v4_forces_dev_,nf);
      auto f_sub=Kokkos::subview(tile_v4_forces_dev_,Kokkos::make_pair(std::size_t(0),nf));
      Kokkos::deep_copy(f_sub,Kokkos::View<const double*,Kokkos::HostSpace,
        Kokkos::MemoryTraits<Kokkos::Unmanaged>>(result.forces.data(),nf));
      const auto f=atomKK->k_f.template view<DeviceType>();
      Kokkos::parallel_for("MACE Polar tile-v4 force writeback",
        Kokkos::RangePolicy<DeviceType>(0,total_nodes),
        KOKKOS_LAMBDA(const int i) {
          const std::size_t i3=std::size_t{3}*static_cast<std::size_t>(i);
          f(i,0)+=f_sub(i3);
          f(i,1)+=f_sub(i3+1);
          f(i,2)+=f_sub(i3+2);
        });
      atomKK->modified(execution_space,F_MASK);
    }
    if(vflag_global&&result.stress.size()==6) {
      const double volume=domain->xprd*domain->yprd*domain->zprd;
      const bool periodic=host_pbc[0]||host_pbc[1]||host_pbc[2];
      const std::array<double,6> stress_arr{
        result.stress[0],result.stress[1],result.stress[2],
        result.stress[3],result.stress[4],result.stress[5]};
      const auto mapped=symmetrix::lammps::polar_stress_to_lammps_virial(
        stress_arr,volume,periodic);
      for(int component=0;component<6;++component)virial[component]+=mapped[component];
    }
    prepared_graph_valid_=true;
    prepared_nodes_=total_nodes;
    prepared_cell_=host_cell;
    prepared_pbc_=host_pbc;
    transaction_count_=static_cast<double>(result.diagnostics.transaction_count);
    reverse_count_=static_cast<double>(result.diagnostics.reverse_count);
    active_nodes_=static_cast<double>(result.diagnostics.active_nodes);
    staged_active_=1.0;
    mh1_walk_evaluation_count_=static_cast<double>(
      consumer_->mh1_walk_evaluation_count());
    mh1_walk_stage_launch_count_=static_cast<double>(
      consumer_->mh1_walk_stage_launch_count());
    return;
  }

  auto *k_list=static_cast<NeighListKokkos<DeviceType> *>(list);
  if(!k_list||list->inum!=atom->nlocal)
    error->all(FLERR,"MACE Polar requires one full neighbor-list entry per owned atom");
  const int owned_nodes=atom->nlocal;
  const bool distributed=distributed_;
  if(distributed) {
    int min_owned=0;
    MPI_Allreduce(&owned_nodes,&min_owned,1,MPI_INT,MPI_MIN,world);
    if(min_owned<=0)
      error->all(FLERR,"Polar mpi_message_passing requires at least one owned atom per rank");
    if(atom->nghost>std::numeric_limits<int>::max()-owned_nodes)
      error->one(FLERR,"Polar halo exceeds local index capacity");
  }
  int nodes=owned_nodes;
  if(distributed) {
    const bool first_graph=!halo_plan_.source_index().data();
    try {
      if(!collective_)throw std::logic_error("Missing MH-1 halo transport");
      nodes=halo_plan_.prepare(comm,world,*collective_,owned_nodes,atom->nghost,
                               neighbor->ago==0);
    } catch(const std::exception& exception) {
      error->one(FLERR,"Polar MH-1 halo preparation failed: {}",exception.what());
    }
    if(first_graph&&comm->me==0)
      utils::logmesg(lmp,"MH-1 graph receivers {} features {} ghosts {}\n",
                     owned_nodes,nodes,atom->nghost);
  }
  const auto source_index=halo_plan_.source_index();
  const auto representative=halo_plan_.representative();
  if(nodes<0||static_cast<std::size_t>(nodes)
      >static_cast<std::size_t>(std::numeric_limits<int>::max()/3))
    error->all(FLERR,"MACE Polar atom count exceeds native index capacity");
  const auto force_values=std::size_t{3}*static_cast<std::size_t>(nodes);
  const std::array<double,9> host_cell{
    domain->xprd,0.0,0.0,domain->xy,domain->yprd,0.0,
    domain->xz,domain->yz,domain->zprd};
  const std::array<int,3> host_pbc{
    domain->xperiodic,domain->yperiodic,domain->zperiodic};
  const auto solver=symmetrix::execution::long_range::
    parse_long_range_solver_request(graph_settings_.electrostatics);
  // Reject an inadmissible boundary condition before scanning the neighbor
  // list or replacing any device allocation owned by this pair style.
  try {consumer_->preflight_solver(solver,host_pbc);}
  catch(const std::exception& exception) {
    error->all(FLERR,"MACE Polar solver request rejected: {}",exception.what());
  }
  const bool cell_changed=!prepared_graph_valid_
    ||host_cell!=prepared_cell_||host_pbc!=prepared_pbc_;
  const bool rebuild_topology=neighbor->ago==0||!prepared_graph_valid_
    ||nodes!=prepared_nodes_||cell_changed;

  if(atomic_numbers_.extent(0)!=static_cast<std::size_t>(nodes))
    Kokkos::realloc(atomic_numbers_,nodes);
  if(node_indices_.extent(0)!=static_cast<std::size_t>(nodes))
    Kokkos::realloc(node_indices_,nodes);
  if(!distributed&&atom_to_node_.extent(0)!=static_cast<std::size_t>(nodes))
    Kokkos::realloc(atom_to_node_,nodes);
  if(num_neigh_.extent(0)!=static_cast<std::size_t>(nodes))
    Kokkos::realloc(num_neigh_,nodes);
  if(first_neigh_.extent(0)!=static_cast<std::size_t>(nodes))
    Kokkos::realloc(first_neigh_,nodes);
  if(positions_.extent(0)!=force_values)
    Kokkos::realloc(positions_,force_values);
  if(forces_.extent(0)!=force_values)
    Kokkos::realloc(forces_,force_values);
  if(cell_.extent(0)!=9)Kokkos::realloc(cell_,9);
  if(pbc_.extent(0)!=3)Kokkos::realloc(pbc_,3);
  if(stress_.extent(0)!=6)Kokkos::realloc(stress_,6);
  if(dipole_.extent(0)!=3)Kokkos::realloc(dipole_,3);
  if(virial_device_.extent(0)!=6)Kokkos::realloc(virial_device_,6);
  symmetrix::lammps::ensure_polar_scalar_view_allocated(
    invalid_mapping_,"MACE Polar invalid mapping");

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK|TAG_MASK);
  const auto x=atomKK->k_x.template view<DeviceType>();
  const auto type=atomKK->k_type.template view<DeviceType>();
  const auto tag=atomKK->k_tag.template view<DeviceType>();
  const auto f=atomKK->k_f.template view<DeviceType>();
  const auto d_numneigh=k_list->d_numneigh;
  const auto d_neighbors=k_list->d_neighbors;
  const auto mapping=type_atomic_numbers_;
  const auto d_ilist=k_list->d_ilist;
  const auto atomic_numbers=atomic_numbers_;
  const auto node_indices=node_indices_;
  const auto atom_to_node=atom_to_node_;
  const auto positions=positions_;
  if(!distributed)Kokkos::deep_copy(atom_to_node,-1);
  Kokkos::parallel_for("MACE Polar LAMMPS compact inputs",nodes,
    KOKKOS_LAMBDA(const int node) {
      const int atom_index=distributed?representative(node):d_ilist(node);
      node_indices(node)=atom_index;
      if(!distributed)atom_to_node(atom_index)=node;
      for(int component=0;component<3;++component)
        positions(std::size_t{3}*static_cast<std::size_t>(node)
          +static_cast<std::size_t>(component))=x(atom_index,component);
      atomic_numbers(node)=mapping(type(atom_index)-1);
    });
  Kokkos::deep_copy(cell_,Kokkos::View<const double*,Kokkos::HostSpace,
    Kokkos::MemoryTraits<Kokkos::Unmanaged>>(host_cell.data(),9));
  Kokkos::deep_copy(pbc_,Kokkos::View<const int*,Kokkos::HostSpace,
    Kokkos::MemoryTraits<Kokkos::Unmanaged>>(host_pbc.data(),3));

  if(rebuild_topology) {
    atomKK->k_map_array.template sync<DeviceType>();
    const auto map_style=atom->map_style;
    const auto k_map_array=atomKK->k_map_array;
    const auto k_map_hash=atomKK->k_map_hash;
    const auto degrees=num_neigh_;
    const auto invalid=invalid_mapping_;
    Kokkos::deep_copy(invalid_mapping_,0);
    Kokkos::parallel_for("MACE Polar LAMMPS receiver degrees",nodes,
      KOKKOS_LAMBDA(const int node) {
        if(node>=owned_nodes) {degrees(node)=0;return;}
        const int receiver=distributed?node:d_ilist(node);
        const int degree=d_numneigh(receiver);
        if(degree<0) {
          Kokkos::atomic_exchange(&invalid(),1);
          degrees(node)=0;
        } else degrees(node)=degree;
      });
    std::int64_t edge_count=0;
    Kokkos::parallel_reduce("MACE Polar LAMMPS edge count",nodes,
      KOKKOS_LAMBDA(const int node,std::int64_t& total) {
        total+=static_cast<std::int64_t>(degrees(node));
      },edge_count);
    if(edge_count<0||edge_count>std::numeric_limits<int>::max()
        ||static_cast<std::uint64_t>(edge_count)
          >std::numeric_limits<std::size_t>::max()/3)
      error->all(FLERR,"MACE Polar neighbor graph exceeds native index capacity");
    const int edges=static_cast<int>(edge_count);
    if(sources_.extent(0)!=static_cast<std::size_t>(edges))
      Kokkos::realloc(sources_,edges);
    if(source_types_.extent(0)!=static_cast<std::size_t>(edges))
      Kokkos::realloc(source_types_,edges);
    if(reference_xyz_.extent(0)!=std::size_t{3}*static_cast<std::size_t>(edges))
      Kokkos::realloc(reference_xyz_,std::size_t{3}*static_cast<std::size_t>(edges));
    const auto offsets=first_neigh_;
    Kokkos::parallel_scan("MACE Polar LAMMPS receiver offsets",nodes,
      KOKKOS_LAMBDA(const int node,int& offset,const bool final) {
        if(final)offsets(node)=offset;
        offset+=degrees(node);
      });
    const auto sources=sources_;
    const auto source_types=source_types_;
    const auto reference_xyz=reference_xyz_;
    Kokkos::parallel_for("MACE Polar LAMMPS full neighbor graph",owned_nodes,
      KOKKOS_LAMBDA(const int node) {
        const int receiver=distributed?node:d_ilist(node);
        int edge=offsets(node);
        for(int jj=0;jj<d_numneigh(receiver);++jj,++edge) {
          const int neighbor=d_neighbors(receiver,jj)&NEIGHMASK;
          const int owned=distributed?source_index(neighbor):AtomKokkos::map_kokkos<DeviceType>(
            tag(neighbor),map_style,k_map_array,k_map_hash);
          if(owned<0||owned>=nodes) {
            Kokkos::atomic_exchange(&invalid(),1);
            sources(edge)=0;
            source_types(edge)=0;
          } else {
            const int source=distributed?owned:atom_to_node(owned);
            if(source<0||source>=nodes) {
              Kokkos::atomic_exchange(&invalid(),1);
              sources(edge)=0;
              source_types(edge)=0;
            } else {
              sources(edge)=source;
              source_types(edge)=mapping(type(neighbor)-1);
            }
          }
          // Retain the raw displacement for every neighbor-list candidate so
          // both the whole-module geometry update and the staged compact graph
          // classify strict `r < cutoff` on the current coordinates across
          // steps that reuse the neighbor list.
          reference_xyz(3*edge)=x(neighbor,0)-x(receiver,0);
          reference_xyz(3*edge+1)=x(neighbor,1)-x(receiver,1);
          reference_xyz(3*edge+2)=x(neighbor,2)-x(receiver,2);
        }
      });
    const auto invalid_host=Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(),invalid_mapping_);
    if(invalid_host()!=0)
      error->all(FLERR,
        "MACE Polar full neighbor list contains an unmapped periodic ghost tag");
    prepared_edges_=edges;
  }

  const bool need_forces=true;
  const bool need_stress=vflag_global;
  symmetrix::mace_polar::ConsumerResult result;
  try {
    if(distributed) {
      consumer_->set_partition(owned_nodes,static_cast<int>(atom->natoms),collective_,
        [this](bool reverse,auto rows) {
          symmetrix::profiling::PhaseTimer timer("hidden");
          halo_plan_.exchange(*collective_,reverse,rows);
        });
    }
    result=consumer_->evaluate_prepared_views(
      atomic_numbers_,positions_,cell_,pbc_,num_neigh_,sources_,source_types_,
      reference_xyz_,rebuild_topology,graph_settings_.total_charge,
      graph_settings_.total_spin,graph_settings_.fermi_level,
      graph_settings_.electric_field,solver,need_forces,need_stress,
      graph_settings_.report_dipole,forces_,stress_,dipole_,
      graph_settings_.pme_mesh,graph_settings_.pme_order);
  } catch(const std::exception& exception) {
    if(distributed)error->one(FLERR,"MACE Polar evaluation failed: {}",exception.what());
    error->all(FLERR,"MACE Polar evaluation failed: {}",exception.what());
  }
  symmetrix::profiling::PhaseTimer::report(comm->me,update->ntimestep);
  const auto &evaluation=result.diagnostics.evaluation;
  if(!prepared_graph_valid_||evaluation.resolved_solver!=last_solver_
      ||evaluation.particle_mesh_shape!=last_mesh_) {
    last_solver_=evaluation.resolved_solver;
    last_mesh_=evaluation.particle_mesh_shape;
    if(comm->me==0)utils::logmesg(lmp,"MACE Polar solver {} ({}) mesh {} {} {} order {}\n",
      symmetrix::execution::long_range::to_string(last_solver_),
      evaluation.solver_reason,last_mesh_[0],last_mesh_[1],last_mesh_[2],
      evaluation.particle_mesh_volume?graph_settings_.pme_order:0);
  }
  if(graph_settings_.report_dipole) {
    if(distributed)collective_->sum_device(Kokkos::DefaultExecutionSpace{},dipole_.data(),3);
    if(comm->me==0) {
      const auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),dipole_);
      utils::logmesg(lmp,"MACE Polar dipole {:.17g} {:.17g} {:.17g}\n",
        host(0),host(1),host(2));
    }
  }
  if(consumer_->mh1_staged_walk_active()&&!staged_execution_reported_) {
    const auto l0=consumer_->mh1_l0_diagnostics();
    utils::logmesg(lmp,
      "MACE Polar staged walk executed {} evaluations ({} stage launches, "
      "l0_route={}, factored_r0_launches={}, factored_r0_reverse_launches={}); "
      "backbone fallbacks {}\n",
      consumer_->mh1_walk_evaluation_count(),
      consumer_->mh1_walk_stage_launch_count(),
      l0.value("route",std::string("unknown")),
      l0.value("factored_r0_launches",std::size_t{0}),
      l0.value("reverse_factored_r0_reverse_launches",std::size_t{0}),
      result.diagnostics.evaluation.backbone_fallback_count);
    staged_execution_reported_=true;
  }
  if(!jit_artifact_.empty()&&!jit_execution_reported_) {
    // Once per loaded model: how many product modules ran both passes. The
    // generated backbone has no other product, so every layer must have.
    std::size_t executed=0;
    for(const auto& product:jit_product_artifacts_)
      if(consumer_->product_artifact_executed(product.layer))++executed;
    utils::logmesg(lmp,
      "MACE Polar JIT executed {}/{} product layers; backbone fallbacks {}\n",
      executed,jit_product_artifacts_.size(),
      result.diagnostics.evaluation.backbone_fallback_count);
    jit_execution_reported_=true;
  }
  if(eflag_global)eng_vdwl+=result.energy;
  symmetrix::mace_polar::add_polar_public_forces_device(
    forces_,0,node_indices_,f,static_cast<std::size_t>(nodes));
  atomKK->modified(execution_space,F_MASK);
  if(vflag_global) {
    const double volume=domain->xprd*domain->yprd*domain->zprd;
    const bool periodic=host_pbc[0]||host_pbc[1]||host_pbc[2];
    symmetrix::mace_polar::map_polar_stress_to_virial_device(
      stress_,volume,periodic,virial_device_);
    const auto mapped=Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(),virial_device_);
    for(int component=0;component<6;++component)virial[component]+=mapped(component);
  }
  prepared_graph_valid_=true;
  prepared_nodes_=nodes;
  prepared_cell_=host_cell;
  prepared_pbc_=host_pbc;
  transaction_count_=static_cast<double>(result.diagnostics.transaction_count);
  reverse_count_=static_cast<double>(result.diagnostics.reverse_count);
  graph_rebuild_count_=static_cast<double>(result.diagnostics.graph_rebuild_count);
  graph_reuse_count_=static_cast<double>(result.diagnostics.graph_reuse_count);
  fallback_count_=static_cast<double>(result.diagnostics.evaluation.fallback_count);
  backbone_fallback_count_=static_cast<double>(
    result.diagnostics.evaluation.backbone_fallback_count);
  polar_fallback_count_=static_cast<double>(
    result.diagnostics.evaluation.polar_fallback_count);
  input_d2h_bytes_=static_cast<double>(result.diagnostics.input_d2h_bytes);
  input_h2d_bytes_=static_cast<double>(
    symmetrix::lammps::polar_pair_input_h2d_bytes(
      result.diagnostics.input_h2d_bytes,
      type_metadata_upload_pending_?type_metadata_h2d_bytes_count_:0));
  type_metadata_upload_pending_=false;
  public_output_d2h_bytes_=static_cast<double>(
    result.diagnostics.public_output_d2h_bytes);
  force_output_d2h_bytes_=static_cast<double>(
    result.diagnostics.force_output_d2h_bytes);
  output_h2d_bytes_=static_cast<double>(result.diagnostics.output_h2d_bytes);
  topology_input_d2h_bytes_=static_cast<double>(
    result.diagnostics.topology_input_d2h_bytes);
  metadata_d2h_bytes_=static_cast<double>(result.diagnostics.metadata_d2h_bytes);
  scalar_output_d2h_bytes_=static_cast<double>(
    result.diagnostics.scalar_output_d2h_bytes);
  virial_output_d2h_bytes_=vflag_global?6.0*sizeof(double):0.0;
  public_output_d2h_bytes_+=virial_output_d2h_bytes_;
  geometry_publish_count_=static_cast<double>(
    result.diagnostics.geometry_publish_count);
  geometry_update_count_=static_cast<double>(
    result.diagnostics.geometry_update_count);
  geometry_reuse_count_=static_cast<double>(
    result.diagnostics.geometry_reuse_count);
  geometry_allocation_count_=static_cast<double>(
    result.diagnostics.geometry_allocation_count);
  geometry_allocation_bytes_=static_cast<double>(
    result.diagnostics.geometry_allocation_bytes);
  public_output_allocation_count_=static_cast<double>(
    result.diagnostics.public_output_allocation_count);
  reciprocal_table_elements_=static_cast<double>(
    result.diagnostics.evaluation.reciprocal_table_elements);
  active_nodes_=static_cast<double>(result.diagnostics.active_nodes);
  active_edges_=static_cast<double>(result.diagnostics.active_edges);
  staged_active_=consumer_->mh1_staged_walk_active()?1.0:0.0;
  mh1_walk_evaluation_count_=static_cast<double>(
    consumer_->mh1_walk_evaluation_count());
  mh1_walk_stage_launch_count_=static_cast<double>(
    consumer_->mh1_walk_stage_launch_count());
  if(consumer_->mh1_staged_walk_active()) {
    const auto l0=consumer_->mh1_l0_diagnostics();
    mh1_factored_r0_launches_=static_cast<double>(
      l0.value("factored_r0_launches",std::size_t{0}));
    mh1_factored_r0_reverse_launches_=static_cast<double>(
      l0.value("reverse_factored_r0_reverse_launches",std::size_t{0}));
  }
}

template<class DeviceType,typename Precision>
symmetrix::stagebundle::NativeStageSet
PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::prepare_staged_set(
  const std::string &model_path)
{
  symmetrix::stagebundle::NativeStageSetRequest request;
  request.model_path=model_path;
  request.pipeline="mh1";
#if defined(KOKKOS_ENABLE_HIP)
  const auto environment=execution_device_execution_environment();
  if(!environment.available||environment.backend!="hip"
      ||environment.architecture.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/polar/kk execution_stage_pipeline staged "
      "could not resolve the loaded HIP device target; request "
      "execution_stage_pipeline whole-module explicitly instead");
  request.target=environment.architecture;
#elif defined(KOKKOS_ENABLE_CUDA)
  const int capability=consumer_->execution_cuda_compute_capability();
  if(capability<=0)
    error->all(
      FLERR,
      "pair_style symmetrix/mace/polar/kk execution_stage_pipeline staged "
      "could not resolve the loaded CUDA device compute capability; request "
      "execution_stage_pipeline whole-module explicitly instead");
  request.target="sm_"+std::to_string(capability);
  request.compute_capability={
    {"available",true},
    {"compute_capability",
     std::to_string(capability/10)+"."+std::to_string(capability%10)},
    {"compute_capability_code",capability}};
#else
  request.target="host";
#endif
  request.precision =
    std::is_same_v<Precision, double> ? "float64" : "float32";
  request.profile="generic_abi3";
  request.edge_tile=64;
  request.deterministic=false;
  request.compile_on_miss=
    stage_settings_.stage_compile_policy=="prepare-on-miss";
  request.stage_jobs=request.compile_on_miss?4:0;
  request.allow_uncompiled_fallback=false;
  const std::string cache_root=
    symmetrix::jitbundle::user_cache_root_from_environment();
  if(cache_root.empty())
    error->all(
      FLERR,
      "pair_style symmetrix/mace/polar/kk execution_stage_pipeline staged "
      "requires a user stage cache root; set SYMMETRIX_JIT_CACHE or "
      "XDG_CACHE_HOME");
  request.cache_root=cache_root;
  for(const std::string &root:stage_settings_.stage_package_roots)
    request.package_roots.emplace_back(root);
  if(!stage_settings_.stage_prepare_request.empty()) {
    PolarStagePolicyDocument document;
    try {
      document=read_polar_stage_policy_document(
        stage_settings_.stage_prepare_request);
    } catch(const std::exception &exception) {
      error->all(
        FLERR,"pair_style symmetrix/mace/polar/kk stage_prepare_request: {}",
        exception.what());
    }
    if(!document.target.empty()&&document.target!=request.target)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/polar/kk stage_prepare_request target '{}' "
        "disagrees with this backend's '{}'",document.target,request.target);
    if(!document.precision.empty()&&document.precision!=request.precision)
      error->all(
        FLERR,
        "pair_style symmetrix/mace/polar/kk stage_prepare_request precision "
        "'{}' disagrees with this pair style's '{}' evaluator",
        document.precision,request.precision);
    if(!document.profile.empty())
      request.profile=document.profile;
    request.edge_tile=document.edge_tile;
    request.variants=document.variants;
    if(document.stage_jobs>0)
      request.stage_jobs=document.stage_jobs;
  }

  symmetrix::stagebundle::NativeStageSet staged;
  try {
    staged=symmetrix::stagebundle::prepare_native_stage_set(request);
  } catch(const std::exception &exception) {
    error->all(
      FLERR,
      "pair_style symmetrix/mace/polar/kk staged mh1 resolution failed for "
      "'{}': {}",model_path,exception.what());
  }
  if(staged.prepared.status!="ready") {
    std::string detail=staged.prepared.reason;
    if(detail.empty())
      detail="no stage artifact could be resolved";
    for(std::size_t index=0;
        index<staged.prepared.diagnostics.size()&&index<3;++index)
      detail+=" ["+staged.prepared.diagnostics[index]+"]";
    error->all(
      FLERR,
      "No staged mh1 set could be prepared for MACE_Polar model '{}' under "
      "policy '{}' and target '{}': {} (compile failures and misses never "
      "fall back to whole-module execution)",
      model_path,stage_settings_.stage_compile_policy,request.target,detail);
  }
  if(comm->me==0)
    utils::logmesg(
      lmp,
      "Prepared staged mh1 set for '{}' (MACE_Polar): {} stages, source: {} "
      "compiled, {} user-cache, {} package, {} requested (target {}, "
      "precision {}, policy {})\n",
      model_path,staged.prepared.outcomes.size(),
      staged.prepared.compiled,staged.prepared.cache_hits,
      staged.prepared.package_hits,staged.prepared.requested_hits,
      request.target,request.precision,stage_settings_.stage_compile_policy);
  return staged;
}

template<class DeviceType,typename Precision>
void PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::load_staged_mh1_set(
  symmetrix::stagebundle::NativeStageSet &staged)
{
  const bool host_target=staged.resolution.target=="host";
  const std::string artifact_field=host_target?"so_sha256":"cubin_sha256";
  nlohmann::json stages=nlohmann::json::array();
  for(const auto &outcome:staged.prepared.outcomes) {
    const auto &record=outcome.record;
    stages.push_back({
      {"stage",outcome.stage},
      {"kind",record.value("kind",std::string())},
      {"layer",record.value("layer",0LL)},
      {"variant",record.value("variant",std::string())},
      {"artifact_id",record.value("artifact_id",std::string())},
      {"path",record.value("path",std::string())},
      {"cache_key",outcome.source_sha256},
      {"stage_fingerprint",record.value("stage_fingerprint",std::string())},
      {"access",record.value("access",std::string())},
      {"access_sha256",record.value("access_sha256",std::string())},
      {"target",record.value("target",std::string())},
      {"artifact_sha256",record.value(artifact_field,std::string())},
      {"topology",record.contains("topology")
        ?record.at("topology"):nlohmann::json::object()},
      {"source_free",outcome.source_free}});
  }
  const nlohmann::json bundle={
    {"sequence_version",staged.resolution.sequence_version},
    {"topology",staged.resolution.packet_extents},
    {"stages",stages}};
  try {
    consumer_->load_mh1_pipeline_bundle(
      bundle,staged.resolution.packet_extents,
      staged.resolution.packet_extents);
  } catch(const std::exception &exception) {
    error->all(
      FLERR,
      "Failed to load the MACE Polar staged MH1 stage set: {}; the staged "
      "path does not fall back to whole-module execution",exception.what());
  }
  if(!consumer_->mh1_pipeline_bundle_ready())
    error->all(
      FLERR,
      "the MACE Polar staged MH1 stage set loaded without becoming ready; "
      "refusing to continue");
  if(comm->me==0)
    utils::logmesg(
      lmp,
      "Activated MACE Polar staged MH1 backbone '{}' ({} stages, {} "
      "source-free package entries, table generation {})\n",
      staged.resolution.sequence_version,
      consumer_->mh1_pipeline_module_count(),
      std::count_if(
        staged.prepared.outcomes.begin(),staged.prepared.outcomes.end(),
        [](const symmetrix::stagebundle::StageOutcome &outcome) {
          return outcome.source_free;
        }),
      consumer_->mh1_pipeline_table_generation());
}

template<class DeviceType,typename Precision>
void *PairSymmetrixMACEPolarKokkos<DeviceType,Precision>::extract(
  const char *name,int &dim)
{
  dim=0;
  if(std::strcmp(name,"symmetrix_polar_transaction_count")==0)return &transaction_count_;
  if(std::strcmp(name,"symmetrix_polar_reverse_count")==0)return &reverse_count_;
  if(std::strcmp(name,"symmetrix_polar_graph_rebuild_count")==0)return &graph_rebuild_count_;
  if(std::strcmp(name,"symmetrix_polar_graph_reuse_count")==0)return &graph_reuse_count_;
  if(std::strcmp(name,"symmetrix_polar_fallback_count")==0)return &fallback_count_;
  if(std::strcmp(name,"symmetrix_polar_backbone_fallback_count")==0)
    return &backbone_fallback_count_;
  if(std::strcmp(name,"symmetrix_polar_portable_fallback_count")==0)
    return &polar_fallback_count_;
  if(std::strcmp(name,"symmetrix_polar_input_d2h_bytes")==0)return &input_d2h_bytes_;
  if(std::strcmp(name,"symmetrix_polar_input_h2d_bytes")==0)return &input_h2d_bytes_;
  if(std::strcmp(name,"symmetrix_polar_type_metadata_h2d_bytes")==0)
    return &type_metadata_h2d_bytes_;
  if(std::strcmp(name,"symmetrix_polar_public_output_d2h_bytes")==0)
    return &public_output_d2h_bytes_;
  if(std::strcmp(name,"symmetrix_polar_force_output_d2h_bytes")==0)
    return &force_output_d2h_bytes_;
  if(std::strcmp(name,"symmetrix_polar_output_h2d_bytes")==0)return &output_h2d_bytes_;
  if(std::strcmp(name,"symmetrix_polar_topology_input_d2h_bytes")==0)
    return &topology_input_d2h_bytes_;
  if(std::strcmp(name,"symmetrix_polar_metadata_d2h_bytes")==0)
    return &metadata_d2h_bytes_;
  if(std::strcmp(name,"symmetrix_polar_scalar_output_d2h_bytes")==0)
    return &scalar_output_d2h_bytes_;
  if(std::strcmp(name,"symmetrix_polar_virial_output_d2h_bytes")==0)
    return &virial_output_d2h_bytes_;
  if(std::strcmp(name,"symmetrix_polar_geometry_publish_count")==0)
    return &geometry_publish_count_;
  if(std::strcmp(name,"symmetrix_polar_geometry_update_count")==0)
    return &geometry_update_count_;
  if(std::strcmp(name,"symmetrix_polar_geometry_reuse_count")==0)
    return &geometry_reuse_count_;
  if(std::strcmp(name,"symmetrix_polar_geometry_allocation_count")==0)
    return &geometry_allocation_count_;
  if(std::strcmp(name,"symmetrix_polar_geometry_allocation_bytes")==0)
    return &geometry_allocation_bytes_;
  if(std::strcmp(name,"symmetrix_polar_public_output_allocation_count")==0)
    return &public_output_allocation_count_;
  if(std::strcmp(name,"symmetrix_polar_reciprocal_table_elements")==0)
    return &reciprocal_table_elements_;
  if(std::strcmp(name,"symmetrix_polar_active_nodes")==0)return &active_nodes_;
  if(std::strcmp(name,"symmetrix_polar_active_edges")==0)return &active_edges_;
  if(std::strcmp(name,"symmetrix_polar_staged_active")==0)return &staged_active_;
  if(std::strcmp(name,"symmetrix_polar_mh1_walk_evaluation_count")==0)
    return &mh1_walk_evaluation_count_;
  if(std::strcmp(name,"symmetrix_polar_mh1_walk_stage_launch_count")==0)
    return &mh1_walk_stage_launch_count_;
  if(std::strcmp(name,"symmetrix_polar_factored_r0_launches")==0)
    return &mh1_factored_r0_launches_;
  if(std::strcmp(name,"symmetrix_polar_factored_r0_reverse_launches")==0)
    return &mh1_factored_r0_reverse_launches_;
  return nullptr;
}

namespace LAMMPS_NS {
template class PairSymmetrixMACEPolarKokkos<LMPDeviceType,double>;
template class PairSymmetrixMACEPolarKokkos<LMPDeviceType,float>;
}
