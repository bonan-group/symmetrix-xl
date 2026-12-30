#include "mace_nonlinear_kokkos.hpp"
#include "mace_nonlinear_schema.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#ifdef KOKKOS_ENABLE_CUDA
#include <dlfcn.h>
#endif
#include <exception>
#include <fstream>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>

#include "Kokkos_Sort.hpp"
#include "KokkosBlas3_gemm.hpp"

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime_api.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

#include "affine_mlp.hpp"
#ifdef SYMMETRIX_ENABLE_METAL
#include "metal_tensor_product_module.hpp"
#include "metal_view_registry.hpp"
#endif
#include "device_backend.hpp"
#include "jit_manifest_identity.hpp"
#include "mace_device_backend.hpp"
#include "neighbor_graph_kokkos.hpp"
#include "mh1_interlude_seams.hpp"
#include "mh1_pipeline_cursor.hpp"
#include "mh1_pipeline_executor.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "sphericart.hpp"
#include "sphericart_device.hpp"
#include "spherical_harmonic_device.hpp"
#include "tools_kokkos.hpp"

namespace symmetrix::detail {
struct MH1ExecutionSourceScheduleEntry {
    int block;
    int source;
    int edge;
};

struct MH1ExecutionSourceScheduleEntryLess {
    KOKKOS_FUNCTION
    bool operator()(
        const MH1ExecutionSourceScheduleEntry left,
        const MH1ExecutionSourceScheduleEntry right) const
    {
        if(left.block!=right.block)return left.block<right.block;
        if(left.source!=right.source)return left.source<right.source;
        return left.edge<right.edge;
    }
};
}

namespace {
nlohmann::json mh1_read_model_json(const std::string& filename)
{
    std::ifstream stream(filename);
    if(!stream)
        throw std::runtime_error(
            "the MH1 model JSON was released and cannot be re-read from '"
            +filename+"'");
    return nlohmann::json::parse(stream);
}
} // namespace

namespace {
using symmetrix::detail::MH1ExecutionSourceScheduleEntry;
using symmetrix::detail::MH1ExecutionSourceScheduleEntryLess;
using symmetrix::mace_nonlinear::SubstageKind;

class ScopedKokkosProfileRegion {
public:
    explicit ScopedKokkosProfileRegion(const char* name)
    {
        Kokkos::Profiling::pushRegion(name);
#ifdef KOKKOS_ENABLE_CUDA
        if(nvtx_enabled())
            nvtx_range_active=nvtx_available();
        if(nvtx_range_active)
            nvtx_push(name);
#endif
    }

    ~ScopedKokkosProfileRegion()
    {
#ifdef KOKKOS_ENABLE_CUDA
        if(nvtx_range_active)
            nvtx_pop();
#endif
        Kokkos::Profiling::popRegion();
    }

    ScopedKokkosProfileRegion(const ScopedKokkosProfileRegion&) = delete;
    ScopedKokkosProfileRegion& operator=(const ScopedKokkosProfileRegion&) = delete;

private:
#ifdef KOKKOS_ENABLE_CUDA
    using NvtxPushFunction=int (*)(const char*);
    using NvtxPopFunction=int (*)();

    struct NvtxApi {
        void* handle=nullptr;
        NvtxPushFunction push=nullptr;
        NvtxPopFunction pop=nullptr;
    };

    static NvtxApi& nvtx_api()
    {
        static NvtxApi api=[] {
            NvtxApi result;
            const char* requested=std::getenv("SYMMETRIX_NVTX_LIBRARY");
            const char* candidates[]={
                requested,
                "libnvtx3interop.so.1",
                nullptr,
            };
            for(const char* candidate:candidates) {
                if(candidate==nullptr || candidate[0]=='\0')
                    continue;
                result.handle=dlopen(candidate,RTLD_LAZY|RTLD_LOCAL);
                if(result.handle==nullptr)
                    continue;
                result.push=reinterpret_cast<NvtxPushFunction>(
                    dlsym(result.handle,"nvtxRangePushA"));
                result.pop=reinterpret_cast<NvtxPopFunction>(
                    dlsym(result.handle,"nvtxRangePop"));
                if(result.push!=nullptr && result.pop!=nullptr)
                    return result;
                dlclose(result.handle);
                result={};
            }
            return result;
        }();
        return api;
    }

    static bool nvtx_enabled()
    {
        static const bool enabled=[] {
            const char* value=std::getenv("SYMMETRIX_MH1_NVTX");
            return value!=nullptr && value[0]!='\0' && value[0]!='0';
        }();
        return enabled;
    }

    static int nvtx_push(const char* name)
    {
        const NvtxApi& api=nvtx_api();
        return api.push==nullptr ? -1 : api.push(name);
    }

    static bool nvtx_available()
    {
        const NvtxApi& api=nvtx_api();
        return api.push!=nullptr && api.pop!=nullptr;
    }

    static int nvtx_pop()
    {
        const NvtxApi& api=nvtx_api();
        return api.pop==nullptr ? -1 : api.pop();
    }

    bool nvtx_range_active=false;
#endif
};

template<typename Value>
std::vector<Value> tensor_values(const nlohmann::json& value){return value.at("values").get<std::vector<Value>>();}
nlohmann::json load_model_json(const std::string& filename){std::ifstream stream(filename);if(!stream)throw std::runtime_error("Could not open MACE_Nonlinear Kokkos model file: "+filename);return nlohmann::json::parse(stream);}
const nlohmann::json& checked_interaction(const nlohmann::json& data){if(data.at("class").get<std::string>()!="RealAgnosticResidualNonLinearInteractionBlock")throw std::invalid_argument("MACE_Nonlinear Kokkos interaction class is unsupported.");return data;}
const nlohmann::json& readout_component(const nlohmann::json& data,int component){const auto readout_class=data.at("class").get<std::string>();if(readout_class=="LinearReadoutBlock")return data.at("linear");if(readout_class=="NonLinearReadoutBlock"||readout_class=="NonLinearBiasReadoutBlock")return data.at(component==2?"linear_2":"linear_1");throw std::invalid_argument("MACE_Nonlinear Kokkos readout class is unsupported: "+readout_class);}
// The bias readout's middle linear: a second hidden layer with its own
// activation between linear_1 and linear_2.
const nlohmann::json& readout_mid_component(const nlohmann::json& data){if(data.at("class").get<std::string>()!="NonLinearBiasReadoutBlock")throw std::invalid_argument("MACE_Nonlinear Kokkos readout has no middle linear.");return data.at("linear_mid");}

template<class View>
void ensure_view(View& view,View& storage,std::size_t extent)
{
    if(storage.extent(0)<extent)
        Kokkos::realloc(Kokkos::WithoutInitializing,storage,extent);
    view=Kokkos::subview(
        storage,std::make_pair(std::size_t(0),extent));
}

template<class View>
void ensure_view(View& view,View& storage,int first,int second)
{
    if(storage.extent(0)<static_cast<std::size_t>(first)
        ||storage.extent(1)!=static_cast<std::size_t>(second))
        Kokkos::realloc(Kokkos::WithoutInitializing,storage,first,second);
    view=Kokkos::subview(storage,std::make_pair(0,first),Kokkos::ALL);
}

inline SymmetrixJitMH1CudaNodeForwardArgsV5 device_node_forward_args(
    const SymmetrixJitMH1HostNodeForwardArgsV4& host,
    float* retained_pre_gate,float* retained_interaction_output)
{
    return {sizeof(SymmetrixJitMH1CudaNodeForwardArgsV5),host.interaction,
        host.phase,host.flags,host.num_nodes,host.element_indices,
        host.node_density,host.linear_parameters,host.readout_parameters,
        host.layer_input,host.up,host.messages,nullptr,host.up_output,
        host.layer_output,host.readout_contribution,host.node_arena,
        retained_pre_gate,retained_interaction_output};
}

inline SymmetrixJitMH1CudaNodeReverseArgsV5 device_node_reverse_args(
    const SymmetrixJitMH1HostNodeReverseArgsV4& host,
    const float* retained_pre_gate,const float* retained_interaction_output)
{
    return {sizeof(SymmetrixJitMH1CudaNodeReverseArgsV5),host.interaction,
        host.phase,host.flags,static_cast<double>(host.energy_scale),
        host.num_nodes,host.element_indices,host.node_density,
        host.linear_parameters,host.readout_parameters,host.layer_input,
        host.up,host.messages,nullptr,host.layer_output,host.node_arena,
        host.layer_output_adjoint,nullptr,host.message_adjoint,host.up_adjoint,
        host.layer_input_adjoint,host.node_density_adjoint,retained_pre_gate,
        retained_interaction_output};
}

template<typename Value>
inline Value* offset_rows(Value* pointer,const int first,const int width,
    const std::size_t scalar_size=sizeof(Value))
{
    if(pointer==nullptr) return nullptr;
    return reinterpret_cast<Value*>(
        reinterpret_cast<std::uintptr_t>(pointer)
        +static_cast<std::size_t>(first)*width*scalar_size);
}

inline SymmetrixJitMH1CudaNodeForwardArgsV5 device_node_forward_tile_args(
    const SymmetrixJitMH1HostNodeForwardArgsV4& host,const int first,
    const int rows,const int input_width,const int up_width,
    const int message_width,const int output_width,
    const int retained_pre_gate_width,
    const int retained_interaction_output_width,
    float* retained_pre_gate,float* retained_interaction_output,
    const std::size_t scalar_size=sizeof(float))
{
    auto result=device_node_forward_args(
        host,retained_pre_gate,retained_interaction_output);
    result.num_nodes=rows;
    result.element_indices=offset_rows(result.element_indices,first,1);
    result.node_density=offset_rows(result.node_density,first,1,scalar_size);
    result.layer_input=offset_rows(
        result.layer_input,first,input_width,scalar_size);
    result.up=offset_rows(result.up,first,up_width,scalar_size);
    result.messages=offset_rows(
        result.messages,first,message_width,scalar_size);
    result.up_output=offset_rows(
        result.up_output,first,up_width,scalar_size);
    result.layer_output=offset_rows(
        result.layer_output,first,output_width,scalar_size);
    result.readout_contribution=
        offset_rows(result.readout_contribution,first,1,scalar_size);
    result.retained_pre_gate=
        offset_rows(result.retained_pre_gate,first,retained_pre_gate_width,
            scalar_size);
    result.retained_interaction_output=offset_rows(
        result.retained_interaction_output,first,
        retained_interaction_output_width,scalar_size);
    return result;
}

inline SymmetrixJitMH1CudaNodeReverseArgsV5 device_node_reverse_tile_args(
    const SymmetrixJitMH1HostNodeReverseArgsV4& host,const int first,
    const int rows,const int input_width,const int up_width,
    const int message_width,const int output_width,
    const int retained_pre_gate_width,
    const int retained_interaction_output_width,
    const float* retained_pre_gate,const float* retained_interaction_output,
    const std::size_t scalar_size=sizeof(float))
{
    auto result=device_node_reverse_args(
        host,retained_pre_gate,retained_interaction_output);
    result.num_nodes=rows;
    result.element_indices=offset_rows(result.element_indices,first,1);
    result.node_density=offset_rows(result.node_density,first,1,scalar_size);
    result.layer_input=offset_rows(
        result.layer_input,first,input_width,scalar_size);
    result.up=offset_rows(result.up,first,up_width,scalar_size);
    result.messages=offset_rows(
        result.messages,first,message_width,scalar_size);
    result.layer_output=offset_rows(
        result.layer_output,first,output_width,scalar_size);
    result.layer_output_adjoint=
        offset_rows(result.layer_output_adjoint,first,output_width,scalar_size);
    result.message_adjoint=
        offset_rows(result.message_adjoint,first,message_width,scalar_size);
    result.up_adjoint=offset_rows(
        result.up_adjoint,first,up_width,scalar_size);
    result.layer_input_adjoint=
        offset_rows(result.layer_input_adjoint,first,input_width,scalar_size);
    result.node_density_adjoint=
        offset_rows(result.node_density_adjoint,first,1,scalar_size);
    result.retained_pre_gate=
        offset_rows(result.retained_pre_gate,first,retained_pre_gate_width,
            scalar_size);
    result.retained_interaction_output=offset_rows(
        result.retained_interaction_output,first,
        retained_interaction_output_width,scalar_size);
    return result;
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
void check_execution_mh1_cuda_status(
    const std::int32_t status,const char* operation)
{
    DeviceBackendTraits<Kokkos::DefaultExecutionSpace>::check_status(
        status,operation);
}

using ExecutionMH1CudaDeviceGuard=
    typename DeviceBackendTraits<Kokkos::DefaultExecutionSpace>::DeviceGuard;

int execution_mh1_device_ordinal(
    const Kokkos::DefaultExecutionSpace& execution_space)
{
    return DeviceBackendTraits<Kokkos::DefaultExecutionSpace>::device_ordinal(
        execution_space);
}

void* execution_mh1_device_stream(
    const Kokkos::DefaultExecutionSpace& execution_space)
{
    return reinterpret_cast<void*>(
        DeviceBackendTraits<Kokkos::DefaultExecutionSpace>::native_stream(
            execution_space));
}

int execution_mh1_persistent_blocks()
{
#ifdef KOKKOS_ENABLE_HIP
    constexpr int blocks_per_compute_unit=8;
#else
    constexpr int blocks_per_compute_unit=4;
#endif
    return std::max(
        1,blocks_per_compute_unit
            *execution_device_execution_environment().compute_unit_count);
}

int execution_mh1_spline_reverse_persistent_blocks()
{
    constexpr int default_blocks_per_compute_unit=8;
    int blocks_per_compute_unit=default_blocks_per_compute_unit;
    const char* raw=std::getenv(
        "SYMMETRIX_MH1_SPLINE_REVERSE_BLOCKS_PER_SM");
    if(raw!=nullptr&&*raw!='\0') {
        char* end=nullptr;
        const long requested=std::strtol(raw,&end,10);
        if(end!=raw&&*end=='\0'&&requested>0&&requested<=32)
            blocks_per_compute_unit=static_cast<int>(requested);
    }
    return std::max(
        1,blocks_per_compute_unit
            *execution_device_execution_environment().compute_unit_count);
}
#endif
}

template<typename Precision>
struct MaceBackboneKokkosT<Precision>::SphericalHarmonicsState {
#if defined(SYMMETRIX_SPHERICART_CUDA) || defined(SYMMETRIX_SPHERICART_HIP)
    explicit SphericalHarmonicsState(int l_max) : calculator(l_max) {}
    ~SphericalHarmonicsState() noexcept
    {
        try {
            calculator.release_device_resources();
        } catch (...) {
            // Evaluator teardown must not propagate device cleanup errors.
        }
    }
    symmetrix::DeviceSphericartCalculator<Precision> calculator;
#else
    explicit SphericalHarmonicsState(int l_max) : calculator(l_max) {}
    sphericart::SphericalHarmonics<Precision> calculator;
#endif
};

template<typename Precision>
void mh1_l0_project_pre_gate(
    const Precision* phi0,
    const Precision* q,
    Precision* pre_gate,
    int nodes,
    int rows_per_node,
    int k0,
    int width)
{
    if (nodes < 0 || rows_per_node <= 0 || k0 <= 0 || width <= 0)
        throw std::invalid_argument("MH1 factored h0 projection has invalid extents");
    const int rows = nodes * rows_per_node;
    using Host = Kokkos::DefaultHostExecutionSpace;
    using Memory = Kokkos::HostSpace;
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    Kokkos::View<const Precision**, Kokkos::LayoutRight, Memory, Unmanaged>
        a(phi0, rows, k0);
    Kokkos::View<const Precision**, Kokkos::LayoutRight, Memory, Unmanaged>
        b(q, k0, width);
    Kokkos::View<Precision**, Kokkos::LayoutRight, Memory, Unmanaged>
        c(pre_gate, rows, width);
    KokkosBlas::gemm(Host{}, "N", "N", Precision(1), a, b, Precision(0), c);
}

#if SYMMETRIX_MACE_NONLINEAR_KOKKOS_PART == 1

template<typename Precision>
MaceBackboneKokkosT<Precision>::~MaceBackboneKokkosT()
{
    Kokkos::fence("MaceBackboneKokkosT teardown");
    spherical_harmonics_state.reset();
}

template<typename Precision>
MaceBackboneKokkosT<Precision>::Gate::Gate(const nlohmann::json& data)
{
    if(data.at("scalar_activation").get<std::string>()!="silu"||data.at("gate_activation").get<std::string>()!="sigmoid")throw std::invalid_argument("MACE_Nonlinear Kokkos gate has unsupported activations.");
    Irreps input(data.at("irreps_in").get<std::string>()),scalars(data.at("irreps_scalars").get<std::string>()),gates(data.at("irreps_gates").get<std::string>()),gated(data.at("irreps_gated").get<std::string>()),output(data.at("irreps_out").get<std::string>());
    input_size=input.dimension();scalar_size=scalars.dimension(); gate_size=gates.dimension(); gated_size=gated.dimension(); output_size=output.dimension(); scalar_blocks=scalars.blocks; gated_blocks=gated.blocks;
    scalar_constants=data.at("scalar_activation_constants").get<std::vector<Precision>>(); gate_constants=data.at("gate_activation_constants").get<std::vector<Precision>>();
    if(scalar_constants.size()!=scalar_blocks.size()||gate_constants.size()!=gated_blocks.size())throw std::invalid_argument("MACE_Nonlinear Kokkos gate activation counts are inconsistent.");
    int planned_gates=0,planned_gated=0;
    for(const auto& block:gated_blocks) {
        planned_gates+=block.multiplicity;
        planned_gated+=block.dimension();
    }
    if(input_size!=scalar_size+gate_size+gated_size
        ||output_size!=scalar_size+gated_size
        ||planned_gates!=gate_size||planned_gated!=gated_size)
        throw std::invalid_argument("MACE_Nonlinear Kokkos gate irreps are inconsistent.");

    fused_scalar_constants=Kokkos::View<Precision*>(
        "nonlinear fused gate scalar constants",scalar_size);
    auto scalar_constant_host=Kokkos::create_mirror_view(fused_scalar_constants);
    for(int block_index=0;block_index<static_cast<int>(scalar_blocks.size());++block_index) {
        const auto block=scalar_blocks[block_index];
        for(int index=0;index<block.dimension();++index)
            scalar_constant_host(block.offset+index)=scalar_constants[block_index];
    }
    Kokkos::deep_copy(fused_scalar_constants,scalar_constant_host);

    fused_gate_plan=Kokkos::View<int**,Kokkos::LayoutRight>(
        "nonlinear fused gate reverse plan",gate_size,7);
    fused_gate_constants=Kokkos::View<Precision*>(
        "nonlinear fused gate constants",gate_size);
    auto plan_host=Kokkos::create_mirror_view(fused_gate_plan);
    auto gate_constant_host=Kokkos::create_mirror_view(fused_gate_constants);
    int gate_offset=scalar_size,gated_offset=scalar_size+gate_size;
    int output_offset=scalar_size,gate_feature=0;
    for(int block_index=0;block_index<static_cast<int>(gated_blocks.size());++block_index) {
        const auto block=gated_blocks[block_index];
        const int width=2*block.l+1;
        const int packed_gated_block=gated_offset;
        const int packed_output_block=output_offset;
        for(int feature=0;feature<block.multiplicity;++feature) {
            plan_host(gate_feature,0)=gate_offset+feature;
            plan_host(gate_feature,1)=gated_offset+feature*width;
            plan_host(gate_feature,2)=output_offset+feature*width;
            plan_host(gate_feature,3)=width;
            plan_host(gate_feature,4)=packed_gated_block;
            plan_host(gate_feature,5)=packed_output_block;
            plan_host(gate_feature,6)=feature;
            gate_constant_host(gate_feature)=gate_constants[block_index];
            ++gate_feature;
        }
        gate_offset+=block.multiplicity;
        gated_offset+=block.dimension();
        output_offset+=block.dimension();
    }
    Kokkos::deep_copy(fused_gate_plan,plan_host);
    Kokkos::deep_copy(fused_gate_constants,gate_constant_host);

    fused_packed_input_plan=Kokkos::View<int**,Kokkos::LayoutRight>(
        "nonlinear packed gate input plan",input_size,4);
    auto packed_input_plan_host=Kokkos::create_mirror_view(
        fused_packed_input_plan);
    for(const auto& block:input.blocks) {
        const int width=2*block.l+1;
        for(int channel=0;channel<block.multiplicity;++channel)
            for(int component=0;component<width;++component) {
                const int index=block.offset+channel*width+component;
                packed_input_plan_host(index,0)=block.offset;
                packed_input_plan_host(index,1)=channel;
                packed_input_plan_host(index,2)=width;
                packed_input_plan_host(index,3)=component;
            }
    }
    Kokkos::deep_copy(fused_packed_input_plan,packed_input_plan_host);
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::Gate::supports_fused_normalized_reverse() const
{
    return input_size>0&&input_size==scalar_size+gate_size+gated_size
        &&output_size==scalar_size+gated_size
        &&fused_scalar_constants.extent(0)==static_cast<std::size_t>(scalar_size)
        &&fused_gate_plan.extent(0)==static_cast<std::size_t>(gate_size)
        &&fused_gate_plan.extent(1)>=4
        &&fused_gate_constants.extent(0)==static_cast<std::size_t>(gate_size)
        &&fused_packed_input_plan.extent(0)
            ==static_cast<std::size_t>(input_size)
        &&fused_packed_input_plan.extent(1)==4;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Gate::evaluate(Kokkos::View<const Precision**,Kokkos::LayoutRight> input,Kokkos::View<Precision**,Kokkos::LayoutRight> output) const
{
    for(int block_index=0;block_index<static_cast<int>(scalar_blocks.size());++block_index){const auto block=scalar_blocks[block_index];const Precision constant=scalar_constants[block_index];Kokkos::parallel_for("nonlinear gate scalars",Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0,0},{static_cast<int>(input.extent(0)),block.dimension()}),KOKKOS_LAMBDA(int sample,int index){const int offset=block.offset+index;const Precision x=input(sample,offset);output(sample,offset)=constant*x/(Precision(1)+Kokkos::exp(-x));});}
    int gate_offset=scalar_size,gated_offset=scalar_size+gate_size,output_offset=scalar_size;
    for(int block_index=0;block_index<static_cast<int>(gated_blocks.size());++block_index){const auto block=gated_blocks[block_index];const int width=2*block.l+1;const int go=gate_offset,gio=gated_offset,oo=output_offset;const Precision constant=gate_constants[block_index];
        Kokkos::parallel_for("nonlinear gate tensors",Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0,0,0},{static_cast<int>(input.extent(0)),block.multiplicity,width}),KOKKOS_LAMBDA(int sample,int feature,int component){const Precision probability=Precision(1)/(Precision(1)+Kokkos::exp(-input(sample,go+feature)));output(sample,oo+feature*width+component)=constant*probability*input(sample,gio+feature*width+component);});
        gate_offset+=block.multiplicity;gated_offset+=block.dimension();output_offset+=block.dimension();}
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Gate::evaluate_normalized_to_packed(
    Kokkos::View<const Precision**,Kokkos::LayoutRight> linear_forward,
    Kokkos::View<const Precision**,Kokkos::LayoutRight> residual,
    Kokkos::View<const int*> residual_active,
    Kokkos::View<const Precision*> densities,Precision alpha,Precision beta,
    Kokkos::View<Precision**,Kokkos::LayoutRight> input,
    Kokkos::View<Precision**,Kokkos::LayoutRight> packed_output,
    const bool linear_is_normalized,
    Kokkos::View<const Precision*> normalization_inverse) const
{
    const int samples=input.extent(0);
    if(!supports_fused_normalized_reverse()
        ||linear_forward.size()!=static_cast<std::size_t>(samples)*input_size
        ||residual.extent(0)!=input.extent(0)
        ||residual.extent(1)!=static_cast<std::size_t>(input_size)
        ||residual_active.extent(0)!=static_cast<std::size_t>(input_size)
        ||input.extent(1)!=static_cast<std::size_t>(input_size)
        ||packed_output.size()!=static_cast<std::size_t>(samples)*output_size
        ||(normalization_inverse.extent(0)!=0
            &&normalization_inverse.extent(0)!=static_cast<std::size_t>(samples)))
        throw std::invalid_argument(
            "MACE_Nonlinear packed normalized gate dimensions are inconsistent.");
    auto scalar_constants_device=fused_scalar_constants;
    auto plan=fused_gate_plan;
    auto gate_constants_device=fused_gate_constants;
    const auto linear_data=linear_forward.data();
    const auto residual_data=residual.data();
    const bool has_inverse=normalization_inverse.extent(0)!=0;
    auto input_data=input.data();
    auto packed_output_data=packed_output.data();
    const int scalar_count=scalar_size;
    Kokkos::parallel_for("mh1 packed normalized gate scalars",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
            {0,0},{scalar_count,samples}),
        KOKKOS_LAMBDA(int feature,int node) {
            const Precision linear_value=linear_data[
                static_cast<std::size_t>(feature)*samples+node];
            const Precision inverse=linear_is_normalized?Precision(1):
                (has_inverse?normalization_inverse(node):
                    Precision(1)/(alpha+beta*densities(node)));
            const Precision normalized=linear_value*inverse
                +(residual_active(feature)
                    ?residual_data[static_cast<std::size_t>(feature)*samples+node]
                    :Precision(0));
            const std::size_t packed_index=
                static_cast<std::size_t>(feature)*samples+node;
            input_data[packed_index]=normalized;
            packed_output_data[packed_index]=
                scalar_constants_device(feature)
                *normalized/(Precision(1)+Kokkos::exp(-normalized));
        });
    if constexpr(std::is_same_v<
        typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>)
        Kokkos::parallel_for("mh1 packed normalized gate tensors host",
            gate_size,KOKKOS_LAMBDA(int feature) {
            const int width=plan(feature,3);
            const int gate_index=plan(feature,0);
            const int gated_index=plan(feature,1);
            const int packed_gated=plan(feature,4);
            const int packed_output_block=plan(feature,5);
            const int channel=plan(feature,6);
            const Precision constant=gate_constants_device(feature);
            const bool gate_has_residual=residual_active(gate_index)!=0;
            unsigned long long gated_residual_mask=0;
            if(width<=64)
                for(int component=0;component<width;++component)
                    gated_residual_mask|=
                        static_cast<unsigned long long>(
                            residual_active(gated_index+component)!=0)
                        << component;
            for(int node=0;node<samples;++node) {
                const Precision inverse=linear_is_normalized?Precision(1):
                    (has_inverse?normalization_inverse(node):
                        Precision(1)/(alpha+beta*densities(node)));
                const std::size_t packed_gate_index=
                    static_cast<std::size_t>(gate_index)*samples+node;
                input_data[packed_gate_index]=
                    linear_data[packed_gate_index]*inverse
                    +(gate_has_residual?residual_data[
                        packed_gate_index]:Precision(0));
                const Precision probability=Precision(1)/(Precision(1)
                    +Kokkos::exp(-input_data[packed_gate_index]));
                // Reverse needs the sigmoid probability, not the pre-activation.
                input_data[packed_gate_index]=probability;
                const Precision gate=constant*probability;
                for(int component=0;component<width;++component) {
                    const int local_gated_index=gated_index+component;
                    const std::size_t packed_gated_index=
                        static_cast<std::size_t>(samples)*packed_gated
                        +static_cast<std::size_t>(channel)*samples*width
                        +node*width+component;
                    const bool component_has_residual=width<=64
                        ?((gated_residual_mask>>component)&1u)!=0
                        :residual_active(local_gated_index)!=0;
                    const Precision value=linear_data[packed_gated_index]*inverse
                        +(component_has_residual
                            ?residual_data[packed_gated_index]:Precision(0));
                    input_data[packed_gated_index]=value;
                    const std::size_t packed_output_index=
                        static_cast<std::size_t>(samples)*packed_output_block
                        +static_cast<std::size_t>(channel)*samples*width
                        +node*width+component;
                    packed_output_data[packed_output_index]=gate*value;
                }
            }
        });
    else Kokkos::parallel_for("mh1 packed normalized gate tensors",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
            {0,0},{gate_size,samples}),
        KOKKOS_LAMBDA(int feature,int node) {
            const int width=plan(feature,3);
            const int gate_index=plan(feature,0);
            const int gated_index=plan(feature,1);
            const int packed_gated=plan(feature,4);
            const int packed_output_block=plan(feature,5);
            const int channel=plan(feature,6);
            const Precision inverse=linear_is_normalized?Precision(1):
                (has_inverse?normalization_inverse(node):
                    Precision(1)/(alpha+beta*densities(node)));
            const std::size_t packed_gate_index=
                static_cast<std::size_t>(gate_index)*samples+node;
            input_data[packed_gate_index]=linear_data[packed_gate_index]*inverse
                +(residual_active(gate_index)?residual_data[
                    packed_gate_index]
                    :Precision(0));
            const Precision probability=Precision(1)/(Precision(1)
                +Kokkos::exp(-input_data[packed_gate_index]));
            // Reverse needs the sigmoid probability, not the gate pre-activation.
            input_data[packed_gate_index]=probability;
            const Precision gate=gate_constants_device(feature)*probability;
            for(int component=0;component<width;++component) {
                const int local_gated_index=gated_index+component;
                const std::size_t packed_gated_index=
                    static_cast<std::size_t>(samples)*packed_gated
                    +static_cast<std::size_t>(channel)*samples*width
                    +node*width+component;
                const Precision value=linear_data[packed_gated_index]*inverse
                    +(residual_active(local_gated_index)
                        ?residual_data[packed_gated_index]:Precision(0));
                input_data[packed_gated_index]=value;
                const std::size_t packed_output_index=
                    static_cast<std::size_t>(samples)*packed_output_block
                    +static_cast<std::size_t>(channel)*samples*width
                    +node*width+component;
                packed_output_data[packed_output_index]=gate*value;
            }
        });
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Gate::reverse(Kokkos::View<const Precision**,Kokkos::LayoutRight> input,Kokkos::View<const Precision**,Kokkos::LayoutRight> output_adjoint,Kokkos::View<Precision**,Kokkos::LayoutRight> input_adjoint) const
{
    ordered_kokkos_deep_copy(input_adjoint,Precision(0));for(int block_index=0;block_index<static_cast<int>(scalar_blocks.size());++block_index){const auto block=scalar_blocks[block_index];const Precision constant=scalar_constants[block_index];Kokkos::parallel_for("reverse gate scalars",Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0,0},{static_cast<int>(input.extent(0)),block.dimension()}),KOKKOS_LAMBDA(int sample,int index){const int offset=block.offset+index;const Precision x=input(sample,offset),probability=Precision(1)/(Precision(1)+Kokkos::exp(-x));input_adjoint(sample,offset)=output_adjoint(sample,offset)*constant*(probability+x*probability*(Precision(1)-probability));});}
    int gate_offset=scalar_size,gated_offset=scalar_size+gate_size,output_offset=scalar_size;
    for(int block_index=0;block_index<static_cast<int>(gated_blocks.size());++block_index){const auto block=gated_blocks[block_index];const int width=2*block.l+1,go=gate_offset,gio=gated_offset,oo=output_offset;const Precision constant=gate_constants[block_index];
        Kokkos::parallel_for("reverse gate tensors",Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0,0},{static_cast<int>(input.extent(0)),block.multiplicity}),KOKKOS_LAMBDA(int sample,int feature){const Precision probability=Precision(1)/(Precision(1)+Kokkos::exp(-input(sample,go+feature))),gate=constant*probability;Precision gate_adjoint=Precision(0);for(int component=0;component<width;++component){input_adjoint(sample,gio+feature*width+component)=gate*output_adjoint(sample,oo+feature*width+component);gate_adjoint+=input(sample,gio+feature*width+component)*output_adjoint(sample,oo+feature*width+component);}input_adjoint(sample,go+feature)=gate_adjoint*constant*probability*(Precision(1)-probability);});
        gate_offset+=block.multiplicity;gated_offset+=block.dimension();output_offset+=block.dimension();}
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Gate::reverse_normalized(
    Kokkos::View<const Precision**,Kokkos::LayoutRight> input,
    Kokkos::View<const Precision**,Kokkos::LayoutRight> output_adjoint,
    Kokkos::View<const Precision**,Kokkos::LayoutRight> linear_forward,
    Kokkos::View<const Precision*> densities,Precision alpha,Precision beta,
    Kokkos::View<Precision**,Kokkos::LayoutRight> input_adjoint,
    Kokkos::View<Precision**,Kokkos::LayoutRight> linear_adjoint,
    Kokkos::View<Precision*> density_adjoint) const
{
    if(!supports_fused_normalized_reverse()
        ||input.extent(1)!=static_cast<std::size_t>(input_size)
        ||output_adjoint.extent(0)!=input.extent(0)
        ||output_adjoint.extent(1)!=static_cast<std::size_t>(output_size)
        ||linear_forward.extent(0)!=input.extent(0)
        ||linear_forward.extent(1)!=input.extent(1)
        ||densities.extent(0)!=input.extent(0)
        ||input_adjoint.extent(0)!=input.extent(0)
        ||input_adjoint.extent(1)!=input.extent(1)
        ||linear_adjoint.extent(0)!=input.extent(0)
        ||linear_adjoint.extent(1)!=input.extent(1)
        ||density_adjoint.extent(0)!=input.extent(0))
        throw std::invalid_argument(
            "MACE_Nonlinear fused gate-normalization reverse dimensions are inconsistent.");

    auto scalar_activation_constants=fused_scalar_constants;
    auto gate_plan=fused_gate_plan;
    auto gated_activation_constants=fused_gate_constants;
    const int scalar_count=scalar_size;
    const int work_items=scalar_size+gate_size;
    // Execution-space concurrency is device-wide on accelerators, not a
    // valid per-team size. Keep teams within the portable launch budget.
    constexpr int maximum_team_size=128;
    const int team_size=std::max(1,std::min({work_items,maximum_team_size,
        Kokkos::DefaultExecutionSpace().concurrency()}));
    using team_policy=Kokkos::TeamPolicy<>;
    Kokkos::parallel_for(
        "mh1 fused reverse gate normalization",
        team_policy(input.extent(0),team_size),
        KOKKOS_LAMBDA(const typename team_policy::member_type& team) {
            const int node=team.league_rank();
            const Precision normalization=alpha+beta*densities(node);
            const Precision inverse=Precision(1)/normalization;
            const Precision density_scale=-beta*inverse*inverse;
            Precision density_value=Precision(0);
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team,work_items),
                [&](const int item,Precision& update) {
                    if(item<scalar_count) {
                        const Precision x=input(node,item);
                        const Precision probability=Precision(1)
                            /(Precision(1)+Kokkos::exp(-x));
                        const Precision value=output_adjoint(node,item)
                            *scalar_activation_constants(item)
                            *(probability+x*probability*(Precision(1)-probability));
                        input_adjoint(node,item)=value;
                        linear_adjoint(node,item)=value*inverse;
                        update+=density_scale*value*linear_forward(node,item);
                        return;
                    }

                    const int feature=item-scalar_count;
                    const int gate_index=gate_plan(feature,0);
                    const int gated_index=gate_plan(feature,1);
                    const int output_index=gate_plan(feature,2);
                    const int width=gate_plan(feature,3);
                    const Precision x=input(node,gate_index);
                    const Precision probability=Precision(1)
                        /(Precision(1)+Kokkos::exp(-x));
                    const Precision constant=gated_activation_constants(feature);
                    const Precision gate=constant*probability;
                    Precision gate_adjoint=Precision(0);
                    for(int component=0;component<width;++component) {
                        const int local_input=gated_index+component;
                        const Precision output_value=output_adjoint(
                            node,output_index+component);
                        const Precision value=gate*output_value;
                        input_adjoint(node,local_input)=value;
                        linear_adjoint(node,local_input)=value*inverse;
                        update+=density_scale*value*linear_forward(node,local_input);
                        gate_adjoint+=input(node,local_input)*output_value;
                    }
                    const Precision gate_value=gate_adjoint*constant*probability
                        *(Precision(1)-probability);
                    input_adjoint(node,gate_index)=gate_value;
                    linear_adjoint(node,gate_index)=gate_value*inverse;
                    update+=density_scale*gate_value*linear_forward(node,gate_index);
                },density_value);
            Kokkos::single(Kokkos::PerTeam(team),[&]() {
                density_adjoint(node)=density_value;
            });
        });
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Gate::reverse_normalized_packed(
    Kokkos::View<const Precision**,Kokkos::LayoutRight> input,
    Kokkos::View<const Precision**,Kokkos::LayoutRight> packed_output_adjoint,
    Kokkos::View<const Precision**,Kokkos::LayoutRight> packed_linear_forward,
    Kokkos::View<const Precision*> densities,Precision alpha,Precision beta,
    Kokkos::View<Precision**,Kokkos::LayoutRight> input_adjoint,
    Kokkos::View<Precision**,Kokkos::LayoutRight> packed_linear_adjoint,
    Kokkos::View<Precision*> density_adjoint,
    const bool linear_is_normalized) const
{
    const int samples=input.extent(0);
    if(!supports_fused_normalized_reverse()
        ||input.extent(1)!=static_cast<std::size_t>(input_size)
        ||packed_output_adjoint.size()
            !=static_cast<std::size_t>(samples)*output_size
        ||packed_linear_forward.size()
            !=static_cast<std::size_t>(samples)*input_size
        ||input_adjoint.extent(0)!=input.extent(0)
        ||input_adjoint.extent(1)!=input.extent(1)
        ||packed_linear_adjoint.size()!=packed_linear_forward.size()
        ||density_adjoint.extent(0)!=input.extent(0))
        throw std::invalid_argument(
            "MACE_Nonlinear packed gate reverse dimensions are inconsistent.");
    auto scalar_constants_device=fused_scalar_constants;
    auto plan=fused_gate_plan;
    auto input_plan=fused_packed_input_plan;
    auto gate_constants_device=fused_gate_constants;
    const auto output_adjoint_data=packed_output_adjoint.data();
    const auto linear_forward_data=packed_linear_forward.data();
    const auto input_data=input.data();
    auto input_adjoint_data=input_adjoint.data();
    auto linear_adjoint_data=packed_linear_adjoint.data();
    const bool shared_normalized_adjoint=linear_is_normalized
        &&input_adjoint_data==linear_adjoint_data;
    const int packed_input_size=input_size;
    Kokkos::parallel_for("mh1 packed reverse gate scalars",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
            {0,0},{scalar_size,samples}),
        KOKKOS_LAMBDA(int item,int node) {
            const Precision x=input_data[
                static_cast<std::size_t>(item)*samples+node];
            const Precision probability=Precision(1)
                /(Precision(1)+Kokkos::exp(-x));
            const Precision value=output_adjoint_data[
                static_cast<std::size_t>(item)*samples+node]
                *scalar_constants_device(item)
                *(probability+x*probability*(Precision(1)-probability));
            input_adjoint_data[static_cast<std::size_t>(item)*samples+node]=
                value;
            if(!shared_normalized_adjoint)
                linear_adjoint_data[
                    static_cast<std::size_t>(item)*samples+node]=
                    linear_is_normalized?value:
                    value/(alpha+beta*densities(node));
        });
    if constexpr(std::is_same_v<
        typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>)
        Kokkos::parallel_for("mh1 packed reverse gate tensors host",
            gate_size,KOKKOS_LAMBDA(int feature) {
            const int gate_index=plan(feature,0);
            const int width=plan(feature,3);
            const int packed_gated=plan(feature,4);
            const int packed_output=plan(feature,5);
            const int channel=plan(feature,6);
            const Precision constant=gate_constants_device(feature);
            for(int node=0;node<samples;++node) {
                const std::size_t packed_gate_index=
                    static_cast<std::size_t>(gate_index)*samples+node;
                const Precision probability=input_data[packed_gate_index];
                const Precision gate=constant*probability;
                const Precision inverse=linear_is_normalized?Precision(1):
                    Precision(1)/(alpha+beta*densities(node));
                Precision gate_adjoint=Precision(0);
                for(int component=0;component<width;++component) {
                    const std::size_t linear_index=
                        static_cast<std::size_t>(samples)*packed_gated
                        +static_cast<std::size_t>(channel)*samples*width
                        +node*width+component;
                    const std::size_t output_index=
                        static_cast<std::size_t>(samples)*packed_output
                        +static_cast<std::size_t>(channel)*samples*width
                        +node*width+component;
                    const Precision output_value=
                        output_adjoint_data[output_index];
                    const Precision value=gate*output_value;
                    input_adjoint_data[linear_index]=value;
                    if(!shared_normalized_adjoint)
                        linear_adjoint_data[linear_index]=value*inverse;
                    gate_adjoint+=input_data[linear_index]*output_value;
                }
                const Precision gate_value=gate_adjoint*constant*probability
                    *(Precision(1)-probability);
                input_adjoint_data[packed_gate_index]=gate_value;
                if(!shared_normalized_adjoint)
                    linear_adjoint_data[packed_gate_index]=gate_value*inverse;
            }
        });
    else Kokkos::parallel_for("mh1 packed reverse gate tensors",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
            {0,0},{gate_size,samples}),
        KOKKOS_LAMBDA(int feature,int node) {
            const int gate_index=plan(feature,0);
            const int width=plan(feature,3);
            const int packed_gated=plan(feature,4);
            const int packed_output=plan(feature,5);
            const int channel=plan(feature,6);
            const std::size_t packed_gate_index=
                static_cast<std::size_t>(gate_index)*samples+node;
            const Precision probability=input_data[packed_gate_index];
            const Precision constant=gate_constants_device(feature);
            const Precision gate=constant*probability;
            const Precision inverse=linear_is_normalized?Precision(1):
                Precision(1)/(alpha+beta*densities(node));
            Precision gate_adjoint=Precision(0);
            for(int component=0;component<width;++component) {
                const std::size_t linear_index=
                    static_cast<std::size_t>(samples)*packed_gated
                    +static_cast<std::size_t>(channel)*samples*width
                    +node*width+component;
                const std::size_t output_index=
                    static_cast<std::size_t>(samples)*packed_output
                    +static_cast<std::size_t>(channel)*samples*width
                    +node*width+component;
                const Precision output_value=output_adjoint_data[output_index];
                const Precision value=gate*output_value;
                input_adjoint_data[linear_index]=value;
                if(!shared_normalized_adjoint)
                    linear_adjoint_data[linear_index]=value*inverse;
                gate_adjoint+=input_data[linear_index]*output_value;
            }
            const Precision gate_value=gate_adjoint*constant*probability
                *(Precision(1)-probability);
            input_adjoint_data[
                static_cast<std::size_t>(gate_index)*samples+node]=gate_value;
            if(!shared_normalized_adjoint)
                linear_adjoint_data[
                    static_cast<std::size_t>(gate_index)*samples+node]=
                    gate_value*inverse;
        });
    if(linear_is_normalized)
        return;
    Kokkos::parallel_for("mh1 packed reverse density",samples,
        KOKKOS_LAMBDA(int node) {
            Precision value=Precision(0);
            const Precision normalization=alpha+beta*densities(node);
            const Precision scale=-beta/(normalization*normalization);
            for(int index=0;index<packed_input_size;++index) {
                const int block_offset=input_plan(index,0);
                const int channel=input_plan(index,1);
                const int width=input_plan(index,2);
                const int component=input_plan(index,3);
                const std::size_t packed_index=
                    static_cast<std::size_t>(samples)*block_offset
                    +static_cast<std::size_t>(channel)*samples*width
                    +node*width+component;
                value+=scale*input_adjoint_data[packed_index]
                    *linear_forward_data[packed_index];
            }
            density_adjoint(node)=value;
        });
}

template<typename Precision>
MaceBackboneKokkosT<Precision>::Interaction::Interaction(const nlohmann::json& data)
    :source_embedding(checked_interaction(data).at("source_embedding")),target_embedding(data.at("target_embedding")),linear_up(data.at("linear_up")),skip(data.at("skip_tp")),linear_res(data.at("linear_res")),linear_1(data.at("linear_1")),linear_2(data.at("linear_2")),convolution(data.at("conv_tp")),convolution_weights(data.at("conv_tp_weights")),density(data.at("density_fn")),gate(data.at("gate")),alpha(data.at("alpha").get<Precision>()),beta(data.at("beta").get<Precision>()){}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Interaction::set_e3_linear_backend(
    const std::string& backend)
{
    source_embedding.set_backend(backend);
    target_embedding.set_backend(backend);
    linear_up.set_backend(backend);
    skip.set_backend(backend);
    linear_res.set_backend(backend);
    linear_1.set_backend(backend);
    linear_2.set_backend(backend);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Interaction::set_e3_linear_workspace(
    const std::shared_ptr<typename E3LinearKokkosT<Precision>::Workspace>& workspace)
{
    source_embedding.set_workspace(workspace);
    target_embedding.set_workspace(workspace);
    linear_up.set_workspace(workspace);
    skip.set_workspace(workspace);
    linear_res.set_workspace(workspace);
    linear_1.set_workspace(workspace);
    linear_2.set_workspace(workspace);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Interaction::set_conditioned_mlp_workspace(
    const std::shared_ptr<typename AffineMLPKokkosT<Precision>::Workspace>&
        workspace)
{
    convolution_weights.set_workspace(workspace);
    density.set_workspace(workspace);
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::Interaction::linear_workspace_bytes() const
{
    return source_embedding.workspace_bytes()+target_embedding.workspace_bytes()
        +linear_up.workspace_bytes()+skip.workspace_bytes()
        +linear_res.workspace_bytes()+linear_1.workspace_bytes()
        +linear_2.workspace_bytes();
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::Interaction::prepare_pair_conditioning(
    const nlohmann::json& data,int radial_size,int model_element_count,
    const std::vector<int>& selected_model_indices)
{
    AffineMLP convolution_mlp(data.at("conv_tp_weights"));
    AffineMLP density_mlp(data.at("density_fn"));
    E3Linear source_linear(data.at("source_embedding"));
    E3Linear target_linear(data.at("target_embedding"));
    const int source_width=source_linear.output_dimension();
    const int target_width=target_linear.output_dimension();
    const int conditioned_input_size=radial_size+source_width+target_width;
    if(source_linear.input_dimension()!=model_element_count
        ||target_linear.input_dimension()!=model_element_count
        ||source_width<=0||target_width<=0
        ||convolution_mlp.input_size()!=conditioned_input_size
        ||density_mlp.input_size()!=conditioned_input_size
        ||!convolution_mlp.supports_conditioned_input(radial_size)
        ||!density_mlp.supports_conditioned_input(radial_size))
        return false;
    const int types=selected_model_indices.size();
    const int convolution_width=data.at("conv_tp_weights").at("layers").at(0)
        .at("weight").at("shape").at(0).get<int>();
    const int density_width=data.at("density_fn").at("layers").at(0)
        .at("weight").at("shape").at(0).get<int>();
    std::vector<Precision> convolution_source(types*convolution_width);
    std::vector<Precision> convolution_target(types*convolution_width);
    std::vector<Precision> density_source(types*density_width);
    std::vector<Precision> density_target(types*density_width);
    const int target_offset=radial_size+source_width;
    for(int type=0;type<types;++type) {
        std::vector<double> attrs(model_element_count,Precision(0));
        attrs.at(selected_model_indices.at(type))=Precision(1);
        const auto source=source_linear.evaluate(attrs);
        const auto target=target_linear.evaluate(attrs);
        const auto convolution_source_row=
            convolution_mlp.first_layer_contribution(radial_size,source);
        const auto convolution_target_row=
            convolution_mlp.first_layer_contribution(target_offset,target);
        const auto density_source_row=
            density_mlp.first_layer_contribution(radial_size,source);
        const auto density_target_row=
            density_mlp.first_layer_contribution(target_offset,target);
        std::copy(convolution_source_row.begin(),convolution_source_row.end(),
            convolution_source.begin()+type*convolution_width);
        std::copy(convolution_target_row.begin(),convolution_target_row.end(),
            convolution_target.begin()+type*convolution_width);
        std::copy(density_source_row.begin(),density_source_row.end(),
            density_source.begin()+type*density_width);
        std::copy(density_target_row.begin(),density_target_row.end(),
            density_target.begin()+type*density_width);
    }
    set_kokkos_view(
        convolution_source_contributions,convolution_source,types,convolution_width);
    set_kokkos_view(
        convolution_target_contributions,convolution_target,types,convolution_width);
    set_kokkos_view(density_source_contributions,density_source,types,density_width);
    set_kokkos_view(density_target_contributions,density_target,types,density_width);
    return true;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::Interaction::prepare_pair_spline(
    const std::function<const nlohmann::json&()>& model,const int layer,
    const double cutoff,const int radial_size,const int model_element_count,
    const std::vector<int>& selected_model_indices,
    const std::vector<int>& model_atomic_numbers,const int spline_nodes,
    RadialFunctionSetKokkos<Precision>& output)
{
    if(spline_nodes<4||!(cutoff>0.0)
        ||selected_model_indices.empty()
        ||static_cast<int>(model_atomic_numbers.size())!=model_element_count)
        return false;
    const int types=static_cast<int>(selected_model_indices.size());
    const int weight_count=convolution.weight_size();
    const int function_count=weight_count+1;
    const std::size_t pair_count=static_cast<std::size_t>(types)*types;
    const std::size_t row_size=static_cast<std::size_t>(spline_nodes-1)*4*function_count;
    constexpr double x0=1.0e-12;
    const double h=(cutoff-x0)/(spline_nodes-1);
    auto coefficients=Kokkos::View<Precision****,Kokkos::LayoutRight>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,"MH-1 pair spline"),
        pair_count,spline_nodes-1,4,function_count);
    auto host=Kokkos::create_mirror_view(coefficients);
    const auto pair_key=[&](const std::size_t pair) {
        // The source and target embeddings differ; this pair is directed.
        return std::pair{selected_model_indices[pair/types],
            selected_model_indices[pair%types]};
    };
    std::vector<std::size_t> missing;
    for(std::size_t pair=0;pair<pair_count;++pair) {
        auto cached=pair_spline_cache.find(pair_key(pair));
        if(cached)
            std::copy(cached->begin(),cached->end(),host.data()+pair*row_size);
        else
            missing.push_back(pair);
    }
    if(!missing.empty()) {
        const auto& model_json=model();
        const auto& data=model_json.at("interactions").at(layer);
        const auto& radial_data=model_json.at("radial_embedding");
        AffineMLP convolution_mlp(data.at("conv_tp_weights"));
        AffineMLP density_mlp(data.at("density_fn"));
        E3Linear source_linear(data.at("source_embedding"));
        E3Linear target_linear(data.at("target_embedding"));
        const int source_width=source_linear.output_dimension();
        const int target_width=target_linear.output_dimension();
        if(source_linear.input_dimension()!=model_element_count
            ||target_linear.input_dimension()!=model_element_count
            ||convolution_mlp.output_size()!=convolution.weight_size()
            ||density_mlp.output_size()!=1
            ||!convolution_mlp.supports_conditioned_input(radial_size)
            ||!density_mlp.supports_conditioned_input(radial_size))
            return false;

        const auto& basis=radial_data.at("basis");
        const auto bessel=tensor_values<double>(basis.at("weights"));
        if(static_cast<int>(bessel.size())!=radial_size)return false;
        const double prefactor=basis.at("prefactor").get<double>();
        const int cutoff_degree=radial_data.at("cutoff").at("p").get<int>();
        const bool embed_cutoff=radial_data.at("apply_cutoff").get<bool>();
        const auto& transform=radial_data.at("distance_transform");
        const bool agnesi=transform.at("type").get<std::string>()=="agnesi";
        const double agnesi_a=agnesi?transform.at("a").get<double>():0.0;
        const double agnesi_q=agnesi?transform.at("q").get<double>():0.0;
        const double agnesi_p=agnesi?transform.at("p").get<double>():0.0;
        const auto covalent_radii=agnesi
            ?transform.at("covalent_radii").get<std::vector<double>>()
            :std::vector<double>();

        const int target_offset=radial_size+source_width;
        std::vector<std::vector<double>> convolution_source(types),
            convolution_target(types),density_source(types),density_target(types);
        for(int type=0;type<types;++type) {
            std::vector<double> attrs(model_element_count,0.0);
            attrs.at(selected_model_indices.at(type))=1.0;
            const auto source=source_linear.evaluate(attrs);
            const auto target=target_linear.evaluate(attrs);
            convolution_source[type]=
                convolution_mlp.first_layer_contribution(radial_size,source);
            convolution_target[type]=
                convolution_mlp.first_layer_contribution(target_offset,target);
            density_source[type]=
                density_mlp.first_layer_contribution(radial_size,source);
            density_target[type]=
                density_mlp.first_layer_contribution(target_offset,target);
        }


        std::vector<std::vector<double>> values(
            function_count,std::vector<double>(spline_nodes));
        auto derivatives=values;
        for(const auto pair : missing) {
            const int source_type=static_cast<int>(pair/types);
            const int target_type=static_cast<int>(pair%types);
            const int source_model=selected_model_indices.at(source_type);
            const int target_model=selected_model_indices.at(target_type);
            const int source_z=model_atomic_numbers.at(source_model);
            const int target_z=model_atomic_numbers.at(target_model);
            double r0=1.0;
            if(agnesi) {
                if(source_z<0||target_z<0
                    ||static_cast<std::size_t>(source_z)>=covalent_radii.size()
                    ||static_cast<std::size_t>(target_z)>=covalent_radii.size())
                    return false;
                r0=0.5*(covalent_radii.at(source_z)+covalent_radii.at(target_z));
                if(!(r0>0.0))return false;
            }
            std::vector<double> radial(static_cast<std::size_t>(spline_nodes)*radial_size);
            std::vector<double> radial_derivative(radial.size());
            std::vector<double> cutoffs(spline_nodes),cutoff_derivatives(spline_nodes);
            for(int node=0;node<spline_nodes;++node) {
                const double distance=x0+h*node;
                const double x=distance/cutoff;
                double envelope=0.0;
                double envelope_derivative=0.0;
                if(distance<cutoff) {
                    envelope=1.0-0.5*(cutoff_degree+1)*(cutoff_degree+2)
                        *std::pow(x,cutoff_degree)
                        +cutoff_degree*(cutoff_degree+2)
                            *std::pow(x,cutoff_degree+1)
                        -0.5*cutoff_degree*(cutoff_degree+1)
                            *std::pow(x,cutoff_degree+2);
                    envelope_derivative=(
                        -0.5*cutoff_degree*(cutoff_degree+1)*(cutoff_degree+2)
                            *std::pow(x,cutoff_degree-1)
                        +cutoff_degree*(cutoff_degree+1)*(cutoff_degree+2)
                            *std::pow(x,cutoff_degree)
                        -0.5*cutoff_degree*(cutoff_degree+1)*(cutoff_degree+2)
                            *std::pow(x,cutoff_degree+1))/cutoff;
                }

                double transformed=distance;
                double transform_derivative=1.0;
                if(agnesi) {
                    const double ratio=distance/r0;
                    const double ratio_power=std::pow(ratio,agnesi_q-agnesi_p);
                    const double denominator=1.0+ratio_power;
                    const double g=agnesi_a*std::pow(ratio,agnesi_q)/denominator;
                    const double dgdx=agnesi_a*(
                        agnesi_q*std::pow(ratio,agnesi_q-1.0)*denominator
                        -(agnesi_q-agnesi_p)
                            *std::pow(ratio,2.0*agnesi_q-agnesi_p-1.0))
                        /(denominator*denominator);
                    transformed=1.0/(1.0+g);
                    transform_derivative=-dgdx/(r0*(1.0+g)*(1.0+g));
                }
                const auto offset=static_cast<std::size_t>(node)*radial_size;
                for(int k=0;k<radial_size;++k) {
                    const double base=prefactor*std::sin(bessel[k]*transformed)
                        /transformed;
                    const double base_derivative=prefactor
                        *(bessel[k]*std::cos(bessel[k]*transformed)*transformed
                            -std::sin(bessel[k]*transformed))
                        /(transformed*transformed)*transform_derivative;
                    radial[offset+k]=embed_cutoff?base*envelope:base;
                    radial_derivative[offset+k]=embed_cutoff
                        ?base_derivative*envelope+base*envelope_derivative
                        :base_derivative;
                }

                cutoffs[node]=embed_cutoff?1.0:envelope;
                cutoff_derivatives[node]=embed_cutoff?0.0:envelope_derivative;
            }
            std::vector<double> weight,weight_derivative,density,density_derivative;
            convolution_mlp.evaluate_conditioned_with_directional_derivative(
                radial,radial_derivative,convolution_source[source_type],
                convolution_target[target_type],weight,weight_derivative,spline_nodes);
            density_mlp.evaluate_conditioned_with_directional_derivative(
                radial,radial_derivative,density_source[source_type],
                density_target[target_type],density,density_derivative,spline_nodes);
            for(int node=0;node<spline_nodes;++node) {
                const double external_cutoff=cutoffs[node];
                const double external_cutoff_derivative=cutoff_derivatives[node];
                for(int function=0;function<weight_count;++function) {
                    const auto index=static_cast<std::size_t>(node)*weight_count+function;
                    values[function][node]=weight[index]*external_cutoff;
                    derivatives[function][node]=
                        weight_derivative[index]*external_cutoff
                        +weight[index]*external_cutoff_derivative;
                }
                const double density_base=std::tanh(density[node]*density[node]);
                const double density_base_derivative=
                    (1.0-density_base*density_base)*2.0*density[node]
                    *density_derivative[node];
                values[weight_count][node]=
                    density_base*external_cutoff;
                derivatives[weight_count][node]=
                    density_base_derivative*external_cutoff
                    +density_base*external_cutoff_derivative;
            }

            auto* row=host.data()+pair*row_size;
            RadialFunctionSetKokkos<Precision>::fit_pair_coefficients(
                row,h,values,derivatives);
            pair_spline_cache.insert(pair_key(pair),
                std::vector<Precision>(row,row+row_size),row_size*sizeof(Precision));
        }
    }
    Kokkos::deep_copy(coefficients,host);
    output=RadialFunctionSetKokkos<Precision>(h,coefficients,x0,cutoff);
    return true;
}

template<typename Precision>
MaceBackboneKokkosT<Precision>::Readout::Readout(const nlohmann::json& data)
    :nonlinear(data.at("class").get<std::string>()=="NonLinearReadoutBlock"),bias(data.at("class").get<std::string>()=="NonLinearBiasReadoutBlock"),linear(readout_component(data,0)),linear_1(readout_component(data,1)),linear_2(readout_component(data,2))
{// The middle linear is the bias variant's own; the other variants leave it
 // default-constructed and never touch it.
 if(bias)linear_mid=E3LinearKokkosT<Precision>(readout_mid_component(data));
 if(nonlinear||bias){if(data.at("activation").get<std::string>()!="silu")throw std::invalid_argument("MACE_Nonlinear Kokkos readout activation is unsupported.");if(data.at("activation_constants").size()!=1)throw std::invalid_argument("MACE_Nonlinear Kokkos readout must carry one activation constant.");activation_constant=data.at("activation_constants").at(0).get<Precision>();}}

// A staged calculator can release the original JSON after loading. Share one
// lazy read across the splines, both tree stages and the L0 proof, then drop
// it on return from graph preparation (including exceptional exits).
template<typename Precision>
const nlohmann::json& MaceBackboneKokkosT<Precision>::mh1_preparation_model(
    nlohmann::json& scratch) const
{
    if(!mh1_model_json_.is_null())
        return mh1_model_json_;
    if(scratch.is_null())
        scratch=mh1_read_model_json(mh1_model_filename_);
    return scratch;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_mh1_pair_spline_for_graph(
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> neigh_types,
    const std::uint64_t graph_generation,nlohmann::json& scratch,
    const Mh1L0Source* source)
{
    if(!mh1_pair_spline_lazy_)
        return;
    if(graph_generation!=0
        &&graph_generation==mh1_spline_graph_generation_)
        return;

    const auto node_types_host=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),node_types);
    const auto neigh_types_host=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),neigh_types);
    // The model vocabulary is small even when a rebuild changes millions
    // of edges. Scan into a presence table and emit the same sorted IDs.
    std::vector<unsigned char> present(atomic_numbers_host.size(),0);
    const auto mark_type=[&](const int type) {
        if(type<0||static_cast<std::size_t>(type)>=present.size())
            throw std::out_of_range(
                "MH-1 pair-spline graph type is out of range.");
        present[type]=1;
    };
    for(std::size_t index=0;index<node_types_host.extent(0);++index)
        mark_type(node_types_host(index));
    for(std::size_t index=0;index<neigh_types_host.extent(0);++index)
        mark_type(neigh_types_host(index));
    std::vector<int> global_types;
    for(std::size_t type=0;type<present.size();++type)
        if(present[type]) global_types.push_back(static_cast<int>(type));
    if(global_types.empty()) {
        Kokkos::fence("Replace MH-1 active pair-spline type views");
        mh1_spline_global_types_.clear();
        mh1_spline_global_to_active_.clear();
        mh1_spline_node_types_=toKokkosView(
            "MH-1 compact spline node types",std::vector<int>());
        mh1_spline_neigh_types_=toKokkosView(
            "MH-1 compact spline neighbor types",std::vector<int>());
        mh1_spline_type_count_=0;
        mh1_spline_graph_generation_=graph_generation;
        return;
    }

    if(global_types!=mh1_spline_global_types_) {
        // Previous evaluations may still reference the old pair tables or
        // compact type views on an asynchronous execution space.
        Kokkos::fence("Replace MH-1 active pair-spline tables");
        const auto start=std::chrono::steady_clock::now();
        auto cached=mh1_spline_set_cache_.find(global_types);
        if(!cached) {
            std::vector<int> selected_indices;
            selected_indices.reserve(global_types.size());
            for(const int global_type : global_types)
                selected_indices.push_back(
                    mh1_selected_model_indices_host_.at(global_type));
            const bool matching=source && source->unavailable_reason.empty()
                && mh1_reduced_model_
                && source->reduced.source_sha==mh1_reduced_model_->source_sha;
            // Only missing pairs need the frozen model or lazy JSON read.
            const auto model=[&]() -> const nlohmann::json& {
                return matching?source->model:mh1_preparation_model(scratch);
            };
            std::vector<RadialFunctionSetKokkos<Precision>> prepared(interactions.size());
            std::size_t bytes=0;
            for(std::size_t layer=0;layer<interactions.size();++layer) {
                auto& spline=prepared[layer];
                if(!interactions[layer].prepare_pair_spline(
                    model,static_cast<int>(layer),r_cut,num_bessel,
                    model_num_elements,selected_indices,
                    mh1_model_atomic_numbers_host_,mh1_pair_spline_nodes_,spline))
                    throw std::runtime_error(
                        "Could not prepare the MH-1 pair-spline table for the graph species.");
                bytes+=static_cast<std::size_t>(spline.edge_type_count())
                    *spline.interval_count()*4*spline.function_count()*sizeof(Precision);
            }
            cached=mh1_spline_set_cache_.insert(global_types,std::move(prepared),bytes);
        }
        // Commit the layers together after every fit and copy has succeeded.
        for(std::size_t layer=0;layer<interactions.size();++layer) {
            auto& interaction=interactions[layer];
            interaction.pair_spline=cached->at(layer);
            interaction.pair_spline_weight_count=interaction.pair_spline.function_count()-1;
            interaction.pair_spline_ready=true;
        }
        mh1_spline_preparation_seconds_+=std::chrono::duration<double>(
            std::chrono::steady_clock::now()-start).count();
        mh1_spline_global_types_=std::move(global_types);
        mh1_spline_global_to_active_.assign(atomic_numbers_host.size(),-1);
        for(std::size_t type=0;type<mh1_spline_global_types_.size();++type)
            mh1_spline_global_to_active_.at(
                mh1_spline_global_types_[type])=static_cast<int>(type);
    }

    std::vector<int> spline_node_types(node_types_host.extent(0));
    std::vector<int> spline_neigh_types(neigh_types_host.extent(0));
    for(std::size_t index=0;index<node_types_host.extent(0);++index)
        spline_node_types[index]=mh1_spline_global_to_active_.at(
            node_types_host(index));
    for(std::size_t index=0;index<neigh_types_host.extent(0);++index)
        spline_neigh_types[index]=mh1_spline_global_to_active_.at(
            neigh_types_host(index));
    Kokkos::fence("Replace MH-1 active pair-spline type views");
    mh1_spline_node_types_=toKokkosView(
        "MH-1 compact spline node types",spline_node_types);
    mh1_spline_neigh_types_=toKokkosView(
        "MH-1 compact spline neighbor types",spline_neigh_types);
    mh1_spline_type_count_=static_cast<int>(mh1_spline_global_types_.size());
    mh1_spline_graph_generation_=graph_generation;
    for(const auto& interaction : interactions)
        if(!interaction.pair_spline_ready)
            throw std::logic_error(
                "MH-1 pair-spline preparation did not produce all layers.");
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_radial_table_cache_limits(
    const std::size_t max_pair_bytes,const std::size_t max_pair_entries,
    const std::size_t max_set_bytes,const std::size_t max_set_entries)
{
    Kokkos::fence("Set MH-1 radial table cache limits");
    const auto layers=interactions.size();
    for(std::size_t layer=0;layer<layers;++layer)
        interactions[layer].pair_spline_cache.set_limits(
            max_pair_bytes/layers+(layer<max_pair_bytes%layers),
            max_pair_entries/layers+(layer<max_pair_entries%layers));
    mh1_spline_set_cache_.set_limits(max_set_bytes,max_set_entries);
}

template<typename Precision>
nlohmann::json MaceBackboneKokkosT<Precision>::radial_table_cache_report() const
{
    nlohmann::json pair={
        {"hits",0},{"misses",0},{"evictions",0},{"entries",0},{"bytes",0},
        {"max_entries",0},{"max_bytes",0}};
    std::size_t active_bytes=0;
    for(const auto& interaction : interactions) {
        const nlohmann::json report=interaction.pair_spline_cache.report();
        for(auto& field : pair.items())
            field.value()=field.value().get<std::size_t>()
                +report.at(field.key()).get<std::size_t>();
        const auto& spline=interaction.pair_spline;
        if(interaction.pair_spline_ready)
            active_bytes+=static_cast<std::size_t>(spline.edge_type_count())
                *spline.interval_count()*4*spline.function_count()*sizeof(Precision);
    }
    return {{"pair",std::move(pair)},{"set",mh1_spline_set_cache_.report()},
        {"active_bytes",active_bytes},{"preparation_seconds",mh1_spline_preparation_seconds_}};
}

template<typename Precision>
nlohmann::json MaceBackboneKokkosT<Precision>::mh1_pair_spline_tables(
    const SplineArrayAllocator& allocate) const
{
    nlohmann::json result;
    result["global_types"]=mh1_spline_global_types_;
    result["spline_nodes"]=mh1_pair_spline_nodes_;
    nlohmann::json layers=nlohmann::json::array();
    for(const auto& interaction : interactions) {
        nlohmann::json entry;
        const auto& spline=interaction.pair_spline;
        if(!interaction.pair_spline_ready
            ||spline.edge_type_count()==0) {
            entry["ready"]=false;
            layers.push_back(std::move(entry));
            continue;
        }
        entry["ready"]=true;
        entry["weight_count"]=interaction.pair_spline_weight_count;
        entry["h"]=spline.spline_h();
        entry["x0"]=spline.spline_x0();
        // The R68 gate's bound. It must equal x0 + h*intervals; a NaN here
        // zeroes every in-range radial read in device code (M4 T11b).
        entry["cutoff"]=spline.spline_cutoff();
        entry["edge_types"]=spline.edge_type_count();
        entry["intervals"]=spline.interval_count();
        entry["functions"]=spline.function_count();
        const int edge_types=spline.edge_type_count();
        const int intervals=spline.interval_count();
        const int functions=spline.function_count();
        Kokkos::View<const Precision****,Kokkos::LayoutRight> device(
            spline.coefficient_data(),edge_types,intervals,4,functions);
        const auto count=static_cast<std::size_t>(edge_types)*intervals*4*functions;
        std::vector<Precision> flat;
        if(!allocate)
            flat.resize(count);
        // Fill the caller's owned contiguous array directly. It remains valid
        // after a vocabulary change replaces the evaluator's spline storage.
        auto* data=allocate?allocate(layers.size(),count):flat.data();
        Kokkos::View<Precision****,Kokkos::LayoutRight,Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged> host(data,edge_types,intervals,4,functions);
        Kokkos::deep_copy(host,device);
        if(!allocate)
            entry["coefficients"]=std::move(flat);
        layers.push_back(std::move(entry));
    }
    result["layers"]=std::move(layers);
    return result;
}

template<typename Precision>
nlohmann::json MaceBackboneKokkosT<Precision>::mh1_pipeline_fixture_intermediates() const
{
    // Qualification-only projection of already-retained views (Ruling 39):
    // every tensor below is copied from state the evaluation itself keeps.
    // No view is resized, written, or recomputed here.
    auto flat2=[](const Kokkos::View<const Precision**,Kokkos::LayoutRight>& v) {
        if(v.span()==0) return std::vector<Precision>{};
        const auto host=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),v);
        return std::vector<Precision>(host.data(),host.data()+host.size());
    };
    auto flat2_mut=[flat2](const Kokkos::View<Precision**,Kokkos::LayoutRight>& v) {
        return flat2(v);
    };
    auto flat1=[](const Kokkos::View<Precision*>& v) {
        if(v.span()==0) return std::vector<Precision>{};
        const auto host=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),v);
        return std::vector<Precision>(host.data(),host.data()+host.size());
    };
    nlohmann::json result;
    result["nodes"]=static_cast<std::int64_t>(features.extent(0));
    result["edges"]=static_cast<std::int64_t>(edge_harmonics.extent(0));
    result["num_lm"]=num_lm;
    result["num_bessel"]=num_bessel;
    result["apply_cutoff"]=apply_cutoff;
    result["has_agnesi"]=has_agnesi;
    result["pair_spline_ready"]=mh1_pair_spline_ready_;
    result["edge_harmonics"]=flat2(edge_harmonics);
    result["edge_harmonics_extent"]={edge_harmonics.extent(0),edge_harmonics.extent(1)};
    result["radial"]=flat2_mut(radial);
    result["radial_extent"]={radial.extent(0),radial.extent(1)};
    result["cutoffs"]=flat1(cutoffs);
    result["bessel_weights"]=flat1(bessel_weights);
    // The prepared execution graph: the exact edge order, CSR, and geometry
    // the evaluation ran on (the caller's arrays are reordered downstream).
    auto flat_int=[](const Kokkos::View<int*>& v) {
        if(v.span()==0) return std::vector<int>{};
        const auto host=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),v);
        return std::vector<int>(host.data(),host.data()+host.size());
    };
    auto flat_double=[](const Kokkos::View<const double*>& v) {
        if(v.span()==0) return std::vector<double>{};
        const auto host=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),v);
        return std::vector<double>(host.data(),host.data()+host.size());
    };
    result["prepared_node_types"]=flat_int(execution_prepared_node_types);
    result["prepared_num_neigh"]=flat_int(execution_prepared_num_neigh);
    result["prepared_offsets"]=flat_int(execution_prepared_offsets);
    result["prepared_neigh_indices"]=flat_int(execution_prepared_neigh_indices);
    result["prepared_neigh_types"]=flat_int(execution_prepared_neigh_types);
    result["prepared_targets"]=flat_int(execution_prepared_targets);
    result["prepared_distances"]=flat_double(execution_prepared_distances);
    result["graph_source_edges"]=flat_int(execution_graph_source_edges);
    result["graph_source_edge_offsets"]=flat_int(execution_graph_source_edge_offsets);
    result["graph_receivers"]=flat_int(execution_graph_receivers);
    result["graph_source_owner_count"]=execution_graph_source_owner_count;
    // The device-compacted graph (Task 2): the evaluation's active stream as
    // the producer published it. Qualification-only like the rest; only the
    // [0, active) prefix of each capacity-sized row set is live.
    if(mh1_last_walk_&&mh1_compact_graph_!=nullptr) {
        const auto& compact=*mh1_compact_graph_;
        const std::size_t nodes=compact.evaluated_num_nodes;
        const std::size_t capacity=compact.evaluated_capacity;
        auto flat_i32=[](const Kokkos::View<std::int32_t*>& v) {
            if(v.span()==0) return std::vector<std::int32_t>{};
            const auto host=Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(),v);
            return std::vector<std::int32_t>(
                host.data(),host.data()+host.size());
        };
        auto flat_i64=[](const Kokkos::View<std::int64_t*>& v) {
            if(v.span()==0) return std::vector<std::int64_t>{};
            const auto host=Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(),v);
            return std::vector<std::int64_t>(
                host.data(),host.data()+host.size());
        };
        // The workspace is growth-only, so every row set may be larger than
        // this evaluation's graph; publish only the logical extent.
        auto logical_i32=[&](const std::vector<std::int32_t>& v,
                              const std::size_t count) {
            return std::vector<std::int32_t>(v.begin(),
                v.begin()+static_cast<std::ptrdiff_t>(
                    std::min(count,v.size())));
        };
        auto logical_i64=[&](const std::vector<std::int64_t>& v,
                              const std::size_t count) {
            return std::vector<std::int64_t>(v.begin(),
                v.begin()+static_cast<std::ptrdiff_t>(
                    std::min(count,v.size())));
        };
        auto logical_scalar=[&](const std::vector<Precision>& v,
                                 const std::size_t count) {
            return std::vector<Precision>(v.begin(),
                v.begin()+static_cast<std::ptrdiff_t>(
                    std::min(count,v.size())));
        };
        auto logical_double=[&](const std::vector<double>& v,
                                 const std::size_t count) {
            return std::vector<double>(v.begin(),
                v.begin()+static_cast<std::ptrdiff_t>(
                    std::min(count,v.size())));
        };
        const auto receiver_offsets=logical_i32(
            flat_i32(compact.receiver_offsets),nodes+1);
        result["compact_capacity"]=
            static_cast<std::int64_t>(capacity);
        result["compact_num_nodes"]=
            static_cast<std::int64_t>(nodes);
        result["compact_harmonics_extent"]={
            static_cast<std::int64_t>(capacity),
            static_cast<std::int64_t>(compact.harmonics_extent)};
        result["compact_active_edges"]=receiver_offsets.empty()
            ?std::int64_t{0}
            :static_cast<std::int64_t>(receiver_offsets.back());
        result["compact_receiver_offsets"]=receiver_offsets;
        result["compact_active_counts"]=logical_i32(
            flat_i32(compact.active_counts),nodes);
        result["compact_candidate_offsets"]=logical_i32(
            flat_i32(compact.candidate_offsets),nodes+1);
        result["compact_sources"]=logical_i32(
            flat_i32(compact.sources),capacity);
        result["compact_neigh_types"]=logical_i32(
            flat_i32(compact.neigh_types),capacity);
        // The additive pair-type segmentation: per-(receiver, source species)
        // offsets/counts and the type-sorted compact edge stream. The terminal
        // species slot of each receiver is zero and its offset closes the
        // receiver's compact range.
        const std::size_t type_stride=compact.evaluated_type_count+1;
        result["compact_type_count"]=
            static_cast<std::int64_t>(compact.evaluated_type_count);
        result["compact_type_offsets"]=logical_i32(
            flat_i32(compact.type_offsets),nodes*type_stride);
        result["compact_type_counts"]=logical_i32(
            flat_i32(compact.type_counts),nodes*type_stride);
        result["compact_type_edges"]=logical_i32(
            flat_i32(compact.type_edges),capacity);
        result["compact_node_types"]=logical_i32(
            flat_i32(compact.node_types),nodes);
        result["compact_global_node_types"]=logical_i32(
            flat_i32(compact.global_node_types),nodes);
        result["compact_global_neigh_types"]=logical_i32(
            flat_i32(compact.global_neigh_types),capacity);
        result["compact_candidate_of_edge"]=logical_i64(
            flat_i64(compact.candidate_of_edge),capacity);
        result["compact_radius"]=logical_double(
            flat_double(compact.radius),capacity);
        result["compact_unit_xyz"]=logical_scalar(
            flat1(compact.unit_xyz),3*capacity);
        result["compact_harmonics"]=logical_scalar(
            flat1(compact.harmonics),capacity*compact.harmonics_extent);
    }
    result["product_elements"]=flat_int(product_elements);
    result["layers"]=nlohmann::json::array();
    for(const auto& state : states) {
        nlohmann::json entry;
        entry["up"]=flat2_mut(state.up);
        entry["up_extent"]={state.up.extent(0),state.up.extent(1)};
        entry["messages"]=flat2_mut(state.messages);
        entry["messages_extent"]={state.messages.extent(0),state.messages.extent(1)};
        entry["weights"]=flat2_mut(state.weights);
        entry["weights_extent"]={state.weights.extent(0),state.weights.extent(1)};
        entry["densities"]=flat1(state.densities);
        entry["execution_input_ir_mul"]=flat2_mut(state.execution_input_ir_mul);
        entry["execution_output_ir_mul"]=flat2_mut(state.execution_output_ir_mul);
        entry["density_matrix"]=flat2_mut(state.density_matrix);
        entry["execution_graph_embedding"]=flat2_mut(state.execution_graph_embedding);
        entry["execution_graph_embedding_extent"]={
            state.execution_graph_embedding.extent(0),
            state.execution_graph_embedding.extent(1)};
        result["layers"].push_back(std::move(entry));
    }
    nlohmann::json runtime_layers=nlohmann::json::array();
    for(const auto& runtime : execution_mh1_node_runtime) {
        nlohmann::json entry;
        entry["pre_gate"]=flat2_mut(runtime.pre_gate);
        entry["pre_gate_extent"]={runtime.pre_gate.extent(0),runtime.pre_gate.extent(1)};
        entry["gated"]=flat2_mut(runtime.gated);
        entry["gated_extent"]={runtime.gated.extent(0),runtime.gated.extent(1)};
        entry["interaction_output"]=flat2_mut(runtime.interaction_output);
        entry["interaction_output_extent"]={
            runtime.interaction_output.extent(0),
            runtime.interaction_output.extent(1)};
        entry["residual"]=flat2_mut(runtime.residual);
        runtime_layers.push_back(std::move(entry));
    }
    result["node_runtime"]=std::move(runtime_layers);
    return result;
}

template<typename Precision>
nlohmann::json MaceBackboneKokkosT<Precision>::mh1_pipeline_node_parameter_packs()
{
    prepare_execution_mh1_node_runtime_parameters();
    const auto host_values=[this](const Kokkos::View<Precision*>& view) {
        if(view.data()==nullptr) return std::vector<Precision>{};
        const auto host=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),view);
        return std::vector<Precision>(host.data(),host.data()+host.size());
    };
    nlohmann::json result;
    result["node_embedding_parameters"]=static_cast<std::int64_t>(
        node_embedding.runtime_parameters_ir_mul().size());
    result["layers"]=nlohmann::json::array();
    for(const auto& runtime : execution_mh1_node_runtime) {
        nlohmann::json entry;
        entry["linear_parameters"]=host_values(runtime.linear_parameters);
        entry["product_parameters"]=host_values(runtime.product_parameters);
        entry["readout_parameters"]=host_values(runtime.readout_parameters);
        result["layers"].push_back(std::move(entry));
    }
    return result;
}

template<typename Precision>
Kokkos::View<const Precision**,Kokkos::LayoutRight,Kokkos::HostSpace>
MaceBackboneKokkosT<Precision>::compute_mh1_pipeline_harmonics(
    Kokkos::View<const double*> xyz)
{
    // The bundle walk needs values only. On CUDA, write SpheriCart directly
    // into the staged edge table and preserve the whole-module normalization.
    // Host, HIP, and whole-module paths retain the existing gradient-capable
    // compute_Y route and its host-mirror contract.
    const std::size_t edges=xyz.extent(0)/3;
    ensure_view(edge_harmonics,edge_harmonics_storage,edges,num_lm);
#if defined(SYMMETRIX_SPHERICART_CUDA)
    if constexpr(!std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>) {
        if(xyz.extent(0)%3!=0)
            throw std::invalid_argument(
                "Spherical-harmonic coordinates must have a multiple-of-three extent.");
        if(edges>static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error(
                "Spherical-harmonic edge count exceeds the 32-bit graph ABI.");
        ensure_view(xyz_shuffled,xyz_shuffled_storage,3*edges);
        const auto execution_space=Kokkos::DefaultExecutionSpace();
        auto shuffled=xyz_shuffled;
        Kokkos::parallel_for(
            "nonlinear shuffle xyz",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(execution_space,0,edges),
            KOKKOS_LAMBDA(const std::size_t edge) {
                shuffled(3*edge)=xyz(3*edge+2);
                shuffled(3*edge+1)=xyz(3*edge);
                shuffled(3*edge+2)=xyz(3*edge+1);
            });
        spherical_harmonics_state->calculator.compute(
            xyz_shuffled.data(),edges,edge_harmonics.data(),
            symmetrix::native_device_stream(execution_space));
        if(edges>0)++execution_sphericart_launches;
        auto local_harmonics=edge_harmonics;
        const int local_num_lm=num_lm;
        const Precision factor=Precision(2)*Precision(std::sqrt(M_PI));
        Kokkos::parallel_for(
            "nonlinear normalize staged harmonics",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(execution_space,0,edges),
            KOKKOS_LAMBDA(const std::size_t edge) {
                for(int lm=0;lm<local_num_lm;++lm)
                    local_harmonics(edge,lm)*=factor;
            });
        return {};
    }
#endif
    compute_Y(xyz,Kokkos::View<const double*>(),false,false);
    auto local_harmonics=edge_harmonics;
    auto flat_y=Y;
    const int local_num_lm=num_lm;
    Kokkos::parallel_for(
        "MH-1 pipeline harmonics projection",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, std::size_t>(0,edges),
        KOKKOS_LAMBDA(const std::size_t edge) {
            for(int lm=0;lm<local_num_lm;++lm)
                local_harmonics(edge,lm)=flat_y(edge*local_num_lm+lm);
        });
    Kokkos::fence("MH-1 pipeline harmonics projection");
    if constexpr(std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>)
        return Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),local_harmonics);
    return {};
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Readout::set_e3_linear_backend(
    const std::string& backend)
{
    linear.set_backend(backend);
    linear_1.set_backend(backend);
    linear_mid.set_backend(backend);
    linear_2.set_backend(backend);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Readout::set_e3_linear_workspace(
    const std::shared_ptr<typename E3LinearKokkosT<Precision>::Workspace>& workspace)
{
    linear.set_workspace(workspace);
    linear_1.set_workspace(workspace);
    linear_mid.set_workspace(workspace);
    linear_2.set_workspace(workspace);
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::Readout::linear_workspace_bytes() const
{
    return linear.workspace_bytes()+linear_1.workspace_bytes()
        +linear_mid.workspace_bytes()+linear_2.workspace_bytes();
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::Readout::supports_portable_scalar_schedule()
    const
{
    constexpr int maximum_hidden=8;
    if(!nonlinear&&!bias)
        return linear.supports_scalar_dense_plan()
            &&linear.output_dimension()==1;
    return linear_1.supports_scalar_dense_plan()
        &&linear_2.supports_scalar_dense_plan()
        &&linear_1.output_dimension()>0
        &&linear_1.output_dimension()<=maximum_hidden
        &&linear_2.input_dimension()==linear_1.output_dimension()
        &&linear_2.output_dimension()==1
        &&(!bias||(linear_mid.supports_scalar_dense_plan()
            &&linear_mid.input_dimension()==linear_1.output_dimension()
            &&linear_mid.output_dimension()==linear_1.output_dimension()));
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Readout::evaluate_portable_scalar(
    Kokkos::View<const Precision**,Kokkos::LayoutRight> input,
    Kokkos::View<Precision*> output)
{
    if(!supports_portable_scalar_schedule()
        ||output.extent(0)!=input.extent(0))
        throw std::invalid_argument(
            "Portable scalar readout dimensions are inconsistent.");
    if(!nonlinear&&!bias) {
        const auto plan=linear.scalar_dense_plan();
        Kokkos::parallel_for("mh1 portable scalar readout",input.extent(0),
            KOKKOS_LAMBDA(const int sample) {
                Precision value=Precision(0);
                for(int source=0;source<plan.input_size;++source)
                    value+=plan.path_weight*plan.weights(source)
                        *input(sample,source);
                if(plan.bias.size()) value+=plan.bias(0);
                output(sample)=value*plan.output_mask(0);
            });
        return;
    }

    const auto first=linear_1.scalar_dense_plan();
    const auto middle=bias?linear_mid.scalar_dense_plan():
        typename E3LinearKokkosT<Precision>::ScalarDensePlan{};
    const auto last=linear_2.scalar_dense_plan();
    const int hidden_dimension=first.output_size;
    ensure_view(hidden,hidden_storage,input.extent(0),hidden_dimension);
    ensure_view(activated,activated_storage,input.extent(0),hidden_dimension);
    ensure_view(result,result_storage,input.extent(0),1);
    auto retained_hidden=hidden;
    auto retained_activated=activated;
    auto retained_result=result;
    const Precision constant=activation_constant;
    const bool use_middle=bias;
    Kokkos::parallel_for("mh1 portable nonlinear scalar readout",input.extent(0),
        KOKKOS_LAMBDA(const int sample) {
            Precision first_hidden[8];
            Precision first_activated[8];
            for(int target=0;target<hidden_dimension;++target) {
                Precision value=Precision(0);
                for(int source=0;source<first.input_size;++source)
                    value+=first.path_weight
                        *first.weights(source*hidden_dimension+target)
                        *input(sample,source);
                if(first.bias.size()) value+=first.bias(target);
                value*=first.output_mask(target);
                first_hidden[target]=value;
                first_activated[target]=constant*value
                    /(Precision(1)+Kokkos::exp(-value));
            }
            if(use_middle) {
                for(int target=0;target<hidden_dimension;++target) {
                    Precision value=Precision(0);
                    for(int source=0;source<hidden_dimension;++source)
                        value+=middle.path_weight
                            *middle.weights(source*hidden_dimension+target)
                            *first_activated[source];
                    if(middle.bias.size()) value+=middle.bias(target);
                    value*=middle.output_mask(target);
                    retained_hidden(sample,target)=value;
                    retained_activated(sample,target)=constant*value
                        /(Precision(1)+Kokkos::exp(-value));
                }
            } else
                for(int target=0;target<hidden_dimension;++target) {
                    retained_hidden(sample,target)=first_hidden[target];
                    retained_activated(sample,target)=first_activated[target];
                }
            Precision value=Precision(0);
            for(int source=0;source<hidden_dimension;++source)
                value+=last.path_weight*last.weights(source)
                    *retained_activated(sample,source);
            if(last.bias.size()) value+=last.bias(0);
            value*=last.output_mask(0);
            retained_result(sample,0)=value;
            output(sample)=value;
        });
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Readout::evaluate(Kokkos::View<const Precision**,Kokkos::LayoutRight> input,Kokkos::View<Precision*> output)
{
    ensure_view(result,result_storage,input.extent(0),1);
    if(!nonlinear&&!bias){linear.evaluate(input,result);ordered_kokkos_deep_copy(output,Kokkos::subview(result,Kokkos::ALL,0));return;}
    const int hidden_dimension=linear_1.output_dimension();
    ensure_view(hidden,hidden_storage,input.extent(0),hidden_dimension);
    ensure_view(activated,activated_storage,input.extent(0),hidden_dimension);
    auto local_hidden=hidden;auto local_activated=activated;
    const Precision constant=activation_constant;
    const auto silu_forward=[&](Kokkos::View<Precision**,Kokkos::LayoutRight> pre_activation,Kokkos::View<Precision**,Kokkos::LayoutRight> output_view) {
        Kokkos::parallel_for("readout silu",pre_activation.size(),KOKKOS_LAMBDA(std::size_t flat){const std::size_t i=flat/pre_activation.extent(1);const int j=flat%pre_activation.extent(1);const Precision x=pre_activation(i,j);output_view(i,j)=constant*x/(Precision(1)+Kokkos::exp(-x));});
    };
    linear_1.evaluate(input,hidden);silu_forward(local_hidden,local_activated);
    if(bias) {
        // The bias variant's second hidden layer, over the same scratch pair:
        // silu(linear_mid(silu(linear_1(x)))).  ``hidden`` then holds h2, the
        // second activation's pre-activation, which the reverse consumes.
        linear_mid.evaluate(activated,hidden);silu_forward(local_hidden,local_activated);
    }
    linear_2.evaluate(activated,result);ordered_kokkos_deep_copy(output,Kokkos::subview(result,Kokkos::ALL,0));
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Readout::reverse(Kokkos::View<const Precision**,Kokkos::LayoutRight> input,Precision scale_value,Kokkos::View<Precision**,Kokkos::LayoutRight> input_adjoint)
{
    ensure_view(seed,seed_storage,input.extent(0),1);ordered_kokkos_deep_copy(seed,scale_value);
    if(!nonlinear&&!bias){linear.reverse(seed,input_adjoint);return;}
    const int hidden_dimension=linear_1.output_dimension();
    ensure_view(hidden,hidden_storage,input.extent(0),hidden_dimension);
    ensure_view(activated_adj,activated_adj_storage,input.extent(0),hidden_dimension);
    ensure_view(hidden_adj,hidden_adj_storage,input.extent(0),hidden_dimension);
    auto local_activated_adj=activated_adj;auto local_hidden_adj=hidden_adj;
    const Precision constant=activation_constant;
    // Each activation's derivative applied to its output's adjoint: the second
    // activation's into the first activation's adjoint slot, the first's into
    // the middle linear's input adjoint.
    const auto silu_reverse=[&](Kokkos::View<Precision**,Kokkos::LayoutRight> pre_activation,Kokkos::View<Precision**,Kokkos::LayoutRight> source,Kokkos::View<Precision**,Kokkos::LayoutRight> output_view) {
        Kokkos::parallel_for("reverse readout silu",pre_activation.size(),KOKKOS_LAMBDA(std::size_t flat){const std::size_t i=flat/pre_activation.extent(1);const int j=flat%pre_activation.extent(1);const Precision x=pre_activation(i,j),probability=Precision(1)/(Precision(1)+Kokkos::exp(-x));output_view(i,j)=source(i,j)*constant*(probability+x*probability*(Precision(1)-probability));});
    };
    linear_2.reverse(seed,activated_adj);
    if(bias) {
        // The bias variant's forward reused both scratch views, so its reverse
        // walks back layer by layer: the second activation consumes the
        // retained h2 (``hidden``), the middle linear's transpose gives the
        // first activation's adjoint, and the first activation's
        // pre-activation h1 is recomputed from the input -- the same linear
        // forward the retained path skipped, and exact.
        silu_reverse(hidden,local_activated_adj,local_hidden_adj);   // h2 -> hidden_adj
        linear_mid.reverse(hidden_adj,activated_adj);                // a1 adjoint
        linear_1.evaluate(input,hidden);                             // recompute h1
        silu_reverse(hidden,local_activated_adj,local_hidden_adj);   // h1 -> hidden_adj
        linear_1.reverse(hidden_adj,input_adjoint);
        return;
    }
    silu_reverse(hidden,local_activated_adj,local_hidden_adj);
    linear_1.reverse(hidden_adj,input_adjoint);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::Readout::reverse_portable_scalar(
    Kokkos::View<const Precision**,Kokkos::LayoutRight> input,
    const Precision scale_value,
    Kokkos::View<Precision**,Kokkos::LayoutRight> input_adjoint)
{
    if(!supports_portable_scalar_schedule()
        ||input_adjoint.extent(0)!=input.extent(0)
        ||input_adjoint.extent(1)!=input.extent(1))
        throw std::invalid_argument(
            "Portable scalar readout reverse dimensions are inconsistent.");
    if(!nonlinear&&!bias) {
        const auto plan=linear.scalar_dense_plan();
        const int full_input_size=input.extent(1);
        Kokkos::parallel_for("mh1 portable scalar readout reverse",
            input.extent(0),KOKKOS_LAMBDA(const int sample) {
                for(int source=0;source<full_input_size;++source)
                    input_adjoint(sample,source)=source<plan.input_size
                        ?scale_value*plan.output_mask(0)*plan.path_weight
                            *plan.weights(source)
                        :Precision(0);
            });
        return;
    }

    const auto first=linear_1.scalar_dense_plan();
    const auto middle=bias?linear_mid.scalar_dense_plan():
        typename E3LinearKokkosT<Precision>::ScalarDensePlan{};
    const auto last=linear_2.scalar_dense_plan();
    const int hidden_dimension=first.output_size;
    auto retained_hidden=hidden;
    const Precision constant=activation_constant;
    const bool use_middle=bias;
    Kokkos::parallel_for("mh1 portable nonlinear scalar readout reverse",
        input.extent(0),KOKKOS_LAMBDA(const int sample) {
            Precision first_hidden[8];
            Precision first_activated[8];
            Precision hidden_adjoint[8];
            Precision activated_adjoint[8];
            for(int target=0;target<hidden_dimension;++target) {
                Precision value=Precision(0);
                for(int source=0;source<first.input_size;++source)
                    value+=first.path_weight
                        *first.weights(source*hidden_dimension+target)
                        *input(sample,source);
                if(first.bias.size()) value+=first.bias(target);
                value*=first.output_mask(target);
                first_hidden[target]=value;
                first_activated[target]=constant*value
                    /(Precision(1)+Kokkos::exp(-value));
                activated_adjoint[target]=scale_value*last.output_mask(0)
                    *last.path_weight*last.weights(target);
            }
            if(use_middle) {
                for(int target=0;target<hidden_dimension;++target) {
                    const Precision value=retained_hidden(sample,target);
                    const Precision probability=Precision(1)
                        /(Precision(1)+Kokkos::exp(-value));
                    hidden_adjoint[target]=activated_adjoint[target]*constant
                        *(probability+value*probability
                            *(Precision(1)-probability));
                }
                for(int source=0;source<hidden_dimension;++source) {
                    Precision value=Precision(0);
                    for(int target=0;target<hidden_dimension;++target)
                        value+=middle.path_weight
                            *middle.weights(source*hidden_dimension+target)
                            *middle.output_mask(target)*hidden_adjoint[target];
                    activated_adjoint[source]=value;
                }
            }
            for(int target=0;target<hidden_dimension;++target) {
                const Precision value=first_hidden[target];
                const Precision probability=Precision(1)
                    /(Precision(1)+Kokkos::exp(-value));
                hidden_adjoint[target]=activated_adjoint[target]*constant
                    *(probability+value*probability
                        *(Precision(1)-probability));
            }
            for(int source=0;source<first.input_size;++source) {
                Precision value=Precision(0);
                for(int target=0;target<hidden_dimension;++target)
                    value+=first.path_weight
                        *first.weights(source*hidden_dimension+target)
                        *first.output_mask(target)*hidden_adjoint[target];
                input_adjoint(sample,source)=value;
            }
            for(int source=first.input_size;
                source<static_cast<int>(input.extent(1));++source)
                input_adjoint(sample,source)=Precision(0);
        });
}

#elif SYMMETRIX_MACE_NONLINEAR_KOKKOS_PART == 2

template<typename Precision>
MaceBackboneKokkosT<Precision>::MaceBackboneKokkosT(
    const std::string& filename, const std::string& requested_head)
    :MaceBackboneKokkosT(select_prediction_head(
        load_model_json(filename), requested_head),MaceBackboneSchema::mh1)
{
    mh1_model_filename_=filename;
}

template<typename Precision>
MaceBackboneKokkosT<Precision>::MaceBackboneKokkosT(
    const std::string& filename, const std::string& requested_head,
    const MaceBackboneSchema schema,const bool require_fast_float_path)
    :MaceBackboneKokkosT(select_prediction_head(
        load_model_json(filename), requested_head),schema,
        require_fast_float_path)
{
    mh1_model_filename_=filename;
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::streamed_edges_mode() const
{
    return execution_mode_name(streamed_edges);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_mh1_edge_executor(std::string executor)
{
    if(executor!="mlp_reference"&&executor!="pair_spline_v1")
        throw std::invalid_argument(
            "MH-1 edge executor must be 'mlp_reference' or 'pair_spline_v1'.");
    if(executor=="pair_spline_v1") {
        if(!mh1_pair_spline_ready_)
            throw std::invalid_argument(
                "MH-1 pair_spline_v1 is unavailable for this model or backend.");
    }
    if(executor==mh1_edge_executor_)return;
    Kokkos::fence("MACE_Nonlinear MH-1 edge-executor transition");
    invalidate_factorized_prepared_graph();
    execution_source_schedule_dirty=true;
    mh1_edge_executor_=std::move(executor);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_mh1_portable_final_layer(
    const bool enabled)
{
    if(enabled&&!mh1_portable_final_layer_ready_)
        throw std::invalid_argument(
            "The block-aware portable MH-1 final-layer schedule is unavailable.");
    if(enabled==mh1_portable_final_layer_enabled_) return;
    Kokkos::fence("MACE_Nonlinear portable final-layer transition");
    mh1_portable_final_layer_enabled_=enabled;
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::selected_execution_mh1_node_arena_tile_rows()
    const
{
    if(execution_mh1_node_arena_tile_rows_override_>0)
        return execution_mh1_node_arena_tile_rows_override_;
    if(execution_mh1_node_arena_policy_=="capacity-v1")
        return execution_mh1_node_arena_tile_rows_selected_;
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
        return ExecutionMH1NodeRuntime::cuda_throughput_tile_rows;
#endif
    return ExecutionMH1NodeRuntime::minimum_capacity_tile_rows;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::execution_mh1_node_arena_bytes_for_rows(
    const int num_nodes,const int tile_rows) const
{
    if(num_nodes<0||tile_rows<=0)
        throw std::invalid_argument(
            "Execution MH-1 node arena sizing requires non-negative nodes and "
            "positive tile rows.");
    std::size_t elements=0;
    for(int layer=0;layer<static_cast<int>(execution_mh1_node_runtime.size());
        ++layer) {
        const auto& runtime=execution_mh1_node_runtime.at(layer);
        if(runtime.arena_dimension<=0)
            throw std::logic_error(
                "Execution MH-1 node arena layout has not been admitted.");
        const auto& interaction=interactions.at(layer);
        const std::size_t residual=static_cast<std::size_t>(
            interaction.linear_res.output_dimension());
        const std::size_t gated=static_cast<std::size_t>(
            interaction.gate.output_size);
        const std::size_t interaction_output=static_cast<std::size_t>(
            interaction.linear_2.output_dimension());
        const std::size_t contraction_output=static_cast<std::size_t>(
            products.at(layer).output_linear().input_dimension());
        const std::size_t columns=static_cast<std::size_t>(runtime.arena_dimension)
            +5*residual+2*gated+2*interaction_output+2*contraction_output;
        const std::size_t rows=static_cast<std::size_t>(
            std::min(num_nodes,tile_rows));
        if(columns!=0&&rows>std::numeric_limits<std::size_t>::max()/columns)
            throw std::overflow_error(
                "Execution MH-1 node arena element count exceeds size_t.");
        const std::size_t layer_elements=rows*columns;
        if(layer_elements>std::numeric_limits<std::size_t>::max()-elements)
            throw std::overflow_error(
                "Execution MH-1 node arena element count exceeds size_t.");
        elements+=layer_elements;
    }
    if(elements>std::numeric_limits<std::size_t>::max()/sizeof(Precision))
        throw std::overflow_error(
            "Execution MH-1 node arena byte count exceeds size_t.");
    return elements*sizeof(Precision);
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::
    select_execution_mh1_capacity_node_arena_tile_rows(const int num_nodes) const
{
    std::size_t free_bytes=execution_geometry_device_free_;
    std::size_t total_bytes=execution_geometry_device_total_;
    bool memory_info_available=execution_geometry_memory_info_override_;
#ifdef KOKKOS_ENABLE_CUDA
    if(!memory_info_available) {
        ExecutionMH1CudaDeviceGuard device_guard(
            execution_mh1_device_ordinal(factorized_execution_space));
        memory_info_available=
            cudaMemGetInfo(&free_bytes,&total_bytes)==cudaSuccess;
    }
#endif
    if(!memory_info_available)
        return ExecutionMH1NodeRuntime::default_capacity_tile_rows;

    constexpr std::size_t minimum_reserve=std::size_t(512)*1024*1024;
    const std::size_t reserve=std::max(minimum_reserve,total_bytes/20);
    std::size_t current_bytes=0;
    for(const auto& runtime:execution_mh1_node_runtime) {
        const std::size_t bytes=runtime.arena_bytes();
        if(bytes>std::numeric_limits<std::size_t>::max()-current_bytes)
            throw std::overflow_error(
                "Execution MH-1 current node arena byte count exceeds size_t.");
        current_bytes+=bytes;
    }
    const std::size_t allocated=total_bytes-free_bytes;
    const std::size_t reclaimable=current_bytes>allocated
        ?total_bytes:free_bytes+current_bytes;
    const std::size_t available_bytes=reclaimable>reserve
        ?reclaimable-reserve:0;
    for(const int candidate:
        ExecutionMH1NodeRuntime::capacity_tile_row_candidates) {
        const std::size_t candidate_bytes=
            execution_mh1_node_arena_bytes_for_rows(num_nodes,candidate);
        if(candidate_bytes<=available_bytes)return candidate;
    }
    const std::size_t minimum_bytes=execution_mh1_node_arena_bytes_for_rows(
        num_nodes,ExecutionMH1NodeRuntime::minimum_capacity_tile_rows);
    throw std::runtime_error(
        "MH-1 capacity node arena requires at least "+
        std::to_string(minimum_bytes)+" bytes for "+std::to_string(num_nodes)+
        " nodes, but only "+std::to_string(available_bytes)+
        " bytes are available after the "+std::to_string(reserve)+
        "-byte device reserve (free="+std::to_string(free_bytes)+
        ", total="+std::to_string(total_bytes)+").");
}

template<typename Precision>
std::array<std::size_t,2>
MaceBackboneKokkosT<Precision>::execution_geometry_device_memory() const
{
    std::size_t free_bytes=execution_geometry_device_free_;
    std::size_t total_bytes=execution_geometry_device_total_;
    bool memory_info_available=execution_geometry_memory_info_override_;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if(!memory_info_available) {
        ExecutionMH1CudaDeviceGuard device_guard(
            execution_mh1_device_ordinal(factorized_execution_space));
#ifdef KOKKOS_ENABLE_CUDA
        memory_info_available=
            cudaMemGetInfo(&free_bytes,&total_bytes)==cudaSuccess;
#else
        memory_info_available=
            hipMemGetInfo(&free_bytes,&total_bytes)==hipSuccess;
#endif
    }
#endif
    if(!memory_info_available)
        return {0,0};
    return {free_bytes,total_bytes};
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::apply_execution_mh1_node_arena_tile_rows()
{
    const int rows=selected_execution_mh1_node_arena_tile_rows();
    for(auto& runtime:execution_mh1_node_runtime) {
        runtime.tile_rows=rows;
        runtime.arena={};
        runtime.residual={};
        runtime.linear_1_output={};
        runtime.pre_gate={};
        runtime.gated={};
        runtime.interaction_output={};
        runtime.interaction_adjoint={};
        runtime.gated_adjoint={};
        runtime.pre_gate_adjoint={};
        runtime.linear_1_adjoint={};
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_execution_mh1_node_arena_policy(
    std::string policy)
{
    if(policy!="throughput-v1"&&policy!="capacity-v1")
        throw std::invalid_argument(
            "Execution MH-1 node arena policy must be 'throughput-v1' or "
            "'capacity-v1'.");
    factorized_execution_space.fence("Set Execution MH-1 node arena policy");
    execution_mh1_node_arena_policy_=std::move(policy);
    execution_mh1_node_arena_tile_rows_override_=0;
    execution_mh1_node_arena_tile_rows_selected_=
        execution_mh1_node_arena_policy_=="capacity-v1"
        ?ExecutionMH1NodeRuntime::minimum_capacity_tile_rows
        :ExecutionMH1NodeRuntime::cuda_throughput_tile_rows;
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
        if(execution_mh1_node_arena_policy_=="capacity-v1")
            execution_mh1_node_arena_tile_rows_selected_=
                ExecutionMH1NodeRuntime::default_capacity_tile_rows;
#endif
    apply_execution_mh1_node_arena_tile_rows();
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::execution_mh1_node_arena_tile_rows() const
{
    return selected_execution_mh1_node_arena_tile_rows();
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>
    ::set_execution_mh1_node_arena_tile_rows_for_testing(const int rows)
{
    if(rows<=0)
        throw std::invalid_argument(
            "Execution MH-1 node arena tile rows must be positive.");
    factorized_execution_space.fence(
        "Set Execution MH-1 node arena test tile rows");
    execution_mh1_node_arena_tile_rows_override_=rows;
    apply_execution_mh1_node_arena_tile_rows();
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::supports_factorized() const
{
    if(!mh1_fast_path||interactions.empty())return false;
    return std::all_of(
        interactions.begin(),interactions.end(),[&](const auto& interaction) {
            if(!interaction.convolution.supports_execution_uvu()
                ||!interaction.convolution_weights
                    .supports_final_linear_factorization(num_bessel))
                return false;
            const auto weight=
                interaction.convolution_weights.final_linear_weight(num_bessel);
            const auto bias=interaction.convolution_weights.final_linear_bias();
            return weight.extent_int(0)==interaction.convolution.weight_size()
                &&weight.extent_int(1)==interaction.convolution_weights
                    .prefix_output_size(num_bessel)
                &&(bias.extent_int(0)==0
                    ||bias.extent_int(0)==interaction.convolution.weight_size());
        });
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_execution_mh1_contract_identity(
    std::string tag,std::string generation_fingerprint,
    std::string semantic_fingerprint,std::string structure_fingerprint,
    const std::uint32_t interaction_count)
{
    if(tag!="symmetrix.execution.mh1_uvu/1"
        &&tag!="symmetrix.execution.mh1_uvu/2"
        &&tag!="symmetrix.execution.mh1_uvu/3")
        throw std::invalid_argument("Execution MH-1 contract tag is unsupported.");
    const auto valid_fingerprint=[](const std::string& value) {
        constexpr std::string_view prefix="sha256:";
        return std::string_view(value).starts_with(prefix)
            &&value.size()==prefix.size()+64
            &&std::all_of(
                value.begin()+static_cast<std::ptrdiff_t>(prefix.size()),
                value.end(),[](const unsigned char character) {
                    return (character>='0'&&character<='9')
                        ||(character>='a'&&character<='f');
                });
    };
    if(!valid_fingerprint(generation_fingerprint)
        ||!valid_fingerprint(semantic_fingerprint)
        ||!valid_fingerprint(structure_fingerprint))
        throw std::invalid_argument(
            "Execution MH-1 contract fingerprints are malformed.");
    if(jit_mh1_host_plugin_v7_ready()||jit_mh1_cuda_plugin_v5_ready())
        throw std::logic_error(
            "Execution MH-1 contract identity cannot change after plugin loading.");
    execution_mh1_has_model_contract=true;
    execution_mh1_contract_interaction_count=interaction_count;
    execution_mh1_model_generation_fingerprint=
        std::move(generation_fingerprint);
    execution_mh1_model_semantic_fingerprint=std::move(semantic_fingerprint);
    execution_mh1_model_structure_fingerprint=std::move(structure_fingerprint);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_execution_mh1_v4_contract_identity(
    std::string tag,std::string generation_fingerprint,
    std::string semantic_fingerprint,std::string structure_fingerprint,
    std::string runtime_layout_fingerprint,
    const std::uint32_t interaction_count)
{
    if(tag!="symmetrix.execution.mh1_uvu/4")
        throw std::invalid_argument("Execution MH-1 v4 contract tag is unsupported.");
    const auto valid_fingerprint=[](const std::string& value) {
        constexpr std::string_view prefix="sha256:";
        return std::string_view(value).starts_with(prefix)
            &&value.size()==prefix.size()+64
            &&std::all_of(
                value.begin()+static_cast<std::ptrdiff_t>(prefix.size()),
                value.end(),[](const unsigned char character) {
                    return (character>='0'&&character<='9')
                        ||(character>='a'&&character<='f');
                });
    };
    if(!valid_fingerprint(generation_fingerprint)
        ||!valid_fingerprint(semantic_fingerprint)
        ||!valid_fingerprint(structure_fingerprint)
        ||!valid_fingerprint(runtime_layout_fingerprint))
        throw std::invalid_argument(
            "Execution MH-1 v4 contract fingerprints are malformed.");
    if(jit_mh1_host_plugin_v7_ready()||jit_mh1_cuda_plugin_v5_ready())
        throw std::logic_error(
            "Execution MH-1 v4 contract identity cannot change after plugin loading.");
    execution_mh1_has_model_contract_v4=true;
    execution_mh1_contract_interaction_count=interaction_count;
    execution_mh1_model_generation_fingerprint_v4=
        std::move(generation_fingerprint);
    execution_mh1_model_semantic_fingerprint_v4=std::move(semantic_fingerprint);
    execution_mh1_model_structure_fingerprint_v4=std::move(structure_fingerprint);
    execution_mh1_model_runtime_layout_fingerprint_v4=
        std::move(runtime_layout_fingerprint);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_host_plugin(
    std::string path)
{
    if constexpr(!std::is_same_v<Precision,float>)
        throw std::invalid_argument(
            "Execution MH-1 host plugins require float32 model execution.");
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
        throw std::invalid_argument(
            "Execution MH-1 host plugins require a host Kokkos execution space.");
#endif
    if(!execution_mh1_has_model_contract||!supports_factorized())
        throw std::invalid_argument(
            "Execution MH-1 host plugins require a validated two-interaction contract.");
    constexpr std::string_view prefix="sha256:";
    if(!std::string_view(execution_mh1_model_generation_fingerprint)
            .starts_with(prefix)
        ||execution_mh1_model_generation_fingerprint.size()<prefix.size()+16)
        throw std::invalid_argument(
            "Execution MH-1 generation fingerprint is malformed.");
    const std::string artifact_id=
        symmetrix::execution::jit_manifest_artifact_id(path);
    const std::uint32_t capabilities=
        SYMMETRIX_JIT_MH1_HOST_FORWARD_OWNER_V3
        |SYMMETRIX_JIT_MH1_HOST_SOURCE_REVERSE_OWNER_V3
        |SYMMETRIX_JIT_MH1_HOST_EDGE_REVERSE_OWNER_V3
        |SYMMETRIX_JIT_MH1_HOST_GRAPH_WIDE_V3
        |SYMMETRIX_JIT_MH1_HOST_IR_MUL_FEATURES_V3
        |SYMMETRIX_JIT_MH1_HOST_CONDITIONING_OWNER_V3;
    symmetrix::execution::MH1HostPluginExpectation expectation;
    expectation.artifact_id=artifact_id;
    expectation.generation_fingerprint=
        execution_mh1_model_generation_fingerprint;
    expectation.semantic_fingerprint=execution_mh1_model_semantic_fingerprint;
    expectation.structure_fingerprint=execution_mh1_model_structure_fingerprint;
    expectation.interaction_count=execution_mh1_contract_interaction_count;
    expectation.required_capabilities=capabilities;
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        const auto& interaction=interactions.at(layer);
        auto& extent=expectation.interactions.at(layer);
        extent.input_1_dimension=interaction.convolution.input_1_dimension();
        extent.input_2_dimension=interaction.convolution.input_2_dimension();
        extent.output_dimension=interaction.convolution.output_dimension();
        extent.weight_size=interaction.convolution.weight_size();
        extent.phi_dimension=interaction.convolution_weights
            .prefix_output_size(num_bessel);
        extent.multiplicity=interaction.convolution.execution_multiplicity();
        extent.input_1_angular_dimension=interaction.convolution
            .execution_input_1_angular_dimension();
        extent.instruction_count=interaction.convolution
            .execution_instruction_count();
    }
    auto loaded=symmetrix::execution::MH1HostPlugin::load(
        std::move(path),expectation);
    Kokkos::fence("Replace Execution MH-1 host plugin");
    jit_mh1_host_plugin=
        std::make_unique<symmetrix::execution::MH1HostPlugin>(std::move(loaded));
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
        release_layer_edge_workspace(layer);
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_host_plugin_ready() const
{
    return std::is_same_v<Precision,float>
        &&jit_mh1_host_plugin&&static_cast<bool>(*jit_mh1_host_plugin);
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::jit_mh1_host_plugin_path() const
{
    return jit_mh1_host_plugin_v7_ready()
        ?jit_mh1_host_plugin_v7->path():std::string();
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::jit_mh1_host_plugin_artifact_id() const
{
    return jit_mh1_host_plugin_v7_ready()
        ?std::string(jit_mh1_host_plugin_v7->descriptor().artifact_id)
        :std::string();
}

template<typename Precision>
symmetrix::execution::MH1HostNodeProgramExpectation
MaceBackboneKokkosT<Precision>::execution_mh1_host_node_expectation(
    int layer) const
{
    if(layer<0||layer>=static_cast<int>(interactions.size())
        ||layer>=static_cast<int>(products.size())
        ||layer>=static_cast<int>(readouts.size())
        ||layer>=static_cast<int>(execution_mh1_node_runtime.size()))
        throw std::out_of_range("Execution MH-1 node layer is invalid.");
    const auto& interaction=interactions.at(layer);
    const auto& product=products.at(layer);
    const auto& readout=readouts.at(layer);
    const auto& runtime=execution_mh1_node_runtime.at(layer);
    const int input_dimension=interaction.linear_up.input_dimension();
    const int up_dimension=interaction.linear_up.output_dimension();
    const int residual_dimension=interaction.linear_res.output_dimension();
    const int gated_dimension=interaction.gate.output_size;
    const int interaction_dimension=interaction.linear_2.output_dimension();
    const int output_dimension=product.output_dimension();
    const int readout_hidden=readout.nonlinear||readout.bias
        ?readout.linear_1.output_dimension():0;
    const int arena_dimension=std::max({
        residual_dimension+gated_dimension,
        gated_dimension+interaction_dimension,
        interaction_dimension+output_dimension,
        2*interaction_dimension+output_dimension,
        layer==0
            ?interaction_dimension+input_dimension+2*output_dimension
            :interaction_dimension+2*output_dimension,
        2*readout_hidden+output_dimension});
    symmetrix::execution::MH1HostNodeProgramExpectation expectation;
    expectation.element_count=node_embedding.input_dimension();
    expectation.input_dimension=input_dimension;
    expectation.up_dimension=up_dimension;
    expectation.residual_dimension=residual_dimension;
    expectation.skip_dimension=interaction.skip.output_dimension();
    expectation.message_dimension=interaction.linear_1.input_dimension();
    expectation.interaction_output_dimension=interaction_dimension;
    expectation.output_dimension=output_dimension;
    expectation.product_term_count=product.compiled_term_count();
    expectation.node_arena_dimension=arena_dimension;
    expectation.requires_tp_source_state_adjoint=layer>0;
    expectation.linear_parameter_count=runtime.linear_parameters.size();
    expectation.product_parameter_count=runtime.product_parameters.size();
    expectation.readout_parameter_count=runtime.readout_parameters.size();
    expectation.forward_owners_per_node={1,1};
    expectation.reverse_owners_per_node={1,layer>0?1:0};
    return expectation;
}

template<typename Precision>
symmetrix::execution::MH1CudaNodeProgramExpectation
MaceBackboneKokkosT<Precision>::execution_mh1_cuda_node_expectation(
    int layer) const
{
    const auto& interaction=interactions.at(layer);
    const auto& runtime=execution_mh1_node_runtime.at(layer);
    const int input_dimension=interaction.linear_up.input_dimension();
    const int up_dimension=interaction.linear_up.output_dimension();
    const int residual_dimension=interaction.linear_res.output_dimension();
    const int interaction_dimension=interaction.linear_2.output_dimension();
    const int output_dimension=products.at(layer).output_dimension();
    const int gated_dimension=interaction.gate.output_size;
    const auto& readout=readouts.at(layer);
    const int readout_hidden=readout.nonlinear
        ?readout.linear_1.output_dimension():0;
    const int arena_dimension=std::max({
        residual_dimension+gated_dimension,
        gated_dimension+interaction_dimension,
        interaction_dimension+output_dimension,
        2*interaction_dimension+output_dimension,
        layer==0
            ?interaction_dimension+input_dimension+2*output_dimension
            :interaction_dimension+2*output_dimension,
        2*readout_hidden+output_dimension});
    symmetrix::execution::MH1CudaNodeProgramExpectation expectation;
    expectation.element_count=node_embedding.input_dimension();
    expectation.input_dimension=input_dimension;
    expectation.up_dimension=up_dimension;
    expectation.residual_dimension=residual_dimension;
    expectation.skip_dimension=interaction.skip.output_dimension();
    expectation.message_dimension=interaction.linear_1.input_dimension();
    expectation.interaction_output_dimension=interaction_dimension;
    expectation.output_dimension=output_dimension;
    expectation.node_arena_dimension=arena_dimension;
    expectation.requires_tp_source_state_adjoint=layer>0;
    expectation.linear_parameter_count=runtime.linear_parameters.size();
    expectation.readout_parameter_count=runtime.readout_parameters.size();
    expectation.forward_threads_per_block={128,128};
    expectation.reverse_threads_per_block={128,layer>0?128:0};
    return expectation;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_host_plugin_v4(
    std::string path)
{
    (void)path;
    throw std::invalid_argument(
        "Execution MH-1 host ABI-v4 was retired in generation 19.");
    if constexpr(!std::is_same_v<Precision,float>)
        throw std::invalid_argument(
            "Execution MH-1 v4 host plugins require float32 model execution.");
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
        throw std::invalid_argument(
            "Execution MH-1 v4 host plugins require a host Kokkos execution space.");
#endif
    if(!execution_mh1_has_model_contract_v4||!supports_factorized())
        throw std::invalid_argument(
            "Execution MH-1 v4 host plugins require a validated node contract.");
    prepare_execution_mh1_node_runtime_parameters();
    const std::string artifact_id=
        symmetrix::execution::jit_manifest_artifact_id(path);
    symmetrix::execution::MH1HostPluginV4Expectation expectation;
    expectation.artifact_id=artifact_id;
    expectation.generation_fingerprint=
        execution_mh1_model_generation_fingerprint_v4;
    expectation.semantic_fingerprint=execution_mh1_model_semantic_fingerprint_v4;
    expectation.structure_fingerprint=execution_mh1_model_structure_fingerprint_v4;
    expectation.runtime_layout_fingerprint=
        execution_mh1_model_runtime_layout_fingerprint_v4;
    expectation.interaction_count=execution_mh1_contract_interaction_count;
    expectation.required_capabilities=
        SYMMETRIX_JIT_MH1_HOST_FORWARD_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_SOURCE_REVERSE_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_EDGE_REVERSE_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_GRAPH_WIDE_V4
        |SYMMETRIX_JIT_MH1_HOST_IR_MUL_FEATURES_V4
        |SYMMETRIX_JIT_MH1_HOST_CONDITIONING_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_PROGRAM_PHASES_V4
        |SYMMETRIX_JIT_MH1_HOST_PERSISTENT_IR_MUL_NODE_STATE_V4
        |SYMMETRIX_JIT_MH1_HOST_FIXED_WEIGHT_COORDINATES_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_TILE_GATE_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_TILE_PRODUCT_V4
        |SYMMETRIX_JIT_MH1_HOST_PHI_MAJOR_FORWARD_WEIGHT_V4;
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        const auto& interaction=interactions.at(layer);
        auto& extent=expectation.interactions.at(layer);
        extent.input_1_dimension=interaction.convolution.input_1_dimension();
        extent.input_2_dimension=interaction.convolution.input_2_dimension();
        extent.output_dimension=interaction.convolution.output_dimension();
        extent.weight_size=interaction.convolution.weight_size();
        extent.phi_dimension=interaction.convolution_weights
            .prefix_output_size(num_bessel);
        extent.multiplicity=interaction.convolution.execution_multiplicity();
        extent.input_1_angular_dimension=interaction.convolution
            .execution_input_1_angular_dimension();
        extent.instruction_count=interaction.convolution
            .execution_instruction_count();
        expectation.node_programs.at(layer)=
            execution_mh1_host_node_expectation(layer);
    }
    auto loaded=symmetrix::execution::MH1HostPluginV4::load(
        std::move(path),expectation);
    for(auto& interaction:interactions)
        interaction.convolution_weights
            .prepare_final_linear_weight_phi_major(num_bessel);
    Kokkos::fence("Replace Execution MH-1 v4 host plugin");
    jit_mh1_host_plugin_v4=
        std::make_unique<symmetrix::execution::MH1HostPluginV4>(
            std::move(loaded));
    mh1_host_view.node_programs=
        jit_mh1_host_plugin_v4->descriptor().node_programs;
    mh1_host_view.composed_node_programs=false;
    mh1_host_view.conditioning=
        jit_mh1_host_plugin_v4->descriptor().conditioning;
    mh1_host_view.forward_owner=
        jit_mh1_host_plugin_v4->descriptor().forward_owner;
    mh1_host_view.source_reverse_owner=
        jit_mh1_host_plugin_v4->descriptor().source_reverse_owner;
    mh1_host_view.edge_reverse_owner=
        jit_mh1_host_plugin_v4->descriptor().edge_reverse_owner;
    mh1_host_view.capabilities=
        jit_mh1_host_plugin_v4->descriptor().capabilities;
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        auto& runtime=execution_mh1_node_runtime.at(layer);
        const auto& node=mh1_host_view.node_programs[layer];
        runtime.arena_dimension=node.node_arena_dimension;
        runtime.retained_pre_gate_dimension=0;
        runtime.retained_interaction_output_dimension=(node.flags
                &SYMMETRIX_JIT_MH1_HOST_NODE_RETAIN_INTERACTION_OUTPUT_V4)
            ?node.interaction_output_dimension:0;
        runtime.reuse_message_adjoint=false;
        states.at(layer).pre_gate={};
        states.at(layer).pre_gate_storage={};
        states.at(layer).interaction_output={};
        states.at(layer).interaction_output_storage={};
    }
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
        release_layer_edge_workspace(layer);
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_host_plugin_v4_ready() const
{
    return false;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_host_plugin_v5(
    std::string path)
{
    (void)path;
    throw std::invalid_argument(
        "Execution MH-1 host ABI-v5 was retired in generation 19.");
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
        throw std::invalid_argument(
            "Execution MH-1 v5 host plugins require a host Kokkos execution space.");
#endif
    if(!execution_mh1_has_model_contract_v4||!supports_factorized())
        throw std::invalid_argument(
            "Execution MH-1 v5 host plugins require a validated node contract.");
    prepare_execution_mh1_node_runtime_parameters();
    const std::string artifact_id=
        symmetrix::execution::jit_manifest_artifact_id(path);
    symmetrix::execution::MH1HostPluginV5Expectation expectation;
    expectation.scalar_size=sizeof(Precision);
    auto& v4=expectation.v4;
    v4.artifact_id=artifact_id;
    v4.generation_fingerprint=execution_mh1_model_generation_fingerprint_v4;
    v4.semantic_fingerprint=execution_mh1_model_semantic_fingerprint_v4;
    v4.structure_fingerprint=execution_mh1_model_structure_fingerprint_v4;
    v4.runtime_layout_fingerprint=
        execution_mh1_model_runtime_layout_fingerprint_v4;
    v4.interaction_count=execution_mh1_contract_interaction_count;
    v4.required_capabilities=
        SYMMETRIX_JIT_MH1_HOST_FORWARD_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_SOURCE_REVERSE_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_EDGE_REVERSE_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_GRAPH_WIDE_V4
        |SYMMETRIX_JIT_MH1_HOST_IR_MUL_FEATURES_V4
        |SYMMETRIX_JIT_MH1_HOST_CONDITIONING_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_PROGRAM_PHASES_V4
        |SYMMETRIX_JIT_MH1_HOST_PERSISTENT_IR_MUL_NODE_STATE_V4
        |SYMMETRIX_JIT_MH1_HOST_FIXED_WEIGHT_COORDINATES_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_TILE_GATE_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_TILE_PRODUCT_V4
        |SYMMETRIX_JIT_MH1_HOST_SOURCE_OWNS_EDGE_REVERSE_V4
        |SYMMETRIX_JIT_MH1_HOST_PHI_MAJOR_FORWARD_WEIGHT_V4;
    expectation.required_capabilities=v4.required_capabilities
        |SYMMETRIX_JIT_MH1_HOST_SPLINE_R_FORWARD_V5
        |SYMMETRIX_JIT_MH1_HOST_SPLINE_R_SOURCE_REVERSE_V5;
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        const auto& interaction=interactions.at(layer);
        auto& extent=v4.interactions.at(layer);
        extent.input_1_dimension=interaction.convolution.input_1_dimension();
        extent.input_2_dimension=interaction.convolution.input_2_dimension();
        extent.output_dimension=interaction.convolution.output_dimension();
        extent.weight_size=interaction.convolution.weight_size();
        extent.phi_dimension=
            interaction.convolution_weights.prefix_output_size(num_bessel);
        extent.multiplicity=interaction.convolution.execution_multiplicity();
        extent.input_1_angular_dimension=
            interaction.convolution.execution_input_1_angular_dimension();
        extent.instruction_count=
            interaction.convolution.execution_instruction_count();
        v4.node_programs.at(layer)=execution_mh1_host_node_expectation(layer);
        auto& spline=expectation.spline_r_programs.at(layer);
        spline.flags=SYMMETRIX_JIT_MH1_HOST_SPLINE_R_PACKED_FORWARD_MESSAGES_V5;
        spline.weight_function_count=interaction.convolution.weight_size();
        spline.density_function_index=interaction.convolution.weight_size();
        spline.coefficient_count=4;
    }
    auto loaded=symmetrix::execution::MH1HostPluginV5::load(path,expectation);
    if constexpr(std::is_same_v<Precision,float>)
        load_jit_mh1_host_plugin_v4(path);
    else
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
            release_layer_edge_workspace(layer);
    Kokkos::fence("Replace Execution MH-1 v5 host plugin");
    jit_mh1_host_plugin_v5=
        std::make_unique<symmetrix::execution::MH1HostPluginV5>(
            std::move(loaded));
    // The v4 load above populated the view's node-program, conditioning and
    // owner entries; the spline R table exists only from ABI v5, so it is the
    // one entry this generation adds.
    mh1_host_view.spline_r_programs=
        jit_mh1_host_plugin_v5->descriptor().spline_r_programs;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_host_plugin_v5_ready() const
{
    return false;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_host_plugin_v6_ready() const
{
    return false;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_host_plugin_v7_ready() const
{
    return jit_mh1_host_plugin_v7
        &&static_cast<bool>(*jit_mh1_host_plugin_v7)
        &&jit_mh1_host_plugin_v7->descriptor().scalar_size==sizeof(Precision);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_mh1_pipeline_bundle(
    const nlohmann::json& bundle,const nlohmann::json& packet_extents,
    const nlohmann::json& model_topology)
{
    if(!mh1_pipeline_schema_allowed_)
        throw std::invalid_argument(
            "MH1 pipeline bundle loading requires an evaluator that admits the "
            "MH-1 stage schema; this one keeps its whole-module route.");
    if(interactions.empty()||interactions.size()>3)
        throw std::invalid_argument(
            "MH1 pipeline bundle loading requires one to three interaction "
            "layers; this evaluator has "+std::to_string(interactions.size())+".");
    if(!mh1_reduced_model_&&!mh1_reduction_refusal_.empty())
        throw std::invalid_argument(mh1_reduction_refusal_);
    {
        // ZBL is an evaluator-native correction in the staged reverse, before
        // the shared force/stress reductions. It adds no artifact slot and
        // never evaluates the whole-module network.
        if(!mh1_family.compatible)
            throw std::invalid_argument(
                "MH1 pipeline bundle loading requires an MH-1 family model: "
                +mh1_family.rejection_reason);
        // The walk's workspace topology source (M5 Task 7): the admitted
        // packet extents, retained so a pair-style evaluation can size its
        // carrier natively without any Python preparation.
        mh1_pipeline_packet_extents_=packet_extents;
        // A reload invalidates the walk's module pointers and its topology.
        mh1_walk_plan_.reset();
        mh1_compact_graph_=nullptr;
        mh1_last_walk_=false;
        mh1_l0_selection_.reset();
        mh1_l0_selected_generation_=0;
        mh1_l0_attempted_generation_=0;
        mh1_l0_prepare_reason_.clear();
        // Three-party admission first: the declared sequence version, the
        // exact stage order, every stage's kind/layer, and the packet/
        // bundle/model extents. A bundle this admission refuses never reaches
        // a module load.
        const auto admission=symmetrix::mh1_pipeline::admit_mh1_pipeline_bundle(
            bundle,packet_extents,model_topology);
#if defined(KOKKOS_ENABLE_CUDA)
        if(!std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
            throw std::invalid_argument(
                "MH1 stage modules require a CUDA Kokkos execution space on a "
                "CUDA build.");
        const std::string target="sm_"
            +std::to_string(execution_cuda_compute_capability());
#elif defined(KOKKOS_ENABLE_HIP)
        if(!std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::HIP>)
            throw std::invalid_argument(
                "MH1 stage modules require a HIP Kokkos execution space on a "
                "HIP build.");
        const std::string target=normalize_hip_agent_target(
            Kokkos::DefaultExecutionSpace().hip_device_prop().gcnArchName)
            .base_isa;
#else
        const std::string target="host";
#endif
        if(admission.topology.layers!=interactions.size())
            throw std::invalid_argument("MH1 bundle depth does not match loaded model");
        const auto& artifact_stages=
            symmetrix::mh1_pipeline::mh1_pipeline_artifact_stages(interactions.size());
        const auto& topology=admission.topology;
        // The per-stage declared topology is the emitted table the artifact
        // embeds. Native compares it against the admitted packet projection
        // parameter by parameter, so the bundle cannot declare one shape and
        // the packet admit another; the module loader then compares the
        // artifact's own embedded table against this declaration.
        const auto scalar_axis_value=[&topology](const auto axis) {
            using Axis=symmetrix::mh1_pipeline::Mh1PipelineAxis;
            switch(axis) {
            case Axis::layers: return topology.layers;
            case Axis::types: return topology.types;
            case Axis::l_max: return topology.l_max;
            case Axis::radial: return topology.radial;
            case Axis::product_tree_species:
                return topology.product_tree_species;
            default: return std::size_t{0};
            }
        };
        std::vector<std::unique_ptr<symmetrix::execution::OperatorModule>>
            loaded;
        loaded.reserve(admission.stages.size());
        nlohmann::json stages=nlohmann::json::object();
        // The packet's closed axis vocabulary: the five scalar axes plus the
        // eighteen per-layer axes (the two widths and the sixteen arenas). A
        // declared topology may carry exactly
        // these plus the four stage identity fields, nothing else.
        const std::array<symmetrix::mh1_pipeline::Mh1PipelineAxis,23>
            packet_axes={{
                symmetrix::mh1_pipeline::Mh1PipelineAxis::layers,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::types,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::channels,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::l_max,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::radial,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::edge_channels,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::product_tree_species,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::product_correlation,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::node_embedding,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_up,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_res,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::skip,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_1,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_2,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::product_linear,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::
                    folded_correlation_coefficients,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::
                    normalization_alpha_beta,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::gate_scalars,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::gate_channels,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::readout,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::conditioned_mlp,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::density_mlp,
                symmetrix::mh1_pipeline::Mh1PipelineAxis::
                    product_tree_weights}};
        std::vector<std::string> axis_names;
        axis_names.reserve(packet_axes.size());
        for(const auto axis:packet_axes)
            axis_names.emplace_back(
                symmetrix::mh1_pipeline::mh1_pipeline_axis_name(axis));
        for(std::size_t index=0;index<admission.stages.size();++index) {
            const auto& request=admission.stages[index];
            const auto& slot=*artifact_stages[index];
            const auto reject_stage=[&request](const std::string& message) {
                throw std::invalid_argument(
                    "MH1 stage '"+request.stage+"' "+message);
            };
            if(request.target!=target)
                reject_stage("target: '"+request.target+"' != '"+target+"'");
            const auto& declared=request.topology;
            for(const auto axis:{symmetrix::mh1_pipeline::Mh1PipelineAxis::layers,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::types,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::l_max,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::radial,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::
                        product_tree_species}) {
                const char* name=
                    symmetrix::mh1_pipeline::mh1_pipeline_axis_name(axis);
                const auto found=declared.find(name);
                if(found==declared.end())
                    reject_stage(std::string("topology parameter '")+name
                        +"' is missing");
                if(!found->is_number_integer())
                    reject_stage(std::string("topology parameter '")+name
                        +"' must be an integer");
                const auto value=found->get<std::int64_t>();
                const auto expected=static_cast<std::int64_t>(
                    scalar_axis_value(axis));
                if(value!=expected)
                    reject_stage(std::string("topology '")+name+"': "
                        +std::to_string(value)+" != "
                        +std::to_string(expected));
            }
            for(const auto axis:{
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::channels,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::edge_channels,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::product_correlation,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::node_embedding,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_up,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_res,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::skip,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_1,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::linear_2,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::product_linear,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::
                        folded_correlation_coefficients,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::
                        normalization_alpha_beta,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::gate_scalars,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::gate_channels,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::readout,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::conditioned_mlp,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::density_mlp,
                    symmetrix::mh1_pipeline::Mh1PipelineAxis::
                        product_tree_weights}) {
                // The tree arena is a node-program axis. The packet carries it
                // for every layer, but the other families' emitted topology
                // deliberately omits it; require it only where it is read.
                if(axis==symmetrix::mh1_pipeline::Mh1PipelineAxis::
                        product_tree_weights
                    &&slot.kind!=symmetrix::mh1_pipeline::Mh1StageKind::
                        node_program)
                    continue;
                const char* name=
                    symmetrix::mh1_pipeline::mh1_pipeline_axis_name(axis);
                const auto found=declared.find(name);
                if(found==declared.end())
                    reject_stage(std::string("topology parameter '")+name
                        +"' is missing");
                if(!found->is_number_integer())
                    reject_stage(std::string("topology parameter '")+name
                        +"' must be an integer");
                const auto value=found->get<std::int64_t>();
                const auto expected=static_cast<std::int64_t>(
                    symmetrix::mh1_pipeline::mh1_pipeline_layer_axis(
                        topology,axis)[slot.layer]);
                if(value!=expected)
                    reject_stage(std::string("topology '")+name+"': "
                        +std::to_string(value)+" != "
                        +std::to_string(expected));
            }
            // The declared table is the emitted one: the identity fields must
            // agree with the sequence slot, and nothing undeclared may ride
            // along. `kind` is the stage family's own topology literal (a
            // Python-registry declaration this native side does not restate);
            // it is checked for presence here and for artifact-vs-manifest
            // equality by the module loader, while the closed-vocabulary kind
            // is checked against the sequence slot through the artifact's
            // descriptor.
            const std::array<std::pair<const char*,std::string>,2>
                identity_fields={{
                    {"stage",slot.name},
                    {"direction",slot.reverse?"reverse":"forward"}}};
            for(const auto& [name,expected]:identity_fields) {
                const auto found=declared.find(name);
                if(found==declared.end()||!found->is_string())
                    reject_stage(std::string("topology parameter '")+name
                        +"' is missing or not a string");
                const auto value=found->template get<std::string>();
                if(value!=expected)
                    reject_stage(std::string("topology '")+name+"': '"+value
                        +"' != '"+expected+"'");
            }
            const auto declared_layer=declared.find("layer");
            if(declared_layer==declared.end()
                ||!declared_layer->is_number_integer())
                reject_stage("topology parameter 'layer' is missing or not an "
                    "integer");
            if(declared_layer->get<std::int64_t>()
                !=static_cast<std::int64_t>(slot.layer))
                reject_stage("topology 'layer': "
                    +declared_layer->dump()+" != "+std::to_string(slot.layer));
            const auto declared_kind=declared.find("kind");
            if(declared_kind==declared.end()||!declared_kind->is_string()
                ||declared_kind->get<std::string>().empty())
                reject_stage("topology parameter 'kind' is missing or not a "
                    "non-empty string");
            for(auto it=declared.begin();it!=declared.end();++it) {
                bool known=
                    std::find(axis_names.begin(),axis_names.end(),it.key())
                        !=axis_names.end();
                known=known||it.key()=="kind"||it.key()=="layer";
                for(const auto& [name,_]:identity_fields)
                    known=known||it.key()==name;
                if(!known)
                    reject_stage("topology parameter '"+it.key()
                        +"' is not a packet axis or a stage identity field");
            }
            symmetrix::execution::OperatorModuleExpectation expectation;
            expectation.kind=
                SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1;
            expectation.artifact_id=request.artifact_id;
            expectation.structure_fingerprint=request.stage_fingerprint;
            expectation.target=request.target;
            expectation.scalar_kind=std::is_same_v<Precision,float>
                ?SYMMETRIX_JIT_OPERATOR_SCALAR_FLOAT32_V1
                :SYMMETRIX_JIT_OPERATOR_SCALAR_FLOAT64_V1;
            expectation.scalar_size=static_cast<std::uint32_t>(
                sizeof(Precision));
            expectation.max_threads_per_block=1024;
            expectation.stage=request.stage;
            // Named local: the expectation holds string_views, so a member
            // must point at storage that outlives it.
            const std::string entry_point=
                request.stage=="r0_forward"||request.stage=="h0_forward"
                    ||request.stage=="r0_reverse"||request.stage=="h0_reverse"
                ?"symmetrix_mh1_"+request.stage+"_unfactored"
                :"symmetrix_mh1_"+request.stage;
            expectation.expected_entry_point=entry_point;
            expectation.cache_key=request.cache_key;
            expectation.cubin_sha256=request.artifact_sha256;
            expectation.expected_topology=declared.dump();
            expectation.stage_index=static_cast<std::int32_t>(index);
            expectation.stage_code=static_cast<std::int32_t>(
                symmetrix::mh1_pipeline::mh1_stage_slot_code(slot));
            expectation.sequence_version=admission.sequence_version;
            expectation.source_free=request.source_free;
            // Kind-5 acceptance: single entry point, embedded identity
            // (kind, stage code, topology, artifact id), descriptor, and the
            // artifact cache record. A failure here throws before anything is
            // committed, so the installed bundle is never half-replaced.
            //
            // The module loader is the single artifact-byte authority: it
            // hashes the artifact and compares the result against both the
            // artifact's own cache record and this bundle's
            // `artifact_sha256` (jit_operator_module.cpp
            // validate_mh1_stage_cache). The stage name is prepended here so
            // a tampered or stale artifact is attributable at load; the
            // loader's own message names the digest field.
            //
            // Pre-existing residual window (not introduced here): the host
            // arm validates the bytes it read and then reopens the artifact
            // path at dlopen (jit_operator_module.cpp:1181-1198), so a swap
            // between those operations is not detected. The CUDA arm loads
            // the validated buffer (cuModuleLoadData).
            try {
                loaded.push_back(
                    std::make_unique<symmetrix::execution::OperatorModule>(
                        symmetrix::execution::OperatorModule::load(
                            request.path,expectation)));
            } catch(const std::exception& error) {
                throw std::runtime_error(
                    "MH1 stage '"+request.stage+"' failed the module-loader "
                    "check: "+error.what());
            }
            const auto descriptor=nlohmann::json::parse(
                loaded.back()->mh1_stage_descriptor());
            stages[request.stage]={
                {"variant",descriptor.at("variant")},
                {"artifact_id",request.artifact_id},
                {"stage_code",expectation.stage_code},
                {"stage_fingerprint",request.stage_fingerprint},
                {"cache_key",request.cache_key},
                {"artifact_sha256",request.artifact_sha256},
                {"path",request.path},
                {"target",request.target},
                {"sequence",descriptor.at("sequence")},
                {"descriptor",descriptor}};
        }
        nlohmann::json manifest={
            {"sequence_version",admission.sequence_version},
            {"target",target},
            {"stage_count",admission.stages.size()},
            {"packet_extents",packet_extents},
            {"stages",stages}};
        // Commit: modules, manifest, readiness, and the generation bump land
        // together. The bump is what invalidates a walk that captured the
        // previous bundle's tables; the manifest lets such a walk report the
        // typed stale-generation rejection instead of a silent mismatch.
        mh1_pipeline_modules_=std::move(loaded);
        mh1_pipeline_bundle_manifest_=manifest.dump();
        mh1_pipeline_ready_=true;
        mh1_pipeline_table_generation_+=1;
        static std::atomic<std::uint64_t> next_bundle_generation{0};
        mh1_pipeline_bundle_generation_=next_bundle_generation.fetch_add(
            1,std::memory_order_relaxed)+1;
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::require_mh1_pipeline_table_generation(
    const std::uint64_t generation) const
{
    if(!mh1_pipeline_ready_)
        throw std::logic_error("MH1 pipeline stage modules are not loaded.");
    if(generation!=mh1_pipeline_table_generation_)
        throw std::logic_error(
            "MH1 pipeline table generation: "+std::to_string(generation)
            +" != "+std::to_string(mh1_pipeline_table_generation_)
            +" (the bundle was reloaded after this walk captured its tables)");
}

template<typename Precision>
const symmetrix::execution::OperatorModule&
MaceBackboneKokkosT<Precision>::mh1_pipeline_module_for_testing(
    const std::string& stage) const
{
    if(!mh1_pipeline_ready_)
        throw std::logic_error("MH1 pipeline stage modules are not loaded.");
    const auto& slots=
        symmetrix::mh1_pipeline::mh1_pipeline_artifact_stages(interactions.size());
    for(std::size_t index=0;index<slots.size();++index)
        if(stage==slots[index]->name) {
            if(index>=mh1_pipeline_modules_.size()
                ||!mh1_pipeline_modules_[index])
                throw std::logic_error(
                    "MH1 pipeline stage module is missing: "+stage);
            return *mh1_pipeline_modules_[index];
        }
    throw std::invalid_argument("Unknown MH1 pipeline stage: "+stage);
}

template<typename Precision>
const symmetrix::execution::OperatorModule&
MaceBackboneKokkosT<Precision>::mh1_pipeline_admitted_module(
    const symmetrix::mh1_pipeline::Mh1StageKind kind, const std::size_t layer,
    const bool reverse) const
{
    namespace mh1=symmetrix::mh1_pipeline;
    if(!mh1_pipeline_ready_)
        throw std::logic_error("MH1 pipeline stage modules are not loaded.");
    const auto slots=mh1::mh1_pipeline_artifact_stages(interactions.size());
    std::size_t index=0;
    while(index<slots.size()&&(slots[index]->kind!=kind||
        slots[index]->layer!=layer||slots[index]->reverse!=reverse)) ++index;
    if(index>=slots.size())
        throw std::logic_error(
            "MH1 sequence v3 has no "+std::string(
                mh1::mh1_stage_kind_name(kind))+" artifact slot for layer "
            +std::to_string(layer)+(reverse?" reverse":" forward")+".");
    if(index>=mh1_pipeline_modules_.size()||!mh1_pipeline_modules_[index])
        throw std::logic_error(
            "MH1 pipeline stage module is missing at artifact slot "
            +std::to_string(index)+" of sequence v3.");
    const auto& slot=*slots[index];
    if(slot.kind!=kind||slot.layer!=layer||slot.reverse!=reverse)
        throw std::logic_error(
            "MH1 pipeline artifact slot "+std::to_string(index)+" is '"
            +slot.name+"', not the requested (kind, layer, direction); the "
            "admitted module order and sequence v3 disagree.");
    return *mh1_pipeline_modules_[index];
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::launch_mh1_pipeline_stage_for_testing(
    const std::string& stage, const std::string& symbol,
    const std::string& primary_args, const std::string& secondary_args) const
{
    if constexpr(!std::is_same_v<Precision,float>)
        throw std::invalid_argument(
            "MH1 pipeline stage modules require the FP32 evaluator.");
    else {
        // Use the same HIP stream as the pipeline walk. Its rocBLAS
        // phases bind to that stream on the first launch.
#if defined(KOKKOS_ENABLE_HIP)
        void* stream=execution_mh1_device_stream(Kokkos::DefaultExecutionSpace());
#else
        void* stream=nullptr;
#endif
        const auto& module=mh1_pipeline_module_for_testing(stage);
        const bool layer_zero=
            stage=="r0_forward"||stage=="h0_forward"
            ||stage=="r0_reverse"||stage=="h0_reverse";
        const std::string expected=
            "symmetrix_mh1_"+stage+(layer_zero?"_unfactored":"");
        if(symbol!=expected)
            throw std::invalid_argument(
                "MH1 stage test launch symbol '"+symbol+"' != '"+expected+"'.");
        const auto code=static_cast<std::uint32_t>(module.mh1_stage_code());
        const auto kind=symmetrix::mh1_pipeline::mh1_stage_code_kind(code);
        const bool reverse=code%2u!=0u;
        const auto from_bytes=[] (auto& args,const std::string& bytes,
                               const char* name) {
            using Args=std::remove_reference_t<decltype(args)>;
            static_assert(std::is_trivially_copyable_v<Args>);
            if(bytes.size()!=sizeof(Args))
                throw std::invalid_argument(
                    std::string("MH1 test launch '")+name+"' struct size "
                    +std::to_string(bytes.size())+" != "
                    +std::to_string(sizeof(Args)));
            std::memcpy(&args,bytes.data(),sizeof(Args));
        };
        switch(kind) {
        case SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1: {
            if(reverse) {
                SymmetrixMh1RadialSourceArgsV1 source{};
                SymmetrixMh1RadialEdgeArgsV1 edge{};
                from_bytes(source,primary_args,"radial source");
                from_bytes(edge,secondary_args,"radial edge");
                module.launch_mh1_stage(source,edge,stream);
            } else {
                SymmetrixMh1RadialForwardArgsV1 args{};
                from_bytes(args,primary_args,"radial forward");
                module.launch_mh1_stage(args,stream);
            }
            break;
        }
        case SYMMETRIX_MH1_STAGE_KIND_MESSAGE_V1: {
            if(reverse) {
                SymmetrixMh1MessageReverseArgsV1 args{};
                from_bytes(args,primary_args,"message reverse");
                module.launch_mh1_stage(args,stream);
            } else {
                SymmetrixMh1MessageForwardArgsV1 args{};
                from_bytes(args,primary_args,"message forward");
                module.launch_mh1_stage(args,stream);
            }
            break;
        }
        case SYMMETRIX_MH1_STAGE_KIND_CONDITIONING_V1: {
            if(reverse) {
                SymmetrixMh1ConditioningReverseArgsV1 args{};
                from_bytes(args,primary_args,"conditioning reverse");
                module.launch_mh1_stage(args,stream);
            } else {
                SymmetrixMh1ConditioningForwardArgsV1 args{};
                from_bytes(args,primary_args,"conditioning forward");
                module.launch_mh1_stage(args,stream);
            }
            break;
        }
        case SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1: {
            if(reverse) {
                SymmetrixMh1NodeProgramReverseArgsV1 args{};
                from_bytes(args,primary_args,"node program reverse");
                module.launch_mh1_stage(args,stream);
            } else {
                SymmetrixMh1NodeProgramForwardArgsV1 args{};
                from_bytes(args,primary_args,"node program forward");
                module.launch_mh1_stage(args,stream);
            }
            break;
        }
        case SYMMETRIX_MH1_STAGE_KIND_READOUT_V1: {
            SymmetrixMh1ReadoutArgsV1 args{};
            from_bytes(args,primary_args,"readout");
            module.launch_mh1_stage(args,stream);
            break;
        }
        default:
            throw std::invalid_argument(
                "MH1 stage test launch kind is unsupported: "
                +std::to_string(kind));
        }
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::launch_mh1_pipeline_up_interlude_for_testing(
    const std::string& stage, const std::uintptr_t layer_input,
    const std::uintptr_t linear_parameters, const std::uintptr_t h1_bias,
    const std::uintptr_t node_species, const std::uintptr_t up,
    const std::int32_t num_nodes) const
{
    if constexpr(!std::is_same_v<Precision,float>)
        throw std::invalid_argument(
            "MH1 pipeline stage modules require the FP32 evaluator.");
    else {
#if !defined(KOKKOS_ENABLE_HIP)
        const auto& module=mh1_pipeline_module_for_testing(stage);
        module.launch_mh1_up_interlude(
            reinterpret_cast<const void*>(layer_input),
            reinterpret_cast<const void*>(linear_parameters),
            reinterpret_cast<const void*>(h1_bias),
            reinterpret_cast<const void*>(node_species),
            reinterpret_cast<void*>(up),num_nodes);
#else
        (void)stage;
        (void)layer_input;
        (void)linear_parameters;
        (void)h1_bias;
        (void)node_species;
        (void)up;
        (void)num_nodes;
        throw std::runtime_error(
            "MH1 up interlude test launch requires a host or CUDA "
            "operator-module build; a HIP build has no MH1 staged arm.");
#endif
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::launch_mh1_pipeline_fold_for_testing(
    const std::string& stage, const std::uintptr_t source_adjoint,
    const std::uintptr_t prepared_reverse_weights,
    const std::uintptr_t linear_parameters,
    const std::uintptr_t correction, const std::int64_t num_nodes) const
{
#if !defined(KOKKOS_ENABLE_HIP)
    const auto& module=mh1_pipeline_module_for_testing(stage);
    SymmetrixMh1NodeProgramReverseArgsV1 args{};
    args.struct_size=static_cast<std::uint32_t>(sizeof(args));
    args.layer=1;
    args.num_nodes=num_nodes;
    args.up_adjoint=reinterpret_cast<void*>(source_adjoint);
    args.up_input_adjoint=reinterpret_cast<void*>(correction);
    args.prepared_reverse_weights=
        reinterpret_cast<const void*>(prepared_reverse_weights);
    args.linear_parameters=reinterpret_cast<const void*>(linear_parameters);
    module.launch_mh1_fold(args);
#else
    (void)stage;
    (void)source_adjoint;
    (void)prepared_reverse_weights;
    (void)linear_parameters;
    (void)correction;
    (void)num_nodes;
    throw std::runtime_error(
        "MH1 fold test launch requires a host or CUDA operator-module build.");
#endif
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::mh1_pipeline_fold_phase_count_for_testing(
    const std::string& stage) const
{
    return mh1_pipeline_module_for_testing(stage).mh1_fold_phase_count();
}

// Only the radial operator addresses remote nodes. Exchange projected
// sources after linear_up and sum their gradients before its transpose.
// The owned prefix retains the node program's packed level-major layout.
// The suffix is indexed by remote owner and doubles as the wire buffer.
template<typename Precision>
void MaceBackboneKokkosT<Precision>::exchange_mh1_sources(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>& workspace,
    const std::size_t layer,const bool reverse)
{
    if(!mh1_exchange_||layer==0) return;
    const auto& layout=mh1_source_layout_.at(layer);
    auto* values=reverse ? workspace.reverse.source_adjoint.device_data()
                         : workspace.layer_scratch[layer].up.device_data();
    mh1_exchange_(reverse,HaloRows{values,workspace.num_feature_nodes,
        workspace.widths.layers[layer].up,true,layout.prefix,layout.within,
        layout.band,workspace.num_nodes});
}

template<typename Precision>
symmetrix::mh1_pipeline::Mh1PipelineForwardReport
MaceBackboneKokkosT<Precision>::execute_mh1_pipeline_forward(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>& workspace,
    const symmetrix::mh1_pipeline::Mh1PipelineForwardGraphT<Precision>& graph,
    const symmetrix::mh1_pipeline::Mh1PipelineForwardEmbeddingProgramT<
        Precision>& embedding,
    const symmetrix::mh1_pipeline::Mh1PipelineForwardLayerTablesT<Precision>*
        tables)
{
    {
        namespace mh1=symmetrix::mh1_pipeline;
        if(!mh1_pipeline_ready_)
            throw std::logic_error(
                "MH1 pipeline stage modules are not loaded.");
        if(workspace.topology.layers!=mh1::mh1_pipeline_layer_count) {
            using namespace symmetrix::mh1_pipeline;
            const std::size_t depth=workspace.topology.layers;
            const std::size_t nodes=graph.num_nodes;
            const auto generation=mh1_pipeline_bundle_generation_;
            auto report=begin_mh1_pipeline_forward(
                workspace,graph,embedding,tables,mh1_stage_timing_enabled_);
            execute_mh1_pipeline_embedding(workspace,graph,embedding,report);
            for(std::size_t i=0;i<depth;++i) {
                const auto& r=mh1_pipeline_admitted_module(Mh1StageKind::radial,i,false);
                const auto& h=mh1_pipeline_admitted_module(Mh1StageKind::node_program,i,false);
                execute_mh1_pipeline_forward_layer_pack(workspace,i,generation,report);
                if(i==2) {
                    // H2 contains both earlier contractions and the first
                    // skip. Unlike H1 its bias cannot be precomposed into
                    // the up projection of a single source.
                    const auto& layout=mh1_layer_retained_feature_layout(i-1);
                    const auto prefix=layout.level_major_prefix;
                    const auto within=layout.level_major_within;
                    const auto band=layout.level_major_width;
                    const auto product=retained_layer_products.at(i-1);
                    const std::size_t width=workspace.widths.layers[i].layer_input;
                    if(width!=product.extent(1)||nodes!=product.extent(0))
                        throw std::logic_error("MH1 third layer product extent mismatch.");
                    auto* output=workspace.slot->layers[i].embeddings.device_data();
                    Kokkos::parallel_for("MH1 third layer input",
                        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                            Kokkos::IndexType<std::size_t>>(0,nodes*width),
                        KOKKOS_LAMBDA(const std::size_t flat) {
                            const auto c=flat%width;
                            const auto node=flat/width;
                            output[nodes*prefix(c)+node*band(c)+within(c)]=product(node,c);
                        });
                }
                execute_mh1_pipeline_forward_layer_up(workspace,graph,i,tables[i],h,report);
                exchange_mh1_sources(workspace,i,false);
                if(i==0)
                    execute_mh1_pipeline_forward_layer_route(
                        workspace,graph,tables[i],r,h,nullptr,nullptr,report);
                else
                    execute_mh1_pipeline_forward_layer_probe(
                        workspace,graph,i,generation,generation,h,report);
                execute_mh1_pipeline_forward_layer_radial(
                    workspace,graph,i,tables[i],r,report);
                execute_mh1_pipeline_forward_layer_h(workspace,graph,i,h,report);
                auto* contraction=workspace.slot->layers[i].node_program.device_data();
                if(retain_layer_features||i+1<depth) {
                    const auto* input=i==0
                        ?workspace.slot->node_embeddings.device_data()
                        :retained_layer_products.at(i-1).data();
                    materialize_retained_layer_product(static_cast<int>(i),
                        static_cast<int>(nodes),contraction,true,input,
                        static_cast<int>(workspace.widths.layers[i].layer_input),i==0);
                }
            }
            execute_mh1_pipeline_readout(workspace,graph,
                mh1_pipeline_admitted_module(Mh1StageKind::readout,0,false),report);
            execute_mh1_pipeline_energy_tail(workspace,graph,report);
            const auto h_count=report.tile_count?report.tile_count*depth:depth;
            if(report.node_program_launches!=h_count+report.up_validation_launches
                ||report.up_interludes+1!=depth||report.readout_launches!=1)
                throw std::logic_error("MH1 variable-depth launch count mismatch.");
            return report;
        }
        // Sequence v3's forward order is owned by the forward cursor: the
        // production entry builds the cursor from this evaluation's plan and
        // the admitted modules, then executes exactly the transitions a
        // qualification caller steps through. The plan references the
        // caller's already-prepared graph/embedding/tables (no copy, no
        // reload, no recompaction), and the cursor's `begin` step binds the
        // workspace's existing compact stream.
        auto plan=mh1::make_mh1_pipeline_forward_plan(
            graph,embedding,tables);
        mh1::Mh1PipelineForwardModules modules;
        for(std::size_t layer=0;layer<mh1::mh1_pipeline_layer_count;++layer) {
            modules.radial[layer]=&mh1_pipeline_admitted_module(
                mh1::Mh1StageKind::radial,layer,false);
            modules.node_program[layer]=&mh1_pipeline_admitted_module(
                mh1::Mh1StageKind::node_program,layer,false);
        }
        modules.readout=&mh1_pipeline_admitted_module(
            mh1::Mh1StageKind::readout,0,false);
        modules.bundle_generation=mh1_pipeline_bundle_generation_;
        // A factored forward discards the legacy message/source state. Admit
        // it only when the matching reverse pair is also present; otherwise
        // the route decision names the legacy fallback and computes normally.
        if(plan.tables[0].factored_requested) {
            modules.radial_reverse=&mh1_pipeline_admitted_module(
                mh1::Mh1StageKind::radial,0,true);
            modules.node_program_reverse=&mh1_pipeline_admitted_module(
                mh1::Mh1StageKind::node_program,0,true);
        }
        mh1::Mh1PipelineCursorT<Precision> cursor(workspace,std::move(plan),
            modules,mh1_stage_timing_enabled_);
        // The retained basis is the evaluator's own seam, not an admitted
        // artifact: the cursor owns that the composition runs between
        // `h1_forward` and `readout`, this publisher owns what it computes and
        // whether a consumer asked for it. Publishing here (rather than after
        // the walk returns) is what makes the composition an observable,
        // ordered transition instead of a post-hoc tap.
        if(mh1_exchange_)
            cursor.set_hidden_exchange([this,&workspace](std::size_t layer) {
                exchange_mh1_sources(workspace,layer,false);
            });
        cursor.set_retained_product_publisher(
            [this](symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>&
                       target) {
                publish_retained_layer_products(target);
            });
        return cursor.run_all();
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::merge_mh1_pipeline_product_seed(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>& workspace,
    const std::size_t layer)
{
    if(!has_layer_product_seed()&&!layer_product_seed_propagation_valid)
        return;
    const std::size_t width=workspace.widths.layers[layer].layer_output;
    const int nodes=static_cast<int>(workspace.num_nodes);
    // The destination is the same carrier the layer's reverse reads: its own
    // record for the top layer, the fold's output for a descending one. A
    // merge into the layer record of a folded layer is written after the fold
    // consumed that record and never reaches the reverse.
    //
    // The baseline this merge accumulates into is explicit, not inherited.
    // `reset` poisons the dynamic buffers instead of zero-filling them, so a
    // carrier that held NaN or a previous evaluation's adjoint would poison
    // every force here. What makes the write safe is the cursor's order: the
    // step immediately before this one rewrites the whole declared region --
    // `readout` zero-fills and seeds the top layer's record, `fold` assigns the
    // descending layer's seed elementwise -- and no path reaches this merge
    // without that step having run in the same session.
    auto& adjoint=
        symmetrix::mh1_pipeline::mh1_pipeline_layer_output_adjoint(
            workspace,layer);
    // The workspace retains capacity when a later batch has fewer nodes.
    if(width==0||adjoint.size()<static_cast<std::size_t>(nodes)*width)
        throw std::logic_error(
            "the walk's layer adjoint extent disagrees with its declared "
            "width.");
    // The carrier is the contraction adjoint the layer's reverse consumes; a
    // consumer's seed addresses the product output, so it is folded through
    // the layer's product linear here, and this layer's own skip adjoint is
    // propagated to the next lower layer's merge.
    fold_layer_product_seed(static_cast<int>(layer),nodes,
        adjoint.device_data(),/*carrier_level_major=*/true,
        /*carrier_ir_mul=*/false);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::publish_retained_layer_products(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>& workspace)
{
    // A derived family's own stage kinds consume this layer's product output
    // (the same tensor the whole-module node program hands its per-layer
    // readouts), so the walk publishes it into the one retained basis both
    // routes share. The walk's h stage publishes the contraction, not the
    // product: the M2.2 composed tables fold the product linear into the
    // readout, so the tap rebuilds the product from the contraction this walk
    // wrote and the layer input
    // (`products[layer].linear(contr_l) + skip_l(input_l)`), layer by layer,
    // and only while a consumer asked for the features.
    if(!retain_layer_features)
        return;
    const int nodes=static_cast<int>(workspace.num_nodes);
    const std::size_t layers=workspace.slot->layers.size();
    if(retained_layer_products.size()!=layers)
        retained_layer_products.assign(layers,{});
    for(std::size_t layer=0;layer<layers;++layer) {
        auto& state=workspace.slot->layers[layer];
        const std::size_t width=
            workspace.widths.layers[layer].layer_output;
        if(width==0)
            continue;
        if(state.node_program.size()<static_cast<std::size_t>(nodes)*width)
            throw std::logic_error(
                "the walk's layer output extent disagrees with its declared "
                "width.");
        const std::size_t input_width=layer==0
            ?workspace.widths.layers[0].layer_input
            :retained_layer_products[layer-1].extent(1);
        const Precision* input=layer==0
            ?workspace.slot->node_embeddings.device_data()
            :retained_layer_products[layer-1].data();
        materialize_retained_layer_product(
            static_cast<int>(layer),nodes,
            state.node_program.device_data(),
            /*contraction_level_major=*/true,input,
            static_cast<int>(input_width),
            /*input_ir_mul=*/layer==0);
    }
}

template<typename Precision>
symmetrix::mh1_pipeline::Mh1PipelineReverseReport
MaceBackboneKokkosT<Precision>::execute_mh1_pipeline_reverse(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>& workspace,
    const symmetrix::mh1_pipeline::Mh1PipelineReverseGraphT<Precision>& graph,
    const symmetrix::mh1_pipeline::Mh1PipelineReverseLayerTablesT<Precision>*
        tables,
    const symmetrix::mh1_pipeline::Mh1PipelineReverseLinearT<Precision>& fold,
    const double volume)
{
    namespace mh1=symmetrix::mh1_pipeline;
    if(!mh1_pipeline_ready_)
        throw std::logic_error("MH1 pipeline stage modules are not loaded.");
    if(workspace.topology.layers!=mh1::mh1_pipeline_layer_count) {
        using namespace symmetrix::mh1_pipeline;
        const std::size_t depth=workspace.topology.layers;
        const auto generation=mh1_pipeline_bundle_generation_;
        const std::size_t nodes=graph.num_nodes;
        auto report=begin_mh1_pipeline_reverse(
            workspace,graph,tables,fold,volume,mh1_stage_timing_enabled_);
        layer_product_seed_propagation_valid=false;
        for(std::size_t i=depth;i-- >0;) {
            merge_mh1_pipeline_product_seed(workspace,i);
            const auto& r=mh1_pipeline_admitted_module(Mh1StageKind::radial,i,true);
            const auto& h=mh1_pipeline_admitted_module(Mh1StageKind::node_program,i,true);
            execute_mh1_pipeline_reverse_h(
                workspace,graph,i,generation,generation,tables[i],r,h,report);
            execute_mh1_pipeline_reverse_radial(
                workspace,graph,i,generation,generation,tables[i],r,h,report);
            exchange_mh1_sources(workspace,i,true);
            if(i==0) continue;
            const auto* projection=i==1?&fold:fold.next;
            if(!projection||projection->layer!=i
                ||projection->input_dimension!=workspace.widths.layers[i].layer_input
                ||projection->output_dimension!=workspace.widths.layers[i].up)
                throw std::logic_error("MH1 fold descriptor does not match its layer.");
            execute_mh1_pipeline_reverse_fold(
                workspace,*projection,tables[i].prepared_reverse_weights,h,report);
            if(i==2) {
                // This fold differentiates the full product H2. Move the
                // correction to the product seed, leaving the readout's
                // contraction seed separate until the next reverse step.
                auto* correction=workspace.reverse.correction.device_data();
                const auto* previous=workspace.layer_scratch[i]
                    .previous_adjoint.device_data();
                const auto width=projection->input_dimension;
                using Range=Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>;
                // Join the radial contribution with the local linear_res
                // contribution before applying the full product transpose.
                Kokkos::parallel_for("MH1 second fold join",Range(0,nodes*width),
                    KOKKOS_LAMBDA(const std::size_t flat) {
                        correction[flat]+=previous[flat];
                    });
                const auto& layout=mh1_layer_retained_feature_layout(i-1);
                const auto prefix=layout.level_major_prefix;
                const auto within=layout.level_major_within;
                const auto band=layout.level_major_width;
                const bool accumulate=layer_product_seed_propagation_valid;
                auto& storage=layer_product_seed_propagation_storage;
                if(storage.extent(0)!=nodes||storage.extent(1)!=width) {
                    if(accumulate)
                        throw std::logic_error("MH1 third layer skip shape mismatch.");
                    storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
                        "MH1 second fold seed",nodes,width);
                }
                auto propagated=storage;
                auto* seed=workspace.reverse.previous_seed.device_data();
                const auto* readout=workspace.slot->layers[i-1]
                    .node_program_adjoint.device_data();
                Kokkos::parallel_for("MH1 second fold",Range(0,nodes*width),
                    KOKKOS_LAMBDA(const std::size_t flat) {
                        const auto c=flat%width;
                        const auto node=flat/width;
                        const auto index=nodes*prefix(c)+node*band(c)+within(c);
                        propagated(node,c)=correction[index]
                            +(accumulate?propagated(node,c):Precision(0));
                        seed[index]=readout[index];
                    });
                layer_product_seed_propagation_valid=true;
            }
        }
        if(has_zbl)
            execute_mh1_pipeline_zbl(workspace,graph,report);
        end_mh1_pipeline_reverse_node_forces(workspace,graph,volume,report);
        end_mh1_pipeline_reverse_stress(workspace,graph,volume,report);
        end_mh1_pipeline_reverse_directed_forces(workspace,graph,volume,report);
        return report;
    }
    mh1::Mh1PipelineReverseModulesT<Precision> modules;
    for(std::size_t layer=0;layer<mh1::mh1_pipeline_layer_count;++layer) {
        modules.radial[layer]=&mh1_pipeline_admitted_module(
            mh1::Mh1StageKind::radial,layer,true);
        modules.node_program[layer]=&mh1_pipeline_admitted_module(
            mh1::Mh1StageKind::node_program,layer,true);
        modules.message[layer]=&mh1_pipeline_admitted_module(
            mh1::Mh1StageKind::message,layer,true);
    }
    modules.fold=&mh1_pipeline_admitted_module(
        mh1::Mh1StageKind::node_program,1,true);
    modules.bundle_generation=mh1_pipeline_bundle_generation_;
    modules.h_artifact_generation.fill(mh1_pipeline_bundle_generation_);
    modules.message_artifact_generation.fill(mh1_pipeline_bundle_generation_);
    if(has_zbl)
        modules.zbl=[this](mh1::Mh1PipelineWorkspaceT<Precision>& ws,
            const mh1::Mh1PipelineReverseGraphT<Precision>& reverse_graph,
            mh1::Mh1PipelineReverseReport& report) {
            execute_mh1_pipeline_zbl(ws,reverse_graph,report);
        };
    // The retained pre-gate adjoint is released at the previous walk
    // boundary, so a repeated evaluation re-materializes it here (one
    // allocation per walk after a release; a no-op while it is sized).
    for(std::size_t layer=0;layer<workspace.layer_scratch.size();++layer)
        workspace.layer_scratch[layer].pre_gate_adjoint.reserve(
            static_cast<std::size_t>(graph.num_nodes)
            *workspace.widths.layers[layer].pre_gate);
    auto plan=mh1::make_mh1_pipeline_reverse_plan(graph,tables,fold,volume);
    mh1::Mh1PipelineCursorT<Precision> cursor(workspace,std::move(plan),
        std::move(modules),mh1_stage_timing_enabled_);
    // The consumer-seed merge is a cursor step, ordered against the fold that
    // produces the descending layer's carrier: `h1_product_seed` before
    // `h1_reverse`, `h0_product_seed` between `fold` and `h0_reverse`. Folding
    // it here instead would run both merges before the fold, which is exactly
    // the ordering defect the poisoned-buffer reset makes fatal.
    if(mh1_exchange_)
        cursor.set_hidden_exchange([this,&workspace](std::size_t layer) {
            exchange_mh1_sources(workspace,layer,true);
        });
    cursor.set_product_seed_publisher(
        [this](mh1::Mh1PipelineWorkspaceT<Precision>& ws,
            const std::size_t layer) {
            merge_mh1_pipeline_product_seed(ws,layer);
        });
    cursor.run_all();
    auto report=cursor.reverse_report();
    return report;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::execute_mh1_pipeline_zbl(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>& workspace,
    const symmetrix::mh1_pipeline::Mh1PipelineReverseGraphT<Precision>& graph,
    symmetrix::mh1_pipeline::Mh1PipelineReverseReport& report)
{
    {
        namespace mh1=symmetrix::mh1_pipeline;
        if(!mh1_pipeline_ready_)
            throw std::logic_error(
                "MH1 pipeline stage modules are not loaded.");
        // ZBL is one cursor checkpoint; its launch body and timer are the
        // production body's original compact-stream implementation.
        if(has_zbl) {
            mh1::StageObservation zbl_observation(report.timings.zbl,
                report.stage_timing_enabled);
            using memory_space=
                typename Kokkos::DefaultExecutionSpace::memory_space;
            using int_view=Kokkos::View<const int*,memory_space,
                Kokkos::MemoryUnmanaged>;
            using double_view=Kokkos::View<const double*,memory_space,
                Kokkos::MemoryUnmanaged>;
            // The ZBL arm consumes the same compact receiver stream: the
            // compact rows carry the original type ids beside the pair-spline
            // species, and the displacement is reconstructed from the FP64
            // radius and unit direction (no candidate xyz array exists).
            auto& compact=workspace.compact;
            auto& payload=*workspace.slot;
            const std::size_t zbl_edges=compact.capacity;
            int_view node_types(compact.global_node_types.data(),
                static_cast<std::size_t>(graph.num_nodes));
            int_view num_neigh(compact.active_counts.data(),
                static_cast<std::size_t>(graph.num_nodes));
            int_view first_neigh(compact.receiver_offsets.data(),
                static_cast<std::size_t>(graph.num_nodes)+1);
            int_view neigh_types(compact.global_neigh_types.data(),zbl_edges);
            double_view radius(compact.radius.data(),zbl_edges);
            const double energy_scale=static_cast<Precision>(scale);
            if constexpr(std::is_same_v<Precision,float>) {
                using float_view=Kokkos::View<const float*,memory_space,
                    Kokkos::MemoryUnmanaged>;
                float_view unit_direction(
                    compact.unit_xyz.data(),3*zbl_edges);
                ++factorized_zbl_evaluator_stream_launches;
                zbl.compute_ZBL(
                    Kokkos::DefaultExecutionSpace{},
                    static_cast<int>(graph.num_nodes),
                    node_types,num_neigh,neigh_types,atomic_numbers,
                    first_neigh,radius,unit_direction,
                    payload.node_energies.view,compact.directed_forces,
                    0,{},{},energy_scale);
                zbl_observation.stop();
                return;
            }
            // The ZBL arm is the only reader of the reconstructed candidate
            // displacement; allocate it here (growth-only) so a non-ZBL staged
            // walk retains nothing for it.
            if(compact.zbl_xyz.extent(0)<3*compact.capacity)
                compact.zbl_xyz=decltype(compact.zbl_xyz)(
                    "mh1 compact zbl displacement",3*compact.capacity);
            mh1::fill_mh1_pipeline_zbl_displacements(compact);
            double_view xyz(compact.zbl_xyz.data(),3*zbl_edges);
            ensure_view(zbl_energies,zbl_energies_storage,graph.num_nodes);
            ensure_view(zbl_forces,zbl_forces_storage,3*zbl_edges);
            Kokkos::deep_copy(factorized_execution_space,zbl_energies,0.0);
            Kokkos::deep_copy(factorized_execution_space,zbl_forces,0.0);
            ++factorized_zbl_evaluator_stream_launches;
            zbl.compute_ZBL(
                factorized_execution_space,static_cast<int>(graph.num_nodes),
                node_types,num_neigh,neigh_types,atomic_numbers,
                first_neigh,radius,xyz,zbl_energies,zbl_forces);
            auto walk_energies=payload.node_energies.view;
            auto walk_forces=compact.directed_forces;
            const auto zbl_e=zbl_energies;
            const auto zbl_f=zbl_forces;
            Kokkos::parallel_for("add mh1 pipeline zbl energy",
                Kokkos::RangePolicy<decltype(factorized_execution_space),
                    Kokkos::IndexType<std::size_t>>(
                    factorized_execution_space,0,graph.num_nodes),
                KOKKOS_LAMBDA(const std::size_t node) {
                    walk_energies(node)+=energy_scale*zbl_e(node);
                });
            // The compact directed rows are the same buffer the radial edge
            // arm accumulated into; `end` publishes them candidate-indexed.
            // The loop spans the allocation, but only THIS evaluation's
            // active prefix may receive a ZBL contribution.
            const auto active_offsets=compact.receiver_offsets;
            const std::int32_t active_nodes=
                static_cast<std::int32_t>(compact.evaluated_num_nodes);
            Kokkos::parallel_for("add mh1 pipeline zbl forces",
                Kokkos::RangePolicy<decltype(factorized_execution_space),
                    Kokkos::IndexType<std::size_t>>(
                    factorized_execution_space,0,3*zbl_edges),
                KOKKOS_LAMBDA(const std::size_t index) {
                    if(index>=3*static_cast<std::size_t>(
                            active_offsets(active_nodes)))
                        return;
                    walk_forces(index)+=energy_scale*zbl_f(index);
                });
            factorized_execution_space.fence(
                "MH-1 staged ZBL before reductions");
            zbl_observation.stop();
        }
    }
}

// ---------------------------------------------------------------------------
// M5 Task-7: the LAMMPS bundle walk branch
// ---------------------------------------------------------------------------
// The pair style's MH1 evaluation runs the same native forward+reverse pair
// the calculator runs (M5 Task 6) with no Python in the loop. The walk's
// model-static material is assembled from the evaluator's own parsed model
// and from the loaded bundle's stage modules:
//
// * the workspace topology is the ADMITTED packet extents the bundle loader
//   retained (`mh1_pipeline_packet_extents_`), never literals;
// * the parameter arenas are the evaluator's runtime node packs, which are
//   the artifact pack bit for bit except the two segments the host
//   whole-module runtime fuses (M5 Task 3 R2); those two segments are
//   restored from the model's own serialized weights, captured before the
//   fusion runs, so the pack IS the walk's pack on every build;
// * the layer tables, the `e` interlude program, the layer-1 fold
//   descriptor, the spline vocabulary, and the output boundary permutation
//   are read from the structures the whole-module path already parsed
//   (E3Linear's path list and packed segments, the convolution's mul->ir
//   table, the pair-spline tables): one projection, no second model parse.
namespace symmetrix_mh1_walk_detail {

// A model-static or per-graph array's execution-space mirror (M7-A Task 7A).
// The host vector stays the assembly source; the mirror is what the staged
// kernels read on a device build, so a walk never hands a host address to a
// device launch. Growth is realloc-exact, so repeated evaluations of the same
// graph allocate nothing.
template <typename Value>
struct Mh1WalkDeviceMirror {
    Kokkos::View<Value*> view;

    void upload(const Value* source, const std::size_t count)
    {
        if (static_cast<std::size_t>(view.extent(0)) != count)
            view = Kokkos::View<Value*>("mh1 walk mirror", count);
        if (count != 0)
            Kokkos::deep_copy(view,
                Kokkos::View<const Value*, Kokkos::HostSpace,
                    Kokkos::MemoryUnmanaged>(source, count));
    }
    void upload(const std::vector<Value>& source)
    {
        upload(source.data(), source.size());
    }
    template <typename ViewType>
    void upload_view(const ViewType& source)
    {
        if (static_cast<std::size_t>(view.extent(0)) != source.extent(0))
            view = Kokkos::View<Value*>("mh1 walk mirror", source.extent(0));
        if (source.extent(0) != 0)
            Kokkos::deep_copy(view, source);
    }
    template <typename ViewType>
    bool matches(const ViewType& source) const
    {
        if (static_cast<std::size_t>(view.extent(0)) != source.extent(0))
            return false;
        int different = 0;
        auto previous = view;
        Kokkos::parallel_reduce(
            "mh1 walk topology comparison",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, std::size_t>(
                0, source.extent(0)),
            KOKKOS_LAMBDA(const std::size_t index, int& update) {
                if (source(index) != previous(index))
                    update = 1;
            },
            Kokkos::Sum<int>(different));
        return different == 0;
    }
    const Value* data() const { return view.data(); }
};

template <typename IntView>
bool topology_matches(
    const Mh1WalkDeviceMirror<std::int32_t>& prev_nodes_m,
    const Mh1WalkDeviceMirror<std::int32_t>& prev_counts_m,
    const Mh1WalkDeviceMirror<std::int32_t>& prev_neigh_m,
    const Mh1WalkDeviceMirror<std::int32_t>& prev_sources_m,
    const IntView& node_types,
    const IntView& num_neigh,
    const IntView& neigh_types,
    const IntView& neigh_indices,
    const std::size_t nodes,
    const std::size_t edges)
{
    if (static_cast<std::size_t>(prev_nodes_m.view.extent(0)) != nodes
        || static_cast<std::size_t>(prev_counts_m.view.extent(0)) != nodes
        || static_cast<std::size_t>(prev_neigh_m.view.extent(0)) != edges
        || static_cast<std::size_t>(prev_sources_m.view.extent(0)) != edges)
        return false;
    int different = 0;
    const auto prev_nodes = prev_nodes_m.view;
    const auto prev_counts = prev_counts_m.view;
    const auto prev_neigh = prev_neigh_m.view;
    const auto prev_sources = prev_sources_m.view;
    const std::size_t span = std::max(nodes, edges);
    Kokkos::parallel_reduce(
        "mh1 walk topology comparison fused",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, std::size_t>(0, span),
        KOKKOS_LAMBDA(const std::size_t idx, int& update) {
            if (idx < nodes
                && (node_types(idx) != prev_nodes(idx)
                    || num_neigh(idx) != prev_counts(idx)))
                update = 1;
            if (idx < edges
                && (neigh_types(idx) != prev_neigh(idx)
                    || neigh_indices(idx) != prev_sources(idx)))
                update = 1;
        },
        Kokkos::Sum<int>(different));
    return different == 0;
}

} // namespace symmetrix_mh1_walk_detail

template<typename Precision>
struct MaceBackboneKokkosT<Precision>::Mh1PipelineWalkPlan {
    symmetrix::mh1_pipeline::Mh1PipelineTopology topology;
    symmetrix::mh1_pipeline::Mh1PipelineWalkWidths widths;
    std::shared_ptr<symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>>
        workspace =
        std::make_shared<symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<
            Precision>>();

    // The `e` interlude's program (the node embedding as an instruction
    // table; the walk's own spelling, M5 Task 4).
    std::vector<std::int32_t> embedding_model_indices;
    std::vector<std::int32_t> embedding_instructions;
    std::vector<Precision> embedding_path_weights;
    std::vector<Precision> embedding_weights;
    std::vector<Precision> embedding_output_mask;

    // The layer-1 `linear_up` transpose the reverse fold applies.
    std::vector<std::int32_t> fold_instructions;
    std::vector<Precision> fold_path_weights;
    symmetrix::mh1_pipeline::Mh1PipelineReverseLinearT<Precision> fold;

    static constexpr std::size_t layer_count =
        symmetrix::mh1_pipeline::mh1_pipeline_layer_capacity;
    std::vector<std::int32_t> final_fold_instructions;
    std::vector<Precision> final_fold_path_weights;
    symmetrix::mh1_pipeline::Mh1PipelineReverseLinearT<Precision> final_fold;

    // True on a device backend: the plan keeps execution-space mirrors and
    // the composition views address them (M7-A Task 7A). A host build leaves
    // every mirror empty and the host pointer fields authoritative.
    static constexpr bool device_mirrored =
        !std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>;

    // Per-layer tables: the pair-spline coefficients and this graph's
    // compacted species vocabulary are per evaluation; the boundary mask is
    // model-static.
    std::array<std::vector<Precision>, layer_count> spline_coefficients;
    std::array<std::vector<std::int32_t>, layer_count> global_types;
    std::array<std::vector<Precision>, layer_count> output_mask;
    std::array<std::uint32_t, layer_count> edge_types{};
    std::array<std::uint32_t, layer_count> intervals{};
    std::array<std::uint32_t, layer_count> functions{};
    std::array<double, layer_count> spline_h{};
    std::array<double, layer_count> spline_x0{};
    std::array<std::size_t, layer_count> message_edge_harmonics{};
    std::array<std::size_t, layer_count> message_output{};
    std::array<std::size_t, layer_count> radial_source_width{};
    symmetrix::mh1_pipeline::Mh1PipelineForwardLayerTablesT<Precision>
        forward_tables[layer_count]{};
    symmetrix::mh1_pipeline::Mh1PipelineReverseLayerTablesT<Precision>
        reverse_tables[layer_count]{};

    // The node-program and readout parameter arenas (model-static). Seven
    // fields per layer in the renderer's declared order.
    std::array<std::array<std::vector<Precision>, 7>, layer_count> pack_fields;
    std::array<std::vector<Precision>, layer_count> product_parameters;
    std::array<std::vector<Precision>, layer_count> product_tree_weights;
    std::array<std::vector<Precision>, layer_count> readout_parameters;
    std::array<std::vector<Precision>, layer_count> reverse_panels;

    // Read-only evaluator tables the walk's energy tail reads.
    std::vector<double> atomic_energies;
    std::vector<double> radial_basis;
    double cutoff = 0.0;
    double scale = 1.0;
    double shift = 0.0;

    bool static_ready = false;
    bool spline_tables_ready = false;
    bool parameters_filled = false;
    // Set by the evaluator only after exact device topology comparison.
    bool topology_reused = false;
    // True only after forward and reverse complete with the mirrored topology.
    bool derived_graph_valid = false;
    // The last native pair's actual launch accounting. Qualification reads
    // the forward counts and the reverse radial launch record from these.
    symmetrix::mh1_pipeline::Mh1PipelineForwardReport forward_report;
    symmetrix::mh1_pipeline::Mh1PipelineReverseReport reverse_report;

    // Execution-space mirrors and the composition views that address them
    // (M7-A Task 7A). Uploaded once for the model-static arrays and per
    // evaluation for the graph arrays and this graph's tables.
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<std::int32_t>
        embedding_model_indices_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<std::int32_t>
        embedding_instructions_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<Precision>
        embedding_path_weights_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<Precision>
        embedding_weights_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<Precision>
        embedding_output_mask_device;
    std::array<symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<std::int32_t>,
        layer_count> global_types_device;
    std::array<symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<Precision>,
        layer_count> output_mask_device;
    std::array<symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<Precision>,
        layer_count> spline_coefficients_device;
    std::array<symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<Precision>,
        layer_count> reverse_panels_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<double>
        atomic_energies_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<std::int32_t>
        node_types_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<std::int32_t>
        neigh_types_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<std::int32_t>
        num_neigh_device;
    symmetrix_mh1_walk_detail::Mh1WalkDeviceMirror<std::int32_t>
        sources_device;
    symmetrix::mh1_pipeline::Mh1PipelineForwardEmbeddingDeviceT<Precision>
        embedding_device{};
    symmetrix::mh1_pipeline::Mh1PipelineReverseLinearDeviceT<Precision>
        fold_device{};
    symmetrix::mh1_pipeline::Mh1PipelineForwardGraphDeviceT<Precision>
        forward_graph_device{};
    symmetrix::mh1_pipeline::Mh1PipelineReverseGraphDeviceT<Precision>
        reverse_graph_device{};
    std::array<symmetrix::mh1_pipeline::Mh1PipelineForwardTableDeviceT<
            Precision>,
        layer_count> table_device{};
    std::array<symmetrix::mh1_pipeline::Mh1PipelineForwardSplineDeviceT<
            Precision>,
        layer_count> spline_device{};

    // Per-evaluation host graph buffers (kept so repeated evaluations
    // allocate nothing).
    std::vector<std::int32_t> node_types;
    std::vector<std::int32_t> num_neigh;
    std::vector<std::int32_t> neigh_types;
    std::vector<std::int32_t> sources;
};

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_mh1_pipeline_walk(std::string mode)
{
    if(mode=="automatic"||mode=="auto")
        mh1_walk_mode_=Mh1WalkMode::automatic;
    else if(mode=="native")
        mh1_walk_mode_=Mh1WalkMode::native;
    else if(mode=="whole-module"||mode=="whole_module")
        mh1_walk_mode_=Mh1WalkMode::whole_module;
    else
        throw std::invalid_argument(
            "MH1 walk mode must be 'automatic', 'native', or "
            "'whole-module'; got '"+mode+"'.");
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::mh1_pipeline_walk() const
{
    switch(mh1_walk_mode_) {
    case Mh1WalkMode::native: return "native";
    case Mh1WalkMode::whole_module: return "whole-module";
    default: return "automatic";
    }
}

template<typename Precision>
Kokkos::View<const double*>
MaceBackboneKokkosT<Precision>::mh1_walk_node_forces() const
{
    if(!mh1_walk_plan_)
        return {};
    return mh1_walk_plan_->workspace->slot->node_forces.view;
}

template<typename Precision>
const double* MaceBackboneKokkosT<Precision>::mh1_walk_stress_tensor() const
{
    if(!mh1_walk_plan_)
        return nullptr;
    return mh1_walk_plan_->workspace->reverse.stress_tensor.host_data();
}

template<typename Precision>
std::vector<double>
MaceBackboneKokkosT<Precision>::reduce_mh1_walk_segmented_stress(
    const std::span<const std::size_t> atom_offsets,
    const std::span<const double> volumes,
    const std::uint64_t graph_generation) const
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_completed_evaluation_graph_generation)
        throw std::invalid_argument(
            "MH-1 staged segmented stress requires the current completed graph.");
    if(!mh1_last_walk_||!mh1_walk_plan_||!mh1_walk_plan_->workspace)
        throw std::logic_error(
            "MH-1 staged segmented stress requires a completed staged walk.");
    return symmetrix::mh1_pipeline::reduce_mh1_segmented_stress(
        *mh1_walk_plan_->workspace,
        std::vector<std::size_t>(atom_offsets.begin(),atom_offsets.end()),
        std::vector<double>(volumes.begin(),volumes.end()));
}

template<typename Precision>
symmetrix::mh1_pipeline::Mh1PipelineForwardReport
MaceBackboneKokkosT<Precision>::mh1_walk_forward_report() const
{
    if(!mh1_walk_plan_)
        return {};
    return mh1_walk_plan_->forward_report;
}

template<typename Precision>
symmetrix::mh1_pipeline::Mh1PipelineReverseReport
MaceBackboneKokkosT<Precision>::mh1_walk_reverse_report() const
{
    if(!mh1_walk_plan_)
        return {};
    return mh1_walk_plan_->reverse_report;
}

// Build (once) the walk's model-static material, then refresh the per-graph
// tables (spline coefficients and compacted species) for this evaluation.
template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_mh1_pipeline_walk_plan(
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> neigh_types,nlohmann::json& scratch)
{
    using namespace symmetrix::mh1_pipeline;
    {
        if(!mh1_pipeline_ready_)
            throw std::logic_error(
                "MH1 pipeline stage modules are not loaded.");
        if(!mh1_reduced_model_) {
            if(!mh1_reduction_refusal_.empty())
                throw std::invalid_argument(mh1_reduction_refusal_);
            throw std::logic_error("the MH1 walk has no load-time reduced model.");
        }
        if(mh1_walk_plan_&&mh1_walk_plan_->topology_reused)
            return;
        // The pair-spline tables are per graph species; the pair style fits
        // them exactly like the whole-module path does.
        prepare_mh1_pair_spline_for_graph(node_types,neigh_types,0,scratch);
        if(!mh1_walk_plan_)
            mh1_walk_plan_=std::make_shared<Mh1PipelineWalkPlan>();
        auto& plan=*mh1_walk_plan_;
        if(!plan.static_ready) {
            plan.topology=mh1_pipeline_topology_from_json(
                mh1_pipeline_packet_extents_,"packet");
            if(plan.topology.layers!=interactions.size()
                ||products.size()!=interactions.size()
                ||readouts.size()!=interactions.size())
                throw std::logic_error(
                    "MH1 walk packet depth disagrees with the loaded model.");
            for(std::size_t layer=0;layer<plan.topology.layers;++layer) {
                const auto& interaction=interactions[layer];
                auto& widths=plan.widths.layers[layer];
                widths.layer_input=static_cast<std::size_t>(
                    interaction.skip.input_dimension());
                widths.messages=static_cast<std::size_t>(
                    interaction.convolution.output_dimension());
                widths.edge_weights=static_cast<std::size_t>(
                    interaction.convolution.weight_size());
                widths.up=static_cast<std::size_t>(
                    interaction.linear_up.output_dimension());
                widths.pre_gate=static_cast<std::size_t>(
                    interaction.linear_res.output_dimension());
                widths.interaction_output=static_cast<std::size_t>(
                    interaction.linear_2.output_dimension());
                widths.layer_output=static_cast<std::size_t>(
                    products[layer].output_linear().output_dimension());
                widths.gated=static_cast<std::size_t>(
                    interaction.gate.output_size);
                widths.density_path_values=
                    interaction.linear_1.runtime_path_value_count();
                plan.message_edge_harmonics[layer]=static_cast<std::size_t>(
                    interaction.convolution.input_2_dimension());
                plan.message_output[layer]=widths.messages;
                plan.radial_source_width[layer]=static_cast<std::size_t>(
                    interaction.convolution.input_1_dimension());
                // The boundary mask is the monolith's own conditioned ir_mul
                // mask, indexed by the r stage's message component.
                const auto mask=Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),
                    interaction.convolution.execution_output_mask_ir_mul());
                if(mask.extent(0)!=widths.messages)
                    throw std::logic_error(
                        "the MH1 convolution's boundary mask does not "
                        "cover the declared message width at layer "
                        +std::to_string(layer)+".");
                plan.output_mask[layer].assign(
                    mask.data(),mask.data()+mask.extent(0));
            }
            // The `e` interlude program: the node embedding's own path list
            // and packed segments (weights, then bias and mask in ir order).
            {
                const auto& embedding=node_embedding;
                const auto instructions=embedding.runtime_instruction_list();
                const auto weights=Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),embedding.runtime_weights());
                const auto bias=Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),embedding.runtime_bias());
                const auto parameters=embedding.runtime_parameters_ir_mul();
                const std::size_t weight_count=
                    static_cast<std::size_t>(weights.extent(0));
                const std::size_t bias_count=
                    static_cast<std::size_t>(bias.extent(0));
                const std::int64_t input_multiplicity=instructions.empty()
                    ?1:instructions.front().input_multiplicity;
                if(input_multiplicity<=0
                    ||weight_count%static_cast<std::size_t>(
                        input_multiplicity)!=0)
                    throw std::logic_error(
                        "the MH1 node embedding's attribute width is "
                        "inconsistent with its packed weights.");
                const std::size_t embedding_output=
                    static_cast<std::size_t>(embedding.output_dimension());
                if(embedding_output==0||weight_count%embedding_output!=0)
                    throw std::logic_error(
                        "the MH1 node embedding's output width is "
                        "inconsistent with its packed weights.");
                const std::size_t attributes=weight_count/embedding_output;
                if(attributes!=mh1_selected_model_indices_host_.size())
                    throw std::logic_error(
                        "the MH1 node embedding's attribute rows do not match "
                        "the local-to-model map.");
                plan.embedding_model_indices.assign(
                    mh1_selected_model_indices_host_.begin(),
                    mh1_selected_model_indices_host_.end());
                plan.embedding_instructions.reserve(6*instructions.size());
                plan.embedding_path_weights.reserve(instructions.size());
                for(const auto& instruction:instructions) {
                    plan.embedding_instructions.insert(
                        plan.embedding_instructions.end(),
                        {instruction.input_offset,instruction.output_offset,
                         instruction.input_multiplicity,
                         instruction.output_multiplicity,instruction.width,
                         instruction.weight_offset});
                    plan.embedding_path_weights.push_back(
                        static_cast<Precision>(instruction.path_weight));
                }
                plan.embedding_weights.assign(
                    weights.data(),weights.data()+weight_count);
                const std::size_t mask_offset=weight_count+bias_count;
                if(parameters.size()!=mask_offset
                        +static_cast<std::size_t>(
                            embedding.output_dimension()))
                    throw std::logic_error(
                        "the MH1 node embedding's packed segments do not "
                        "cover its declared output width.");
                plan.embedding_output_mask.assign(
                    parameters.begin()+mask_offset,parameters.end());
            }
            // Each `linear_up` transpose descriptor: thirteen columns
            // per path with ABSOLUTE offsets into the layer's pack plus the
            // l-major placement of both blocks. The linear is the pack's
            // first field, so its own segment offsets are the absolute ones.
            for(std::size_t layer=1;layer<plan.topology.layers;++layer) {
                const auto& linear=interactions[layer].linear_up;
                auto& instructions_pack=layer==1
                    ?plan.fold_instructions:plan.final_fold_instructions;
                auto& path_weights=layer==1
                    ?plan.fold_path_weights:plan.final_fold_path_weights;
                auto& fold=layer==1?plan.fold:plan.final_fold;
                fold.layer=layer;
                const auto instructions=linear.runtime_instruction_list();
                const auto blocks=linear.runtime_output_block_list();
                const auto& input_blocks=linear.runtime_input_block_list();
                const auto input_slots=
                    symmetrix::mh1_pipeline::mh1_pipeline_lmajor_block_slots(
                        input_blocks);
                const auto output_slots=
                    symmetrix::mh1_pipeline::mh1_pipeline_lmajor_block_slots(
                        blocks);
                const auto width=plan.widths.layers[layer].up;
                std::vector<int> prefix(width),within(width),band(width);
                for(std::size_t index=0;index<blocks.size();++index) {
                    const auto [first,channels,offset]=output_slots[index];
                    if(offset!=0) continue;
                    const int span=channels*blocks[index].width;
                    for(int c=0;c<span;++c) {
                        prefix.at(first+c)=first;
                        within.at(first+c)=c;
                        band.at(first+c)=span;
                    }
                }
                auto& layout=mh1_source_layout_.at(layer);
                layout.prefix=toKokkosView("MH1 source prefix",prefix);
                layout.within=toKokkosView("MH1 source channel",within);
                layout.band=toKokkosView("MH1 source band",band);
                const std::size_t weight_count=static_cast<std::size_t>(
                    linear.runtime_weights().extent(0));
                const std::size_t bias_count=static_cast<std::size_t>(
                    linear.runtime_bias().extent(0));
                const std::size_t mask_offset=weight_count+bias_count;
                instructions_pack.reserve(
                    symmetrix::mh1_pipeline::
                        mh1_pipeline_fold_instruction_columns
                    *instructions.size());
                path_weights.reserve(instructions.size());
                for(const auto& instruction:instructions) {
                    std::size_t packed_base=0;
                    std::size_t output_index=blocks.size();
                    for(std::size_t index=0;index<blocks.size();++index) {
                        if(blocks[index].offset==instruction.output_offset) {
                            output_index=index;
                            break;
                        }
                        packed_base+=static_cast<std::size_t>(
                            blocks[index].multiplicity)*
                            static_cast<std::size_t>(blocks[index].width);
                    }
                    std::size_t input_index=input_blocks.size();
                    for(std::size_t index=0;index<input_blocks.size();++index)
                        if(input_blocks[index].offset==instruction.input_offset) {
                            input_index=index;
                            break;
                        }
                    if(output_index==blocks.size()
                        ||input_index==input_blocks.size())
                        throw std::logic_error(
                            "the MH1 layer-1 linear_up path names no input "
                            "or output block.");
                    instructions_pack.insert(
                        instructions_pack.end(),
                        {instruction.input_offset,instruction.output_offset,
                         instruction.input_multiplicity,
                         instruction.output_multiplicity,instruction.width,
                         instruction.weight_offset,
                         static_cast<std::int32_t>(
                             mask_offset+packed_base),
                         input_slots[input_index][0],
                         input_slots[input_index][1],
                         input_slots[input_index][2],
                         output_slots[output_index][0],
                         output_slots[output_index][1],
                         output_slots[output_index][2]});
                    path_weights.push_back(Precision(1));
                }
                fold.input_dimension=static_cast<std::size_t>(
                    linear.input_dimension());
                fold.output_dimension=static_cast<std::size_t>(
                    linear.output_dimension());
                fold.num_paths=instructions.size();
            }
            // The parameter arenas: the runtime node packs, which are the
            // artifact pack bit for bit except the two host-fused weight
            // segments, restored from the model's own serialized weights.
            {
                prepare_execution_mh1_node_runtime_parameters();
                const nlohmann::json& declaration=mh1_preparation_model(scratch)
                    .at("native_tree_stage");
                for(std::size_t layer=0;layer<plan.topology.layers;
                    ++layer) {
                    const auto& runtime=
                        execution_mh1_node_runtime[layer];
                    const auto linear=Kokkos::create_mirror_view_and_copy(
                        Kokkos::HostSpace(),runtime.linear_parameters);
                    std::size_t offset=0;
                    if(layer==0)
                        offset=static_cast<std::size_t>(
                            node_embedding.runtime_parameters_ir_mul().size());
                    if(static_cast<std::size_t>(linear.extent(0))<offset)
                        throw std::logic_error(
                            "the MH1 runtime linear pack is shorter than its "
                            "node-embedding prefix.");
                    const auto& interaction=interactions[layer];
                    if(!mh1_reduced_model_)
                        throw std::logic_error(
                            "the MH1 walk has no load-time reduced model.");
                    auto assign_field=[&](const std::size_t field_index,
                                          const std::vector<Precision>& source,
                                          const char* reduced_key=nullptr) {
                        const std::size_t count=source.size();
                        if(offset+count
                            >static_cast<std::size_t>(linear.extent(0)))
                            throw std::logic_error(
                                "the MH1 runtime linear pack is shorter than "
                                "the walk's field layout at layer "
                                +std::to_string(layer)+".");
                        auto& destination=plan.pack_fields[layer][field_index];
                        if(reduced_key==nullptr) {
                            // The closing scalars have no fused runtime segment:
                            // their supplied reduced values are authoritative.
                            destination=source;
                        } else {
                            destination.assign(linear.data()+offset,
                                linear.data()+offset+count);
                            // M2.2: the layer-1 up interlude runs the
                            // composed `H1_weights` (`W_lin0[L] @ W_up1[L]`),
                            // a drop-in replacement for the folded layer-1
                            // linear_up path weights (same block order and
                            // shapes), exactly like the Python route's pack.
                            // Every other field reads its own reduced array.
                            const bool composed_h1_up=
                                layer==1&&std::string_view(reduced_key)
                                    =="linear_up";
                            const auto& reduced=mh1_reduced_model_->arrays.at(
                                composed_h1_up
                                    ?"H1_weights"
                                    :"h"+std::to_string(layer)+"."
                                        +reduced_key+".weights");
                            if(reduced.size()>count)
                                throw std::logic_error(
                                    "the reduced MH1 weight array exceeds its "
                                    "packed field at layer "
                                    +std::to_string(layer)+".");
                            std::transform(reduced.begin(),reduced.end(),
                                destination.begin(),[](const double value) {
                                    return static_cast<Precision>(value);
                                });
                        }
                        offset+=count;
                    };
                    assign_field(0,interaction.linear_up
                        .runtime_parameters_ir_mul(),"linear_up");
                    assign_field(1,interaction.linear_res
                        .runtime_parameters_ir_mul(),"linear_res");
                    assign_field(2,interaction.skip
                        .runtime_parameters_ir_mul(),"skip_tp");
                    assign_field(3,interaction.linear_1
                        .runtime_parameters_ir_mul(),"linear_1");
                    assign_field(4,interaction.linear_2
                        .runtime_parameters_ir_mul(),"linear_2");
                    assign_field(5,products[layer].output_linear()
                        .runtime_parameters_ir_mul(),"product_linear");
                    // The closing scalar pair is the model's alpha and the
                    // M2.4 fold's derived beta/alpha, exactly the staged
                    // artifact's contract; the emitted h bodies normalize by
                    // 1 + density_scale*density and never read beta.
                    const auto& density_scale=mh1_reduced_model_->arrays.at(
                        "h"+std::to_string(layer)+".density_scale");
                    assign_field(6,std::vector<Precision>{interaction.alpha,
                        static_cast<Precision>(density_scale.at(0))});
                    const auto& tree=declaration.at("stages").at(
                        "M"+std::to_string(layer));
                    const auto& weights=tree.at("weights");
                    auto& tree_weights=plan.product_tree_weights[layer];
                    tree_weights.clear();
                    tree_weights.reserve(plan.topology.product_tree_weights[layer]);
                    const bool species_agnostic=
                        declaration.at("species_agnostic").get<bool>();
                    const std::size_t species_count=species_agnostic
                        ?plan.topology.product_tree_species:weights.size();
                    for(std::size_t species=0;species<species_count;++species) {
                        const auto& species_weights=weights.at(
                            species_agnostic?0:species);
                        for(const auto& row:species_weights)
                            for(const auto& value:row)
                                tree_weights.push_back(
                                    static_cast<Precision>(value.get<double>()));
                    }
                    if(tree_weights.size()
                        !=plan.topology.product_tree_weights[layer])
                        throw std::logic_error(
                            "the MH1 native tree weights do not match the "
                            "walk's packet arena at layer "
                            +std::to_string(layer)+".");
                    if(offset!=static_cast<std::size_t>(linear.extent(0)))
                        throw std::logic_error(
                            "the MH1 runtime linear pack is longer than the "
                            "walk's field layout at layer "
                            +std::to_string(layer)+".");
                    // The reduced arrays are also the unfused source for the
                    // two linears the float whole-module path rewrites. The
                    // factored Host h0 reverse consumes the same transposed
                    // panel arena as the device route; legacy Host bodies
                    // continue to read the runtime linear pack.
                    {
                        const std::array<const E3LinearKokkosT<Precision>*,6>
                            linears{&interaction.linear_up,&interaction.linear_res,
                                &interaction.skip,&interaction.linear_1,
                                &interaction.linear_2,
                                &products[layer].output_linear()};
                        auto& panels=plan.reverse_panels[layer];
                        // One raw, transposed panel per angular level l of
                        // each linear: panel[k*W_in(l)+j] holds the packed
                        // weight of output row k = output_within+target and
                        // input column j = input_within+source. The staged
                        // reverse GEMM applies the output mask on its loads;
                        // path weights are already folded into these panels.
                        // A level is every output block of one width (2*l+1)
                        // concatenated in projected block order, and it exists
                        // only when an instruction names an input block with
                        // that l; its W_out and W_in are the level's summed
                        // output and input multiplicities.
                        struct ReversePanelLevel {
                            int width=0;
                            std::size_t input_width=0;
                            std::size_t output_width=0;
                        };
                        std::array<std::vector<ReversePanelLevel>,6> levels;
                        std::size_t panel_count=0;
                        for(std::size_t field=0;field<linears.size();++field) {
                            const auto& linear=*linears[field];
                            const auto& instructions=
                                linear.runtime_instruction_list();
                            const auto& blocks=
                                linear.runtime_output_block_list();
                            auto& linear_levels=levels[field];
                            for(const auto& instruction:instructions) {
                                const bool known=std::any_of(linear_levels.begin(),
                                    linear_levels.end(),
                                    [&](const ReversePanelLevel& level) {
                                        return level.width==instruction.width;
                                    });
                                if(!known)
                                    linear_levels.push_back(
                                        ReversePanelLevel{instruction.width});
                            }
                            std::sort(linear_levels.begin(),linear_levels.end(),
                                [](const ReversePanelLevel& left,
                                   const ReversePanelLevel& right) {
                                    return left.width<right.width;
                                });
                            for(auto& level:linear_levels) {
                                for(const auto& instruction:instructions)
                                    if(instruction.width==level.width)
                                        level.input_width+=
                                            static_cast<std::size_t>(
                                                instruction.input_multiplicity);
                                for(const auto& block:blocks)
                                    if(block.width==level.width)
                                        level.output_width+=
                                            static_cast<std::size_t>(
                                                block.multiplicity);
                                panel_count+=
                                    level.input_width*level.output_width;
                            }
                        }
                        panels.clear();
                        panels.reserve(panel_count);
                        for(std::size_t field=0;field<linears.size();++field) {
                            const auto& linear=*linears[field];
                            const auto& instructions=
                                linear.runtime_instruction_list();
                            const auto& blocks=
                                linear.runtime_output_block_list();
                            const auto& parameters=plan.pack_fields[layer][field];
                            for(const auto& level:levels[field]) {
                                const std::size_t base=panels.size();
                                panels.resize(base
                                    +level.input_width*level.output_width,
                                    Precision(0));
                                std::size_t input_within=0;
                                for(const auto& instruction:instructions) {
                                    if(instruction.width!=level.width)
                                        continue;
                                    std::size_t output_within=0;
                                    bool found=false;
                                    for(const auto& block:blocks) {
                                        if(block.width!=level.width)
                                            continue;
                                        if(block.offset
                                            ==instruction.output_offset) {
                                            found=true;
                                            break;
                                        }
                                        output_within+=static_cast<std::size_t>(
                                            block.multiplicity);
                                    }
                                    if(!found)
                                        throw std::logic_error(
                                            "an MH1 reverse panel path names no output block.");
                                    const std::size_t weights=
                                        static_cast<std::size_t>(
                                            instruction.input_multiplicity)
                                        *instruction.output_multiplicity;
                                    const std::size_t weight_base=
                                        static_cast<std::size_t>(
                                            instruction.weight_offset);
                                    const std::size_t targets=
                                        static_cast<std::size_t>(
                                            instruction.output_multiplicity);
                                    if(weight_base+weights>parameters.size()
                                        ||output_within+targets
                                            >level.output_width)
                                        throw std::logic_error(
                                            "an MH1 reverse panel exceeds its packed field.");
                                    for(int target=0;
                                        target<instruction.output_multiplicity;++target)
                                        for(int source=0;
                                            source<instruction.input_multiplicity;++source)
                                            panels[base+(output_within
                                                    +static_cast<std::size_t>(target))
                                                    *level.input_width
                                                +input_within
                                                +static_cast<std::size_t>(source)]=
                                                parameters[weight_base
                                                    +static_cast<std::size_t>(source)
                                                        *instruction.output_multiplicity
                                                    +target];
                                    input_within+=static_cast<std::size_t>(
                                        instruction.input_multiplicity);
                                }
                            }
                        }
                        if(panels.size()!=panel_count)
                            throw std::logic_error(
                                "the MH1 reverse panel arena has the wrong extent.");
                    }
                }
                for(std::size_t layer=0;layer<plan.topology.layers;
                    ++layer) {
                    const auto product=Kokkos::create_mirror_view_and_copy(
                        Kokkos::HostSpace(),
                        execution_mh1_node_runtime[layer].product_parameters);
                    plan.product_parameters[layer].assign(
                        product.data(),product.data()+product.extent(0));
                    // M2.2: the walk's readout arena is the reducer's COMPOSED
                    // flat pack (layer 0 `q`; layer 1 U^T, V^T, B, w2, c), not
                    // the retained whole-module runtime's raw linear pack.
                    const auto& readout=mh1_reduced_model_->arrays.at(
                        "layer_"+std::to_string(layer)+".readout");
                    plan.readout_parameters[layer].assign(
                        readout.begin(),readout.end());
                }
            }
            plan.atomic_energies=mh1_walk_atomic_energies_;
            plan.radial_basis=mh1_walk_radial_basis_;
            plan.cutoff=r_cut;
            plan.scale=scale;
            plan.shift=shift;
            plan.static_ready=true;
            if constexpr(Mh1PipelineWalkPlan::device_mirrored) {
                // Model-static mirrors: uploaded once, reused by every
                // evaluation (M7-A Task 7A's multi-step reuse contract).
                plan.embedding_model_indices_device.upload(
                    plan.embedding_model_indices);
                plan.embedding_instructions_device.upload(
                    plan.embedding_instructions);
                plan.embedding_path_weights_device.upload(
                    plan.embedding_path_weights);
                plan.embedding_weights_device.upload(
                    plan.embedding_weights);
                plan.embedding_output_mask_device.upload(
                    plan.embedding_output_mask);
                plan.atomic_energies_device.upload(plan.atomic_energies);
                for(std::size_t i=0;i<plan.topology.layers;++i) {
                    plan.output_mask_device[i].upload(plan.output_mask[i]);
                    plan.reverse_panels_device[i].upload(plan.reverse_panels[i]);
                }
                plan.embedding_device.model_indices=
                    plan.embedding_model_indices_device.data();
                plan.embedding_device.instructions=
                    plan.embedding_instructions_device.data();
                plan.embedding_device.path_weights=
                    plan.embedding_path_weights_device.data();
                plan.embedding_device.weights=
                    plan.embedding_weights_device.data();
                plan.embedding_device.output_mask=
                    plan.embedding_output_mask_device.data();
                plan.fold.device=&plan.fold_device;
                plan.final_fold.device=&plan.fold_device;
            }
        }
        // A neighbor rebuild can change every edge without changing
        // the model's active species. The walk owns its coefficient copies
        // and table pointers for the lifetime of this model and bundle.
        // Republish only when the ordered species vocabulary changes.
        if(plan.spline_tables_ready&&plan.global_types[0]==mh1_spline_global_types_)
            return;
        plan.spline_tables_ready=false;
        // This graph's compacted pair-spline species vocabulary.
        plan.global_types[0].assign(
            mh1_spline_global_types_.begin(),mh1_spline_global_types_.end());
        for(std::size_t i=1;i<plan.topology.layers;++i)
            plan.global_types[i]=plan.global_types[0];
        for(std::size_t layer=0;layer<plan.topology.layers;++layer) {
            const auto& spline=interactions[layer].pair_spline;
            const int types=spline.edge_type_count();
            const int interval_count=spline.interval_count();
            const int function_count=spline.function_count();
            if(!interactions[layer].pair_spline_ready||types==0
                ||interval_count==0||function_count==0)
                throw std::runtime_error(
                    "the MH1 pair-spline table is not ready for this graph's "
                    "species at layer "+std::to_string(layer)+".");
            Kokkos::View<const Precision****,Kokkos::LayoutRight> coefficients(
                spline.coefficient_data(),types,interval_count,4,
                function_count);
            const auto host=Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(),coefficients);
            plan.spline_coefficients[layer].assign(
                host.data(),host.data()+host.size());
            if constexpr(Mh1PipelineWalkPlan::device_mirrored)
                plan.spline_coefficients_device[layer].upload(
                    plan.spline_coefficients[layer]);
            plan.edge_types[layer]=static_cast<std::uint32_t>(types);
            plan.intervals[layer]=
                static_cast<std::uint32_t>(interval_count);
            plan.functions[layer]=
                static_cast<std::uint32_t>(function_count);
            plan.spline_h[layer]=spline.spline_h();
            plan.spline_x0[layer]=spline.spline_x0();
        }
        for(std::size_t layer=0;layer<plan.topology.layers;++layer) {
            auto& table=plan.forward_tables[layer];
            table.spline.coefficients=plan.spline_coefficients[layer].data();
            table.spline.edge_types=plan.edge_types[layer];
            table.spline.intervals=plan.intervals[layer];
            table.spline.functions=plan.functions[layer];
            table.spline.h=plan.spline_h[layer];
            table.spline.x0=plan.spline_x0[layer];
            table.global_types=plan.global_types[layer].data();
            table.global_type_count=plan.global_types[layer].size();
            table.output_mask=plan.output_mask[layer].data();
            table.output_mask_dimension=plan.output_mask[layer].size();
            if constexpr(Mh1PipelineWalkPlan::device_mirrored) {
                plan.global_types_device[layer].upload(
                    plan.global_types[layer]);
                auto& device=plan.table_device[layer];
                device.spline_coefficients=
                    plan.spline_coefficients_device[layer].data();
                device.global_types=
                    plan.global_types_device[layer].data();
                device.output_mask=plan.output_mask_device[layer].data();
                auto& spline=plan.spline_device[layer];
                spline.coefficients=
                    plan.spline_coefficients_device[layer].data();
                table.device=&device;
                table.device_spline=&spline;
            }
            auto& reverse_table=plan.reverse_tables[layer];
            reverse_table.stage=table;
            reverse_table.extents.message_edge_harmonics=
                plan.message_edge_harmonics[layer];
            reverse_table.extents.message_output=plan.message_output[layer];
            reverse_table.extents.radial_source_width=
                plan.radial_source_width[layer];
            reverse_table.prepared_reverse_weights_count=
                plan.reverse_panels[layer].size();
            if constexpr(Mh1PipelineWalkPlan::device_mirrored)
                reverse_table.prepared_reverse_weights=
                    plan.reverse_panels_device[layer].data();
            else
                reverse_table.prepared_reverse_weights=
                    plan.reverse_panels[layer].data();
        }
        if(plan.topology.layers==3) plan.fold.next=&plan.final_fold;
        plan.final_fold.instructions=plan.final_fold_instructions.data();
        plan.final_fold.path_weights=plan.final_fold_path_weights.data();
        plan.fold.instructions=plan.fold_instructions.empty()
            ?nullptr:plan.fold_instructions.data();
        plan.fold.path_weights=plan.fold_path_weights.empty()
            ?nullptr:plan.fold_path_weights.data();
        plan.spline_tables_ready=true;
    }
}

// True when this evaluation goes through the native bundle walk. `automatic`
// resolves PER BACKEND: the walk's staged artifacts launch from host entries
// or their device arm, so an automatic request keeps the whole-module
// algorithm on a device build (the pre-bundle device surface). An explicit
// `native` request still reaches the walk (and its device arm or refusal).
template<typename Precision>
bool MaceBackboneKokkosT<Precision>::mh1_walk_selected() const
{
    bool selected = mh1_walk_mode_ != Mh1WalkMode::whole_module;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (mh1_walk_mode_ == Mh1WalkMode::automatic)
        selected = false;
#endif
    return selected;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::ensure_mh1_pipeline_walk_workspace(
    const std::size_t feature_nodes, const std::size_t edges)
{
    const auto nodes=mh1_exchange_ ? static_cast<std::size_t>(mh1_owned_) : feature_nodes;
    if(mh1_exchange_&&mh1_walk_tiled_)
        throw std::invalid_argument("MH1 halo exchange requires an untiled walk.");
    using namespace symmetrix::mh1_pipeline;
    mh1_tile_v4_workspace_owned_ = false;
    if(!mh1_walk_plan_)
        throw std::logic_error("the MH1 walk workspace has no prepared plan");
    auto& plan=*mh1_walk_plan_;
    auto& workspace=*plan.workspace;
    if(mh1_walk_tiled_&&!workspace.node_state_policy_frozen) {
        workspace.tile_mode=Mh1PipelineTileMode::tiled;
        workspace.tile_rows=mh1_walk_tile_rows_;
        set_mh1_pipeline_node_state_policy(workspace,mh1_walk_tile_policy_);
#ifdef KOKKOS_ENABLE_CUDA
        if(!workspace.tile_rows) {
            ExecutionMH1CudaDeviceGuard guard(
                execution_mh1_device_ordinal(factorized_execution_space));
            if(cudaMemGetInfo(&workspace.device_free_bytes,
                    &workspace.device_total_bytes)!=cudaSuccess)
                throw std::runtime_error(
                    "MH1 tiled walk could not query CUDA memory.");
        }
#endif
    }
    ensure_mh1_pipeline_workspace(workspace,plan.topology,plan.widths,nodes,edges,feature_nodes);
    if(mh1_walk_tiled_)
        begin_mh1_pipeline_walk(workspace,nodes);
    ensure_mh1_pipeline_forward_scratch(workspace.forward,plan.topology,
        plan.widths,nodes,edges,num_lm,plan.embedding_model_indices.size());
    std::size_t message_edge_harmonics=0;
    std::size_t message_output=0;
    for(std::size_t layer=0;layer<plan.topology.layers;++layer) {
        message_edge_harmonics=std::max(message_edge_harmonics,
            plan.message_edge_harmonics[layer]);
        message_output=std::max(message_output,plan.message_output[layer]);
    }
    ensure_mh1_pipeline_reverse_scratch(workspace.reverse,plan.topology,
        plan.widths,nodes,edges,message_edge_harmonics,message_output);
    if(feature_nodes>nodes) {
        workspace.forward.node_species.reserve(feature_nodes);
        for(std::size_t layer=0;layer<plan.topology.layers;++layer)
            workspace.reverse.source_adjoint.reserve(
                feature_nodes*plan.widths.layers[layer].up);
    }
    mh1_compact_graph_=&workspace.compact;
    if(plan.parameters_filled) return;
    for(std::size_t layer=0;layer<plan.topology.layers;++layer) {
        for(std::size_t field=0;field<7;++field) {
            const auto dynamic=mh1_pipeline_node_program_pack_fields[layer][field];
            fill_mh1_pipeline_parameter_arena(workspace,dynamic,
                plan.pack_fields[layer][field]);
        }
        const auto copy_field=[&](const Mh1PipelineDynamicField field,
                                  const std::vector<Precision>& values) {
            fill_mh1_pipeline_parameter_arena(workspace,field,values);
        };
        copy_field(layer==0
                ?Mh1PipelineDynamicField::layer_0_folded_correlation_coefficients
                :layer==1?Mh1PipelineDynamicField::layer_1_folded_correlation_coefficients
                :Mh1PipelineDynamicField::layer_2_folded_correlation_coefficients,
            plan.product_parameters[layer]);
        copy_field(layer==0
                ?Mh1PipelineDynamicField::layer_0_product_tree_weights
                :layer==1?Mh1PipelineDynamicField::layer_1_product_tree_weights
                :Mh1PipelineDynamicField::layer_2_product_tree_weights,
            plan.product_tree_weights[layer]);
        copy_field(layer==0?Mh1PipelineDynamicField::layer_0_readout
                :layer==1?Mh1PipelineDynamicField::layer_1_readout
                :Mh1PipelineDynamicField::layer_2_readout,
            plan.readout_parameters[layer]);
    }
    auto& tables=workspace.read_only_tables;
    tables.radial_basis=plan.radial_basis.empty()
        ?nullptr:plan.radial_basis.data();
    tables.atomic_energies=plan.atomic_energies.empty()
        ?nullptr:plan.atomic_energies.data();
    if constexpr(Mh1PipelineWalkPlan::device_mirrored)
        tables.atomic_energies_device=plan.atomic_energies.empty()?nullptr
            :plan.atomic_energies_device.data();
    tables.cutoff=plan.cutoff;
    tables.scale=plan.scale;
    tables.shift=plan.shift;
    if(!mh1_reduced_model_)
        throw std::logic_error("the MH1 walk has no load-time reduced model.");
    const std::size_t h0_rows=mh1_selected_model_indices_host_.size();
    if(h0_rows==0)
        throw std::logic_error("the MH1 walk has no exported h0 species rows.");
    const auto h0_table=[&](const char* name) {
        const auto& values=mh1_reduced_model_->arrays.at(name);
        return std::vector<Precision>(values.begin(),values.end());
    };
    const auto h0_up=h0_table("h0_up");
    const auto h0_skip=h0_table("h0_skip");
    const auto h0_residual=h0_table("h0_residual");
    const std::vector<std::int32_t> h0_model_indices(
        mh1_selected_model_indices_host_.begin(),
        mh1_selected_model_indices_host_.end());
    fill_mh1_pipeline_h0_tables(workspace,h0_up,h0_up.size()/h0_rows,
        h0_skip,h0_skip.size()/h0_rows,h0_residual,
        h0_residual.size()/h0_rows,h0_model_indices);
    const auto h1_bias=plan.topology.layers==1
        ?std::vector<Precision>{}:h0_table("H1_bias");
    if(plan.topology.layers==3)
        workspace.h2_zero_bias.resize(h0_rows*plan.widths.layers[2].up);
    const auto& shift_values=mh1_reduced_model_->arrays.at("atomic_energy_shift");
    const std::vector<double> atomic_energy_shift(
        shift_values.begin(),shift_values.end());
    fill_mh1_pipeline_h1_tables(workspace,h1_bias,
        h1_bias.size()/h0_rows,atomic_energy_shift);
    plan.parameters_filled=true;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_mh1_factorized_l0(
    const std::uint64_t graph_generation)
{
    using namespace symmetrix::mh1_pipeline;
    mh1_l0_attempted_generation_=graph_generation;
    mh1_l0_selected_generation_=0;
    mh1_l0_selection_.reset();
    mh1_l0_prepare_reason_.clear();
    mh1_l0_prepared_key_=Mh1L0CacheKey{};
    // The tiled H stages replay the unfactored R0 output. A factored
    // projection discards that output before the seeded reverse.
    if(mh1_walk_tiled_||interactions.size()!=2)
        return;
    std::string injected_failure=std::move(
        mh1_l0_prepare_failure_override_);
    mh1_l0_prepare_failure_override_.clear();
    const auto fail=[&](std::string reason) {
        mh1_l0_prepare_reason_=std::move(reason);
        if(mh1_walk_plan_&&mh1_walk_plan_->workspace)
            set_mh1_pipeline_factored_l0_unavailable(
                *mh1_walk_plan_->workspace,mh1_l0_prepare_reason_);
    };
    try {
    std::vector<int> local_types=execution_prepared_node_types_host;
    local_types.insert(local_types.end(),
        execution_prepared_neigh_types_host.begin(),
        execution_prepared_neigh_types_host.end());
    std::sort(local_types.begin(),local_types.end());
    local_types.erase(std::unique(local_types.begin(),local_types.end()),
        local_types.end());
    std::vector<int> active;
    for(const int local:local_types) {
        const int model=mh1_selected_model_indices_host_.at(
            static_cast<std::size_t>(local));
        mh1_l0_prepared_key_.local_to_model.insert(
            mh1_l0_prepared_key_.local_to_model.end(),{local,model});
        active.push_back(model);
    }
    std::sort(active.begin(),active.end());
    active.erase(std::unique(active.begin(),active.end()),active.end());
    mh1_l0_prepared_key_.model_sha256=mh1_model_sha256_;
    mh1_l0_prepared_key_.sorted_active_model_indices=active;
    mh1_l0_prepared_key_.precision=std::is_same_v<Precision,double>
        ?"float64":"float32";
    mh1_l0_prepared_key_.algebra="m4-l0-v1";

    if(mh1_walk_plan_) mh1_walk_plan_->topology_reused=false;
    if(injected_failure.starts_with("walk_plan_failure:")
        ||injected_failure.starts_with("pair_spline_failure:"))
        throw std::runtime_error(injected_failure);
    nlohmann::json scratch;
    prepare_mh1_pipeline_walk_plan(
        execution_prepared_node_types,execution_prepared_neigh_types,scratch);
    if(injected_failure.starts_with("workspace_allocation_failure:"))
        throw std::bad_alloc();
    if(injected_failure.starts_with("workspace_layout_failure:"))
        throw std::runtime_error(injected_failure);
    ensure_mh1_pipeline_walk_workspace(
        execution_prepared_node_types.extent(0),
        execution_prepared_neigh_types.extent(0));
    auto& workspace=*mh1_walk_plan_->workspace;
        if(!injected_failure.empty()) {
            const std::string reason=std::move(injected_failure);
            fail((reason.starts_with("allocation_failure:")
                    ?"l0_prepare_allocation_failed: "
                    :"l0_prepare_unavailable: ")+reason);
            return;
        }
        auto entry=mh1_l0_table_cache().find(mh1_l0_prepared_key_);
        if(!entry) {
            auto prepared=prepare_mh1_l0_tables(
                mh1_preparation_model(scratch),active,&mh1_reduced_model_.value());
            if(!prepared.tables) {
                const auto& reason=prepared.unavailable_reason;
                fail((reason.starts_with("allocation_failure:")
                        ?"l0_prepare_allocation_failed: "
                        :"l0_prepare_unavailable: ")+reason);
                return;
            }
            entry=mh1_l0_table_cache().insert(mh1_l0_prepared_key_,
                std::make_shared<const Mh1L0Tables>(std::move(*prepared.tables)));
        }
        mh1_l0_selection_=entry;
        mh1_l0_selection_key_=mh1_l0_prepared_key_;
        mh1_l0_selected_generation_=graph_generation;
        set_mh1_pipeline_factored_l0_tables(workspace,entry->tables);
        ensure_mh1_pipeline_factored_l0_scratch(workspace,
            workspace.num_nodes,
            execution_prepared_neigh_types.extent(0));
        if(!workspace.factored_l0.unavailable_reason.empty())
            fail("l0_layout_unavailable: "
                +workspace.factored_l0.unavailable_reason);
    } catch(const std::bad_alloc&) {
        if(injected_failure.starts_with("workspace_allocation_failure:"))
            fail("l0_prepare_allocation_failed: "+injected_failure);
        else
            fail("l0_prepare_allocation_failed: allocation_failure: "
                "evaluator-native layer-0 cache or workspace");
    } catch(const std::exception& error) {
        fail("l0_prepare_unavailable: "+std::string(error.what()));
    }
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::mh1_factorized_l0_ready(
    const std::uint64_t graph_generation) const
{
    if(!mh1_walk_selected()||!mh1_pipeline_ready_
        ||graph_generation==0
        ||mh1_l0_attempted_generation_!=graph_generation
        ||mh1_l0_selected_generation_!=graph_generation
        ||!mh1_l0_selection_||!mh1_walk_plan_
        ||mh1_l0_selection_key_!=mh1_l0_prepared_key_
        ||!mh1_l0_prepare_reason_.empty())
        return false;
    const auto& workspace=*mh1_walk_plan_->workspace;
    const auto& state=workspace.factored_l0;
    const std::size_t nodes=workspace.num_nodes;
    const std::size_t edges=execution_prepared_neigh_types.extent(0);
    const std::size_t stride=state.phi0_stride();
    return state.tables==mh1_l0_selection_->tables
        &&state.unavailable_reason.empty()&&stride!=0
        &&workspace.capacity_nodes>=nodes&&workspace.capacity_edges>=edges
        &&state.phi0_capacity_nodes>=nodes&&state.neigh_capacity>=edges
        &&state.phi0.size()>=nodes*stride&&state.dphi0.size()>=nodes*stride
        &&state.node_compact_types.size()>=nodes
        &&state.neigh_compact_types.size()>=std::max<std::size_t>(1,edges)
        &&state.tables->sorted_active_model_indices
            ==mh1_l0_prepared_key_.sorted_active_model_indices;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::evict_mh1_l0_cache_for_testing()
{
    mh1_l0_test_active_eviction_observed_=false;
    mh1_l0_test_active_eviction_in_use_=0;
    mh1_l0_test_active_eviction_entries_=0;
    mh1_l0_test_active_eviction_delta_=0;
    auto& cache=mh1_l0_table_cache();
    cache.evict_for_testing();
    mh1_l0_evict_during_next_evaluation_for_testing_=
        mh1_l0_selection_!=nullptr;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::invalidate_mh1_l0_selection_for_testing(
    std::string reason)
{
    mh1_l0_selection_.reset();
    mh1_l0_selected_generation_=0;
    mh1_l0_attempted_generation_=0;
    mh1_l0_prepare_reason_=std::move(reason);
    if(mh1_walk_plan_)
        symmetrix::mh1_pipeline::set_mh1_pipeline_factored_l0_unavailable(
            *mh1_walk_plan_->workspace,mh1_l0_prepare_reason_);
}

template<typename Precision>
nlohmann::json MaceBackboneKokkosT<Precision>::mh1_l0_diagnostics() const
{
    const auto cache=mh1_l0_table_cache().diagnostics();
    nlohmann::json local_to_model=nlohmann::json::array();
    for(std::size_t index=0;index<mh1_l0_prepared_key_.local_to_model.size();
        index+=2)
        local_to_model.push_back({
            mh1_l0_prepared_key_.local_to_model[index],
            mh1_l0_prepared_key_.local_to_model[index+1]});
    nlohmann::json result={
        {"route",mh1_l0_route_},
        {"fallback_reason",mh1_l0_fallback_reason_.empty()
            ?nlohmann::json():nlohmann::json(mh1_l0_fallback_reason_)},
        {"preparations",cache.preparations},
        {"cache_hits",cache.hits},{"cache_misses",cache.misses},
        {"cache_entries",cache.entries},{"cache_bytes",cache.bytes},
        {"cache_evictions",cache.evictions},{"cache_in_use",cache.in_use},
        {"cache_max_entries",cache.max_entries},
        {"cache_max_bytes",cache.max_bytes},
        {"test_cache_only_eviction_observed",
            cache.test_cache_only_eviction_observed},
        {"test_cache_only_eviction_in_use",
            cache.test_cache_only_eviction_in_use},
        {"test_cache_only_eviction_entries",
            cache.test_cache_only_eviction_entries},
        {"test_cache_only_eviction_delta",
            cache.test_cache_only_eviction_delta},
        {"test_active_eviction_observed",
            mh1_l0_test_active_eviction_observed_},
        {"test_active_eviction_in_use",mh1_l0_test_active_eviction_in_use_},
        {"test_active_eviction_entries",mh1_l0_test_active_eviction_entries_},
        {"test_active_eviction_delta",mh1_l0_test_active_eviction_delta_},
        {"timed_preparations",mh1_l0_timed_preparations_},
        {"timed_workspace_growth_bytes",mh1_l0_timed_workspace_growth_bytes_},
        {"factored_evaluations",mh1_l0_factored_evaluations_},
        {"fallback_evaluations",mh1_l0_fallback_evaluations_},
        {"selected_token",mh1_l0_selected_generation_},
        {"prepared_token",mh1_l0_attempted_generation_},
        {"model_sha256",mh1_model_sha256_},
        {"local_to_model",std::move(local_to_model)},
        {"sorted_active_model_indices",
            mh1_l0_prepared_key_.sorted_active_model_indices},
        {"active_type_count",
            mh1_l0_prepared_key_.sorted_active_model_indices.size()},
        {"basis_width",0},{"level_widths",nlohmann::json::array()},
        {"workspace_bytes",std::size_t{0}},
        {"factored_r0_launches",std::size_t{0}},
        {"factored_h0_launches",std::size_t{0}},
        {"legacy_l0_r0_launches",std::size_t{0}},
        {"legacy_l0_h0_launches",std::size_t{0}},
        {"reverse_l0_route","legacy"},
        {"reverse_l0_fallback_reason",nlohmann::json()},
        {"reverse_factored_r0_reverse_launches",std::size_t{0}},
        {"reverse_factored_h0_reverse_launches",std::size_t{0}},
        {"reverse_legacy_l0_r0_reverse_launches",std::size_t{0}},
        {"reverse_legacy_l0_h0_reverse_launches",std::size_t{0}}};
    if(mh1_l0_selection_) {
        result["basis_width"]=mh1_l0_selection_->tables->basis_width;
        result["level_widths"]=mh1_l0_selection_->tables->level_widths;
    }
    if(mh1_walk_plan_) {
        const auto& plan=*mh1_walk_plan_;
        result["workspace_bytes"]=plan.workspace->bytes();
        result["tile_rows"]=plan.forward_report.tile_rows;
        result["tile_count"]=plan.forward_report.tile_count;
        result["tile_launches"]=plan.forward_report.tile_launches;
        result["radial_tile_launches"]=plan.reverse_report.radial_tile_launches;
        result["factored_r0_launches"]=
            plan.forward_report.factored_r0_launches;
        result["factored_h0_launches"]=
            plan.forward_report.factored_h0_launches;
        result["legacy_l0_r0_launches"]=
            plan.forward_report.legacy_l0_r0_launches;
        result["legacy_l0_h0_launches"]=
            plan.forward_report.legacy_l0_h0_launches;
        result["reverse_l0_route"]=plan.reverse_report.l0_route;
        result["reverse_l0_fallback_reason"]=
            plan.reverse_report.l0_fallback_reason.empty()
            ?nlohmann::json():nlohmann::json(
                plan.reverse_report.l0_fallback_reason);
        result["reverse_factored_r0_reverse_launches"]=
            plan.reverse_report.factored_r0_reverse_launches;
        result["reverse_factored_h0_reverse_launches"]=
            plan.reverse_report.factored_h0_reverse_launches;
        result["reverse_legacy_l0_r0_reverse_launches"]=
            plan.reverse_report.legacy_l0_r0_reverse_launches;
        result["reverse_legacy_l0_h0_reverse_launches"]=
            plan.reverse_report.legacy_l0_h0_reverse_launches;
    }
    return result;
}

// One pair-style evaluation through the walk: the graph in the pair style's
// own receiver-major layout, the forward then the reverse composition on one
// persistent workspace, and the walk's own per-atom-force and stress
// reductions published for the caller.
template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_mh1_pipeline_walk(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> distances)
{
    // The explicit-geometry route: the caller's FP64 displacement triples and
    // FP64 radius are the compact producer's input. No full-candidate
    // harmonic or radius array is materialized by the walk; the producer's
    // fill emits the compact unit directions and harmonics.
    if(distances.extent(0)!=xyz.extent(0)/3)
        throw std::invalid_argument(
            "the MH1 bundle walk needs one distance per edge and three "
            "coordinates per edge.");
    symmetrix::mh1_pipeline::Mh1PipelineCompactGeometryT<Precision> geometry;
    geometry.mode=symmetrix::mh1_pipeline::Mh1PipelineCompactMode::
        explicit_geometry;
    geometry.xyz=xyz.data();
    geometry.radius=distances.data();
    compute_mh1_pipeline_walk_geometry(num_nodes,node_types,num_neigh,
        neigh_indices,neigh_types,geometry,distances.extent(0));
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_mh1_pipeline_walk_geometry(
    int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    const symmetrix::mh1_pipeline::Mh1PipelineCompactGeometryT<Precision>&
        geometry,
    const std::size_t capacity,
    const std::function<bool()>& after_forward)
{
    using namespace symmetrix::mh1_pipeline;
    {
        if(!mh1_pipeline_ready_)
            throw std::logic_error(
                "the MH1 bundle walk requires a loaded MH1 stage bundle.");
        const std::size_t nodes=static_cast<std::size_t>(num_nodes);
        const std::size_t edges=capacity;
        if(node_types.extent(0)!=nodes||num_neigh.extent(0)!=nodes
            ||neigh_types.extent(0)!=edges||neigh_indices.extent(0)!=edges)
            throw std::invalid_argument(
                "the MH1 bundle walk's graph arrays disagree with the graph "
                "extents.");

        if(!mh1_walk_plan_)
            mh1_walk_plan_=std::make_shared<Mh1PipelineWalkPlan>();
        auto& plan=*mh1_walk_plan_;
        plan.topology_reused=false;
        if constexpr(Mh1PipelineWalkPlan::device_mirrored) {
            plan.topology_reused = plan.derived_graph_valid
                && symmetrix_mh1_walk_detail::topology_matches(
                    plan.node_types_device, plan.num_neigh_device,
                    plan.neigh_types_device, plan.sources_device,
                    node_types, num_neigh, neigh_types, neigh_indices,
                    nodes, edges);
            if(plan.topology_reused)
                ++execution_mh1_walk_topology_reuses;
            if(!plan.topology_reused)
                plan.derived_graph_valid=false;
        }
        if(!mh1_prepared_factored_active_) {
            nlohmann::json scratch;
            prepare_mh1_pipeline_walk_plan(node_types,neigh_types,scratch);
        }
        auto& workspace=*plan.workspace;

        const bool reuse_derived_graph=plan.topology_reused;
        if constexpr(Mh1PipelineWalkPlan::device_mirrored) {
            if(!reuse_derived_graph) {
                const auto nodes_host=Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),node_types);
                const auto counts_host=Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),num_neigh);
                const auto neigh_host=Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),neigh_types);
                const auto sources_host=Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace(),neigh_indices);
                plan.node_types.assign(
                    nodes_host.data(),nodes_host.data()+nodes);
                plan.num_neigh.assign(
                    counts_host.data(),counts_host.data()+nodes);
                plan.neigh_types.assign(
                    neigh_host.data(),neigh_host.data()+edges);
                plan.sources.assign(
                    sources_host.data(),sources_host.data()+edges);
                plan.node_types_device.upload_view(node_types);
                plan.num_neigh_device.upload_view(num_neigh);
                plan.neigh_types_device.upload_view(neigh_types);
                plan.sources_device.upload_view(neigh_indices);
            }
            auto& forward_device=plan.forward_graph_device;
            forward_device.node_types=plan.node_types_device.data();
            forward_device.neigh_types=edges>0
                ?plan.neigh_types_device.data():nullptr;
            forward_device.num_neigh=plan.num_neigh_device.data();
            forward_device.sources=edges>0?plan.sources_device.data():nullptr;
            // The compact stream carries the geometry; the graph's own
            // radius/harmonic pointers are no longer consumed by the
            // compositions.
            forward_device.radius=nullptr;
            forward_device.harmonics=nullptr;
            auto& reverse_device=plan.reverse_graph_device;
            reverse_device.node_types=forward_device.node_types;
            reverse_device.neigh_types=forward_device.neigh_types;
            reverse_device.num_neigh=forward_device.num_neigh;
            reverse_device.sources=forward_device.sources;
            reverse_device.radius=nullptr;
            reverse_device.xyz=nullptr;
            reverse_device.harmonics=nullptr;
        } else {
            plan.node_types.assign(node_types.data(),node_types.data()+nodes);
            plan.num_neigh.assign(num_neigh.data(),num_neigh.data()+nodes);
            plan.neigh_types.assign(neigh_types.data(),neigh_types.data()+edges);
            plan.sources.assign(neigh_indices.data(),neigh_indices.data()+edges);
        }

        if(!mh1_prepared_factored_active_)
            ensure_mh1_pipeline_walk_workspace(nodes,edges);
        mh1_compact_graph_=&workspace.compact;

        // The device-compacted graph: one count/scan/fill over this
        // evaluation's geometry. Reused topology skips only the static
        // source/species sweep; the counting, compaction, unit directions,
        // and harmonics are rebuilt every evaluation.
        {
            Mh1PipelineCompactTopologyT<Precision> topology;
            topology.num_nodes=workspace.num_nodes;
            topology.num_feature_nodes=nodes;
            topology.capacity=edges;
            topology.node_types=node_types.data();
            topology.num_neigh=num_neigh.data();
            topology.sources=edges>0?neigh_indices.data():nullptr;
            topology.neigh_types=edges>0?neigh_types.data():nullptr;
            topology.global_types=
                plan.forward_tables[0].device!=nullptr
                ?plan.forward_tables[0].device->global_types
                :plan.forward_tables[0].global_types;
            topology.global_type_count=
                plan.forward_tables[0].global_type_count;
            topology.cutoff=plan.cutoff;
            compact_mh1_pipeline_graph(workspace.compact,topology,geometry,
                !reuse_derived_graph);
        }

        Mh1PipelineForwardGraphT<Precision> forward_graph;
        forward_graph.num_nodes=workspace.num_nodes;
        forward_graph.num_edges=edges;
        forward_graph.node_types=plan.node_types.data();
        forward_graph.neigh_types=edges>0?plan.neigh_types.data():nullptr;
        forward_graph.num_neigh=plan.num_neigh.data();
        forward_graph.sources=edges>0?plan.sources.data():nullptr;
        forward_graph.radius=nullptr;
        forward_graph.harmonics=nullptr;
        forward_graph.harmonics_extent=static_cast<std::size_t>(num_lm);
        forward_graph.device=Mh1PipelineWalkPlan::device_mirrored
            ?&plan.forward_graph_device:nullptr;
        forward_graph.compact_prepared=true;

        Mh1PipelineForwardEmbeddingProgramT<Precision> embedding;
        embedding.num_attributes=plan.embedding_model_indices.size();
        embedding.num_instructions=plan.embedding_path_weights.size();
        embedding.output_dimension=plan.embedding_output_mask.size();
        embedding.model_indices=plan.embedding_model_indices.data();
        embedding.instructions=plan.embedding_instructions.empty()
            ?nullptr:plan.embedding_instructions.data();
        embedding.path_weights=plan.embedding_path_weights.empty()
            ?nullptr:plan.embedding_path_weights.data();
        embedding.weights=plan.embedding_weights.empty()
            ?nullptr:plan.embedding_weights.data();
        embedding.output_mask=plan.embedding_output_mask.empty()
            ?nullptr:plan.embedding_output_mask.data();
        embedding.device=Mh1PipelineWalkPlan::device_mirrored
            ?&plan.embedding_device:nullptr;

        // The evaluator's own walk entries own the fixed sequence and resolve
        // each stage module from the admitted array by its slot identity.
        // The evaluator-native lifecycle binds the owner in the graph hook;
        // the composition's explicit request flag selects that bound route.
        plan.forward_tables[0].factored_requested=
            mh1_prepared_factored_active_&&workspace.factored_l0.requested;
        plan.forward_report=execute_mh1_pipeline_forward(workspace,forward_graph,
            embedding,plan.forward_tables);

        if(after_forward&&!after_forward()) {
            const auto walk_energies=workspace.slot->node_energies.view;
            if(node_energies.extent(0)!=workspace.num_nodes)
                Kokkos::realloc(node_energies,workspace.num_nodes);
            Kokkos::deep_copy(node_energies,
                Kokkos::subview(walk_energies,std::make_pair(
                    std::size_t{0},workspace.num_nodes)));
            factorized_execution_space.fence(
                "MH1 bundle walk forward energy evaluation");
            plan.derived_graph_valid=true;
            mh1_last_walk_=true;
            ++mh1_walk_evaluations_;
            mh1_walk_stage_launches_+=
                plan.forward_report.radial_block_launches
                +plan.forward_report.node_program_launches
                +plan.forward_report.readout_launches;
            mh1_l0_route_=plan.forward_report.l0_route;
            mh1_l0_fallback_reason_=plan.forward_report.l0_fallback_reason;
            return;
        }

        Mh1PipelineReverseGraphT<Precision> reverse_graph;
        reverse_graph.num_nodes=workspace.num_nodes;
        reverse_graph.num_edges=edges;
        reverse_graph.node_types=plan.node_types.data();
        reverse_graph.neigh_types=edges>0?plan.neigh_types.data():nullptr;
        reverse_graph.num_neigh=plan.num_neigh.data();
        reverse_graph.sources=edges>0?plan.sources.data():nullptr;
        reverse_graph.radius=nullptr;
        reverse_graph.xyz=nullptr;
        reverse_graph.harmonics=nullptr;
        reverse_graph.harmonics_extent=static_cast<std::size_t>(num_lm);
        reverse_graph.compact_prepared=true;
        reverse_graph.device=Mh1PipelineWalkPlan::device_mirrored
            ?&plan.reverse_graph_device:nullptr;
        reverse_graph.reuse_derived_graph=reuse_derived_graph;
        reverse_graph.factored_requested=mh1_prepared_factored_active_&&workspace.factored_l0.requested;

        // Unit stress denominator: the walk's tensor is the raw
        // -sum(directed_f * xyz) the pair style converts to its virial.
        plan.reverse_report=execute_mh1_pipeline_reverse(workspace,
            reverse_graph,plan.reverse_tables,plan.fold,1.0);

        // Public diagnostics describe the executed pair, not the request.
        // In particular, an internal forward fallback and a direct legacy
        // call both replace any stale prepared-factored route.
        const bool executed_factored=
            plan.forward_report.l0_route=="factored"
            &&plan.reverse_report.l0_route=="factored";
        mh1_l0_route_=executed_factored?"factored":"legacy";
        mh1_l0_fallback_reason_.clear();
        if(!executed_factored) {
            if(!plan.forward_report.l0_fallback_reason.empty())
                mh1_l0_fallback_reason_=
                    plan.forward_report.l0_fallback_reason;
            else if(!plan.reverse_report.l0_fallback_reason.empty())
                mh1_l0_fallback_reason_=
                    plan.reverse_report.l0_fallback_reason;
        }

        const auto& slot=*workspace.slot;
        const auto walk_energies=slot.node_energies.view;
        const auto walk_directed=slot.directed_forces.view;
        if(node_energies.extent(0)!=workspace.num_nodes)
            Kokkos::realloc(node_energies,workspace.num_nodes);
        if(node_forces.extent(0)!=3*edges)
            Kokkos::realloc(node_forces,3*edges);
        // Deep copies, not kernels: nvcc forbids an extended `__device__`
        // lambda inside a private member function. The walk accumulators are
        // capacity-sized, so publish only this graph's initialized prefix.
        Kokkos::deep_copy(node_energies,
            Kokkos::subview(walk_energies,std::make_pair(
                std::size_t{0},workspace.num_nodes)));
        if(edges>0)
            Kokkos::deep_copy(node_forces,
                Kokkos::subview(walk_directed,std::make_pair(
                    std::size_t{0},3*edges)));
        factorized_execution_space.fence(
            "MH1 bundle walk energy and force evaluation");
        plan.derived_graph_valid=true;
        mh1_last_walk_=true;
        ++mh1_walk_evaluations_;
        mh1_walk_stage_launches_+=
            plan.forward_report.radial_block_launches
            +plan.forward_report.node_program_launches
            +plan.forward_report.readout_launches
            +plan.reverse_report.node_program_launches
            +plan.reverse_report.radial_launches
            +plan.reverse_report.message_proof_launches;
    }
}

#include "mace_nonlinear_tile_v4.tpp"

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_host_plugin_v6(
    std::string path)
{
    (void)path;
    throw std::invalid_argument(
        "Execution MH-1 host ABI-v6 was retired in generation 19.");
    if(!execution_mh1_has_model_contract_v4||!supports_factorized())
        throw std::invalid_argument(
            "Execution MH-1 host ABI-v6 plugins require a validated staged "
            "contract.");
    prepare_execution_mh1_node_runtime_parameters();
    constexpr std::string_view prefix="sha256:";
    if(!std::string_view(execution_mh1_model_generation_fingerprint_v4)
            .starts_with(prefix)
        ||execution_mh1_model_generation_fingerprint_v4.size()
            <prefix.size()+16)
        throw std::invalid_argument(
            "Execution MH-1 generation fingerprint is malformed.");
    const std::string artifact_id=
        symmetrix::execution::jit_manifest_artifact_id(path);
    symmetrix::execution::MH1HostPluginV6Expectation expectation;
    expectation.artifact_id=artifact_id;
    expectation.generation_fingerprint=
        execution_mh1_model_generation_fingerprint_v4;
    expectation.semantic_fingerprint=execution_mh1_model_semantic_fingerprint_v4;
    expectation.structure_fingerprint=execution_mh1_model_structure_fingerprint_v4;
    expectation.runtime_layout_fingerprint=
        execution_mh1_model_runtime_layout_fingerprint_v4;
    expectation.required_capabilities=
        SYMMETRIX_JIT_MH1_HOST_FORWARD_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_SOURCE_REVERSE_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_EDGE_REVERSE_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_GRAPH_WIDE_V4
        |SYMMETRIX_JIT_MH1_HOST_IR_MUL_FEATURES_V4
        |SYMMETRIX_JIT_MH1_HOST_CONDITIONING_OWNER_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_PROGRAM_PHASES_V4
        |SYMMETRIX_JIT_MH1_HOST_PERSISTENT_IR_MUL_NODE_STATE_V4
        |SYMMETRIX_JIT_MH1_HOST_FIXED_WEIGHT_COORDINATES_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_TILE_GATE_V4
        |SYMMETRIX_JIT_MH1_HOST_NODE_TILE_PRODUCT_V4
        |SYMMETRIX_JIT_MH1_HOST_SOURCE_OWNS_EDGE_REVERSE_V4
        |SYMMETRIX_JIT_MH1_HOST_PHI_MAJOR_FORWARD_WEIGHT_V4
        |SYMMETRIX_JIT_MH1_HOST_SPLINE_R_FORWARD_V5
        |SYMMETRIX_JIT_MH1_HOST_SPLINE_R_SOURCE_REVERSE_V5;
    expectation.scalar_size=sizeof(Precision);
    // ABI v6 admits the contract's interaction count, so every table is sized
    // from the model's own topology rather than from the compiled-in bound.
    expectation.interactions.resize(interactions.size());
    expectation.node_programs.resize(interactions.size());
    expectation.spline_r_programs.resize(interactions.size());
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        const auto& interaction=interactions.at(layer);
        auto& extent=expectation.interactions.at(layer);
        extent.input_1_dimension=interaction.convolution.input_1_dimension();
        extent.input_2_dimension=interaction.convolution.input_2_dimension();
        extent.output_dimension=interaction.convolution.output_dimension();
        extent.weight_size=interaction.convolution.weight_size();
        extent.phi_dimension=
            interaction.convolution_weights.prefix_output_size(num_bessel);
        extent.multiplicity=interaction.convolution.execution_multiplicity();
        extent.input_1_angular_dimension=
            interaction.convolution.execution_input_1_angular_dimension();
        extent.instruction_count=
            interaction.convolution.execution_instruction_count();
        expectation.node_programs.at(layer)=
            execution_mh1_host_node_expectation(layer);
        auto& spline=expectation.spline_r_programs.at(layer);
        spline.flags=SYMMETRIX_JIT_MH1_HOST_SPLINE_R_PACKED_FORWARD_MESSAGES_V5;
        spline.weight_function_count=interaction.convolution.weight_size();
        spline.density_function_index=interaction.convolution.weight_size();
        spline.coefficient_count=4;
    }
    auto loaded=symmetrix::execution::MH1HostPluginV6::load(
        std::move(path),expectation);
    for(auto& interaction:interactions)
        interaction.convolution_weights
            .prepare_final_linear_weight_phi_major(num_bessel);
    Kokkos::fence("Replace Execution MH-1 v6 host plugin");
    jit_mh1_host_plugin_v6=
        std::make_unique<symmetrix::execution::MH1HostPluginV6>(
            std::move(loaded));
    const auto& descriptor=jit_mh1_host_plugin_v6->descriptor();
    mh1_host_view.node_programs=descriptor.node_programs;
    mh1_host_view.composed_node_programs=false;
    mh1_host_view.conditioning=descriptor.conditioning;
    mh1_host_view.spline_r_programs=descriptor.spline_r_programs;
    mh1_host_view.forward_owner=descriptor.forward_owner;
    mh1_host_view.source_reverse_owner=descriptor.source_reverse_owner;
    mh1_host_view.edge_reverse_owner=descriptor.edge_reverse_owner;
    mh1_host_view.capabilities=descriptor.capabilities;
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        auto& runtime=execution_mh1_node_runtime.at(layer);
        const auto& node=descriptor.node_programs[layer];
        runtime.arena_dimension=node.node_arena_dimension;
        runtime.retained_pre_gate_dimension=0;
        runtime.retained_interaction_output_dimension=(node.flags
                &SYMMETRIX_JIT_MH1_HOST_NODE_RETAIN_INTERACTION_OUTPUT_V4)
            ?node.interaction_output_dimension:0;
        runtime.reuse_message_adjoint=false;
        states.at(layer).pre_gate={};
        states.at(layer).pre_gate_storage={};
        states.at(layer).interaction_output={};
        states.at(layer).interaction_output_storage={};
    }
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
        release_layer_edge_workspace(layer);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_host_plugin_v7(
    std::string path)
{
    if(!execution_mh1_has_model_contract_v4||!supports_factorized())
        throw std::invalid_argument(
            "Execution MH-1 host ABI-v7 plugins require a validated staged "
            "contract.");
    prepare_execution_mh1_node_runtime_parameters();
    constexpr std::string_view prefix="sha256:";
    if(!std::string_view(execution_mh1_model_generation_fingerprint_v4)
            .starts_with(prefix)
        ||execution_mh1_model_generation_fingerprint_v4.size()
            <prefix.size()+16)
        throw std::invalid_argument(
            "Execution MH-1 generation fingerprint is malformed.");
    const std::string artifact_id=
        symmetrix::execution::jit_manifest_artifact_id(path);
    const symmetrix::execution::MH1SplitPhaseExpectation expectation{
        artifact_id,
        execution_mh1_model_generation_fingerprint_v4,
        execution_mh1_model_semantic_fingerprint_v4,
        execution_mh1_model_structure_fingerprint_v4,
        execution_mh1_model_runtime_layout_fingerprint_v4,
        static_cast<std::uint32_t>(interactions.size()),sizeof(Precision),
        "host",""};
    auto loaded=symmetrix::execution::MH1HostPluginV7::load(path,expectation);
    const auto& split_descriptor=loaded.descriptor();
    for(int layer=0;layer<static_cast<int>(products.size());++layer) {
        const auto& node=split_descriptor.node_programs[layer];
        const auto expected=execution_mh1_cuda_node_expectation(layer);
        if(node.struct_size!=sizeof(SymmetrixJitMH1HostNodeProgramV7)
            ||node.interaction!=static_cast<std::uint32_t>(layer)
            ||node.element_count!=expected.element_count
            ||node.input_dimension!=expected.input_dimension
            ||node.up_dimension!=expected.up_dimension
            ||node.contraction_input_dimension!=expected.interaction_output_dimension
            ||node.contraction_output_dimension
                !=products[layer].output_linear().input_dimension()
            ||node.output_dimension!=expected.output_dimension
            ||node.node_arena_dimension!=expected.node_arena_dimension
            ||node.linear_parameter_count!=expected.linear_parameter_count
            ||node.readout_parameter_count!=expected.readout_parameter_count
            ||node.pre_forward_owner==nullptr||node.post_forward_owner==nullptr
            ||node.post_reverse_owner==nullptr||node.pre_reverse_owner==nullptr
            ||node.initial_forward_owner==nullptr
            ||node.final_reverse_owner==nullptr)
            throw std::invalid_argument(
                "Execution MH-1 host ABI-v7 node program does not match.");
    }
    for(auto& interaction:interactions)
        interaction.convolution_weights
            .prepare_final_linear_weight_phi_major(num_bessel);
    auto staged_split=
        std::make_unique<symmetrix::execution::MH1HostPluginV7>(
            std::move(loaded));
    const auto& descriptor=staged_split->descriptor();
    Kokkos::fence("Replace Execution MH-1 v7 host composition");
    jit_mh1_host_plugin_v6.reset();
    jit_mh1_host_plugin_v7=std::move(staged_split);
    mh1_host_view.node_programs=nullptr;
    mh1_host_view.composed_node_programs=true;
    mh1_host_view.conditioning=descriptor.conditioning;
    mh1_host_view.spline_r_programs=descriptor.spline_r_programs;
    mh1_host_view.forward_owner=descriptor.forward_owner;
    mh1_host_view.source_reverse_owner=descriptor.source_reverse_owner;
    mh1_host_view.edge_reverse_owner=descriptor.edge_reverse_owner;
    mh1_host_view.capabilities=descriptor.capabilities;
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        auto& runtime=execution_mh1_node_runtime.at(layer);
        const auto& node=split_descriptor.node_programs[layer];
        runtime.arena_dimension=node.node_arena_dimension;
        runtime.retained_pre_gate_dimension=0;
        runtime.retained_interaction_output_dimension=(node.flags
                &SYMMETRIX_JIT_MH1_HOST_NODE_RETAIN_INTERACTION_OUTPUT_V4)
            ?node.contraction_input_dimension:0;
        runtime.reuse_message_adjoint=false;
        states.at(layer).pre_gate={};
        states.at(layer).pre_gate_storage={};
        states.at(layer).interaction_output={};
        states.at(layer).interaction_output_storage={};
    }
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
        release_layer_edge_workspace(layer);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_cuda_plugin(
    std::string path)
{
    if constexpr(!std::is_same_v<Precision,float>)
        throw std::invalid_argument(
            "Execution MH-1 CUDA plugins require float32 model execution.");
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(!std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        throw std::invalid_argument(
            "Execution MH-1 CUDA plugins require a CUDA Kokkos execution space.");
    } else {
        if(!execution_mh1_has_model_contract||!supports_factorized())
            throw std::invalid_argument(
                "Execution MH-1 CUDA plugins require a validated "
                "two-interaction contract.");
        constexpr std::string_view prefix="sha256:";
        if(!std::string_view(execution_mh1_model_generation_fingerprint)
                .starts_with(prefix)
            ||execution_mh1_model_generation_fingerprint.size()<prefix.size()+16)
            throw std::invalid_argument(
                "Execution MH-1 generation fingerprint is malformed.");
        Kokkos::DefaultExecutionSpace execution_space;
        ExecutionMH1CudaDeviceGuard device_guard(execution_space.cuda_device());
        const auto& device=execution_space.cuda_device_prop();
        const std::string artifact_id=
            symmetrix::execution::jit_manifest_artifact_id(path);
        const std::uint32_t capabilities=
            SYMMETRIX_JIT_MH1_CUDA_FORWARD_LAUNCH_V3
            |SYMMETRIX_JIT_MH1_CUDA_REVERSE_LAUNCH_V3
            |SYMMETRIX_JIT_MH1_CUDA_PHI_MAJOR_LINEAR_WEIGHT_V3
            |SYMMETRIX_JIT_MH1_CUDA_ACTIVE_RECEIVERS_V3
            |SYMMETRIX_JIT_MH1_CUDA_GRAPH_WIDE_V3
            |SYMMETRIX_JIT_MH1_CUDA_IR_MUL_FEATURES_V3
            |SYMMETRIX_JIT_MH1_CUDA_GLOBAL_SOURCE_REVERSE_V3
            |SYMMETRIX_JIT_MH1_CUDA_EDGE_LAUNCH_COUNT_V3
            |SYMMETRIX_JIT_MH1_CUDA_CONDITIONING_LAUNCH_V3;
        symmetrix::execution::MH1CudaPluginExpectation expectation;
        expectation.artifact_id=artifact_id;
        expectation.generation_fingerprint=
            execution_mh1_model_generation_fingerprint;
        expectation.semantic_fingerprint=execution_mh1_model_semantic_fingerprint;
        expectation.structure_fingerprint=execution_mh1_model_structure_fingerprint;
        expectation.target_compute_capability=10*device.major+device.minor;
        expectation.max_threads_per_block=device.maxThreadsPerBlock;
        expectation.required_capabilities=capabilities;
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
            const auto& interaction=interactions.at(layer);
            auto& extent=expectation.interactions.at(layer);
            extent.input_1_dimension=interaction.convolution.input_1_dimension();
            extent.input_2_dimension=interaction.convolution.input_2_dimension();
            extent.output_dimension=interaction.convolution.output_dimension();
            extent.weight_size=interaction.convolution.weight_size();
            extent.phi_dimension=interaction.convolution_weights
                .prefix_output_size(num_bessel);
            extent.multiplicity=interaction.convolution.execution_multiplicity();
            extent.input_1_angular_dimension=interaction.convolution
                .execution_input_1_angular_dimension();
            extent.instruction_count=interaction.convolution
                .execution_instruction_count();
        }
        auto loaded=symmetrix::execution::MH1CudaPlugin::load(
            std::move(path),expectation);
        for(auto& interaction:interactions)
            interaction.convolution_weights
                .prepare_final_linear_weight_phi_major(num_bessel);
        execution_space.fence("Replace Execution MH-1 CUDA plugin");
        jit_mh1_cuda_plugin=
            std::make_unique<symmetrix::execution::MH1CudaPlugin>(
                std::move(loaded));
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
            release_layer_edge_workspace(layer);
    }
#else
    (void)path;
    throw std::invalid_argument(
        "Execution MH-1 CUDA plugins require a CUDA-enabled Kokkos build.");
#endif
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_cuda_plugin_v4(
    std::string path, std::string launch_plan_json)
{
    (void)path;(void)launch_plan_json;
    throw std::invalid_argument(
        "Execution MH-1 CUDA shared-library ABI-v4 was retired in "
        "generation 19.");
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_jit_mh1_cuda_plugin_v5(
    std::string path, std::string launch_plan_json)
{
    if(launch_plan_json.empty())
        throw std::invalid_argument(
            "Execution MH-1 generation-19 device modules require a launch plan.");
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if constexpr(!device_execution_space<Kokkos::DefaultExecutionSpace>) {
        throw std::invalid_argument(
            "Execution MH-1 v4 device modules require a GPU Kokkos execution space.");
    } else {
        if(!execution_mh1_has_model_contract_v4||!supports_factorized())
            throw std::invalid_argument(
                "Execution MH-1 v4 CUDA plugins require a validated node contract.");
        prepare_execution_mh1_node_runtime_parameters();
        const std::string artifact_id=
            symmetrix::execution::jit_manifest_artifact_id(path);
        Kokkos::DefaultExecutionSpace execution_space;
        using Traits=DeviceBackendTraits<Kokkos::DefaultExecutionSpace>;
        ExecutionMH1CudaDeviceGuard device_guard(
            Traits::device_ordinal(execution_space));
        const auto device=execution_device_execution_environment();
        symmetrix::execution::MH1CudaPluginV4Expectation expectation;
        expectation.interaction_count=interactions.size();
        expectation.interactions.resize(interactions.size());
        expectation.node_programs.resize(interactions.size());
        expectation.artifact_id=artifact_id;
        expectation.generation_fingerprint=
            execution_mh1_model_generation_fingerprint_v4;
        expectation.semantic_fingerprint=
            execution_mh1_model_semantic_fingerprint_v4;
        expectation.structure_fingerprint=
            execution_mh1_model_structure_fingerprint_v4;
        expectation.runtime_layout_fingerprint=
            execution_mh1_model_runtime_layout_fingerprint_v4;
        expectation.target_backend=Traits::backend_name;
        expectation.target_architecture=device.architecture;
        expectation.target_compute_capability=device.compute_capability;
        expectation.max_threads_per_block=device.max_team_size;
        expectation.scalar_size=sizeof(Precision);
        expectation.required_capabilities=
            SYMMETRIX_JIT_MH1_CUDA_EXTERNAL_PRODUCT_V5
            |SYMMETRIX_JIT_MH1_CUDA_NODE_PROGRAM_METADATA_V5;
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
            const auto& interaction=interactions.at(layer);
            auto& extent=expectation.interactions.at(layer);
            extent.input_1_dimension=
                interaction.convolution.input_1_dimension();
            extent.input_2_dimension=
                interaction.convolution.input_2_dimension();
            extent.output_dimension=interaction.convolution.output_dimension();
            extent.weight_size=interaction.convolution.weight_size();
            extent.phi_dimension=interaction.convolution_weights
                .prefix_output_size(num_bessel);
            extent.multiplicity=interaction.convolution.execution_multiplicity();
            extent.input_1_angular_dimension=interaction.convolution
                .execution_input_1_angular_dimension();
            extent.instruction_count=interaction.convolution
                .execution_instruction_count();
            expectation.node_programs.at(layer)=
                execution_mh1_cuda_node_expectation(layer);
        }
        auto loaded=symmetrix::execution::MH1CudaPluginV4::load_module(
            std::move(path),expectation,std::move(launch_plan_json));
        for(auto& interaction:interactions)
            interaction.convolution_weights
                .prepare_final_linear_weight_phi_major(num_bessel);
        execution_space.fence("Replace Execution MH-1 v4 CUDA plugin");
        const auto& descriptor=loaded.descriptor();
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
            const auto& node=descriptor.node_programs[layer];
            auto& runtime=execution_mh1_node_runtime.at(layer);
            runtime.arena_dimension=node.node_arena_dimension;
            runtime.retained_pre_gate_dimension=(node.flags
                    &SYMMETRIX_JIT_MH1_CUDA_NODE_RETAIN_PRE_GATE_V5)
                ?expectation.node_programs[layer].residual_dimension:0;
            runtime.retained_interaction_output_dimension=(node.flags
                    &SYMMETRIX_JIT_MH1_CUDA_NODE_RETAIN_INTERACTION_OUTPUT_V5)
                ?node.contraction_input_dimension:0;
            runtime.reuse_message_adjoint=(node.flags
                &SYMMETRIX_JIT_MH1_CUDA_NODE_REUSE_MESSAGE_ADJOINT_V5)!=0;
            runtime.tile_rows=selected_execution_mh1_node_arena_tile_rows();
            if(runtime.retained_pre_gate_dimension==0) {
                states.at(layer).pre_gate={};
                states.at(layer).pre_gate_storage={};
            }
            if(runtime.retained_interaction_output_dimension==0) {
                states.at(layer).interaction_output={};
                states.at(layer).interaction_output_storage={};
            }
        }
        jit_mh1_cuda_plugin_v4=
            std::make_unique<symmetrix::execution::MH1CudaPluginV4>(
                std::move(loaded));
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
            release_layer_edge_workspace(layer);
    }
#else
    (void)path;(void)launch_plan_json;
    throw std::invalid_argument(
        "Execution MH-1 v4 device modules require a GPU-enabled Kokkos build.");
#endif
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_cuda_plugin_ready() const
{
#ifdef KOKKOS_ENABLE_CUDA
    return std::is_same_v<Precision,float>
        &&std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>
        &&jit_mh1_cuda_plugin&&static_cast<bool>(*jit_mh1_cuda_plugin);
#else
    return false;
#endif
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_cuda_plugin_v4_ready() const
{
    return false;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::jit_mh1_cuda_plugin_v5_ready() const
{
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    return device_execution_space<Kokkos::DefaultExecutionSpace>
        &&jit_mh1_cuda_plugin_v4
        &&static_cast<bool>(*jit_mh1_cuda_plugin_v4)
        &&jit_mh1_cuda_plugin_v4->descriptor().scalar_size==sizeof(Precision);
#else
    return false;
#endif
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::jit_mh1_cuda_plugin_path() const
{
    if(jit_mh1_cuda_plugin_v5_ready())
        return jit_mh1_cuda_plugin_v4->path();
    return jit_mh1_cuda_plugin_ready()
        ?jit_mh1_cuda_plugin->path():std::string();
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::jit_mh1_cuda_plugin_artifact_id() const
{
    if(jit_mh1_cuda_plugin_v5_ready())
        return std::string(jit_mh1_cuda_plugin_v4->descriptor().artifact_id);
    return jit_mh1_cuda_plugin_ready()
        ?std::string(jit_mh1_cuda_plugin->descriptor().artifact_id)
        :std::string();
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::load_execution_mh1_product_module(
    const int layer,std::string kind,std::string path,std::string metadata_json,
    std::string schedule,const int persistent_blocks_per_compute_unit,
    std::string backend)
{
    if(layer<0||layer>=static_cast<int>(products.size()))
        throw std::invalid_argument("Execution MH-1 product layer is invalid.");
    const auto& product=products.at(layer);
    const int product_channels=product.runtime_compiled_coefficients().extent_int(2);
    if(product_channels<=0
        ||product.output_linear().input_dimension()%product_channels!=0)
        throw std::invalid_argument(
            "Execution MH-1 product output topology is invalid.");
    const int product_output_components=
        product.output_linear().input_dimension()/product_channels;
    const std::string expected_kind=product_output_components==1?"M1":"M0";
    if(kind!=expected_kind)
        throw std::invalid_argument(
            "Execution MH-1 product operator kind does not match its layer.");
    const auto metadata=nlohmann::json::parse(metadata_json);
    const auto& contract=metadata.at("contract");
    const auto require_int=[&](const char* name) {
        const auto value=metadata.at(name).get<int>();
        if(value<=0)throw std::invalid_argument(
            std::string("Execution MH-1 product ")+name+" is invalid.");
        return value;
    };
    const int channels=contract.at("channels").get<int>();
    if(channels<=0)
        throw std::invalid_argument(
            "Execution MH-1 product channels is invalid.");
    const int input_components=require_int("input_components");
    const int output_components=require_int("output_components");
    const int correlation=require_int("correlation");
    const int term_count=require_int("term_count");
    const auto coefficients=product.runtime_compiled_coefficients();
    std::string native_backend;
    if constexpr (symmetrix::execution::host_execution_space<
            Kokkos::DefaultExecutionSpace>)
        native_backend="host";
#ifdef KOKKOS_ENABLE_CUDA
    else if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
        native_backend="cuda";
#endif
#ifdef KOKKOS_ENABLE_HIP
    else if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::HIP>)
        native_backend="hip";
#endif
    const auto artifact_id=metadata.at("artifact_id").get<std::string>();
    const auto structure_fingerprint=
        metadata.at("structure_fingerprint").get<std::string>();
    const auto module_target=metadata.at("target").get<std::string>();
    const symmetrix::execution::MH1ProductModuleCandidate candidate{
        layer,kind,backend,module_target,artifact_id,structure_fingerprint,
        metadata.at("scalar_size").get<std::uint32_t>(),channels,
        input_components,output_components,correlation,term_count};
    const symmetrix::execution::MH1ProductModuleExpectation expectation{
        layer,static_cast<int>(products.size()),expected_kind,native_backend,
        module_target,artifact_id,structure_fingerprint,sizeof(Precision),
        coefficients.extent_int(2),product.input_dimension()/channels,
        product.output_linear().input_dimension()/channels,3,
        product.compiled_term_count()};
    symmetrix::execution::validate_mh1_product_module_candidate(
        candidate,expectation);
    if(contract.at("type_count").get<int>()!=1||!product.is_agnostic()
        ||product.input_dimension()!=channels*input_components
        ||product.output_linear().input_dimension()!=channels*output_components
        ||product.compiled_term_count()!=term_count
        // The native Kokkos view is term/type/channel LayoutRight.  The
        // admitted agnostic projection has one type, so its flat storage is
        // exactly the common ABI's type/term/channel payload.
        ||coefficients.extent_int(0)!=term_count
        ||coefficients.extent_int(1)!=1
        ||coefficients.extent_int(2)!=channels
        ||correlation!=3)
        throw std::invalid_argument(
            "Execution MH-1 product module dimensions do not match native product data.");
    if(metadata.at("operator").get<std::string>()!=kind
        ||metadata.at("schedule").get<std::string>()!=schedule)
        throw std::invalid_argument(
            "Execution MH-1 product module identity or schedule does not match.");
    if(backend!="host"&&schedule!="chunk32"&&schedule!="tiled128x4-v1")
        throw std::invalid_argument(
            "Execution MH-1 device product module schedule is unsupported.");

    ExecutionMH1ProductArtifact loaded;
    loaded.kind=kind;
    loaded.schedule=schedule;
    loaded.target=module_target;
    loaded.artifact_id=artifact_id;
    loaded.structure_fingerprint=structure_fingerprint;
    if(backend=="host") {
        const auto generated_artifact_id=metadata.at("generated_identity")
            .at("artifact_id").get<std::string>();
        symmetrix::execution::M0HostPluginExpectation expectation{
            loaded.artifact_id,loaded.structure_fingerprint,
            metadata.at("scalar_kind").get<std::uint32_t>(),
            metadata.at("scalar_size").get<std::uint32_t>(),channels,
            input_components,output_components,correlation,term_count,
            generated_artifact_id,loaded.target};
        auto plugin=kind=="M0"
            ?symmetrix::execution::M0HostPlugin::load(path,expectation)
            :symmetrix::execution::M0HostPlugin::load_m1(path,expectation);
        loaded.host_plugin=
            std::make_unique<symmetrix::execution::M0HostPlugin>(std::move(plugin));
    } else if(backend=="cuda"||backend=="hip") {
        symmetrix::execution::OperatorModuleExpectation expectation;
        expectation.kind=kind=="M0"?SYMMETRIX_JIT_OPERATOR_KIND_M0_V1
            :SYMMETRIX_JIT_OPERATOR_KIND_M1_V1;
        expectation.artifact_id=loaded.artifact_id;
        expectation.structure_fingerprint=loaded.structure_fingerprint;
        expectation.target=loaded.target;
        expectation.scalar_kind=metadata.at("scalar_kind").get<std::uint32_t>();
        expectation.scalar_size=metadata.at("scalar_size").get<std::uint32_t>();
        expectation.required_capabilities=
            metadata.at("capabilities").get<std::uint32_t>();
        expectation.input_components=input_components;
        expectation.output_components=output_components;
        expectation.correlation=correlation;
        expectation.term_count=term_count;
        expectation.expected_threads_per_block=
            metadata.at("threads_per_block").get<int>();
        expectation.max_threads_per_block=expectation.expected_threads_per_block;
        expectation.schedule_revision=metadata.at("schedule_revision").get<int>();
        if(schedule=="tiled128x4-v1") {
            const auto& geometry=metadata.at("launch_geometry");
            expectation.channel_tile=geometry.at("channel_tile").get<int>();
            expectation.forward_node_tile=
                geometry.at("forward_node_tile").get<int>();
            expectation.forward_component_tile=
                geometry.at("forward_output_component_tile").get<int>();
            expectation.reverse_node_tile=
                geometry.at("reverse_node_tile").get<int>();
            expectation.reverse_component_tile=
                geometry.at("reverse_input_component_tile").get<int>();
            expectation.logical_tiles_per_block=1;
        } else {
            expectation.channel_tile=1;
            expectation.forward_node_tile=1;
            expectation.forward_component_tile=output_components;
            expectation.reverse_node_tile=1;
            expectation.reverse_component_tile=input_components;
            expectation.logical_tiles_per_block=
                expectation.expected_threads_per_block;
        }
        auto module=symmetrix::execution::OperatorModule::load(path,expectation);
        loaded.device_module=
            std::make_unique<symmetrix::execution::OperatorModule>(std::move(module));
        loaded.channel_tile=expectation.channel_tile;
        loaded.forward_node_tile=expectation.forward_node_tile;
        loaded.forward_component_tile=expectation.forward_component_tile;
        loaded.reverse_node_tile=expectation.reverse_node_tile;
        loaded.reverse_component_tile=expectation.reverse_component_tile;
        loaded.logical_tiles_per_block=expectation.logical_tiles_per_block;
        loaded.channels=channels;
        loaded.input_components=input_components;
        loaded.output_components=output_components;
    } else {
        throw std::invalid_argument(
            "Execution MH-1 product module backend is unsupported.");
    }
    if(persistent_blocks_per_compute_unit<=0
        ||persistent_blocks_per_compute_unit>32)
        throw std::invalid_argument(
            "Execution MH-1 product blocks-per-compute-unit count is invalid.");
    loaded.persistent_blocks_per_compute_unit=persistent_blocks_per_compute_unit;
    loaded.persistent_blocks=std::max(
        1,persistent_blocks_per_compute_unit
            *execution_device_execution_environment().compute_unit_count);
    if(execution_mh1_product_artifacts.size()!=products.size())
        execution_mh1_product_artifacts.resize(products.size());
    Kokkos::fence("Replace Execution MH-1 product module");
    execution_mh1_product_artifacts.at(layer)=std::move(loaded);
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::execution_mh1_product_module_ready(
    const int layer) const
{
    return layer>=0
        &&layer<static_cast<int>(execution_mh1_product_artifacts.size())
        &&execution_mh1_product_artifacts.at(layer).ready();
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::execution_mh1_product_modules_ready() const
{
    return !products.empty()
        &&execution_mh1_product_artifacts.size()==products.size()
        &&std::all_of(
            execution_mh1_product_artifacts.begin(),
            execution_mh1_product_artifacts.end(),
            [](const auto& artifact) { return artifact.ready(); });
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::clear_execution_mh1_product_modules()
{
    if(!execution_mh1_product_artifacts.empty())
        Kokkos::fence("Clear Execution MH-1 product modules");
    execution_mh1_product_artifacts.clear();
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::execution_mh1_product_module_artifact_id(
    const int layer) const
{
    return execution_mh1_product_module_ready(layer)
        ?execution_mh1_product_artifacts.at(layer).artifact_id:std::string();
}

template<typename Precision>
std::size_t
MaceBackboneKokkosT<Precision>::execution_mh1_product_module_forward_launch_count(
    const int layer) const
{
    return execution_mh1_product_module_ready(layer)
        ?execution_mh1_product_artifacts.at(layer).forward_launch_count:0;
}

template<typename Precision>
std::size_t
MaceBackboneKokkosT<Precision>::execution_mh1_product_module_reverse_launch_count(
    const int layer) const
{
    return execution_mh1_product_module_ready(layer)
        ?execution_mh1_product_artifacts.at(layer).reverse_launch_count:0;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::
test_execution_mh1_product_module_launch_validation(
    const int layer,const bool reverse,const int num_nodes,
    const bool alias_input) const
{
    if(num_nodes<0)
        throw std::invalid_argument("Execution product validation node count is invalid.");
    if(!execution_mh1_product_module_ready(layer))
        throw std::logic_error("Execution product validation module is unavailable.");
    const auto& artifact=execution_mh1_product_artifacts.at(layer);
    if(!artifact.device_module)
        throw std::logic_error("Execution product validation requires a device module.");
    const auto pointer=num_nodes==0?nullptr:reinterpret_cast<void*>(std::uintptr_t{4096});
    const auto other=num_nodes==0?nullptr:reinterpret_cast<void*>(std::uintptr_t{8192});
    const SymmetrixJitM0ArgsV1 args{
        sizeof(SymmetrixJitM0ArgsV1),0,num_nodes,artifact.channels,0,
        static_cast<const std::int32_t*>(other),pointer,other,other,
        reverse?other:pointer,
        reverse?(alias_input?pointer:other):other,nullptr};
    if(artifact.kind=="M0") {
        artifact.device_module->validate_m0_launch(
            args,reverse,artifact.persistent_blocks);
    } else {
        artifact.device_module->validate_m1_launch(
            args,reverse,artifact.persistent_blocks);
    }
}

template<typename Precision>
std::vector<std::string>
MaceBackboneKokkosT<Precision>::execution_mh1_product_module_diagnostics() const
{
    std::vector<std::string> result;
    result.reserve(products.size());
    for(std::size_t layer=0;layer<products.size();++layer) {
        if(layer>=execution_mh1_product_artifacts.size()
            ||!execution_mh1_product_artifacts[layer].ready()) {
            result.push_back("product_"+std::to_string(layer)+": missing");
            continue;
        }
        const auto& artifact=execution_mh1_product_artifacts[layer];
        result.push_back(
            "product_"+std::to_string(layer)+": kind="+artifact.kind
            +" schedule="+artifact.schedule+" target="+artifact.target
            +" artifact_id="+artifact.artifact_id+" forward_launches="
            +std::to_string(artifact.forward_launch_count)+" reverse_launches="
            +std::to_string(artifact.reverse_launch_count)
            +" blocks_per_compute_unit="
            +std::to_string(artifact.persistent_blocks_per_compute_unit)
            +" persistent_block_cap="
            +std::to_string(artifact.persistent_blocks)
            +" forward_logical_tiles="
            +std::to_string(artifact.forward_logical_tiles)
            +" forward_tiles_per_block="
            +std::to_string(artifact.logical_tiles_per_block)
            +" forward_required_blocks="
            +std::to_string(artifact.forward_required_blocks)
            +" forward_realized_blocks="
            +std::to_string(artifact.forward_realized_blocks)
            +" reverse_logical_tiles="
            +std::to_string(artifact.reverse_logical_tiles)
            +" reverse_tiles_per_block="
            +std::to_string(artifact.logical_tiles_per_block)
            +" reverse_required_blocks="
            +std::to_string(artifact.reverse_required_blocks)
            +" reverse_realized_blocks="
            +std::to_string(artifact.reverse_realized_blocks));
    }
    return result;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::device_cuda_available() const
{
#ifdef KOKKOS_ENABLE_CUDA
    return std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>;
#else
    return false;
#endif
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::execution_cuda_device_name() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        Kokkos::DefaultExecutionSpace execution_space;
        return execution_space.cuda_device_prop().name;
    }
#endif
    return {};
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::execution_cuda_device_ordinal() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        Kokkos::DefaultExecutionSpace execution_space;
        return execution_space.cuda_device();
    }
#endif
    return -1;
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::execution_cuda_compute_capability() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        Kokkos::DefaultExecutionSpace execution_space;
        const auto& device=execution_space.cuda_device_prop();
        return 10*device.major+device.minor;
    }
#endif
    return 0;
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::execution_cuda_multiprocessor_count() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        Kokkos::DefaultExecutionSpace execution_space;
        return execution_space.cuda_device_prop().multiProcessorCount;
    }
#endif
    return 0;
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::execution_cuda_warp_width() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        Kokkos::DefaultExecutionSpace execution_space;
        return execution_space.cuda_device_prop().warpSize;
    }
#endif
    return 0;
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::execution_cuda_runtime_version() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        int version=0;
        check_execution_mh1_cuda_status(
            static_cast<std::int32_t>(cudaRuntimeGetVersion(&version)),
            "Querying the CUDA runtime version");
        return version;
    }
#endif
    return 0;
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::execution_cuda_driver_version() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        int version=0;
        check_execution_mh1_cuda_status(
            static_cast<std::int32_t>(cudaDriverGetVersion(&version)),
            "Querying the CUDA driver version");
        return version;
    }
#endif
    return 0;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_streamed_edges(std::string mode)
{
    ExecutionMode requested=ExecutionMode::direct;
    try {
        requested=parse_execution_mode(mode);
    } catch(const std::invalid_argument& error) {
        // Family-owned guidance: the shared parser cannot name the reference
        // implementation for the family that retired the spelling.
        throw std::invalid_argument(
            std::string(error.what())
            +" Use mace-torch for the reference implementation.");
    }
    if(!supports_streamed_edges())
        throw std::invalid_argument(
            "Streamed edges require a compatible MACE-MH-1 family fast path.");
    if(!supports_factorized())
        throw std::invalid_argument(
            "direct requires a factorable MACE-MH-1 "
            "edge tensor product.");
    Kokkos::fence("MACE_Nonlinear streamed-mode transition");
    invalidate_factorized_prepared_graph();
    execution_source_schedule_dirty=true;
    streamed_edges=requested;
    factorized_source_owned_reverse_used=false;
    for(int layer=0;layer<static_cast<int>(states.size());++layer)
        release_layer_edge_workspace(layer);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_execution_mh1_scratch_budget_bytes(
    const std::size_t budget_bytes)
{
    Kokkos::fence("MACE_Nonlinear Execution MH-1 scratch-budget transition");
    execution_mh1_scratch_budget=budget_bytes;
    execution_mh1_scratch_minimum=0;
    execution_mh1_scratch_planned=0;
    execution_mh1_scratch_retained=0;
    execution_mh1_scratch_recomputed=0;
    execution_mh1_scratch_recomputed_layers=0;
    execution_mh1_retain_graph_embedding.clear();
    execution_mh1_graph_embedding_scratch_slot.clear();
    execution_mh1_graph_embedding_scratch_widths.clear();
    execution_mh1_graph_embedding_scratch_storage.clear();
    execution_mh1_graph_embedding_adjoint_scratch_storage.clear();
    execution_mh1_graph_harmonic_adjoint_scratch_storage={};
    execution_mh1_graph_cutoff_adjoint_scratch_storage={};
    execution_mh1_message_adjoint_scratch_storage={};
    execution_mh1_up_adjoint_scratch_storage={};
    execution_mh1_input_adjoint_scratch_storage={};
    execution_mh1_density_adjoint_scratch_storage={};
    for(auto& state:states) {
        state.message_adj={};
        state.up_adj={};
        state.execution_input_adjoint_ir_mul={};
        state.density_adj={};
        state.execution_graph_embedding={};
        state.execution_graph_embedding_storage={};
        state.execution_graph_embedding_adj={};
        state.execution_graph_embedding_adj_storage={};
        state.execution_graph_harmonic_adj={};
        state.execution_graph_harmonic_adj_storage={};
        state.execution_graph_cutoff_adj={};
        state.execution_graph_cutoff_adj_storage={};
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::invalidate_factorized_prepared_graph()
{
    factorized_prepared_graph_generation=0;
    factorized_prepared_geometry_graph_generation=0;
    factorized_prepared_geometry_segmented=false;
    factorized_prepared_batch_graph_generation=0;
    factorized_completed_evaluation_graph_generation=0;
    execution_prepared_batch_edge_offsets_host.clear();
    execution_prepared_cell_host.clear();
    execution_prepared_pbc_host.clear();
    mh1_l0_selection_.reset();
    mh1_l0_selected_generation_=0;
    mh1_l0_attempted_generation_=0;
    mh1_l0_prepare_reason_.clear();
    mh1_l0_prepared_key_=Mh1L0CacheKey{};
    mh1_l0_selection_key_=Mh1L0CacheKey{};
    mh1_prepared_factored_active_=false;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reserve_execution_geometry_workspace(
    const int edges)
{
    if(edges<0)
        throw std::invalid_argument(
            "Execution geometry workspace requires a non-negative edge count.");
    if(edges<=execution_geometry_edge_capacity) {
        execution_geometry_growth_reason_="existing capacity reused";
        return;
    }
    const int doubled=execution_geometry_edge_capacity
            >std::numeric_limits<int>::max()/2
        ?std::numeric_limits<int>::max()
        :2*execution_geometry_edge_capacity;
    int capacity=std::max(edges,std::max(1,doubled));
    const std::size_t harmonics=static_cast<std::size_t>(num_lm);
    const std::size_t geometry_bytes_per_edge=
        4*sizeof(double)+(3+7*harmonics)*sizeof(Precision);
    std::size_t free_bytes=execution_geometry_device_free_;
    std::size_t total_bytes=execution_geometry_device_total_;
    bool memory_info_available=execution_geometry_memory_info_override_;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if(!memory_info_available) {
        ExecutionMH1CudaDeviceGuard device_guard(
            execution_mh1_device_ordinal(factorized_execution_space));
#ifdef KOKKOS_ENABLE_CUDA
        memory_info_available=
            cudaMemGetInfo(&free_bytes,&total_bytes)==cudaSuccess;
#else
        memory_info_available=
            hipMemGetInfo(&free_bytes,&total_bytes)==hipSuccess;
#endif
    }
#endif
    if(memory_info_available) {
        constexpr std::size_t minimum_reserve=std::size_t(512)*1024*1024;
        const std::size_t reserve=std::max(minimum_reserve,total_bytes/20);
        const std::size_t current_bytes=
            static_cast<std::size_t>(execution_geometry_edge_capacity)
                *geometry_bytes_per_edge;
        const std::size_t reclaimable=current_bytes>total_bytes-free_bytes
            ?total_bytes:free_bytes+current_bytes;
        const std::size_t available=reclaimable>reserve
            ?reclaimable-reserve:0;
        const std::size_t exact_bytes=
            static_cast<std::size_t>(edges)*geometry_bytes_per_edge;
        if(exact_bytes>available)
            throw std::runtime_error(
                "MH-1 direct geometry requires "+std::to_string(exact_bytes)+
                " bytes for "+std::to_string(edges)+" directed edges ("+
                std::to_string(geometry_bytes_per_edge)+
                " bytes per edge), but only "+std::to_string(available)+
                " bytes are available after the "+std::to_string(reserve)+
                "-byte device reserve (free="+std::to_string(free_bytes)+
                ", total="+std::to_string(total_bytes)+").");
        const std::size_t geometric_bytes=
            static_cast<std::size_t>(capacity)*geometry_bytes_per_edge;
        if(geometric_bytes>available) {
            capacity=edges;
            execution_geometry_growth_reason_=
                "exact growth: geometric headroom exceeds available device memory";
        } else {
            execution_geometry_growth_reason_=
                "geometric growth fits available device memory";
        }
    } else {
        execution_geometry_growth_reason_=
            "geometric growth: device memory query unavailable";
    }
    const std::size_t edge_capacity=static_cast<std::size_t>(capacity);
    const std::size_t harmonic_capacity=edge_capacity
        *static_cast<std::size_t>(num_lm);

    factorized_execution_space.fence(
        "Replace MH-1 execution geometry workspace capacity");
    xyz_shuffled={};
    Y={};
    Y_grad={};
    Y_grad_shuffled={};
    xyz_shuffled_storage={};
    Y_storage={};
    Y_grad_storage={};
    Y_grad_shuffled_storage={};
    execution_prepared_xyz={};
    execution_prepared_distances={};
    execution_geometry_edge_capacity=0;
    execution_prepared_xyz=decltype(execution_prepared_xyz)(
        Kokkos::view_alloc(
            "MH-1 Execution prepared xyz",Kokkos::WithoutInitializing),
        3*edge_capacity);
    execution_prepared_distances=decltype(execution_prepared_distances)(
        Kokkos::view_alloc(
            "MH-1 Execution prepared distances",Kokkos::WithoutInitializing),
        edge_capacity);
    xyz_shuffled_storage=decltype(xyz_shuffled_storage)(
        Kokkos::view_alloc(
            "MH-1 Execution shuffled xyz storage",Kokkos::WithoutInitializing),
        3*edge_capacity);
    Y_storage=decltype(Y_storage)(
        Kokkos::view_alloc(
            "MH-1 Execution harmonic storage",Kokkos::WithoutInitializing),
        harmonic_capacity);
    Y_grad_storage=decltype(Y_grad_storage)(
        Kokkos::view_alloc(
            "MH-1 Execution harmonic gradient storage",
            Kokkos::WithoutInitializing),
        3*harmonic_capacity);
    Y_grad_shuffled_storage=decltype(Y_grad_shuffled_storage)(
        Kokkos::view_alloc(
            "MH-1 Execution raw harmonic gradient storage",
            Kokkos::WithoutInitializing),
        3*harmonic_capacity);
    execution_geometry_edge_capacity=capacity;
    ++execution_geometry_allocations;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::execution_geometry_workspace_bytes()
    const
{
    return sizeof(double)*(execution_prepared_xyz.size()
        +execution_prepared_distances.size()
        +execution_prepared_reference_positions.size()
        +execution_prepared_reference_xyz.size()
        +execution_prepared_cell.size()
        +execution_prepared_inverse_cell.size()
        +execution_prepared_positions.size()
        +execution_prepared_displacements.size()
        +execution_prepared_batch_volumes.size()
        +execution_prepared_batch_cells.size())
        +sizeof(int)*(execution_prepared_pbc.size()
            +execution_prepared_geometry_invalid.size()
            +execution_prepared_batch_edge_shifts.size())
        +sizeof(std::int64_t)*execution_prepared_batch_edge_offsets.size()
        +sizeof(Precision)*(xyz_shuffled_storage.size()+Y_storage.size()
            +Y_grad_storage.size()+Y_grad_shuffled_storage.size());
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::record_factorized_input_h2d(
    const std::size_t elements,const std::size_t element_size,const char* what)
{
    if(element_size!=0
        &&elements>std::numeric_limits<std::size_t>::max()/element_size)
        throw std::overflow_error(
            std::string("MH-1 Execution ")+what+
            " host-to-device byte count overflows size_t.");
    const std::size_t bytes=elements*element_size;
    if(factorized_input_h2d_bytes_
        >std::numeric_limits<std::size_t>::max()-bytes)
        throw std::overflow_error(
            "MH-1 Execution cumulative host-to-device byte count overflows "
            "size_t.");
    factorized_input_h2d_bytes_+=bytes;
}

template<typename Precision>
std::uint64_t MaceBackboneKokkosT<Precision>::prepare_factorized_graph(
    const int num_nodes,const std::span<const int> node_types,
    const std::span<const int> num_neigh,
    const std::span<const int> neigh_indices,
    const std::span<const int> neigh_types)
{
    if(num_nodes<0
        ||node_types.size()!=static_cast<std::size_t>(num_nodes)
        ||num_neigh.size()!=static_cast<std::size_t>(num_nodes)
        ||neigh_indices.size()!=neigh_types.size()
        ||neigh_indices.size()
            >static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument(
            "Prepared MH-1 Execution R1 graph extents are inconsistent.");

    if(factorized_prepared_topology_validations
        ==std::numeric_limits<std::size_t>::max())
        throw std::overflow_error(
            "Prepared MH-1 Execution R1 topology validation count "
            "overflows size_t.");
    if(factorized_prepared_topology_validated_edges
        >std::numeric_limits<std::size_t>::max()-neigh_indices.size())
        throw std::overflow_error(
            "Prepared MH-1 Execution R1 topology validation edge count "
            "overflows size_t.");
    ++factorized_prepared_topology_validations;
    factorized_prepared_topology_validated_edges+=neigh_indices.size();

    const auto prepared_node_types=std::vector<int>(
        node_types.begin(),node_types.end());
    const auto prepared_num_neigh=std::vector<int>(
        num_neigh.begin(),num_neigh.end());
    const auto prepared_neigh_indices=std::vector<int>(
        neigh_indices.begin(),neigh_indices.end());
    const auto prepared_neigh_types=std::vector<int>(
        neigh_types.begin(),neigh_types.end());
    const int local_types=static_cast<int>(atomic_numbers_host.size());
    for(const int type:prepared_node_types)
        if(type<0||type>=local_types)
            throw std::out_of_range(
                "Prepared MH-1 Execution R1 node type is out of range.");
    if(mh1_exchange_&&(mh1_owned_<0||mh1_owned_>num_nodes
        ||std::any_of(prepared_num_neigh.begin()+mh1_owned_,
            prepared_num_neigh.end(),[](int degree) {return degree!=0;})))
        throw std::invalid_argument(
            "Prepared MH-1 halo requires owned receivers and source-only ghosts.");
    std::int64_t counted_edges=0;
    for(const int degree:prepared_num_neigh) {
        if(degree<0)
            throw std::invalid_argument(
                "Prepared MH-1 Execution R1 graph has a negative receiver degree.");
        counted_edges+=degree;
    }
    if(counted_edges!=static_cast<std::int64_t>(prepared_neigh_indices.size()))
        throw std::invalid_argument(
            "Prepared MH-1 Execution R1 receiver degrees do not sum to the edge count.");
    for(std::size_t edge=0;edge<prepared_neigh_indices.size();++edge) {
        const int source=prepared_neigh_indices[edge];
        const int type=prepared_neigh_types[edge];
        if(source<0||source>=num_nodes)
            throw std::out_of_range(
                "Prepared MH-1 Execution R1 source index is out of range.");
        if(type<0||type>=local_types
            ||type!=prepared_node_types[static_cast<std::size_t>(source)])
            throw std::invalid_argument(
                "Prepared MH-1 Execution R1 neighbor type is inconsistent.");
    }

    const bool same_identity=factorized_prepared_graph_generation!=0
        &&prepared_node_types==execution_prepared_node_types_host
        &&prepared_num_neigh==execution_prepared_num_neigh_host
        &&prepared_neigh_indices==execution_prepared_neigh_indices_host
        &&prepared_neigh_types==execution_prepared_neigh_types_host
        &&!execution_source_schedule_dirty;
    if(same_identity) {
        if(mh1_walk_selected()&&mh1_pipeline_ready_
            &&mh1_l0_attempted_generation_
                !=factorized_prepared_graph_generation)
            prepare_mh1_factorized_l0(factorized_prepared_graph_generation);
        return factorized_prepared_graph_generation;
    }

    invalidate_factorized_prepared_graph();
    std::vector<int> receiver_offsets(
        static_cast<std::size_t>(num_nodes)+1,0);
    std::vector<int> edge_targets(prepared_neigh_indices.size(),0);
    int edge=0;
    for(int receiver=0;receiver<num_nodes;++receiver) {
        receiver_offsets[static_cast<std::size_t>(receiver)]=edge;
        for(int offset=0;offset<prepared_num_neigh[receiver];++offset)
            edge_targets[static_cast<std::size_t>(edge++)]=receiver;
    }
    receiver_offsets[static_cast<std::size_t>(num_nodes)]=edge;

    prepare_execution_source_schedule_host(
        num_nodes,prepared_neigh_indices,edge_targets);
    reserve_execution_geometry_workspace(
        static_cast<int>(prepared_neigh_indices.size()));
    execution_prepared_node_types=toKokkosView(
        "MH-1 Execution prepared node types",prepared_node_types);
    execution_prepared_num_neigh=toKokkosView(
        "MH-1 Execution prepared receiver degrees",prepared_num_neigh);
    execution_prepared_neigh_indices=toKokkosView(
        "MH-1 Execution prepared source indices",prepared_neigh_indices);
    execution_prepared_neigh_types=toKokkosView(
        "MH-1 Execution prepared neighbor types",prepared_neigh_types);
    execution_prepared_offsets=toKokkosView(
        "MH-1 Execution prepared receiver offsets",receiver_offsets);
    execution_prepared_targets=toKokkosView(
        "MH-1 Execution prepared edge targets",edge_targets);
    factorized_execution_space.fence("MH-1 Execution explicit graph preparation");
    ++factorized_preparation_fences;
    record_factorized_input_h2d(
        prepared_node_types.size()+prepared_num_neigh.size()
            +prepared_neigh_indices.size()+prepared_neigh_types.size()
            +receiver_offsets.size()+edge_targets.size(),
        sizeof(int),"prepared graph");

    execution_prepared_node_types_host=prepared_node_types;
    execution_prepared_num_neigh_host=prepared_num_neigh;
    execution_prepared_neigh_indices_host=prepared_neigh_indices;
    execution_prepared_neigh_types_host=prepared_neigh_types;
    ++factorized_graph_generation_counter;
    if(factorized_graph_generation_counter==0)
        ++factorized_graph_generation_counter;
    factorized_prepared_graph_generation=factorized_graph_generation_counter;
    if(mh1_walk_selected()&&mh1_pipeline_ready_)
        prepare_mh1_factorized_l0(factorized_prepared_graph_generation);
    ++factorized_prepared_graphs;
    return factorized_prepared_graph_generation;
}

template<typename Precision>
typename MaceBackboneKokkosT<Precision>::PeriodicFactorizedGraphResult
MaceBackboneKokkosT<Precision>::prepare_periodic_factorized_graph(
    const std::span<const int> node_types,
    const std::span<const double> positions,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const double neighbor_cutoff)
{
    if(positions.size()%3!=0||node_types.size()!=positions.size()/3
        ||cell.size()!=9||inverse_cell.size()!=9)
        throw std::invalid_argument(
            "Native periodic MH-1 graph extents are inconsistent.");
    if(node_types.size()
        >=static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "Native periodic MH-1 graph exceeds 32-bit node indexing.");
    const int num_nodes=static_cast<int>(node_types.size());
    const int local_types=static_cast<int>(atomic_numbers_host.size());
    const auto prepared_node_types=std::vector<int>(
        node_types.begin(),node_types.end());
    for(const int type:prepared_node_types)
        if(type<0||type>=local_types)
            throw std::out_of_range(
                "Native periodic MH-1 graph node type is out of range.");

    invalidate_factorized_prepared_graph();
    auto graph=symmetrix::execution::build_periodic_neighbor_graph_kokkos(
        positions,cell,inverse_cell,neighbor_cutoff,
        /*retain_shifts=*/false);
    if(graph.num_edges
        >static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "Native periodic MH-1 graph exceeds 32-bit edge indexing.");
    const int num_edges=static_cast<int>(graph.num_edges);
    reserve_execution_geometry_workspace(num_edges);

    execution_prepared_node_types=toKokkosView(
        "MH-1 native periodic node types",prepared_node_types);
    execution_prepared_num_neigh=graph.num_neigh;
    execution_prepared_neigh_indices=graph.sources;
    execution_prepared_offsets=graph.receiver_offsets;
    execution_prepared_neigh_types=Kokkos::View<int*>(
        Kokkos::view_alloc(
            "MH-1 native periodic neighbor types",Kokkos::WithoutInitializing),
        graph.num_edges);
    execution_prepared_targets=Kokkos::View<int*>(
        Kokkos::view_alloc(
            "MH-1 native periodic edge targets",Kokkos::WithoutInitializing),
        graph.num_edges);
    const auto prepared_offsets=execution_prepared_offsets;
    const auto prepared_targets=execution_prepared_targets;
    const auto prepared_sources=execution_prepared_neigh_indices;
    const auto prepared_types=execution_prepared_neigh_types;
    const auto prepared_nodes=execution_prepared_node_types;
    Kokkos::parallel_for(
        "MaceNonlinearKokkos::prepare_periodic_edge_metadata",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,num_nodes),
        KOKKOS_LAMBDA(const int receiver) {
            for(int edge=prepared_offsets(receiver);
                edge<prepared_offsets(receiver+1);++edge) {
                const int source=prepared_sources(edge);
                prepared_targets(edge)=receiver;
                prepared_types(edge)=prepared_nodes(source);
            }
        });
    prepare_execution_source_schedule_device(
        num_nodes,num_edges,execution_prepared_neigh_indices,
        execution_prepared_targets);

    const auto allocate_double=[](
        const char* label,const std::size_t size) {
        return Kokkos::View<double*>(
            Kokkos::view_alloc(
                std::string(label),Kokkos::WithoutInitializing),size);
    };
    execution_prepared_reference_positions=allocate_double(
        "MH-1 native periodic reference positions",positions.size());
    execution_prepared_reference_xyz=allocate_double(
        "MH-1 native periodic reference xyz",3*graph.num_edges);
    execution_prepared_cell=allocate_double(
        "MH-1 native periodic cell",cell.size());
    execution_prepared_inverse_cell=allocate_double(
        "MH-1 native periodic inverse cell",inverse_cell.size());
    execution_prepared_pbc=Kokkos::View<int*>(
        "MH-1 native periodic pbc",3);
    execution_prepared_positions=allocate_double(
        "MH-1 native periodic current positions",positions.size());
    execution_prepared_displacements=allocate_double(
        "MH-1 native periodic atom displacements",positions.size());
    execution_prepared_geometry_invalid=Kokkos::View<int*>(
        "MH-1 native periodic geometry invalid",1);

    const auto positions_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            positions.data(),positions.size());
    const auto cell_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            cell.data(),cell.size());
    const auto inverse_cell_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            inverse_cell.data(),inverse_cell.size());
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_reference_positions,
        positions_host);
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_cell,cell_host);
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_inverse_cell,
        inverse_cell_host);
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_pbc,1);
    const auto fractional_xyz=graph.fractional_xyz;
    const auto reference_xyz=execution_prepared_reference_xyz;
    const auto prepared_cell=execution_prepared_cell;
    Kokkos::parallel_for(
        "MaceNonlinearKokkos::prepare_periodic_reference_xyz",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,std::size_t(0),graph.num_edges),
        KOKKOS_LAMBDA(const std::size_t edge) {
            for(int component=0;component<3;++component) {
                double value=0.0;
                for(int lattice=0;lattice<3;++lattice)
                    value+=fractional_xyz(edge,lattice)
                        *prepared_cell(3*lattice+component);
                reference_xyz(3*edge+component)=value;
            }
        });
    factorized_execution_space.fence(
        "Native periodic MH-1 graph preparation");
    ++factorized_preparation_fences;

    execution_prepared_node_types_host=prepared_node_types;
    std::vector<int>().swap(execution_prepared_num_neigh_host);
    std::vector<int>().swap(execution_prepared_neigh_indices_host);
    std::vector<int>().swap(execution_prepared_neigh_types_host);
    execution_prepared_cell_host.assign(cell.begin(),cell.end());
    execution_prepared_pbc_host={1,1,1};
    execution_prepared_positions_host.clear();
    execution_prepared_positions_graph_generation=0;
    factorized_completed_evaluation_graph_generation=0;
    ++factorized_graph_generation_counter;
    if(factorized_graph_generation_counter==0)
        ++factorized_graph_generation_counter;
    factorized_prepared_graph_generation=factorized_graph_generation_counter;
    factorized_prepared_geometry_graph_generation=
        factorized_prepared_graph_generation;
    // Every periodic source indexes a local node, so the host node types
    // already cover the active species without downloading any edges.
    if(mh1_walk_selected()&&mh1_pipeline_ready_)
        prepare_mh1_factorized_l0(factorized_prepared_graph_generation);
    ++factorized_prepared_graphs;
    return {factorized_prepared_graph_generation,graph.num_edges};
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_factorized_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const double> reference_xyz,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const std::span<const int> pbc)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||execution_source_schedule_dirty)
        throw std::invalid_argument(
            "MH-1 Execution geometry requires the current prepared graph token.");
    const std::size_t num_nodes=execution_prepared_node_types.extent(0);
    const std::size_t num_edges=execution_prepared_neigh_indices.extent(0);
    if(reference_positions.size()!=3*num_nodes
        ||reference_xyz.size()!=3*num_edges
        ||cell.size()!=9||inverse_cell.size()!=9||pbc.size()!=3)
        throw std::invalid_argument(
            "MH-1 Execution prepared geometry extents are inconsistent.");
    const auto finite=[](const double value) {return std::isfinite(value);};
    if(!std::all_of(reference_positions.begin(),reference_positions.end(),finite)
        ||!std::all_of(reference_xyz.begin(),reference_xyz.end(),finite)
        ||!std::all_of(cell.begin(),cell.end(),finite)
        ||!std::all_of(inverse_cell.begin(),inverse_cell.end(),finite))
        throw std::invalid_argument(
            "MH-1 Execution prepared geometry contains a non-finite value.");

    std::vector<double> staged_cell_host(cell.begin(),cell.end());
    std::vector<int> staged_pbc_host(pbc.begin(),pbc.end());
    const auto allocate_double=[](
        const char* label,const std::size_t size) {
        return Kokkos::View<double*>(
            Kokkos::view_alloc(
                std::string(label),Kokkos::WithoutInitializing),size);
    };
    auto staged_reference_positions=allocate_double(
        "MH-1 Execution reference positions",reference_positions.size());
    auto staged_reference_xyz=allocate_double(
        "MH-1 Execution reference xyz",reference_xyz.size());
    auto staged_cell=allocate_double("MH-1 Execution cell",cell.size());
    auto staged_inverse_cell=allocate_double(
        "MH-1 Execution inverse cell",inverse_cell.size());
    const auto pbc_host=Kokkos::View<
        const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            pbc.data(),pbc.size());
    Kokkos::View<int*> staged_pbc(
        Kokkos::view_alloc("MH-1 Execution pbc",Kokkos::WithoutInitializing),
        pbc.size());
    Kokkos::View<double*> staged_positions(
        Kokkos::view_alloc(
            "MH-1 Execution current positions",Kokkos::WithoutInitializing),
        3*num_nodes);
    Kokkos::View<double*> staged_displacements(
        Kokkos::view_alloc(
            "MH-1 Execution atom displacements",Kokkos::WithoutInitializing),
        3*num_nodes);
    Kokkos::View<int*> staged_geometry_invalid(
        "MH-1 Execution geometry invalid",1);
    const auto copy_double=[&](
        Kokkos::View<double*> destination,
        const std::span<const double> source) {
        const auto host=Kokkos::View<
            const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                source.data(),source.size());
        Kokkos::deep_copy(factorized_execution_space,destination,host);
    };
    try {
        copy_double(staged_reference_positions,reference_positions);
        copy_double(staged_reference_xyz,reference_xyz);
        copy_double(staged_cell,cell);
        copy_double(staged_inverse_cell,inverse_cell);
        Kokkos::deep_copy(factorized_execution_space,staged_pbc,pbc_host);
        factorized_execution_space.fence(
            "MH-1 Execution prepared geometry initialization");
        record_factorized_input_h2d(
            reference_positions.size()+reference_xyz.size()+cell.size()
                +inverse_cell.size(),
            sizeof(double),"prepared geometry");
        record_factorized_input_h2d(
            pbc.size(),sizeof(int),"prepared PBC");
    }
    catch(...) {
        factorized_execution_space.fence(
            "MH-1 Execution failed prepared geometry cleanup");
        throw;
    }
    if(factorized_geometry_prepare_failure_armed_) {
        factorized_geometry_prepare_failure_armed_=false;
        throw std::runtime_error(
            "injected prepared-geometry failure before state publication");
    }

    execution_prepared_reference_positions=staged_reference_positions;
    execution_prepared_reference_xyz=staged_reference_xyz;
    execution_prepared_cell=staged_cell;
    execution_prepared_inverse_cell=staged_inverse_cell;
    execution_prepared_pbc=staged_pbc;
    execution_prepared_positions=staged_positions;
    execution_prepared_displacements=staged_displacements;
    execution_prepared_geometry_invalid=staged_geometry_invalid;
    factorized_prepared_geometry_segmented=false;
    execution_prepared_cell_host=std::move(staged_cell_host);
    execution_prepared_pbc_host=std::move(staged_pbc_host);
    execution_prepared_positions_host.clear();
    execution_prepared_positions_graph_generation=0;
    factorized_completed_evaluation_graph_generation=0;
    factorized_prepared_geometry_graph_generation=graph_generation;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_factorized_segment_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const int> edge_shifts,
    const std::span<const double> cells)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_prepared_batch_graph_generation
        ||execution_source_schedule_dirty)
        throw std::invalid_argument(
            "MH-1 segment geometry requires current graph and batch tokens.");
    const std::size_t num_nodes=execution_prepared_node_types.extent(0);
    const std::size_t num_edges=execution_prepared_neigh_indices.extent(0);
    const std::size_t batch_offset_count=
        execution_prepared_batch_edge_offsets.extent(0);
    if(batch_offset_count<2)
        throw std::invalid_argument(
            "MH-1 segment geometry requires prepared batch edge offsets.");
    const std::size_t graph_count=batch_offset_count-1;
    if(reference_positions.size()!=3*num_nodes
        ||edge_shifts.size()!=3*num_edges
        ||cells.size()!=9*graph_count)
        throw std::invalid_argument(
            "MH-1 segment geometry extents are inconsistent.");
    const auto finite=[](const double value) {return std::isfinite(value);};
    if(!std::all_of(reference_positions.begin(),reference_positions.end(),finite)
        ||!std::all_of(cells.begin(),cells.end(),finite))
        throw std::invalid_argument(
            "MH-1 segment geometry contains a non-finite value.");
    for(std::size_t graph=0;graph<graph_count;++graph) {
        const double* cell=cells.data()+9*graph;
        const double determinant=
            cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
            -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
            +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
        if(!std::isfinite(determinant)||determinant==0.0)
            throw std::invalid_argument(
                "MH-1 segment geometry cells must be invertible.");
    }

    const auto allocate_double=[](
        const char* label,const std::size_t size) {
        return Kokkos::View<double*>(
            Kokkos::view_alloc(std::string(label),Kokkos::WithoutInitializing),
            size);
    };
    if(execution_prepared_reference_positions.extent(0)!=reference_positions.size())
        execution_prepared_reference_positions=allocate_double(
            "MH-1 prepared segment reference positions",reference_positions.size());
    if(execution_prepared_positions.extent(0)!=reference_positions.size())
        execution_prepared_positions=allocate_double(
            "MH-1 prepared segment current positions",reference_positions.size());
    if(execution_prepared_displacements.extent(0)!=reference_positions.size())
        execution_prepared_displacements=allocate_double(
            "MH-1 prepared segment displacements",reference_positions.size());
    if(execution_prepared_geometry_invalid.extent(0)!=1)
        execution_prepared_geometry_invalid=Kokkos::View<int*>(
            "MH-1 prepared segment geometry invalid",1);

    const auto positions_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            reference_positions.data(),reference_positions.size());
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_reference_positions,
        positions_host);
    if(execution_prepared_batch_edge_shifts.extent(0)!=edge_shifts.size())
        execution_prepared_batch_edge_shifts=Kokkos::View<int*>(
            Kokkos::view_alloc(
                "MH-1 prepared batch edge shifts",Kokkos::WithoutInitializing),
            edge_shifts.size());
    const auto shifts_host=Kokkos::View<
        const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            edge_shifts.data(),edge_shifts.size());
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_batch_edge_shifts,
        shifts_host);
    if(execution_prepared_batch_cells.extent(0)!=cells.size())
        execution_prepared_batch_cells=Kokkos::View<double*>(
            Kokkos::view_alloc(
                "MH-1 prepared batch cells",Kokkos::WithoutInitializing),
            cells.size());
    const auto cells_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            cells.data(),cells.size());
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_batch_cells,cells_host);
    record_factorized_input_h2d(
        reference_positions.size()+cells.size(),sizeof(double),
        "prepared segment geometry");
    record_factorized_input_h2d(
        edge_shifts.size(),sizeof(int),"prepared segment edge shifts");
    factorized_execution_space.fence(
        "MH-1 segment geometry preparation");
    execution_prepared_positions_graph_generation=0;
    factorized_prepared_geometry_graph_generation=graph_generation;
    factorized_prepared_geometry_segmented=true;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::update_factorized_segment_cells(
    const std::uint64_t graph_generation,
    const std::span<const double> cells)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_prepared_geometry_graph_generation
        ||execution_source_schedule_dirty
        ||!factorized_prepared_geometry_segmented
        ||cells.size()!=execution_prepared_batch_cells.extent(0))
        throw std::invalid_argument(
            "MH-1 segment cell update requires current segment geometry tokens.");
    const auto finite=[](const double value) {return std::isfinite(value);};
    if(!std::all_of(cells.begin(),cells.end(),finite))
        throw std::invalid_argument(
            "MH-1 segment cell update contains a non-finite value.");
    for(std::size_t graph=0;graph<cells.size()/9;++graph) {
        const double* cell=cells.data()+9*graph;
        const double determinant=
            cell[0]*(cell[4]*cell[8]-cell[5]*cell[7])
            -cell[1]*(cell[3]*cell[8]-cell[5]*cell[6])
            +cell[2]*(cell[3]*cell[7]-cell[4]*cell[6]);
        if(!std::isfinite(determinant)||determinant==0.0)
            throw std::invalid_argument(
                "MH-1 segment cell update requires invertible cells.");
    }
    const auto cells_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            cells.data(),cells.size());
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_batch_cells,cells_host);
    record_factorized_input_h2d(
        cells.size(),sizeof(double),"prepared segment cell update");
    execution_prepared_positions_graph_generation=0;
}

template<typename Precision>
std::uint64_t MaceBackboneKokkosT<Precision>::replace_factorized_graph_geometry(
    const int num_nodes,const std::span<const int> node_types,
    const std::span<const int> num_neigh,
    const std::span<const int> neigh_indices,
    const std::span<const int> neigh_types,
    const std::span<const double> reference_positions,
    const std::span<const double> reference_xyz,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const std::span<const int> pbc)
{
    // Move host owners and retain device-view handles instead of copying or
    // downloading the predecessor.  Clearing the live handles forces the
    // existing preparation routines to allocate a disjoint candidate.
#define SYMMETRIX_RETAIN_VIEW(name) auto old_##name=std::move(name);name={}
    SYMMETRIX_RETAIN_VIEW(execution_prepared_node_types);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_num_neigh);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_neigh_indices);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_neigh_types);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_offsets);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_targets);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_reference_positions);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_reference_xyz);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_cell);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_inverse_cell);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_pbc);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_positions);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_displacements);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_geometry_invalid);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_batch_edge_offsets);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_batch_volumes);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_batch_edge_shifts);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_batch_cells);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_xyz);
    SYMMETRIX_RETAIN_VIEW(execution_prepared_distances);
    SYMMETRIX_RETAIN_VIEW(execution_block_source_segments);
    SYMMETRIX_RETAIN_VIEW(execution_source_edge_offsets);
    SYMMETRIX_RETAIN_VIEW(execution_source_edges);
    SYMMETRIX_RETAIN_VIEW(execution_block_receivers);
    SYMMETRIX_RETAIN_VIEW(execution_graph_source_edge_offsets);
    SYMMETRIX_RETAIN_VIEW(execution_graph_source_edges);
    SYMMETRIX_RETAIN_VIEW(execution_graph_receivers);
    SYMMETRIX_RETAIN_VIEW(execution_block_source_segments_storage);
    SYMMETRIX_RETAIN_VIEW(execution_source_edge_offsets_storage);
    SYMMETRIX_RETAIN_VIEW(execution_source_edges_storage);
    SYMMETRIX_RETAIN_VIEW(execution_block_receivers_storage);
    SYMMETRIX_RETAIN_VIEW(execution_graph_source_edge_offsets_storage);
    SYMMETRIX_RETAIN_VIEW(execution_graph_source_edges_storage);
    SYMMETRIX_RETAIN_VIEW(execution_graph_receivers_storage);
    SYMMETRIX_RETAIN_VIEW(xyz_shuffled);
    SYMMETRIX_RETAIN_VIEW(Y);
    SYMMETRIX_RETAIN_VIEW(Y_grad);
    SYMMETRIX_RETAIN_VIEW(Y_grad_shuffled);
    SYMMETRIX_RETAIN_VIEW(xyz_shuffled_storage);
    SYMMETRIX_RETAIN_VIEW(Y_storage);
    SYMMETRIX_RETAIN_VIEW(Y_grad_storage);
    SYMMETRIX_RETAIN_VIEW(Y_grad_shuffled_storage);
#undef SYMMETRIX_RETAIN_VIEW

#define SYMMETRIX_RETAIN_HOST(name) auto old_##name=std::move(name);name={}
    SYMMETRIX_RETAIN_HOST(execution_block_source_segments_host);
    SYMMETRIX_RETAIN_HOST(execution_block_receiver_counts_host);
    SYMMETRIX_RETAIN_HOST(execution_schedule_sources_host);
    SYMMETRIX_RETAIN_HOST(execution_schedule_targets_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_node_types_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_num_neigh_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_neigh_indices_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_neigh_types_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_cell_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_pbc_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_positions_host);
    SYMMETRIX_RETAIN_HOST(execution_prepared_batch_edge_offsets_host);
#undef SYMMETRIX_RETAIN_HOST

    const auto old_graph_generation_counter=factorized_graph_generation_counter;
    const auto old_graph_generation=factorized_prepared_graph_generation;
    const auto old_geometry_generation=
        factorized_prepared_geometry_graph_generation;
    const auto old_segmented_geometry=factorized_prepared_geometry_segmented;
    const auto old_batch_generation=factorized_prepared_batch_graph_generation;
    const auto old_completed_generation=
        factorized_completed_evaluation_graph_generation;
    const auto old_positions_generation=
        execution_prepared_positions_graph_generation;
    const auto old_prepared_graphs=factorized_prepared_graphs;
    const auto old_geometry_capacity=execution_geometry_edge_capacity;
    const auto old_geometry_growth_reason=execution_geometry_growth_reason_;
    const auto old_schedule_num_nodes=execution_schedule_num_nodes;
    const auto old_graph_source_owner_count=execution_graph_source_owner_count;
    const auto old_graph_receiver_count=execution_graph_receiver_count;
    const auto old_schedule_dirty=execution_source_schedule_dirty;

    factorized_prepared_graph_generation=0;
    factorized_prepared_geometry_graph_generation=0;
    factorized_prepared_geometry_segmented=false;
    factorized_prepared_batch_graph_generation=0;
    factorized_completed_evaluation_graph_generation=0;
    execution_prepared_positions_graph_generation=0;
    execution_geometry_edge_capacity=0;
    execution_schedule_num_nodes=0;
    execution_graph_source_owner_count=0;
    execution_graph_receiver_count=0;
    execution_source_schedule_dirty=true;

    const auto restore_predecessor=[&] {
        factorized_execution_space.fence(
            "Restore predecessor after failed MH-1 graph replacement");
#define SYMMETRIX_RESTORE_VIEW(name) name=std::move(old_##name)
        SYMMETRIX_RESTORE_VIEW(execution_prepared_node_types);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_num_neigh);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_neigh_indices);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_neigh_types);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_offsets);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_targets);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_reference_positions);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_reference_xyz);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_cell);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_inverse_cell);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_pbc);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_positions);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_displacements);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_geometry_invalid);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_batch_edge_offsets);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_batch_volumes);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_batch_edge_shifts);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_batch_cells);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_xyz);
        SYMMETRIX_RESTORE_VIEW(execution_prepared_distances);
        SYMMETRIX_RESTORE_VIEW(execution_block_source_segments);
        SYMMETRIX_RESTORE_VIEW(execution_source_edge_offsets);
        SYMMETRIX_RESTORE_VIEW(execution_source_edges);
        SYMMETRIX_RESTORE_VIEW(execution_block_receivers);
        SYMMETRIX_RESTORE_VIEW(execution_graph_source_edge_offsets);
        SYMMETRIX_RESTORE_VIEW(execution_graph_source_edges);
        SYMMETRIX_RESTORE_VIEW(execution_graph_receivers);
        SYMMETRIX_RESTORE_VIEW(execution_block_source_segments_storage);
        SYMMETRIX_RESTORE_VIEW(execution_source_edge_offsets_storage);
        SYMMETRIX_RESTORE_VIEW(execution_source_edges_storage);
        SYMMETRIX_RESTORE_VIEW(execution_block_receivers_storage);
        SYMMETRIX_RESTORE_VIEW(execution_graph_source_edge_offsets_storage);
        SYMMETRIX_RESTORE_VIEW(execution_graph_source_edges_storage);
        SYMMETRIX_RESTORE_VIEW(execution_graph_receivers_storage);
        SYMMETRIX_RESTORE_VIEW(xyz_shuffled);
        SYMMETRIX_RESTORE_VIEW(Y);
        SYMMETRIX_RESTORE_VIEW(Y_grad);
        SYMMETRIX_RESTORE_VIEW(Y_grad_shuffled);
        SYMMETRIX_RESTORE_VIEW(xyz_shuffled_storage);
        SYMMETRIX_RESTORE_VIEW(Y_storage);
        SYMMETRIX_RESTORE_VIEW(Y_grad_storage);
        SYMMETRIX_RESTORE_VIEW(Y_grad_shuffled_storage);
#undef SYMMETRIX_RESTORE_VIEW
#define SYMMETRIX_RESTORE_HOST(name) name=std::move(old_##name)
        SYMMETRIX_RESTORE_HOST(execution_block_source_segments_host);
        SYMMETRIX_RESTORE_HOST(execution_block_receiver_counts_host);
        SYMMETRIX_RESTORE_HOST(execution_schedule_sources_host);
        SYMMETRIX_RESTORE_HOST(execution_schedule_targets_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_node_types_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_num_neigh_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_neigh_indices_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_neigh_types_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_cell_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_pbc_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_positions_host);
        SYMMETRIX_RESTORE_HOST(execution_prepared_batch_edge_offsets_host);
#undef SYMMETRIX_RESTORE_HOST
        factorized_graph_generation_counter=old_graph_generation_counter;
        factorized_prepared_graph_generation=old_graph_generation;
        factorized_prepared_geometry_graph_generation=old_geometry_generation;
        factorized_prepared_geometry_segmented=old_segmented_geometry;
        factorized_prepared_batch_graph_generation=old_batch_generation;
        factorized_completed_evaluation_graph_generation=old_completed_generation;
        execution_prepared_positions_graph_generation=old_positions_generation;
        factorized_prepared_graphs=old_prepared_graphs;
        execution_geometry_edge_capacity=old_geometry_capacity;
        execution_geometry_growth_reason_=old_geometry_growth_reason;
        execution_schedule_num_nodes=old_schedule_num_nodes;
        execution_graph_source_owner_count=old_graph_source_owner_count;
        execution_graph_receiver_count=old_graph_receiver_count;
        execution_source_schedule_dirty=old_schedule_dirty;
    };

    try {
        const auto generation=prepare_factorized_graph(
            num_nodes,node_types,num_neigh,neigh_indices,neigh_types);
        prepare_factorized_geometry(
            generation,reference_positions,reference_xyz,cell,inverse_cell,pbc);
        return generation;
    } catch(...) {
        restore_predecessor();
        throw;
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::validate_factorized_prepared_system(
    const std::uint64_t graph_generation,
    const std::span<const int> node_types,
    const std::span<const double> cell,
    const std::span<const int> pbc) const
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_prepared_geometry_graph_generation)
        throw std::invalid_argument(
            "Prepared MH-1 system validation requires the current prepared "
            "graph and geometry token.");
    if(node_types.size()!=execution_prepared_node_types_host.size()
        ||!std::equal(node_types.begin(),node_types.end(),
            execution_prepared_node_types_host.begin()))
        throw std::invalid_argument(
            "Prepared MH-1 system node types do not match the prepared graph.");
    if(cell.size()!=execution_prepared_cell_host.size()
        ||!std::equal(cell.begin(),cell.end(),
            execution_prepared_cell_host.begin()))
        throw std::invalid_argument(
            "Prepared MH-1 system cell does not match the prepared geometry.");
    if(pbc.size()!=execution_prepared_pbc_host.size()
        ||!std::equal(pbc.begin(),pbc.end(),execution_prepared_pbc_host.begin()))
        throw std::invalid_argument(
            "Prepared MH-1 system PBC does not match the prepared geometry.");
}

template<typename Precision>
double MaceBackboneKokkosT<Precision>::factorized_prepared_cell_volume(
    const std::uint64_t graph_generation) const
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_geometry_graph_generation
        ||execution_prepared_cell_host.size()!=9)
        throw std::invalid_argument(
            "Prepared MH-1 cell volume requires the current prepared "
            "geometry token.");
    const auto& c=execution_prepared_cell_host;
    const double determinant=
        c[0]*(c[4]*c[8]-c[5]*c[7])
        -c[1]*(c[3]*c[8]-c[5]*c[6])
        +c[2]*(c[3]*c[7]-c[4]*c[6]);
    const double volume=std::abs(determinant);
    if(!std::isfinite(volume)||!(volume>0.0))
        throw std::invalid_argument(
            "Prepared periodic MH-1 cell must have a finite positive volume.");
    return volume;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_prepared_factorized(
    const std::uint64_t graph_generation,const std::span<const double> xyz,
    const std::span<const double> distances)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||execution_source_schedule_dirty)
        throw std::invalid_argument(
            "Execution R1 graph token is stale; prepare the graph again.");
    const std::size_t edges=execution_prepared_neigh_indices.extent(0);
    if(distances.size()!=edges||xyz.size()!=3*edges)
        throw std::invalid_argument(
            "Execution R1 prepared coordinates do not match the graph extents.");
    const bool mh1_route=mh1_walk_selected()&&mh1_pipeline_ready_;
    const bool prepared_factored=mh1_route
        &&mh1_factorized_l0_ready(graph_generation);
    if(mh1_route) {
        if(prepared_factored) {
            mh1_l0_route_="factored";
            mh1_l0_fallback_reason_.clear();
        } else {
            mh1_l0_route_="legacy";
            const std::string workspace_reason=mh1_walk_plan_
                ?mh1_walk_plan_->workspace->factored_l0.unavailable_reason
                :std::string();
            mh1_l0_fallback_reason_=!mh1_l0_prepare_reason_.empty()
                ?mh1_l0_prepare_reason_
                :!workspace_reason.empty()
                    ?workspace_reason
                    :"l0_token_missing: no prepared table selection matches this graph";
            if(mh1_walk_plan_)
                symmetrix::mh1_pipeline::set_mh1_pipeline_factored_l0_unavailable(
                    *mh1_walk_plan_->workspace,mh1_l0_fallback_reason_);
        }
    }
    const std::string prepared_fallback_reason=
        mh1_route?mh1_l0_fallback_reason_:std::string();
    reserve_execution_geometry_workspace(static_cast<int>(edges));
    const std::size_t factored_workspace_before=prepared_factored
        ?mh1_walk_plan_->workspace->bytes():0;
    if(prepared_factored) {
        mh1_l0_table_cache().acquire(mh1_l0_selection_);
        mh1_prepared_factored_active_=true;
        if(mh1_l0_evict_during_next_evaluation_for_testing_) {
            mh1_l0_evict_during_next_evaluation_for_testing_=false;
            auto& cache=mh1_l0_table_cache();
            const auto before=cache.diagnostics().evictions;
            cache.evict();
            const auto after=cache.diagnostics();
            mh1_l0_test_active_eviction_observed_=true;
            mh1_l0_test_active_eviction_in_use_=after.in_use;
            mh1_l0_test_active_eviction_entries_=after.entries;
            mh1_l0_test_active_eviction_delta_=after.evictions-before;
        }
    }

    const auto xyz_device=Kokkos::subview(
        execution_prepared_xyz,std::make_pair(std::size_t(0),xyz.size()));
    const auto distances_device=Kokkos::subview(
        execution_prepared_distances,
        std::make_pair(std::size_t(0),distances.size()));
    const auto xyz_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            xyz.data(),xyz.size());
    const auto distances_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            distances.data(),distances.size());
    try {
        Kokkos::deep_copy(factorized_execution_space,xyz_device,xyz_host);
        Kokkos::deep_copy(
            factorized_execution_space,distances_device,distances_host);
        record_factorized_input_h2d(
            xyz.size()+distances.size(),sizeof(double),
            "prepared edge geometry");
        execution_geometry_copies+=2;
        compute_node_energies_forces(
            static_cast<int>(execution_prepared_node_types.extent(0)),
            Kokkos::View<const int*>(),Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),Kokkos::View<const int*>(),
            xyz_device,distances_device,graph_generation);
        if(mh1_route) {
            if(mh1_l0_route_=="factored") {
                ++mh1_l0_factored_evaluations_;
            } else if(!mh1_walk_tiled_&&interactions.size()==2) {
                if(mh1_l0_fallback_reason_.empty())
                    mh1_l0_fallback_reason_=prepared_fallback_reason;
                if(mh1_l0_fallback_reason_.empty())
                    mh1_l0_fallback_reason_=mh1_l0_prepare_reason_.empty()
                        ?"l0_token_missing: no prepared table selection matches this graph"
                        :mh1_l0_prepare_reason_;
                ++mh1_l0_fallback_evaluations_;
            }
        }
        if(prepared_factored) {
            mh1_prepared_factored_active_=false;
            mh1_l0_table_cache().release(mh1_l0_selection_);
            const std::size_t after=mh1_walk_plan_->workspace->bytes();
            if(after>factored_workspace_before)
                mh1_l0_timed_workspace_growth_bytes_+=
                    after-factored_workspace_before;
        }
    } catch(...) {
        if(prepared_factored) {
            mh1_prepared_factored_active_=false;
            mh1_l0_table_cache().release(mh1_l0_selection_);
        }
        const auto failure=std::current_exception();
        factorized_execution_space.fence(
            "MH-1 Execution failed evaluation host input lifetime");
        ++factorized_evaluation_fences;
        std::rethrow_exception(failure);
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_prepared_factorized_positions(
    const std::uint64_t graph_generation,
    const std::span<const double> positions)
{
    compute_prepared_positions_with_consumer(graph_generation,positions,{});
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_prepared_positions_with_consumer(
    const std::uint64_t graph_generation,
    const std::span<const double> positions,
    const std::function<bool()>& after_forward)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_prepared_geometry_graph_generation
        ||execution_source_schedule_dirty)
        throw std::invalid_argument(
            "MH-1 Execution positions require current graph and geometry tokens.");
    const int num_nodes=static_cast<int>(execution_prepared_node_types.extent(0));
    const int num_edges=static_cast<int>(execution_prepared_neigh_indices.extent(0));
    if(positions.size()!=3*static_cast<std::size_t>(num_nodes))
        throw std::invalid_argument(
            "MH-1 Execution prepared positions do not match the graph extent.");
    if(!std::all_of(positions.begin(),positions.end(),
            [](const double value) {return std::isfinite(value);}))
        throw std::invalid_argument(
            "MH-1 Execution prepared positions contain a non-finite value.");

    // The native bundle walk reads its geometry through the compact producer,
    // so it never materializes the whole-candidate displacement/radius
    // arrays; the whole-module algorithm keeps the materializing route.
    const bool use_walk=mh1_walk_selected()&&mh1_pipeline_ready_;
    if(after_forward&&!use_walk)
        throw std::logic_error("A backbone consumer requires a staged walk.");
    const auto run_positions_walk=[&](
            const symmetrix::mh1_pipeline::Mh1PipelineCompactGeometryT<Precision>&
                geometry) {
        const bool prepared_factored=mh1_factorized_l0_ready(graph_generation);
        if(prepared_factored) {
            mh1_l0_route_="factored";
            mh1_l0_fallback_reason_.clear();
        } else if(mh1_walk_tiled_||interactions.size()!=2) {
            mh1_l0_route_="legacy";
            mh1_l0_fallback_reason_.clear();
        } else {
            mh1_l0_route_="legacy";
            const std::string workspace_reason=mh1_walk_plan_
                ?mh1_walk_plan_->workspace->factored_l0.unavailable_reason
                :std::string();
            mh1_l0_fallback_reason_=!mh1_l0_prepare_reason_.empty()
                ?mh1_l0_prepare_reason_
                :!workspace_reason.empty()
                    ?workspace_reason
                    :"l0_token_missing: no prepared table selection matches this graph";
            if(mh1_walk_plan_)
                symmetrix::mh1_pipeline::set_mh1_pipeline_factored_l0_unavailable(
                    *mh1_walk_plan_->workspace,mh1_l0_fallback_reason_);
        }
        const std::string prepared_fallback_reason=mh1_l0_fallback_reason_;
        const std::size_t factored_workspace_before=prepared_factored
            ?mh1_walk_plan_->workspace->bytes():0;
        if(prepared_factored) {
            mh1_l0_table_cache().acquire(mh1_l0_selection_);
            mh1_prepared_factored_active_=true;
        }
        try {
            compute_mh1_pipeline_walk_geometry(num_nodes,
                execution_prepared_node_types,execution_prepared_num_neigh,
                execution_prepared_neigh_indices,
                execution_prepared_neigh_types,geometry,
                static_cast<std::size_t>(num_edges),after_forward);
            if(mh1_l0_route_=="factored") {
                ++mh1_l0_factored_evaluations_;
            } else if(!mh1_walk_tiled_&&interactions.size()==2) {
                if(mh1_l0_fallback_reason_.empty())
                    mh1_l0_fallback_reason_=prepared_fallback_reason;
                ++mh1_l0_fallback_evaluations_;
            }
            if(prepared_factored) {
                mh1_prepared_factored_active_=false;
                mh1_l0_table_cache().release(mh1_l0_selection_);
                const std::size_t after=mh1_walk_plan_->workspace->bytes();
                if(after>factored_workspace_before)
                    mh1_l0_timed_workspace_growth_bytes_+=
                        after-factored_workspace_before;
            }
        } catch(...) {
            if(prepared_factored) {
                mh1_prepared_factored_active_=false;
                mh1_l0_table_cache().release(mh1_l0_selection_);
            }
            throw;
        }
    };

    auto xyz=Kokkos::subview(execution_prepared_xyz,
        std::make_pair(std::size_t(0),3*static_cast<std::size_t>(num_edges)));
    auto distances=Kokkos::subview(execution_prepared_distances,
        std::make_pair(std::size_t(0),static_cast<std::size_t>(num_edges)));
    const auto positions_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            positions.data(),positions.size());
    if(factorized_prepared_geometry_segmented) {
        Kokkos::deep_copy(
            factorized_execution_space,execution_prepared_positions,
            positions_host);
        record_factorized_input_h2d(
            positions.size(),sizeof(double),"prepared segment positions");
        ++execution_geometry_copies;
        if(use_walk) {
            // One geometry descriptor for the producer: each candidate's
            // lattice-shifted displacement, validated and compacted without a
            // whole-candidate xyz/distance array. The compact stream is
            // position-dependent state and is rebuilt every evaluation.
            ++factorized_prepared_evaluations;
            ++factorized_topology_validation_skips;
            factorized_completed_evaluation_graph_generation=0;
            symmetrix::mh1_pipeline::Mh1PipelineCompactGeometryT<Precision>
                geometry;
            geometry.mode=symmetrix::mh1_pipeline::Mh1PipelineCompactMode::
                segmented_positions;
            geometry.positions=execution_prepared_positions.data();
            geometry.edge_shifts=execution_prepared_batch_edge_shifts.data();
            geometry.segment_cells=execution_prepared_batch_cells.data();
            geometry.segment_offsets=
                execution_prepared_batch_edge_offsets.data();
            const std::size_t segment_extent=
                execution_prepared_batch_edge_offsets.extent(0);
            geometry.segment_count=segment_extent>0
                ?static_cast<std::int64_t>(segment_extent)-1:0;
            run_positions_walk(geometry);
            ++factorized_evaluation_fences;
            factorized_completed_evaluation_graph_generation=graph_generation;
            execution_prepared_positions_host.assign(
                positions.begin(),positions.end());
            execution_prepared_positions_graph_generation=graph_generation;
            return;
        }
        Kokkos::deep_copy(
            factorized_execution_space,execution_prepared_geometry_invalid,0);
        const auto current_positions=execution_prepared_positions;
        const auto edge_receivers=execution_prepared_targets;
        const auto edge_sources=execution_prepared_neigh_indices;
        const auto shifts=execution_prepared_batch_edge_shifts;
        const auto offsets=execution_prepared_batch_edge_offsets;
        const auto cells=execution_prepared_batch_cells;
        auto invalid=execution_prepared_geometry_invalid;
        const double cutoff=r_cut;
        const std::size_t graph_count=offsets.extent(0)-1;
        Kokkos::parallel_for(
            "MaceNonlinearKokkos::prepared_segment_edge_geometry",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space,0,num_edges),
            KOKKOS_LAMBDA(const int edge) {
                std::size_t lower=0;
                std::size_t upper=graph_count;
                while(lower+1<upper) {
                    const std::size_t middle=(lower+upper)/2;
                    if(edge<offsets(middle))
                        upper=middle;
                    else
                        lower=middle;
                }
                const int receiver=edge_receivers(edge);
                const int source=edge_sources(edge);
                double vector[3];
                double squared_distance=0.0;
                for(int component=0;component<3;++component) {
                    double value=current_positions(3*source+component)
                        -current_positions(3*receiver+component);
                    for(int lattice=0;lattice<3;++lattice)
                        value+=shifts(3*edge+lattice)
                            *cells(9*lower+3*lattice+component);
                    vector[component]=value;
                    squared_distance+=value*value;
                }
                if(!Kokkos::isfinite(squared_distance)
                    ||!(squared_distance>0.0)) {
                    Kokkos::atomic_add(&invalid(0),1);
                    xyz(3*edge)=cutoff;
                    xyz(3*edge+1)=0.0;
                    xyz(3*edge+2)=0.0;
                    distances(edge)=cutoff;
                    return;
                }
                const double distance=Kokkos::sqrt(squared_distance);
                const double clamp=distance>=cutoff?cutoff/distance:1.0;
                for(int component=0;component<3;++component)
                    xyz(3*edge+component)=clamp*vector[component];
                distances(edge)=distance>=cutoff?cutoff:distance;
            });
        compute_node_energies_forces(
            num_nodes,Kokkos::View<const int*>(),Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),Kokkos::View<const int*>(),
            xyz,distances,graph_generation);
        const auto invalid_host=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),execution_prepared_geometry_invalid);
        if(invalid_host(0)!=0) {
            factorized_completed_evaluation_graph_generation=0;
            throw std::invalid_argument(
                "MH-1 segmented positions produced invalid edge geometry.");
        }
        execution_prepared_positions_host.assign(positions.begin(),positions.end());
        execution_prepared_positions_graph_generation=graph_generation;
        return;
    }
    if(!use_walk&&execution_prepared_positions_graph_generation==graph_generation
        &&execution_prepared_positions_host.size()==positions.size()
        &&std::equal(execution_prepared_positions_host.begin(),
            execution_prepared_positions_host.end(),positions.begin())) {
        compute_node_energies_forces(
            num_nodes,Kokkos::View<const int*>(),Kokkos::View<const int*>(),
            Kokkos::View<const int*>(),Kokkos::View<const int*>(),
            xyz,distances,graph_generation);
        return;
    }

    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_positions,positions_host);
    record_factorized_input_h2d(
        positions.size(),sizeof(double),"prepared positions");
    ++execution_geometry_copies;
    if(use_walk) {
        // The non-segmented position geometry descriptor: the producer takes
        // the minimum-image atom displacements and the prepared reference
        // vectors/cell/pbc and compacts in one count/scan/fill. The
        // whole-candidate displacement/xyz/distance arrays are not written.
        ++factorized_prepared_evaluations;
        ++factorized_topology_validation_skips;
        factorized_completed_evaluation_graph_generation=0;
        symmetrix::mh1_pipeline::Mh1PipelineCompactGeometryT<Precision>
            geometry;
        geometry.mode=
            symmetrix::mh1_pipeline::Mh1PipelineCompactMode::positions;
        geometry.positions=execution_prepared_positions.data();
        geometry.reference_positions=
            execution_prepared_reference_positions.data();
        geometry.reference_xyz=execution_prepared_reference_xyz.data();
        geometry.cell=execution_prepared_cell.data();
        geometry.inverse_cell=execution_prepared_inverse_cell.data();
        geometry.pbc=execution_prepared_pbc.data();
        run_positions_walk(geometry);
        ++factorized_evaluation_fences;
        factorized_completed_evaluation_graph_generation=graph_generation;
        execution_prepared_positions_host.assign(
            positions.begin(),positions.end());
        execution_prepared_positions_graph_generation=graph_generation;
        return;
    }
    Kokkos::deep_copy(
        factorized_execution_space,execution_prepared_geometry_invalid,0);

    const auto current_positions=execution_prepared_positions;
    const auto reference_positions=execution_prepared_reference_positions;
    const auto reference_xyz=execution_prepared_reference_xyz;
    const auto cell_view=execution_prepared_cell;
    const auto inverse_cell_view=execution_prepared_inverse_cell;
    const auto pbc_view=execution_prepared_pbc;
    const auto edge_receivers=execution_prepared_targets;
    const auto edge_sources=execution_prepared_neigh_indices;
    auto displacements=execution_prepared_displacements;
    auto invalid=execution_prepared_geometry_invalid;
    const double cutoff=r_cut;

    Kokkos::parallel_for(
        "MaceNonlinearKokkos::prepared_atom_displacements",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,num_nodes),
        KOKKOS_LAMBDA(const int atom) {
            double delta[3];
            double fractional[3];
            for(int component=0;component<3;++component)
                delta[component]=current_positions(3*atom+component)
                    -reference_positions(3*atom+component);
            if(pbc_view(0)==0&&pbc_view(1)==0&&pbc_view(2)==0) {
                for(int component=0;component<3;++component)
                    displacements(3*atom+component)=delta[component];
                return;
            }
            for(int lattice=0;lattice<3;++lattice) {
                fractional[lattice]=0.0;
                for(int component=0;component<3;++component)
                    fractional[lattice]+=delta[component]
                        *inverse_cell_view(3*component+lattice);
                if(pbc_view(lattice)!=0)
                    fractional[lattice]-=Kokkos::floor(
                        fractional[lattice]+0.5);
            }
            for(int component=0;component<3;++component) {
                double value=0.0;
                for(int lattice=0;lattice<3;++lattice)
                    value+=fractional[lattice]*cell_view(3*lattice+component);
                displacements(3*atom+component)=value;
            }
        });
    Kokkos::parallel_for(
        "MaceNonlinearKokkos::prepared_edge_geometry",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,num_edges),
        KOKKOS_LAMBDA(const int edge) {
            const int receiver=edge_receivers(edge);
            const int source=edge_sources(edge);
            double vector[3];
            double squared_distance=0.0;
            for(int component=0;component<3;++component) {
                vector[component]=reference_xyz(3*edge+component)
                    +displacements(3*source+component)
                    -displacements(3*receiver+component);
                squared_distance+=vector[component]*vector[component];
            }
            if(!Kokkos::isfinite(squared_distance)
                ||!(squared_distance>0.0)) {
                Kokkos::atomic_add(&invalid(0),1);
                xyz(3*edge)=cutoff;
                xyz(3*edge+1)=0.0;
                xyz(3*edge+2)=0.0;
                distances(edge)=cutoff;
                return;
            }
            const double distance=Kokkos::sqrt(squared_distance);
            const double clamp=distance>=cutoff?cutoff/distance:1.0;
            for(int component=0;component<3;++component)
                xyz(3*edge+component)=clamp*vector[component];
            // Multiplication by the scale can round below the strict spline
            // cutoff and re-enable an edge from the neighbor-list skin.
            distances(edge)=distance>=cutoff?cutoff:distance;
        });

    compute_node_energies_forces(
        num_nodes,Kokkos::View<const int*>(),Kokkos::View<const int*>(),
        Kokkos::View<const int*>(),Kokkos::View<const int*>(),
        xyz,distances,graph_generation);
    const auto invalid_host=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),execution_prepared_geometry_invalid);
    if(invalid_host(0)!=0) {
        factorized_completed_evaluation_graph_generation=0;
        throw std::invalid_argument(
            "MH-1 Execution prepared positions produced invalid edge geometry.");
    }
    execution_prepared_positions_host.assign(positions.begin(),positions.end());
    execution_prepared_positions_graph_generation=graph_generation;
}

template<typename Precision>
typename MaceBackboneKokkosT<Precision>::LayerRetainedFeatureLayout
MaceBackboneKokkosT<Precision>::make_layer_retained_feature_layout(
    const std::size_t layer) const
{
    if(layer>=mh1_family.layer_count()||layer>=products.size())
        throw std::out_of_range(
            "MH-1 retained-feature layer index is out of range.");
    const auto& descriptor=mh1_family.layer(layer);
    LayerRetainedFeatureLayout layout;
    layout.channels=mh1_family.node_channels;
    int offset=0;
    for(std::size_t block_index=0;
        block_index<descriptor.product_output_blocks.size();++block_index) {
        const auto& block=descriptor.product_output_blocks[block_index];
        if(block.multiplicity!=layout.channels)
            throw std::runtime_error(
                "MH-1 retained-feature blocks must use the family node "
                "channel count.");
        if(block.l!=static_cast<int>(block_index)
            ||block.parity!=(block.l%2==0?1:-1)||block.l>2)
            throw std::runtime_error(
                "MH-1 retained features require canonical bands through l=2.");
        if(block.l==0&&layout.scalar_offset<0&&offset==0) {
            layout.scalar_offset=offset;
            layout.scalar_multiplicity=block.multiplicity;
        } else if(block.l==1&&layout.scalar_offset==0
            &&layout.vector_offset<0) {
            layout.vector_offset=offset;
            layout.vector_multiplicity=block.multiplicity;
            layout.vector_components=3;
            layout.retained_from_native_components={1,2,0};
            layout.retained_from_native_signs={-1,-1,-1};
        }
        offset+=block.multiplicity*(2*block.l+1);
    }
    layout.width=offset;
    if(layout.scalar_offset<0
        ||layout.width!=products.at(layer).output_dimension())
        throw std::runtime_error(
            "MH-1 retained-feature layout does not match the product output.");

    std::vector<int> portable_indices(layout.width,-1);
    std::vector<int> generated_indices(layout.width,-1);
    std::vector<int> portable_secondary_indices(layout.width,-1);
    std::vector<int> generated_secondary_indices(layout.width,-1);
    std::vector<Precision> signs(layout.width,Precision(0));
    std::vector<Precision> secondary_coefficients(layout.width,Precision(0));
    std::vector<int> portable_retained_indices(layout.width,-1);
    std::vector<int> generated_retained_indices(layout.width,-1);
    std::vector<int> portable_secondary_retained_indices(layout.width,-1);
    std::vector<int> generated_secondary_retained_indices(layout.width,-1);
    std::vector<int> level_major_prefix(layout.width,-1);
    std::vector<int> level_major_within(layout.width,-1);
    std::vector<int> level_major_width(layout.width,-1);
    std::vector<Precision> portable_native_coefficients(
        layout.width,Precision(0));
    std::vector<Precision> generated_native_coefficients(
        layout.width,Precision(0));
    std::vector<Precision> portable_native_secondary_coefficients(
        layout.width,Precision(0));
    std::vector<Precision> generated_native_secondary_coefficients(
        layout.width,Precision(0));
    const auto set_reverse=[&](const int portable_native,
                               const int generated_native,
                               const int retained,
                               const Precision coefficient) {
        auto assign=[&](std::vector<int>& primary,
                        std::vector<int>& secondary,
                        std::vector<Precision>& primary_coefficient,
                        std::vector<Precision>& secondary_coefficient,
                        const int native) {
            if(primary[native]<0) {
                primary[native]=retained;
                primary_coefficient[native]=coefficient;
            } else if(secondary[native]<0) {
                secondary[native]=retained;
                secondary_coefficient[native]=coefficient;
            } else
                throw std::runtime_error(
                    "MH-1 retained-feature transform has too many terms.");
        };
        assign(portable_retained_indices,
            portable_secondary_retained_indices,
            portable_native_coefficients,
            portable_native_secondary_coefficients,portable_native);
        assign(generated_retained_indices,
            generated_secondary_retained_indices,
            generated_native_coefficients,
            generated_native_secondary_coefficients,generated_native);
    };
    int block_offset=0;
    for(const auto& block:descriptor.product_output_blocks) {
        const int components=2*block.l+1;
        for(int channel=0;channel<block.multiplicity;++channel)
            for(int retained_component=0;
                retained_component<components;++retained_component) {
                int sources[2]={retained_component,-1};
                Precision coefficients[2]={Precision(1),Precision(0)};
                if(block.l==1) {
                    constexpr int source[3]={1,2,0};
                    sources[0]=source[retained_component];
                    coefficients[0]=Precision(-1);
                } else if(block.l==2) {
                    constexpr int primary[5]={1,3,2,0,2};
                    constexpr int secondary[5]={-1,-1,4,-1,4};
                    constexpr double root_three_over_two=0.86602540378443864676;
                    constexpr double primary_coefficient[5]={1,1,-0.5,1,
                        -root_three_over_two};
                    constexpr double secondary_coefficient[5]={0,0,
                        root_three_over_two,0,-0.5};
                    sources[0]=primary[retained_component];
                    sources[1]=secondary[retained_component];
                    coefficients[0]=Precision(
                        primary_coefficient[retained_component]);
                    coefficients[1]=Precision(
                        secondary_coefficient[retained_component]);
                }
                const int retained=block_offset+channel*components
                    +retained_component;
                for(int term=0;term<2&&sources[term]>=0;++term) {
                    const int portable_native=block_offset+channel*components
                        +sources[term];
                    const int generated_native=block_offset
                        +sources[term]*block.multiplicity+channel;
                    if(term==0) {
                        portable_indices[retained]=portable_native;
                        generated_indices[retained]=generated_native;
                        signs[retained]=coefficients[term];
                    } else {
                        portable_secondary_indices[retained]=portable_native;
                        generated_secondary_indices[retained]=generated_native;
                        secondary_coefficients[retained]=coefficients[term];
                    }
                    set_reverse(portable_native,generated_native,retained,
                        coefficients[term]);
                }
            }
        for(int channel=0;channel<block.multiplicity;++channel)
            for(int component=0;component<components;++component) {
                const int native=block_offset+channel*components+component;
                level_major_prefix[native]=block_offset;
                level_major_within[native]=
                    component*block.multiplicity+channel;
                level_major_width[native]=
                    components*block.multiplicity;
            }
        block_offset+=block.multiplicity*components;
    }
    if(std::any_of(portable_indices.begin(),portable_indices.end(),
            [](const int index) { return index<0; })
        ||std::any_of(generated_indices.begin(),generated_indices.end(),
            [](const int index) { return index<0; })
        ||std::any_of(portable_retained_indices.begin(),
            portable_retained_indices.end(),[](const int index) {
                return index<0;
            })
        ||std::any_of(generated_retained_indices.begin(),
            generated_retained_indices.end(),[](const int index) {
                return index<0;
            }))
        throw std::runtime_error(
            "MH-1 retained-feature layout leaves an output component unmapped.");
    const auto suffix=std::to_string(layer);
    const auto portable_label="mh1 retained portable source indices "+suffix;
    const auto generated_label="mh1 retained generated source indices "+suffix;
    const auto signs_label="mh1 retained feature signs "+suffix;
    layout.portable_source_indices=toKokkosView(
        portable_label.c_str(),portable_indices);
    layout.generated_source_indices=toKokkosView(
        generated_label.c_str(),generated_indices);
    layout.portable_secondary_source_indices=toKokkosView(
        (portable_label+" secondary").c_str(),portable_secondary_indices);
    layout.generated_secondary_source_indices=toKokkosView(
        (generated_label+" secondary").c_str(),generated_secondary_indices);
    layout.retained_signs=toKokkosView(
        signs_label.c_str(),signs);
    layout.retained_secondary_coefficients=toKokkosView(
        (signs_label+" secondary").c_str(),secondary_coefficients);
    layout.portable_retained_indices=toKokkosView(
        (portable_label+" reverse").c_str(),portable_retained_indices);
    layout.generated_retained_indices=toKokkosView(
        (generated_label+" reverse").c_str(),generated_retained_indices);
    layout.portable_secondary_retained_indices=toKokkosView(
        (portable_label+" reverse secondary").c_str(),
        portable_secondary_retained_indices);
    layout.generated_secondary_retained_indices=toKokkosView(
        (generated_label+" reverse secondary").c_str(),
        generated_secondary_retained_indices);
    layout.portable_native_coefficients=toKokkosView(
        (signs_label+" portable reverse").c_str(),
        portable_native_coefficients);
    layout.generated_native_coefficients=toKokkosView(
        (signs_label+" generated reverse").c_str(),
        generated_native_coefficients);
    layout.portable_native_secondary_coefficients=toKokkosView(
        (signs_label+" portable reverse secondary").c_str(),
        portable_native_secondary_coefficients);
    layout.generated_native_secondary_coefficients=toKokkosView(
        (signs_label+" generated reverse secondary").c_str(),
        generated_native_secondary_coefficients);
    if(std::any_of(level_major_prefix.begin(),level_major_prefix.end(),
            [](const int index) { return index<0; }))
        throw std::runtime_error(
            "MH-1 retained-feature layout leaves a staged level unmapped.");
    layout.level_major_prefix=toKokkosView(
        (portable_label+" level prefix").c_str(),level_major_prefix);
    layout.level_major_within=toKokkosView(
        (portable_label+" level within").c_str(),level_major_within);
    layout.level_major_width=toKokkosView(
        (portable_label+" level width").c_str(),level_major_width);
    const auto& skip_input_blocks=
        interactions.at(layer).skip.runtime_input_block_list();
    const int skip_input_dimension=
        interactions.at(layer).skip.input_dimension();
    std::vector<int> skip_input_indices(
        static_cast<std::size_t>(skip_input_dimension),-1);
    for(const auto& block:skip_input_blocks)
        for(int channel=0;channel<block.multiplicity;++channel)
            for(int component=0;component<block.width;++component) {
                const int native=block.offset+channel*block.width+component;
                if(native<0||native>=skip_input_dimension)
                    throw std::runtime_error(
                        "MH-1 retained-feature skip input block is outside "
                        "its declared width.");
                skip_input_indices[static_cast<std::size_t>(native)]=
                    block.offset+component*block.multiplicity+channel;
            }
    if(std::any_of(skip_input_indices.begin(),skip_input_indices.end(),
            [](const int index) { return index<0; }))
        throw std::runtime_error(
            "MH-1 retained-feature skip input leaves a component unmapped.");
    layout.skip_input_ir_mul_indices=toKokkosView(
        (portable_label+" skip input ir-mul").c_str(),skip_input_indices);
    return layout;
}

template<typename Precision>
const typename MaceBackboneKokkosT<Precision>::LayerRetainedFeatureLayout&
MaceBackboneKokkosT<Precision>::mh1_layer_retained_feature_layout(
    const std::size_t layer) const
{
    if(layer>=layer_retained_feature_layouts.size())
        throw std::out_of_range(
            "MH-1 retained-feature layer index is out of range.");
    return layer_retained_feature_layouts[layer];
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::layer_feature_components(
    const int width) const
{
    const auto found=std::find_if(
        layer_retained_feature_layouts.begin(),
        layer_retained_feature_layouts.end(),
        [&](const auto& layout) { return layout.width==width; });
    if(found==layer_retained_feature_layouts.end())
        throw std::runtime_error(
            "MH-1 layer node features do not match a retained layout; "
            "model-convention conversion supports canonical bands through "
            "l=2 only (higher bases are unsupported).");
    return found->channels>0?found->width/found->channels:0;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::retain_layer_output(
    const int layer, const int num_nodes,
    const Kokkos::View<const Precision**,Kokkos::LayoutRight>& output,
    const bool generated_layout, const bool level_major)
{
    if(!retain_layer_features)
        return;
    if(layer<0||layer>=static_cast<int>(interactions.size()))
        return;
    const int layers=static_cast<int>(interactions.size());
    if(static_cast<int>(retained_layer_features.size())!=layers)
        retained_layer_features.assign(static_cast<std::size_t>(layers),{});
    const auto& layout=mh1_layer_retained_feature_layout(
        static_cast<std::size_t>(layer));
    const int width=layout.width;
    if(output.extent(1)!=static_cast<std::size_t>(width))
        throw std::invalid_argument(
            "MH-1 retained-feature width does not match its layer layout.");
    auto& storage=retained_layer_features[static_cast<std::size_t>(layer)];
    if(storage.extent(0)!=static_cast<std::size_t>(num_nodes)
        ||storage.extent(1)!=static_cast<std::size_t>(width))
        storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
            "mh1 retained layer features",num_nodes,width);
    auto destination=storage;
    auto source=output;
    const auto source_indices=generated_layout
        ?layout.generated_source_indices:layout.portable_source_indices;
    const auto secondary_source_indices=generated_layout
        ?layout.generated_secondary_source_indices
        :layout.portable_secondary_source_indices;
    const auto signs=layout.retained_signs;
    const auto secondary_coefficients=layout.retained_secondary_coefficients;
    // The walk's h stage publishes each angular level as one slab over all
    // nodes, so an l-major address is absolute -- the level's prefix over the
    // whole graph, then the node inside the level:
    // `nodes*prefix + (node*components + component)*multiplicity + channel`
    // (the renderer's `mh1_readout_lmajor_input_index`). The whole-module node
    // program instead writes node-major rows, which is the other branch. The
    // retained basis keeps the canonical scalar and one vector band, so the
    // vector level's prefix is the scalar level's per-node width.
    if(level_major
        &&(layout.scalar_offset!=0
            ||layout.vector_offset!=layout.scalar_multiplicity
            ||width!=layout.scalar_multiplicity
                +layout.vector_components*layout.vector_multiplicity))
        throw std::invalid_argument(
            "MH-1 l-major retention supports the canonical scalar and vector "
            "bands only.");
    const Precision* source_data=source.data();
    const std::size_t nodes=static_cast<std::size_t>(num_nodes);
    const std::size_t row_stride=static_cast<std::size_t>(width);
    const int scalar_offset=layout.scalar_offset;
    const int scalar_multiplicity=layout.scalar_multiplicity;
    const int vector_offset=layout.vector_offset;
    const int vector_multiplicity=layout.vector_multiplicity;
    const int vector_components=layout.vector_components;
    const std::size_t retain_total=nodes*row_stride;
    Kokkos::parallel_for("mh1 retain layer features",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(0,retain_total),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const int node=static_cast<int>(flat/row_stride);
            const int retained=static_cast<int>(flat%row_stride);
            int primary=source_indices(retained);
            const int secondary=secondary_source_indices(retained);
            if(level_major) {
                const bool vector_band=primary>=vector_offset;
                const int band_offset=
                    vector_band?vector_offset:scalar_offset;
                const int band_multiplicity=
                    vector_band?vector_multiplicity:scalar_multiplicity;
                const int band_components=vector_band?vector_components:1;
                const int within=primary-band_offset;
                const int component=generated_layout
                    ?within/band_multiplicity:within%band_components;
                const int channel=generated_layout
                    ?within%band_multiplicity:within/band_components;
                primary=static_cast<int>(
                    nodes*static_cast<std::size_t>(band_offset)
                    +static_cast<std::size_t>(node)
                        *static_cast<std::size_t>(
                            band_components*band_multiplicity)
                    +static_cast<std::size_t>(
                        component*band_multiplicity+channel));
            }
            const std::size_t row=level_major
                ?0:static_cast<std::size_t>(node)*row_stride;
            Precision value=signs(retained)
                *source_data[row+static_cast<std::size_t>(primary)];
            if(secondary>=0) {
                if(level_major)
                    Kokkos::abort(
                        "MH-1 l-major retention has no secondary source.");
                value+=secondary_coefficients(retained)
                    *source_data[row+static_cast<std::size_t>(secondary)];
            }
            destination(node,retained)=value;
        });
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_layer_product_seed(
    const std::vector<Kokkos::View<const Precision**,Kokkos::LayoutRight>>&
        seeds)
{
    if(seeds.empty()) {
        clear_layer_product_seed();
        return;
    }
    if(static_cast<int>(seeds.size())!=static_cast<int>(interactions.size()))
        throw std::invalid_argument(
            "MH-1 layer-product seeds must carry one entry per interaction "
            "layer.");
    if(layer_product_seed_storage.size()!=seeds.size())
        layer_product_seed_storage.resize(seeds.size());
    layer_product_seeds.clear();
    layer_product_seeds.reserve(seeds.size());
    for(std::size_t layer=0;layer<seeds.size();++layer) {
        const auto& seed=seeds[layer];
        const auto& layout=mh1_layer_retained_feature_layout(layer);
        if(seed.extent(1)!=static_cast<std::size_t>(layout.width))
            throw std::invalid_argument(
                "MH-1 layer-product seed width does not match its retained "
                "layout.");
        auto& storage=layer_product_seed_storage[layer];
        if(storage.extent(0)!=seed.extent(0)
            ||storage.extent(1)!=seed.extent(1)) {
            storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
                "mh1 layer product seed",seed.extent(0),seed.extent(1));
            ++layer_product_seed_workspace_replacements;
        }
        Kokkos::deep_copy(storage,seed);
        layer_product_seeds.push_back(storage);
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_layer_product_seed_flat(
    const Kokkos::View<const Precision**,Kokkos::LayoutRight>& seeds)
{
    if(seeds.extent(0)==0||seeds.extent(1)==0) {
        clear_layer_product_seed();
        return;
    }
    const std::size_t layers=interactions.size();
    if(layer_retained_feature_layouts.size()!=layers)
        throw std::invalid_argument(
            "MH-1 flat layer-product seed requires every retained layout.");
    std::size_t total_width=0;
    for(const auto& layout:layer_retained_feature_layouts)
        total_width+=static_cast<std::size_t>(layout.width);
    if(seeds.extent(1)!=total_width)
        throw std::invalid_argument(
            "MH-1 flat layer-product seed width does not match the retained "
            "layer layouts.");

    if(layer_product_seed_storage.size()!=layers)
        layer_product_seed_storage.resize(layers);
    layer_product_seeds.clear();
    layer_product_seeds.reserve(layers);
    std::size_t offset=0;
    for(std::size_t layer=0;layer<layers;++layer) {
        const int width=layer_retained_feature_layouts[layer].width;
        auto& storage=layer_product_seed_storage[layer];
        if(storage.extent(0)!=seeds.extent(0)
            ||storage.extent(1)!=static_cast<std::size_t>(width)) {
            storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
                "mh1 native layer product seed",seeds.extent(0),width);
            ++layer_product_seed_workspace_replacements;
        }
        auto destination=storage;
        auto source=seeds;
        const std::size_t source_offset=offset;
        const std::size_t flat_total=
            seeds.extent(0)*static_cast<std::size_t>(width);
        Kokkos::parallel_for("mh1 adopt flat layer product seed",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(0,flat_total),
            KOKKOS_LAMBDA(const std::size_t flat) {
                const int node=static_cast<int>(flat/width);
                const int column=static_cast<int>(flat%width);
                destination(node,column)=source(
                    node,source_offset+static_cast<std::size_t>(column));
            });
        layer_product_seeds.push_back(storage);
        offset+=static_cast<std::size_t>(width);
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::clear_layer_product_seed()
{
    layer_product_seeds.clear();
    layer_product_seed_propagation_valid=false;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::add_layer_product_seed(
    const int layer, const int num_nodes,
    const Kokkos::View<Precision**,Kokkos::LayoutRight>& adjoint,
    const bool generated_layout, const bool level_major) const
{
    if(layer<0||layer>=static_cast<int>(layer_product_seeds.size()))
        throw std::invalid_argument(
            "MH-1 layer-product seed index is outside the adopted seeds.");
    const auto& seed=layer_product_seeds[static_cast<std::size_t>(layer)];
    if(seed.extent(1)!=adjoint.extent(1))
        throw std::invalid_argument(
            "MH-1 layer-product seed width does not match its product "
            "output.");
    if(seed.extent(0)!=adjoint.extent(0))
        throw std::invalid_argument(
            "MH-1 layer-product seed node count does not match its product "
            "output.");
    const auto& layout=mh1_layer_retained_feature_layout(
        static_cast<std::size_t>(layer));
    auto local_seed=seed;
    auto local_adjoint=adjoint;
    const auto retained_indices=generated_layout
        ?layout.generated_retained_indices:layout.portable_retained_indices;
    const auto secondary_retained_indices=generated_layout
        ?layout.generated_secondary_retained_indices
        :layout.portable_secondary_retained_indices;
    const auto signs=generated_layout
        ?layout.generated_native_coefficients
        :layout.portable_native_coefficients;
    const auto secondary_coefficients=generated_layout
        ?layout.generated_native_secondary_coefficients
        :layout.portable_native_secondary_coefficients;
    const int width=layout.width;
    // The walk's adjoint carrier is the same l-major tensor the forward h
    // stage writes, so its destination address is absolute; the whole-module
    // carrier is node-major. The closed form is `retain_layer_output`'s, read
    // backwards.
    if(level_major
        &&(layout.scalar_offset!=0
            ||layout.vector_offset!=layout.scalar_multiplicity
            ||width!=layout.scalar_multiplicity
                +layout.vector_components*layout.vector_multiplicity))
        throw std::invalid_argument(
            "MH-1 l-major layer-product seeds support the canonical scalar "
            "and vector bands only.");
    const std::size_t nodes=static_cast<std::size_t>(num_nodes);
    const int scalar_multiplicity=layout.scalar_multiplicity;
    const int vector_offset=layout.vector_offset;
    const int vector_multiplicity=layout.vector_multiplicity;
    const int vector_components=layout.vector_components;
    Kokkos::parallel_for("mh1 add layer product seed",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
            {0,0},{num_nodes,width}),
        KOKKOS_LAMBDA(const int node,const int native) {
            Precision value=signs(native)
                *local_seed(node,retained_indices(native));
            const int secondary=secondary_retained_indices(native);
            if(secondary>=0)
                value+=secondary_coefficients(native)*local_seed(node,secondary);
            if(level_major) {
                const bool vector_band=native>=vector_offset;
                const int band_offset=vector_band?vector_offset:0;
                const int band_multiplicity=
                    vector_band?vector_multiplicity:scalar_multiplicity;
                const int band_components=vector_band?vector_components:1;
                const int within=native-band_offset;
                const int component=generated_layout
                    ?within/band_multiplicity:within%band_components;
                const int channel=generated_layout
                    ?within%band_multiplicity:within/band_components;
                const std::size_t address=
                    nodes*static_cast<std::size_t>(band_offset)
                    +static_cast<std::size_t>(node)
                        *static_cast<std::size_t>(
                            band_components*band_multiplicity)
                    +static_cast<std::size_t>(
                        component*band_multiplicity+channel);
                local_adjoint.data()[address]+=value;
                return;
            }
            local_adjoint(node,native)+=value;
        });
}

namespace {
// A tiny structure uses scalar E3 linears, but joining it can select packed
// GEMM. A last-bit change in the retained features can be amplified by the
// Polar response. Keep each structure's FP64 dispatch in both directions
// when the join crosses that boundary. The backbone itself stays joined.
template<typename Precision,typename Input,typename Output,typename Apply>
void apply_retained_linear(const E3LinearKokkosT<Precision>& linear,
    std::span<const std::int64_t> offsets,const Input& input,
    const Output& output,Apply apply)
{
    if constexpr(std::is_same_v<Precision,double>) {
        if(offsets.size()>2) {
            const auto joined=linear.selected_backend(input.extent(0));
            for(std::size_t g=1;g<offsets.size();++g) {
                if(linear.selected_backend(offsets[g]-offsets[g-1])==joined)
                    continue;
                for(std::size_t i=1;i<offsets.size();++i) {
                    const auto rows=std::make_pair(offsets[i-1],offsets[i]);
                    apply(Kokkos::subview(input,rows,Kokkos::ALL),
                        Kokkos::subview(output,rows,Kokkos::ALL));
                }
                return;
            }
        }
    }
    apply(input,output);
}
} // namespace

template<typename Precision>
void MaceBackboneKokkosT<Precision>::materialize_retained_layer_product(
    const int layer,const int num_nodes,
    const Precision* contraction,const bool contraction_level_major,
    const Precision* input,const int input_width,const bool input_ir_mul)
{
    if(!retain_layer_features&&!(contraction_level_major&&interactions.size()==3))
        return;
    if(layer<0||layer>=static_cast<int>(interactions.size()))
        throw std::invalid_argument(
            "MH-1 retained-product layer index is outside the layers.");
    if(contraction==nullptr||input==nullptr)
        throw std::invalid_argument(
            "MH-1 retained-product source is null.");
    const auto& layout=mh1_layer_retained_feature_layout(
        static_cast<std::size_t>(layer));
    const int width=layout.width;
    const auto& product_linear=products.at(
        static_cast<std::size_t>(layer)).output_linear();
    // The product linear is square on the product output width (the MH-1
    // node-program contract enforces the same shape), so the retained basis
    // and the linear's input basis are one tensor.
    if(product_linear.input_dimension()!=width
        ||product_linear.output_dimension()!=width)
        throw std::runtime_error(
            "MH-1 retained-product output linear is not square on the "
            "layer's product width; the retained basis cannot carry the "
            "composition.");
    const auto& skip=interactions.at(static_cast<std::size_t>(layer)).skip;
    if(input_width!=skip.input_dimension())
        throw std::invalid_argument(
            "MH-1 retained-product input does not match its layer's skip "
            "input width; the retained basis cannot carry the composition.");
    if(static_cast<int>(retained_layer_products.size())
        !=static_cast<int>(interactions.size()))
        retained_layer_products.assign(interactions.size(),{});
    auto& product=retained_layer_products[static_cast<std::size_t>(layer)];
    if(product.extent(0)!=static_cast<std::size_t>(num_nodes)
        ||product.extent(1)!=static_cast<std::size_t>(width))
        product=Kokkos::View<Precision**,Kokkos::LayoutRight>(
            "mh1 retained layer product",num_nodes,width);
    auto& contraction_storage=retained_product_contraction_storage;
    if(contraction_storage.extent(0)!=static_cast<std::size_t>(num_nodes)
        ||contraction_storage.extent(1)!=static_cast<std::size_t>(width))
        contraction_storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
            "mh1 retained product contraction",num_nodes,width);
    auto& input_storage=retained_product_input_storage;
    if(input_storage.extent(0)!=static_cast<std::size_t>(num_nodes)
        ||input_storage.extent(1)!=static_cast<std::size_t>(input_width))
        input_storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
            "mh1 retained product input",num_nodes,input_width);
    // Decode the arm's contraction into the product linear's channel-major
    // input layout.  The staged h stage keeps each canonical band as one slab
    // over all nodes (component-major inside the band); the generated
    // fallback keeps node-major ir-mul rows.  Both are the same tensor, read
    // through the layout's band maps.
    const auto prefix=layout.level_major_prefix;
    const auto within=layout.level_major_within;
    const auto level_width=layout.level_major_width;
    auto native_contraction=contraction_storage;
    const std::size_t contraction_total=
        static_cast<std::size_t>(num_nodes)*static_cast<std::size_t>(width);
    Kokkos::parallel_for("mh1 decode retained product contraction",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(0,contraction_total),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const int node=static_cast<int>(flat/width);
            const int native=static_cast<int>(flat%width);
            const std::size_t address=contraction_level_major
                ?static_cast<std::size_t>(num_nodes)
                        *static_cast<std::size_t>(prefix(native))
                    +static_cast<std::size_t>(node)
                        *static_cast<std::size_t>(level_width(native))
                    +static_cast<std::size_t>(within(native))
                :static_cast<std::size_t>(node)
                        *static_cast<std::size_t>(width)
                    +static_cast<std::size_t>(prefix(native))
                    +static_cast<std::size_t>(within(native));
            native_contraction(node,native)=contraction[address];
        });
    const Precision* native_input=input;
    if(input_ir_mul) {
        auto input_storage_values=input_storage;
        const auto ir_mul_indices=layout.skip_input_ir_mul_indices;
        const std::size_t input_total=
            static_cast<std::size_t>(num_nodes)
            *static_cast<std::size_t>(input_width);
        Kokkos::parallel_for("mh1 decode retained product input",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(0,input_total),
            KOKKOS_LAMBDA(const std::size_t flat) {
                const int node=static_cast<int>(flat/input_width);
                const int native=static_cast<int>(flat%input_width);
                input_storage_values(node,native)=input[
                    static_cast<std::size_t>(node)
                        *static_cast<std::size_t>(input_width)
                    +static_cast<std::size_t>(ir_mul_indices(native))];
            });
        native_input=input_storage.data();
    }
    apply_retained_linear(product_linear,retained_product_atom_offsets_,
        native_contraction,product,[&](auto in,auto out) {
            product_linear.evaluate(in,out);
        });
    const int skip_width=skip.output_dimension();
    int active=skip.active_output_prefix_dimension();
    if(active<0)
        active=width;
    if(active>width||skip_width>width||skip_width<0||active>skip_width)
        throw std::runtime_error(
            "MH-1 retained-product skip writes outside its own or the "
            "layer's product width; the retained basis cannot carry the "
            "composition.");
    if(active>0) {
        auto& skip_storage=retained_product_skip_storage;
        if(skip_storage.extent(0)!=static_cast<std::size_t>(num_nodes)
            ||skip_storage.extent(1)!=static_cast<std::size_t>(skip_width))
            skip_storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
                "mh1 retained product skip",num_nodes,skip_width);
        auto skip_values=skip_storage;
        const Kokkos::View<const Precision**,Kokkos::LayoutRight,
            Kokkos::MemoryUnmanaged> input_view(
                native_input,static_cast<std::size_t>(num_nodes),
                static_cast<std::size_t>(input_width));
        apply_retained_linear(skip,retained_product_atom_offsets_,
            input_view,skip_values,[&](auto in,auto out) {
                skip.evaluate(in,out);
            });
        auto product_values=product;
        const std::size_t skip_total=
            static_cast<std::size_t>(num_nodes)
            *static_cast<std::size_t>(active);
        Kokkos::parallel_for("mh1 add retained product skip",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(0,skip_total),
            KOKKOS_LAMBDA(const std::size_t flat) {
                const int node=static_cast<int>(flat/active);
                const int column=static_cast<int>(flat%active);
                product_values(node,column)+=
                    skip_values(node,column);
            });
    }
    retain_layer_output(
        layer,num_nodes,product,false,/*level_major=*/false);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::fold_layer_product_seed(
    const int layer,const int num_nodes,Precision* carrier,
    const bool carrier_level_major,const bool carrier_ir_mul)
{
    if(layer<0||layer>=static_cast<int>(interactions.size()))
        throw std::invalid_argument(
            "MH-1 layer-product seed fold index is outside the layers.");
    if(!has_layer_product_seed()&&!layer_product_seed_propagation_valid)
        return;
    if(carrier==nullptr)
        throw std::invalid_argument(
            "MH-1 layer-product seed fold has no carrier.");
    const auto& layout=mh1_layer_retained_feature_layout(
        static_cast<std::size_t>(layer));
    const int width=layout.width;
    const auto& product_linear=products.at(
        static_cast<std::size_t>(layer)).output_linear();
    if(product_linear.input_dimension()!=width
        ||product_linear.output_dimension()!=width)
        throw std::runtime_error(
            "MH-1 layer-product seed fold requires a square product linear "
            "on the retained width.");
    auto& seed_storage=layer_product_seed_native_storage;
    if(seed_storage.extent(0)!=static_cast<std::size_t>(num_nodes)
        ||seed_storage.extent(1)!=static_cast<std::size_t>(width))
        seed_storage=Kokkos::View<Precision**,Kokkos::LayoutRight>(
            "mh1 layer product seed native",num_nodes,width);
    auto seed=seed_storage;
    ordered_kokkos_deep_copy(seed,Precision(0));
    if(has_layer_product_seed())
        add_layer_product_seed(layer,num_nodes,seed,false,false);
    if(layer_product_seed_propagation_valid) {
        const auto& propagated=layer_product_seed_propagation_storage;
        if(propagated.extent(0)!=static_cast<std::size_t>(num_nodes)
            ||propagated.extent(1)!=static_cast<std::size_t>(width))
            throw std::invalid_argument(
                "MH-1 propagated skip adjoint does not match the layer's "
                "retained product width.");
        auto seed_values=seed;
        auto propagated_values=propagated;
        const std::size_t seed_total=
            static_cast<std::size_t>(num_nodes)*static_cast<std::size_t>(width);
        Kokkos::parallel_for("mh1 add propagated layer product seed",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>(0,seed_total),
            KOKKOS_LAMBDA(const std::size_t flat) {
                const int node=static_cast<int>(flat/width);
                const int column=static_cast<int>(flat%width);
                seed_values(node,column)+=propagated_values(node,column);
            });
        layer_product_seed_propagation_valid=false;
    }
    auto& contraction=layer_product_seed_contraction_storage;
    if(contraction.extent(0)!=static_cast<std::size_t>(num_nodes)
        ||contraction.extent(1)!=static_cast<std::size_t>(width))
        contraction=Kokkos::View<Precision**,Kokkos::LayoutRight>(
            "mh1 layer product seed contraction",num_nodes,width);
    apply_retained_linear(product_linear,retained_product_atom_offsets_,
        seed,contraction,[&](auto in,auto out) {
            product_linear.reverse(in,out);
        });
    const std::size_t nodes=static_cast<std::size_t>(num_nodes);
    const auto prefix=layout.level_major_prefix;
    const auto within=layout.level_major_within;
    const auto level_width=layout.level_major_width;
    auto contraction_values=contraction;
    const std::size_t fold_total=nodes*static_cast<std::size_t>(width);
    Kokkos::parallel_for("mh1 fold layer product seed",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(0,fold_total),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const int node=static_cast<int>(flat/width);
            const int native=static_cast<int>(flat%width);
            const std::size_t address=carrier_level_major
                ?nodes*static_cast<std::size_t>(prefix(native))
                    +static_cast<std::size_t>(node)
                        *static_cast<std::size_t>(level_width(native))
                    +static_cast<std::size_t>(within(native))
                :carrier_ir_mul
                    ?static_cast<std::size_t>(node)
                            *static_cast<std::size_t>(width)
                        +static_cast<std::size_t>(prefix(native))
                        +static_cast<std::size_t>(within(native))
                    :static_cast<std::size_t>(node)
                            *static_cast<std::size_t>(width)
                        +static_cast<std::size_t>(native);
            carrier[address]+=contraction_values(node,native);
        });
    if(layer==0) {
        // Layer 0's skip consumes the node embedding, whose parameters the
        // staged walk and the whole-module chain carry as model-static; the
        // consumer seed has no geometry image to propagate, exactly as the
        // native reverse leaves its layer-0 skip adjoint unread.
        return;
    }
    const auto& skip=interactions.at(static_cast<std::size_t>(layer)).skip;
    const int skip_width=skip.output_dimension();
    const int skip_input_width=skip.input_dimension();
    if(skip_width<=0||skip_input_width<=0) {
        layer_product_seed_propagation_valid=false;
        return;
    }
    if(skip_width>width)
        throw std::runtime_error(
            "MH-1 layer-product seed fold sees a skip output wider than the "
            "layer's product width.");
    auto prefix_seed=Kokkos::subview(seed,Kokkos::ALL,
        std::make_pair<std::size_t>(
            std::size_t(0),static_cast<std::size_t>(skip_width)));
    auto& propagated=layer_product_seed_propagation_storage;
    if(propagated.extent(0)!=static_cast<std::size_t>(num_nodes)
        ||propagated.extent(1)!=static_cast<std::size_t>(skip_input_width))
        propagated=Kokkos::View<Precision**,Kokkos::LayoutRight>(
            "mh1 layer product seed propagation",num_nodes,skip_input_width);
    ordered_kokkos_deep_copy(propagated,Precision(0));
    apply_retained_linear(skip,retained_product_atom_offsets_,
        prefix_seed,propagated,[&](auto in,auto out) {
            skip.reverse(in,out,false);
        });
    layer_product_seed_propagation_valid=true;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_retain_layer_features(
    const bool retain)
{
    retain_layer_features=retain;
    if(!retain) {
        retained_layer_features.clear();
        retained_layer_products.clear();
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_execution_source_schedule(
    int num_nodes,int samples,Kokkos::View<const int*> source_indices,
    Kokkos::View<const int*> target_indices)
{
    if(num_nodes<0||samples<0
        ||source_indices.extent(0)
            >static_cast<std::size_t>(std::numeric_limits<int>::max())
        ||target_indices.extent(0)
            >static_cast<std::size_t>(std::numeric_limits<int>::max())
        ||source_indices.extent(0)<static_cast<std::size_t>(samples)
        ||target_indices.extent(0)<static_cast<std::size_t>(samples))
        throw std::invalid_argument(
            "MH-1 Execution source schedule dimensions are inconsistent.");
    const std::size_t copied_elements=2*static_cast<std::size_t>(samples);
    if(copied_elements
        >std::numeric_limits<std::size_t>::max()
            -factorized_schedule_topology_d2h_elements_)
        throw std::overflow_error(
            "MH-1 Execution topology transfer counter overflowed.");
    factorized_schedule_topology_d2h_elements_+=copied_elements;
    const auto host_sources=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),source_indices);
    const auto host_targets=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),target_indices);
    prepare_execution_source_schedule_host(
        num_nodes,
        std::span<const int>(host_sources.data(),samples),
        std::span<const int>(host_targets.data(),samples));
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_execution_source_schedule_device(
    const int num_nodes,const int samples,
    Kokkos::View<const int*> source_indices,
    Kokkos::View<const int*> target_indices)
{
    if(num_nodes<0||samples<0
        ||source_indices.extent(0)<static_cast<std::size_t>(samples)
        ||target_indices.extent(0)<static_cast<std::size_t>(samples))
        throw std::invalid_argument(
            "MH-1 device source schedule dimensions are inconsistent.");
    if(factorized_prepared_graph_generation!=0)
        invalidate_factorized_prepared_graph();

    const std::int64_t block_count_64=(static_cast<std::int64_t>(samples)
        +streamed_edge_block_size-1)/streamed_edge_block_size;
    if(block_count_64>std::numeric_limits<int>::max())
        throw std::overflow_error(
            "MH-1 device source schedule is too large.");
    const int block_count=static_cast<int>(block_count_64);
    const int block_size=streamed_edge_block_size;

    ensure_view(execution_block_source_segments,
        execution_block_source_segments_storage,
        static_cast<std::size_t>(block_count)+1);
    ensure_view(execution_source_edges,execution_source_edges_storage,samples);
    ensure_view(execution_block_receivers,
        execution_block_receivers_storage,samples);

    if(samples==0) {
        ensure_view(execution_source_edge_offsets,
            execution_source_edge_offsets_storage,1);
        ensure_view(execution_graph_source_edge_offsets,
            execution_graph_source_edge_offsets_storage,1);
        ensure_view(execution_graph_source_edges,
            execution_graph_source_edges_storage,0);
        ensure_view(execution_graph_receivers,
            execution_graph_receivers_storage,0);
        Kokkos::deep_copy(
            factorized_execution_space,execution_block_source_segments,0);
        Kokkos::deep_copy(
            factorized_execution_space,execution_source_edge_offsets,0);
        Kokkos::deep_copy(
            factorized_execution_space,execution_graph_source_edge_offsets,0);
        execution_graph_source_owner_count=0;
        execution_graph_receiver_count=0;
        execution_block_source_segments_host={0};
        execution_block_receiver_counts_host.clear();
        std::vector<int>().swap(execution_schedule_sources_host);
        std::vector<int>().swap(execution_schedule_targets_host);
        execution_schedule_num_nodes=num_nodes;
        execution_source_schedule_dirty=false;
        ++factorized_schedule_builds;
        ++factorized_device_schedule_builds;
        return;
    }

    auto entries=Kokkos::View<MH1ExecutionSourceScheduleEntry*>(
        Kokkos::view_alloc(
            "MH-1 device source schedule sort entries",
            Kokkos::WithoutInitializing),
        static_cast<std::size_t>(samples));
    const auto sources=source_indices;
    const auto targets=target_indices;
    Kokkos::parallel_for(
        "MH-1 device block source schedule entries",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(const int edge) {
            entries(edge)={edge/block_size,sources(edge),edge};
        });
    int invalid_nodes=0;
    Kokkos::parallel_reduce(
        "MH-1 device source schedule validation",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(const int edge,int& invalid) {
            invalid+=sources(edge)<0||sources(edge)>=num_nodes
                ||targets(edge)<0||targets(edge)>=num_nodes;
        },invalid_nodes);
    if(invalid_nodes!=0)
        throw std::invalid_argument(
            "MH-1 device source schedule contains an invalid node.");

    Kokkos::sort(
        factorized_execution_space,entries,
        MH1ExecutionSourceScheduleEntryLess{});
    int source_segments=0;
    Kokkos::parallel_reduce(
        "MH-1 device block source segment count",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(const int ordered_edge,int& count) {
            count+=ordered_edge==0
                ||entries(ordered_edge).block!=entries(ordered_edge-1).block
                ||entries(ordered_edge).source!=entries(ordered_edge-1).source;
        },source_segments);
    ensure_view(execution_source_edge_offsets,
        execution_source_edge_offsets_storage,
        static_cast<std::size_t>(source_segments)+1);
    const auto block_segments=execution_block_source_segments;
    const auto source_offsets=execution_source_edge_offsets;
    const auto source_edges=execution_source_edges;
    Kokkos::parallel_scan(
        "MH-1 device block source schedule",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(
            const int ordered_edge,int& update,const bool final) {
            const bool new_block=ordered_edge==0
                ||entries(ordered_edge).block!=entries(ordered_edge-1).block;
            const bool new_source=new_block
                ||entries(ordered_edge).source!=entries(ordered_edge-1).source;
            if(final) {
                source_edges(ordered_edge)=entries(ordered_edge).edge;
                if(new_source)source_offsets(update)=ordered_edge;
                if(new_block)block_segments(entries(ordered_edge).block)=update;
            }
            if(new_source)++update;
            if(final&&ordered_edge==samples-1) {
                source_offsets(update)=samples;
                block_segments(block_count)=update;
            }
        });

    auto block_receiver_counts=Kokkos::View<int*>(
        Kokkos::view_alloc(
            "MH-1 device block receiver counts",Kokkos::WithoutInitializing),
        block_count);
    const auto block_receivers=execution_block_receivers;
    Kokkos::parallel_for(
        "MH-1 device block receiver schedule",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,block_count),
        KOKKOS_LAMBDA(const int block) {
            const int begin=block*block_size;
            const int remaining=samples-begin;
            const int end=begin+(block_size<remaining?block_size:remaining);
            int count=0;
            for(int edge=begin;edge<end;++edge)
                if(edge==begin||targets(edge)!=targets(edge-1))
                    block_receivers(begin+count++)=targets(edge);
            block_receiver_counts(block)=count;
        });

    Kokkos::parallel_for(
        "MH-1 device graph source schedule entries",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(const int edge) {
            entries(edge)={0,sources(edge),edge};
        });
    Kokkos::sort(
        factorized_execution_space,entries,
        MH1ExecutionSourceScheduleEntryLess{});
    int graph_source_segments=0;
    Kokkos::parallel_reduce(
        "MH-1 device graph source segment count",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(const int ordered_edge,int& count) {
            count+=ordered_edge==0
                ||entries(ordered_edge).source!=entries(ordered_edge-1).source;
        },graph_source_segments);
    int graph_receiver_count=0;
    Kokkos::parallel_reduce(
        "MH-1 device graph receiver count",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(const int edge,int& count) {
            count+=edge==0||targets(edge)!=targets(edge-1);
        },graph_receiver_count);
    ensure_view(execution_graph_source_edge_offsets,
        execution_graph_source_edge_offsets_storage,
        static_cast<std::size_t>(graph_source_segments)+1);
    ensure_view(execution_graph_source_edges,
        execution_graph_source_edges_storage,samples);
    ensure_view(execution_graph_receivers,
        execution_graph_receivers_storage,graph_receiver_count);
    const auto graph_source_offsets=execution_graph_source_edge_offsets;
    const auto graph_source_edges=execution_graph_source_edges;
    Kokkos::parallel_scan(
        "MH-1 device graph source schedule",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(
            const int ordered_edge,int& update,const bool final) {
            const bool new_source=ordered_edge==0
                ||entries(ordered_edge).source!=entries(ordered_edge-1).source;
            if(final) {
                graph_source_edges(ordered_edge)=entries(ordered_edge).edge;
                if(new_source)graph_source_offsets(update)=ordered_edge;
            }
            if(new_source)++update;
            if(final&&ordered_edge==samples-1)
                graph_source_offsets(update)=samples;
        });
    const auto graph_receivers=execution_graph_receivers;
    Kokkos::parallel_scan(
        "MH-1 device graph receiver schedule",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space,0,samples),
        KOKKOS_LAMBDA(const int edge,int& update,const bool final) {
            const bool new_receiver=edge==0||targets(edge)!=targets(edge-1);
            if(final&&new_receiver)graph_receivers(update)=targets(edge);
            if(new_receiver)++update;
        });

    // The host launches one kernel per fixed-size edge block, so it retains
    // only two compact integers per block.  Edge topology and both O(E)
    // schedules remain in Kokkos memory.
    const auto host_block_segments=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),execution_block_source_segments);
    const auto host_block_receiver_counts=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),block_receiver_counts);
    execution_block_source_segments_host.resize(
        static_cast<std::size_t>(block_count)+1);
    for(int block=0;block<=block_count;++block)
        execution_block_source_segments_host[static_cast<std::size_t>(block)]=
            host_block_segments(block);
    execution_block_receiver_counts_host.resize(block_count);
    for(int block=0;block<block_count;++block)
        execution_block_receiver_counts_host[static_cast<std::size_t>(block)]=
            host_block_receiver_counts(block);
    std::vector<int>().swap(execution_schedule_sources_host);
    std::vector<int>().swap(execution_schedule_targets_host);
    execution_graph_source_owner_count=graph_source_segments;
    execution_graph_receiver_count=graph_receiver_count;
    execution_schedule_num_nodes=num_nodes;
    execution_source_schedule_dirty=false;
    ++factorized_schedule_builds;
    ++factorized_device_schedule_builds;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::prepare_execution_source_schedule_host(
    const int num_nodes,const std::span<const int> source_indices,
    const std::span<const int> target_indices)
{
    if(num_nodes<0||source_indices.size()!=target_indices.size()
        ||source_indices.size()
            >static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument(
            "MH-1 Execution source schedule dimensions are inconsistent.");
    const int samples=static_cast<int>(source_indices.size());
    const auto schedule_sources=std::vector<int>(
        source_indices.begin(),source_indices.end());
    const auto schedule_targets=std::vector<int>(
        target_indices.begin(),target_indices.end());
    if(!execution_source_schedule_dirty&&num_nodes==execution_schedule_num_nodes
        &&schedule_sources==execution_schedule_sources_host
        &&schedule_targets==execution_schedule_targets_host)
        return false;
    if(factorized_prepared_graph_generation!=0)
        invalidate_factorized_prepared_graph();

    const std::int64_t block_count_64=(static_cast<std::int64_t>(samples)
        +streamed_edge_block_size-1)/streamed_edge_block_size;
    if(block_count_64>std::numeric_limits<int>::max()
        ||static_cast<std::int64_t>(samples)+1
            >std::numeric_limits<int>::max())
        throw std::overflow_error("MH-1 Execution source schedule is too large.");
    const int block_count=static_cast<int>(block_count_64);

    // Build stable block-local and graph-wide source CSRs. Segments are source
    // ordered and edges within a segment retain their original graph order.
    std::vector<int> block_source_segments;
    std::vector<int> source_edge_offsets;
    std::vector<int> source_edges;
    std::vector<int> block_receiver_counts(block_count,0);
    std::vector<int> block_receivers(samples,0);
    std::vector<int> graph_source_edge_offsets;
    std::vector<int> graph_source_edges;
    std::vector<int> graph_receivers;
    block_source_segments.reserve(static_cast<std::size_t>(block_count)+1);
    source_edge_offsets.reserve(static_cast<std::size_t>(samples)+1);
    source_edges.reserve(samples);
    block_source_segments.push_back(0);
    std::vector<std::pair<int,int>> block_edges;
    block_edges.reserve(std::min(samples,streamed_edge_block_size));
    for(int block=0;block<block_count;++block) {
        const int block_begin=block*streamed_edge_block_size;
        const int block_end=block_begin
            +std::min(streamed_edge_block_size,samples-block_begin);
        block_edges.clear();
        for(int edge=block_begin;edge<block_end;++edge) {
            const int source=schedule_sources[static_cast<std::size_t>(edge)];
            const int target=schedule_targets[static_cast<std::size_t>(edge)];
            if(source<0||source>=num_nodes||target<0||target>=num_nodes)
                throw std::invalid_argument(
                    "MH-1 Execution source schedule contains an invalid node.");
            block_edges.emplace_back(source,edge);
            if(edge==block_begin
                ||target!=schedule_targets[static_cast<std::size_t>(edge-1)])
                block_receivers[block_begin
                    +block_receiver_counts[block]++]=target;
        }
        std::sort(block_edges.begin(),block_edges.end());
        int previous_source=-1;
        for(const auto [source,edge]:block_edges) {
            if(source!=previous_source) {
                source_edge_offsets.push_back(
                    static_cast<int>(source_edges.size()));
                previous_source=source;
            }
            source_edges.push_back(edge);
        }
        block_source_segments.push_back(
            static_cast<int>(source_edge_offsets.size()));
    }
    source_edge_offsets.push_back(static_cast<int>(source_edges.size()));

    std::vector<std::pair<int,int>> graph_edges;
    graph_edges.reserve(samples);
    graph_source_edge_offsets.reserve(static_cast<std::size_t>(samples)+1);
    graph_source_edges.reserve(samples);
    graph_receivers.reserve(std::min(num_nodes,samples));
    for(int edge=0;edge<samples;++edge) {
        graph_edges.emplace_back(
            schedule_sources[static_cast<std::size_t>(edge)],edge);
        if(edge==0
            ||schedule_targets[static_cast<std::size_t>(edge)]
                !=schedule_targets[static_cast<std::size_t>(edge-1)])
            graph_receivers.push_back(
                schedule_targets[static_cast<std::size_t>(edge)]);
    }
    std::sort(graph_edges.begin(),graph_edges.end());
    int previous_graph_source=-1;
    for(const auto [source,edge]:graph_edges) {
        if(source!=previous_graph_source) {
            graph_source_edge_offsets.push_back(
                static_cast<int>(graph_source_edges.size()));
            previous_graph_source=source;
        }
        graph_source_edges.push_back(edge);
    }
    graph_source_edge_offsets.push_back(
        static_cast<int>(graph_source_edges.size()));

    ensure_view(execution_block_source_segments,
        execution_block_source_segments_storage,
        static_cast<int>(block_source_segments.size()));
    ensure_view(execution_source_edge_offsets,execution_source_edge_offsets_storage,
        static_cast<int>(source_edge_offsets.size()));
    ensure_view(execution_source_edges,execution_source_edges_storage,
        static_cast<int>(source_edges.size()));
    ensure_view(execution_block_receivers,execution_block_receivers_storage,samples);
    ensure_view(execution_graph_source_edge_offsets,
        execution_graph_source_edge_offsets_storage,
        static_cast<int>(graph_source_edge_offsets.size()));
    ensure_view(execution_graph_source_edges,execution_graph_source_edges_storage,
        static_cast<int>(graph_source_edges.size()));
    ensure_view(execution_graph_receivers,execution_graph_receivers_storage,
        static_cast<int>(graph_receivers.size()));
    const auto copy_to_device=[](auto destination,const std::vector<int>& values) {
        auto host=Kokkos::create_mirror_view(destination);
        for(std::size_t index=0;index<values.size();++index)
            host(index)=values[index];
        Kokkos::deep_copy(destination,host);
    };
    copy_to_device(execution_block_source_segments,block_source_segments);
    copy_to_device(execution_source_edge_offsets,source_edge_offsets);
    copy_to_device(execution_source_edges,source_edges);
    copy_to_device(execution_block_receivers,block_receivers);
    copy_to_device(execution_graph_source_edge_offsets,graph_source_edge_offsets);
    copy_to_device(execution_graph_source_edges,graph_source_edges);
    copy_to_device(execution_graph_receivers,graph_receivers);
    record_factorized_input_h2d(
        block_source_segments.size()+source_edge_offsets.size()
            +source_edges.size()+block_receivers.size()
            +graph_source_edge_offsets.size()+graph_source_edges.size()
            +graph_receivers.size(),
        sizeof(int),"prepared source schedule");
    execution_graph_source_owner_count=
        static_cast<int>(graph_source_edge_offsets.size())-1;
    execution_graph_receiver_count=static_cast<int>(graph_receivers.size());
    execution_block_source_segments_host=std::move(block_source_segments);
    execution_block_receiver_counts_host=std::move(block_receiver_counts);
    execution_schedule_sources_host=schedule_sources;
    execution_schedule_targets_host=schedule_targets;
    execution_schedule_num_nodes=num_nodes;
    execution_source_schedule_dirty=false;
    ++factorized_schedule_builds;
    return true;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::release_layer_edge_workspace(int layer)
{
    if(layer<0||layer>=static_cast<int>(states.size()))return;
    auto& state=states[layer];
#define SYMMETRIX_CLEAR_EDGE_VIEW(name) state.name={};state.name##_storage={}
    SYMMETRIX_CLEAR_EDGE_VIEW(edge_features);
    SYMMETRIX_CLEAR_EDGE_VIEW(raw_weights);
    SYMMETRIX_CLEAR_EDGE_VIEW(weights);
    SYMMETRIX_CLEAR_EDGE_VIEW(edge_up);
    SYMMETRIX_CLEAR_EDGE_VIEW(edge_messages);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_embedding);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_embedding_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_graph_embedding);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_graph_embedding_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_graph_fixed_contribution);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_graph_harmonic_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_input_ir_mul);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_output_ir_mul);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_input_adjoint_ir_mul);
    SYMMETRIX_CLEAR_EDGE_VIEW(convolution_contributions);
    SYMMETRIX_CLEAR_EDGE_VIEW(density_contributions);
    SYMMETRIX_CLEAR_EDGE_VIEW(density_matrix);
    SYMMETRIX_CLEAR_EDGE_VIEW(edge_message_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(edge_up_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(edge_harmonic_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(weight_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(raw_weight_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(edge_feature_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(density_raw_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(density_feature_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(density_raw);
    SYMMETRIX_CLEAR_EDGE_VIEW(density_base);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_cutoff_adj);
    SYMMETRIX_CLEAR_EDGE_VIEW(execution_graph_cutoff_adj);
#undef SYMMETRIX_CLEAR_EDGE_VIEW
    interactions[layer].convolution_weights.clear_workspace();
    interactions[layer].density.clear_workspace();
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::edge_workspace_rows() const
{
    int rows=0;
    for(int layer=0;layer<static_cast<int>(states.size());++layer) {
        const auto& state=states[layer];
#define SYMMETRIX_MAX_EDGE_ROWS(name) rows=std::max(rows,state.name##_storage.extent_int(0))
        SYMMETRIX_MAX_EDGE_ROWS(edge_features);
        SYMMETRIX_MAX_EDGE_ROWS(raw_weights);
        SYMMETRIX_MAX_EDGE_ROWS(weights);
        SYMMETRIX_MAX_EDGE_ROWS(edge_up);
        SYMMETRIX_MAX_EDGE_ROWS(edge_messages);
        SYMMETRIX_MAX_EDGE_ROWS(execution_embedding);
        SYMMETRIX_MAX_EDGE_ROWS(execution_embedding_adj);
        SYMMETRIX_MAX_EDGE_ROWS(execution_graph_embedding);
        SYMMETRIX_MAX_EDGE_ROWS(execution_graph_embedding_adj);
        SYMMETRIX_MAX_EDGE_ROWS(execution_graph_fixed_contribution);
        SYMMETRIX_MAX_EDGE_ROWS(execution_graph_harmonic_adj);
        SYMMETRIX_MAX_EDGE_ROWS(execution_input_ir_mul);
        SYMMETRIX_MAX_EDGE_ROWS(execution_output_ir_mul);
        SYMMETRIX_MAX_EDGE_ROWS(execution_input_adjoint_ir_mul);
        SYMMETRIX_MAX_EDGE_ROWS(convolution_contributions);
        SYMMETRIX_MAX_EDGE_ROWS(density_contributions);
        SYMMETRIX_MAX_EDGE_ROWS(density_matrix);
        SYMMETRIX_MAX_EDGE_ROWS(edge_message_adj);
        SYMMETRIX_MAX_EDGE_ROWS(edge_up_adj);
        SYMMETRIX_MAX_EDGE_ROWS(edge_harmonic_adj);
        SYMMETRIX_MAX_EDGE_ROWS(weight_adj);
        SYMMETRIX_MAX_EDGE_ROWS(raw_weight_adj);
        SYMMETRIX_MAX_EDGE_ROWS(edge_feature_adj);
        SYMMETRIX_MAX_EDGE_ROWS(density_raw_adj);
        SYMMETRIX_MAX_EDGE_ROWS(density_feature_adj);
        SYMMETRIX_MAX_EDGE_ROWS(density_raw);
        SYMMETRIX_MAX_EDGE_ROWS(density_base);
        SYMMETRIX_MAX_EDGE_ROWS(execution_cutoff_adj);
        SYMMETRIX_MAX_EDGE_ROWS(execution_graph_cutoff_adj);
#undef SYMMETRIX_MAX_EDGE_ROWS
    }
    if(conditioned_mlp_workspace)
        rows=std::max(rows,conditioned_mlp_workspace->workspace_rows());
    for(const auto& storage:execution_mh1_graph_embedding_scratch_storage)
        rows=std::max(rows,storage.extent_int(0));
    for(const auto& storage:execution_mh1_graph_embedding_adjoint_scratch_storage)
        rows=std::max(rows,storage.extent_int(0));
    rows=std::max(
        rows,execution_mh1_graph_harmonic_adjoint_scratch_storage.extent_int(0));
    rows=std::max(
        rows,execution_mh1_graph_cutoff_adjoint_scratch_storage.extent_int(0));
    rows=std::max(rows,execution_mh1_spline_intervals_storage.extent_int(0));
    rows=std::max(rows,execution_mh1_spline_coordinates_storage.extent_int(0));
    return rows;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::edge_workspace_bytes() const
{
    std::size_t bytes=0;
    for(int layer=0;layer<static_cast<int>(states.size());++layer) {
        const auto& state=states[layer];
#define SYMMETRIX_ADD_EDGE_BYTES(name) bytes+=sizeof(Precision)*state.name##_storage.size()
        SYMMETRIX_ADD_EDGE_BYTES(edge_features);
        SYMMETRIX_ADD_EDGE_BYTES(raw_weights);
        SYMMETRIX_ADD_EDGE_BYTES(weights);
        SYMMETRIX_ADD_EDGE_BYTES(edge_up);
        SYMMETRIX_ADD_EDGE_BYTES(edge_messages);
        SYMMETRIX_ADD_EDGE_BYTES(execution_embedding);
        SYMMETRIX_ADD_EDGE_BYTES(execution_embedding_adj);
        SYMMETRIX_ADD_EDGE_BYTES(execution_graph_embedding);
        SYMMETRIX_ADD_EDGE_BYTES(execution_graph_embedding_adj);
        SYMMETRIX_ADD_EDGE_BYTES(execution_graph_fixed_contribution);
        SYMMETRIX_ADD_EDGE_BYTES(execution_graph_harmonic_adj);
        SYMMETRIX_ADD_EDGE_BYTES(execution_input_ir_mul);
        SYMMETRIX_ADD_EDGE_BYTES(execution_output_ir_mul);
        SYMMETRIX_ADD_EDGE_BYTES(execution_input_adjoint_ir_mul);
        SYMMETRIX_ADD_EDGE_BYTES(convolution_contributions);
        SYMMETRIX_ADD_EDGE_BYTES(density_contributions);
        SYMMETRIX_ADD_EDGE_BYTES(density_matrix);
        SYMMETRIX_ADD_EDGE_BYTES(edge_message_adj);
        SYMMETRIX_ADD_EDGE_BYTES(edge_up_adj);
        SYMMETRIX_ADD_EDGE_BYTES(edge_harmonic_adj);
        SYMMETRIX_ADD_EDGE_BYTES(weight_adj);
        SYMMETRIX_ADD_EDGE_BYTES(raw_weight_adj);
        SYMMETRIX_ADD_EDGE_BYTES(edge_feature_adj);
        SYMMETRIX_ADD_EDGE_BYTES(density_raw_adj);
        SYMMETRIX_ADD_EDGE_BYTES(density_feature_adj);
        SYMMETRIX_ADD_EDGE_BYTES(density_raw);
        SYMMETRIX_ADD_EDGE_BYTES(density_base);
        SYMMETRIX_ADD_EDGE_BYTES(execution_cutoff_adj);
        SYMMETRIX_ADD_EDGE_BYTES(execution_graph_cutoff_adj);
#undef SYMMETRIX_ADD_EDGE_BYTES
    }
    if(conditioned_mlp_workspace)
        bytes+=conditioned_mlp_workspace->bytes();
    for(const auto& storage:execution_mh1_graph_embedding_scratch_storage)
        bytes+=sizeof(Precision)*storage.size();
    for(const auto& storage:execution_mh1_graph_embedding_adjoint_scratch_storage)
        bytes+=sizeof(Precision)*storage.size();
    bytes+=sizeof(Precision)*(
        execution_mh1_graph_harmonic_adjoint_scratch_storage.size()
        +execution_mh1_graph_cutoff_adjoint_scratch_storage.size()
        +execution_mh1_input_adjoint_scratch_storage.size());
    bytes+=sizeof(int)*(execution_block_source_segments_storage.size()
        +execution_source_edge_offsets_storage.size()
        +execution_source_edges_storage.size()
        +execution_block_receivers_storage.size()
        +execution_graph_source_edge_offsets_storage.size()
        +execution_graph_source_edges_storage.size()
        +execution_graph_receivers_storage.size()
        +execution_mh1_spline_intervals_storage.size());
    bytes+=sizeof(Precision)*execution_mh1_spline_coordinates_storage.size();
    return bytes;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::conditioned_mlp_workspace_bytes() const
{
    return conditioned_mlp_workspace?conditioned_mlp_workspace->bytes():0;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_e3_linear_backend(
    const std::string& backend)
{
    std::string selected=backend;
#ifdef KOKKOS_ENABLE_CUDA
    if(backend=="auto"&&std::is_same_v<Precision,float>&&mh1_fast_path)
        selected="packed_gemm";
#endif
    mh1_species_embedding_={};
    mh1_species_up_={};
    node_embedding.set_backend(selected);
    for(auto& interaction:interactions)
        interaction.set_e3_linear_backend(selected);
    for(auto& readout:readouts) readout.set_e3_linear_backend(selected);
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::e3_linear_backend() const
{
    return node_embedding.backend();
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::selected_e3_linear_backend(
    std::size_t samples) const
{
    return node_embedding.selected_backend(samples);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_execution_mh1_host_node_backend(
    const std::string& backend)
{
    if(backend!="auto"&&backend!="generated"&&backend!="kokkos")
        throw std::invalid_argument(
            "Execution MH-1 host node backend must be auto, generated, or kokkos.");
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if(backend=="kokkos"
        &&device_execution_space<Kokkos::DefaultExecutionSpace>)
        throw std::invalid_argument(
            "Execution MH-1 Kokkos node fallback is currently host-only.");
#endif
    execution_mh1_host_node_backend_request=backend;
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::
selected_execution_mh1_host_node_backend() const
{
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>)
        return "inactive";
#endif
    if(execution_mh1_host_node_backend_request=="kokkos") return "kokkos";
    if(execution_mh1_host_node_backend_request=="generated")
        return jit_mh1_host_plugin_v7_ready()?"generated":"unavailable";
    return jit_mh1_host_plugin_v7_ready()?"generated":"kokkos";
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::tensor_product_backend() const
{
    return std::all_of(interactions.begin(),interactions.end(),[](const auto& interaction) {
        return interaction.convolution.uses_direct_execution_plan();
    }) ? "official_kokkos" : "generic_kokkos";
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::tensor_product_execution_backend() const
{
    if(interactions.empty()) return "none";
    if(uses_prepared_execution(streamed_edges)) return "mixed";
    const auto selected=interactions.front().convolution.execution_backend();
    return std::all_of(
        interactions.begin(),interactions.end(),[&selected](const auto& interaction) {
            return interaction.convolution.execution_backend()==selected;
        }) ? selected : "mixed";
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::tensor_product_channel_team_size() const
{
    if(interactions.empty()) return 0;
    if(uses_prepared_execution(streamed_edges)) return -1;
    const int selected=interactions.front().convolution.channel_team_size();
    return std::all_of(
        interactions.begin(),interactions.end(),[selected](const auto& interaction) {
            return interaction.convolution.channel_team_size()==selected;
        }) ? selected : -1;
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::tensor_product_harmonic_team_size() const
{
    if(interactions.empty()) return 0;
    if(uses_prepared_execution(streamed_edges)) return -1;
    const int selected=interactions.front().convolution.harmonic_team_size();
    return std::all_of(
        interactions.begin(),interactions.end(),[selected](const auto& interaction) {
            return interaction.convolution.harmonic_team_size()==selected;
        }) ? selected : -1;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::fused_gate_normalization_reverse_available() const
{
    if constexpr(std::is_same_v<Precision,float>)
        return mh1_fast_path&&std::all_of(
            interactions.begin(),interactions.end(),[](const auto& interaction) {
                return interaction.gate.supports_fused_normalized_reverse();
            });
    if constexpr(std::is_same_v<Precision,double>
        &&std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>)
        return mh1_fast_path&&std::all_of(
            interactions.begin(),interactions.end(),[](const auto& interaction) {
                return interaction.gate.supports_fused_normalized_reverse();
            });
    return false;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::uses_packed_node_linears() const
{
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>)
        return false;
#endif
    return uses_fused_gate_normalization_reverse();
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::uses_fused_gate_normalization_reverse() const
{
    return fused_gate_normalization_reverse_enabled
        &&fused_gate_normalization_reverse_available();
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_fused_gate_normalization_reverse(bool enabled)
{
    if(enabled&&!fused_gate_normalization_reverse_available())
        throw std::invalid_argument(
            "Fused gate-normalization reverse requires a compatible host Float32 or Float64 "
            "MACE-MH-1 evaluator, or a supported Float32 device evaluator.");
    fused_gate_normalization_reverse_enabled=enabled;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::direct_node_tensor_reverse_available() const
{
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Precision,float>
        &&std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>)
        return mh1_fast_path&&std::all_of(
            interactions.begin(),interactions.end(),[](const auto& interaction) {
                return interaction.convolution.supports_direct_node_reverse();
            });
#endif
    return false;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::uses_direct_node_tensor_reverse() const
{
    return direct_node_tensor_reverse_enabled
        &&direct_node_tensor_reverse_available();
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_direct_node_tensor_reverse(bool enabled)
{
    if(enabled&&!direct_node_tensor_reverse_available())
        throw std::invalid_argument(
            "Direct-node tensor reverse requires a compatible Float32 CUDA MACE-MH-1 evaluator.");
    direct_node_tensor_reverse_enabled=enabled;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::linear_workspace_bytes() const
{
    return e3_linear_workspace ? e3_linear_workspace->bytes() : 0;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::tensor_workspace_bytes() const
{
    std::size_t bytes=0;
    for(const auto& interaction:interactions)
        bytes+=interaction.convolution.workspace_bytes();
    return bytes;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::product_workspace_bytes() const
{
    std::size_t bytes=0;
    for(const auto& product:products)
        bytes+=product.workspace_bytes();
    return bytes;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::node_workspace_bytes() const
{
    std::size_t bytes=sizeof(Precision)*(
        attrs_storage.size()+features_storage.size()
        +mh1_species_embedding_.size()+mh1_species_up_.size()
        +readout_contribution_storage.size());
    for(const auto& state:states) {
#define SYMMETRIX_ADD_NODE_BYTES(name) \
        bytes+=sizeof(Precision)*state.name##_storage.size()
        SYMMETRIX_ADD_NODE_BYTES(up);
        SYMMETRIX_ADD_NODE_BYTES(residual);
        SYMMETRIX_ADD_NODE_BYTES(skip);
        SYMMETRIX_ADD_NODE_BYTES(messages);
        SYMMETRIX_ADD_NODE_BYTES(linear_1_output);
        SYMMETRIX_ADD_NODE_BYTES(pre_gate);
        SYMMETRIX_ADD_NODE_BYTES(gated);
        SYMMETRIX_ADD_NODE_BYTES(interaction_output);
        SYMMETRIX_ADD_NODE_BYTES(output);
        SYMMETRIX_ADD_NODE_BYTES(execution_input_ir_mul);
        SYMMETRIX_ADD_NODE_BYTES(execution_output_ir_mul);
        SYMMETRIX_ADD_NODE_BYTES(execution_input_adjoint_ir_mul);
        SYMMETRIX_ADD_NODE_BYTES(layer_adjoint);
        SYMMETRIX_ADD_NODE_BYTES(interaction_output_adj);
        SYMMETRIX_ADD_NODE_BYTES(skip_adj);
        SYMMETRIX_ADD_NODE_BYTES(gated_adj);
        SYMMETRIX_ADD_NODE_BYTES(pre_gate_adj);
        SYMMETRIX_ADD_NODE_BYTES(linear_adj);
        SYMMETRIX_ADD_NODE_BYTES(message_adj);
        SYMMETRIX_ADD_NODE_BYTES(up_adj);
        SYMMETRIX_ADD_NODE_BYTES(densities);
        SYMMETRIX_ADD_NODE_BYTES(density_adj);
        SYMMETRIX_ADD_NODE_BYTES(normalization_inverse);
#undef SYMMETRIX_ADD_NODE_BYTES
    }
    for(const auto& readout:readouts)
        bytes+=sizeof(Precision)*(
            readout.hidden_storage.size()+readout.activated_storage.size()
            +readout.result_storage.size()+readout.seed_storage.size()
            +readout.activated_adj_storage.size()
            +readout.hidden_adj_storage.size());
    for(const auto& runtime:execution_mh1_node_runtime)
        bytes+=runtime.bytes();
    bytes+=sizeof(Precision)*(
        execution_mh1_message_adjoint_scratch_storage.size()
        +execution_mh1_up_adjoint_scratch_storage.size()
        +execution_mh1_input_adjoint_scratch_storage.size()
        +execution_mh1_density_adjoint_scratch_storage.size());
    return bytes;
}

template<typename Precision>
std::size_t MaceBackboneKokkosT<Precision>::precision_workspace_bytes() const
{
    return edge_workspace_bytes()+linear_workspace_bytes()
        +tensor_workspace_bytes()+product_workspace_bytes();
}

template<typename Precision>
MaceBackboneKokkosT<Precision>::MaceBackboneKokkosT(
    const nlohmann::json& data, const MaceBackboneSchema schema,
    const bool require_fast_float_path)
    :node_embedding(data.at("node_embedding"))
{
    validate_mace_backbone_schema(data,schema);
    // Both schemas mount the same MH1 walk. Its direct parameter plan and L0
    // cache key own the canonical model payload regardless of the family
    // schema used to validate the surrounding evaluator.
    mh1_model_json_=data;
    sha256::Digest digest;
    digest.update(mh1_model_json_.dump());
    mh1_model_sha256_=digest.finish();
    if(data.at("interactions").size()<=3) {
        try {
            mh1_reduced_model_=reduce_mh1_model(data);
        } catch(const std::invalid_argument& error) {
            mh1_reduction_refusal_=error.what();
        }
    }
    // Stage timing is opt-in and off by default; the same first-character rule
    // the NVTX switch uses. The evaluator setter overrides this per instance.
    const char* stage_timing=std::getenv("SYMMETRIX_MH1_STAGE_TIMING");
    mh1_stage_timing_enabled_=stage_timing!=nullptr
        &&stage_timing[0]!='\0'&&stage_timing[0]!='0';
    const bool reference_retention=
        mace_backbone_materialized_retention_required(schema);
    if(reference_retention)
        for(const auto& product:data.at("products"))
            validate_mace_retained_product_connectivity(product);
    const bool reference_layouts=reference_retention
        &&!mace_backbone_materialized_retention_deferred(data,schema);
    mh1_pair_spline_nodes_=data.at("radial_embedding").value(
        "num_spline_points",256);
    selected_head=data.value("selected_head",std::string());available_heads=data.value("available_heads",std::vector<std::string>());
    atomic_numbers_host=data.at("atomic_numbers").get<std::vector<int>>();
    mh1_selected_model_indices_host_=data.at("model_indices").get<std::vector<int>>();
    mh1_model_atomic_numbers_host_=data.at("model_atomic_numbers").get<std::vector<int>>();
    atomic_numbers=toKokkosView("atomic numbers",atomic_numbers_host);model_indices=toKokkosView("model indices",mh1_selected_model_indices_host_);model_atomic_numbers=toKokkosView("model atomic numbers",mh1_model_atomic_numbers_host_);model_num_elements=model_atomic_numbers.size();r_cut=data.at("r_cut").get<double>();l_max=data.at("l_max").get<int>();num_lm=(l_max+1)*(l_max+1);
    const auto& radial_data=data.at("radial_embedding");apply_cutoff=radial_data.at("apply_cutoff").get<bool>();bessel_weights=toKokkosView("bessel weights",tensor_values<Precision>(radial_data.at("basis").at("weights")));num_bessel=bessel_weights.size();radial_prefactor=radial_data.at("basis").at("prefactor").get<double>();cutoff_power=radial_data.at("cutoff").at("p").get<int>();const auto& transform=radial_data.at("distance_transform");has_agnesi=transform.at("type").get<std::string>()=="agnesi";if(has_agnesi){agnesi_a=transform.at("a").get<double>();agnesi_q=transform.at("q").get<double>();agnesi_p=transform.at("p").get<double>();covalent_radii=toKokkosView("covalent radii",transform.at("covalent_radii").get<std::vector<Precision>>());}
    scale=tensor_values<double>(data.at("scale_shift").at("scale")).at(0);shift=tensor_values<double>(data.at("scale_shift").at("shift")).at(0);const auto all_e0=tensor_values<double>(data.at("atomic_energies"));std::vector<double> e0(atomic_numbers_host.size());auto indices=data.at("model_indices").get<std::vector<int>>();for(int i=0;i<e0.size();++i)e0[i]=all_e0.at(indices[i]);atomic_energies=toKokkosView("atomic energies",e0);
    for(const auto& value:data.at("interactions"))interactions.emplace_back(value);for(const auto& value:data.at("products"))products.emplace_back(value);for(const auto& value:data.at("readouts"))readouts.emplace_back(value);
    if constexpr(std::is_same_v<Precision,float>
        &&std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>) {
        constexpr int vector_width=3;
        if(interactions.size()==2&&products.size()==2&&readouts.size()==2
            &&!readouts[0].nonlinear
            &&products[0].mutable_output_linear()
                .supports_identity_replacement(vector_width)
            &&!interactions[0].skip.has_instruction_width(vector_width)
            &&!interactions[1].skip.has_instruction_width(vector_width)
            &&!readouts[0].linear.has_instruction_width(vector_width)
            &&interactions[1].linear_up.try_compose_input_block(
                products[0].output_linear(),vector_width))
            products[0].mutable_output_linear().replace_block_with_identity(
                vector_width);

    }
    node_embedding.set_profile_name("node_embedding");
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        auto& interaction=interactions[layer];
        const auto prefix="layer_"+std::to_string(layer)+"/";
        interaction.source_embedding.set_profile_name(prefix+"source_embedding");
        interaction.target_embedding.set_profile_name(prefix+"target_embedding");
        interaction.linear_up.set_profile_name(prefix+"linear_up");
        interaction.skip.set_profile_name(prefix+"skip");
        interaction.linear_res.set_profile_name(prefix+"linear_res");
        interaction.linear_1.set_profile_name(prefix+"linear_1");
        interaction.linear_2.set_profile_name(prefix+"linear_2");
        products[layer].set_profile_name(prefix+"product_output");
        readouts[layer].linear.set_profile_name(prefix+"readout_linear");
        readouts[layer].linear_1.set_profile_name(prefix+"readout_linear_1");
        readouts[layer].linear_2.set_profile_name(prefix+"readout_linear_2");
    }
    e3_linear_workspace=
        std::make_shared<typename E3LinearKokkosT<Precision>::Workspace>();
    conditioned_mlp_workspace=
        std::make_shared<typename AffineMLPKokkosT<Precision>::Workspace>();
    node_embedding.set_workspace(e3_linear_workspace);
    for(auto& interaction:interactions) {
        interaction.set_e3_linear_workspace(e3_linear_workspace);
        interaction.set_conditioned_mlp_workspace(conditioned_mlp_workspace);
    }
    for(auto& product:products)
        product.set_e3_linear_workspace(e3_linear_workspace);
    for(auto& readout:readouts)
        readout.set_e3_linear_workspace(e3_linear_workspace);
    if(interactions.size()!=products.size()||interactions.size()!=readouts.size())
        throw std::invalid_argument("MACE_Nonlinear Kokkos layer counts are inconsistent.");
    // The stage description is the validated model's topology as data: its
    // layer count names every profiling region the orchestration below enters,
    // so the evaluator carries no compiled-in two-layer table.
    stage_description=symmetrix::mace_nonlinear::StageDescription::canonical(
        interactions.size());
    mh1_family=analyze_mh1_family_architecture(data,schema);
    // Retained reference consumers may admit topologies outside the generated
    // node support matrix. The schema defers canonical higher-angular bases
    // to composition admission; malformed layouts still reach validation.
    if(mh1_family.compatible||reference_layouts) {
        layer_retained_feature_layouts.reserve(mh1_family.layer_count());
        for(std::size_t layer=0;layer<mh1_family.layer_count();++layer)
            layer_retained_feature_layouts.push_back(
                make_layer_retained_feature_layout(layer));
    }
    // The Python routing layer validates the contract against the complete
    // model before setting this identity. Do not trust embedded hashes here:
    // same-sized tensor-product programs can have different semantics.
    mh1_compiled_products=std::all_of(
        products.begin(),products.end(),[](const auto& product) {
            return product.uses_compiled_plan();
        });
    mh1_external_uvu_tensors=std::all_of(
        interactions.begin(),interactions.end(),[](const auto& interaction) {
            return interaction.convolution.uses_direct_execution_plan();
        });
    const bool primitive_candidate=mh1_family.compatible
        &&mh1_compiled_products&&mh1_external_uvu_tensors;
    mh1_pair_conditioning=primitive_candidate;
    if(primitive_candidate)
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer)
            mh1_pair_conditioning=interactions[layer].prepare_pair_conditioning(
                data.at("interactions").at(layer),num_bessel,model_num_elements,indices)
                &&mh1_pair_conditioning;
    mh1_fast_path=primitive_candidate&&mh1_pair_conditioning;
    if(!mh1_fast_path) {
        if(!mh1_family.compatible)
            mh1_fast_path_rejection=mh1_family.rejection_reason;
        else if(!mh1_compiled_products)
            mh1_fast_path_rejection="Compiled correlation-three product plan is unavailable.";
        else if(!mh1_external_uvu_tensors)
            mh1_fast_path_rejection="External weighted uvu tensor plan is unavailable.";
        else
            mh1_fast_path_rejection="Conditioned edge MLP plan is unavailable.";
    }
    if constexpr(std::is_same_v<Precision,float>)
        if(!mh1_fast_path&&require_fast_float_path)
            throw std::invalid_argument(
                "Float32 MACE_Nonlinear requires a compatible MACE-MH-1 family fast path.");
    if(mh1_fast_path&&!mh1_family.layers.empty()
        &&mh1_family.layers.back().final_output_policy
            ==MaceMH1FinalOutputPolicy::keep_last
        &&mh1_family.layers.back().product_output_blocks.size()==2
        &&mh1_family.layers.back().product_output_blocks[0].multiplicity
            ==mh1_family.node_channels
        &&mh1_family.layers.back().product_output_blocks[0].l==0
        &&mh1_family.layers.back().product_output_blocks[0].parity==1
        &&mh1_family.layers.back().product_output_blocks[1].multiplicity
            ==mh1_family.node_channels
        &&mh1_family.layers.back().product_output_blocks[1].l==1
        &&mh1_family.layers.back().product_output_blocks[1].parity==-1
        &&products.back().uses_compiled_plan()
        &&readouts.back().supports_portable_scalar_schedule()) {
        mh1_portable_final_layer_ready_=true;
        mh1_portable_final_layer_enabled_=true;
        mh1_portable_final_layer_kind_="block_scalar_vector_readout_v1";
    }
    set_radial_table_cache_limits();
    mh1_pair_spline_lazy_=mh1_fast_path;
    mh1_pair_spline_ready_=mh1_fast_path;
    // The full model-domain conditioning data stays owned by
    // `mh1_model_json_`; the pair-spline preparation reads it directly, so the
    // former `interactions`/radial copies are not retained.
    // The walk's energy tail and packet tables are model data in BOTH
    // precisions: the raw per-element atomic-energy table and the radial
    // basis the model declares.
    mh1_walk_atomic_energies_=
        tensor_values<double>(data.at("atomic_energies"));
    if(data.contains("radial_embedding")) {
        const auto& embedding=data.at("radial_embedding");
        if(embedding.contains("basis")
            &&embedding.at("basis").contains("weights"))
            mh1_walk_radial_basis_=tensor_values<double>(
                embedding.at("basis").at("weights"));
    }
    if(mh1_pair_spline_ready_)
        mh1_edge_executor_="pair_spline_v1";
    set_e3_linear_backend("auto");
    states.resize(interactions.size());has_zbl=data.at("has_zbl").get<bool>();if(has_zbl){const auto& value=data.at("zbl");zbl=ZBLKokkos(value.at("a_exp").get<double>(),value.at("a_prefactor").get<double>(),tensor_values<double>(value.at("c")),tensor_values<double>(value.at("covalent_radii")),static_cast<int>(tensor_values<double>(value.at("p")).at(0)));}
    if(supports_streamed_edges())streamed_edges=ExecutionMode::direct;
    spherical_harmonics_state=std::make_unique<SphericalHarmonicsState>(l_max);
    execution_sphericart_initializations=1;
}

namespace {
std::uint64_t mh1_json_tree_bytes(const nlohmann::json& value)
{
    std::uint64_t total=sizeof(nlohmann::json);
    if(value.is_string())
        return total+value.get_ref<const std::string&>().size()+1;
    if(value.is_array()||value.is_object()) {
        total+=static_cast<std::uint64_t>(value.size())*sizeof(void*);
        for(const auto& child:value)
            total+=mh1_json_tree_bytes(child);
    }
    return total;
}
std::uint64_t mh1_json_nodes(const nlohmann::json& value)
{
    std::uint64_t total=1;
    if(value.is_array()||value.is_object())
        for(const auto& child:value)
            total+=mh1_json_nodes(child);
    return total;
}
} // namespace

template<typename Precision>
std::vector<std::pair<std::string,std::uint64_t>>
MaceBackboneKokkosT<Precision>::mh1_load_byte_diagnostics()
{
    std::vector<std::pair<std::string,std::uint64_t>> result;
    std::uint64_t params=0, arenas=0;
    for(std::size_t layer=0;layer<execution_mh1_node_runtime.size();++layer) {
        const auto& runtime=execution_mh1_node_runtime[layer];
        const std::uint64_t layer_params=sizeof(Precision)*(
            static_cast<std::uint64_t>(runtime.linear_parameters.size())
            +runtime.vendor_dense_parameters.size()
            +runtime.product_parameters.size()
            +runtime.readout_parameters.size());
        params+=layer_params;
        arenas+=runtime.arena_bytes();
        result.emplace_back("runtime_params_l"+std::to_string(layer),layer_params);
    }
    result.emplace_back("runtime_params",params);
    result.emplace_back("runtime_arenas",arenas);
    const std::string dumped=mh1_model_json_.dump();
    result.emplace_back("model_json_dump",dumped.size());
    result.emplace_back("model_json_tree_estimate",mh1_json_tree_bytes(mh1_model_json_));
    result.emplace_back("model_json_nodes",mh1_json_nodes(mh1_model_json_));
    result.emplace_back("l0_cache_bytes",mh1_l0_table_cache().diagnostics().bytes);
    result.emplace_back("stage_modules",mh1_pipeline_module_count());
    return result;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::release_staged_model_json()
{
    if(mh1_model_filename_.empty()||mh1_model_json_.is_null())
        return;
    mh1_model_json_=nlohmann::json{};
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::set_mh1_model_source_file(
    std::string filename)
{
    if(!filename.empty())
        mh1_model_filename_=std::move(filename);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::release_mh1_pipeline_walk_buffers(
    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>& workspace)
{
    if constexpr (!std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>)
        return;
    // The retained pre-gate adjoint is the factored reverse's projection input
    // and is recomputed by the next reverse. It is not in `state_view()`'s read
    // set. Returning its storage here is the production walk boundary; the
    // qualification cursor keeps it for observation because it does not call
    // this.
    for(auto& scratch:workspace.layer_scratch)
        scratch.pre_gate_adjoint.release();
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_execution_mh1_node_runtime_parameters()
{
    if(!execution_mh1_node_runtime.empty()) return;
    if(interactions.empty()||interactions.size()!=products.size()
        ||interactions.size()!=readouts.size())
        throw std::logic_error(
            "Execution MH-1 node runtime requires one product and one readout "
            "per interaction.");
    execution_mh1_node_runtime.resize(interactions.size());
    auto append_linear=[](std::vector<Precision>& destination,
                          const E3LinearKokkosT<Precision>& linear) {
        auto values=linear.runtime_parameters_ir_mul();
        destination.insert(destination.end(),values.begin(),values.end());
    };
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        const auto& interaction=interactions.at(layer);
        const auto& product=products.at(layer);
        const auto& readout=readouts.at(layer);
        std::vector<Precision> linear_parameters;
        if(layer==0) append_linear(linear_parameters,node_embedding);
        append_linear(linear_parameters,interaction.linear_up);
        append_linear(linear_parameters,interaction.linear_res);
        append_linear(linear_parameters,interaction.skip);
        append_linear(linear_parameters,interaction.linear_1);
        append_linear(linear_parameters,interaction.linear_2);
        append_linear(linear_parameters,product.output_linear());
        linear_parameters.push_back(interaction.alpha);
        linear_parameters.push_back(interaction.beta);

        const auto coefficients=Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(),product.runtime_compiled_coefficients());
        std::vector<Precision> product_parameters(
            coefficients.data(),coefficients.data()+coefficients.size());

        std::vector<Precision> readout_parameters;
        if(readout.bias) {
            // The bias variant's stack is linear_1, the square middle linear,
            // and linear_2, in the order the node contract's readout pack
            // declares; the generated node program reads them at those
            // offsets.
            append_linear(readout_parameters,readout.linear_1);
            append_linear(readout_parameters,readout.linear_mid);
            append_linear(readout_parameters,readout.linear_2);
        } else if(readout.nonlinear) {
            append_linear(readout_parameters,readout.linear_1);
            append_linear(readout_parameters,readout.linear_2);
        } else append_linear(readout_parameters,readout.linear);

        auto& runtime=execution_mh1_node_runtime.at(layer);
        runtime.linear_parameters=toKokkosView(
            layer==0?"Execution MH-1 node linear parameters 0"
                :"Execution MH-1 node linear parameters 1",
            linear_parameters);
        const auto message_dense=interaction.linear_1.runtime_effective_weights();
        const auto interaction_dense=
            interaction.linear_2.runtime_effective_weights();
        std::vector<Precision> vendor_dense_parameters;
        if(message_dense.size()==interaction.linear_1.runtime_weights().size()
            &&interaction_dense.size()
                ==interaction.linear_2.runtime_weights().size()) {
            vendor_dense_parameters.reserve(
                message_dense.size()+interaction_dense.size());
            vendor_dense_parameters.insert(
                vendor_dense_parameters.end(),
                message_dense.begin(),message_dense.end());
            vendor_dense_parameters.insert(vendor_dense_parameters.end(),
                interaction_dense.begin(),interaction_dense.end());
        }
        runtime.vendor_dense_parameters=toKokkosView(
            layer==0?"Execution MH-1 vendor dense parameters 0"
                :"Execution MH-1 vendor dense parameters 1",
            vendor_dense_parameters);
        runtime.product_parameters=toKokkosView(
            layer==0?"Execution MH-1 node product parameters 0"
                :"Execution MH-1 node product parameters 1",
            product_parameters);
        runtime.readout_parameters=toKokkosView(
            layer==0?"Execution MH-1 node readout parameters 0"
                :"Execution MH-1 node readout parameters 1",
            readout_parameters);
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reserve_execution_mh1_node_arena(int num_nodes)
{
    if(num_nodes<0)
        throw std::invalid_argument("Execution MH-1 node count must not be negative.");
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr(std::is_same_v<Kokkos::DefaultExecutionSpace,Kokkos::Cuda>) {
        if(execution_mh1_node_arena_policy_=="capacity-v1"
            &&execution_mh1_node_arena_tile_rows_override_==0) {
            const int selected=
                select_execution_mh1_capacity_node_arena_tile_rows(num_nodes);
            if(selected!=execution_mh1_node_arena_tile_rows_selected_) {
                factorized_execution_space.fence(
                    "Resize Execution MH-1 capacity node arena");
                execution_mh1_node_arena_tile_rows_selected_=selected;
                apply_execution_mh1_node_arena_tile_rows();
            }
        }
    }
#endif
    for(int layer=0;layer<static_cast<int>(execution_mh1_node_runtime.size());
        ++layer) {
        auto& runtime=execution_mh1_node_runtime.at(layer);
        if(runtime.arena_dimension<=0)
            throw std::logic_error(
                "Execution MH-1 node arena layout has not been admitted.");
        const int rows=std::min(num_nodes,runtime.tile_rows);
        const auto& interaction=interactions.at(layer);
        const int residual=interaction.linear_res.output_dimension();
        const int gated=interaction.gate.output_size;
        const int interaction_output=interaction.linear_2.output_dimension();
        const int contraction_output=
            products.at(layer).output_linear().input_dimension();
        auto reserve=[&](auto& view,const int columns) {
            if(view.extent(0)<static_cast<std::size_t>(rows)
                ||view.extent(1)!=static_cast<std::size_t>(columns))
                Kokkos::realloc(Kokkos::WithoutInitializing,view,rows,columns);
        };
        reserve(runtime.arena,runtime.arena_dimension);
        reserve(runtime.residual,residual);
        reserve(runtime.linear_1_output,residual);
        reserve(runtime.pre_gate,residual);
        reserve(runtime.gated,gated);
        reserve(runtime.interaction_output,interaction_output);
        reserve(runtime.interaction_adjoint,interaction_output);
        reserve(runtime.contraction_output,contraction_output);
        reserve(runtime.contraction_adjoint,contraction_output);
        reserve(runtime.gated_adjoint,gated);
        reserve(runtime.pre_gate_adjoint,residual);
        reserve(runtime.linear_1_adjoint,residual);
    }
}

// --- Family adapter interface ----------------------------------------------
// Each member delegates to the MH-1 entry point that already owns the
// behaviour, so the neutral lifecycle adds no second execution path.  The
// program is compiled from the model state this evaluator has already parsed
// and every registry predicate reads this evaluator's own readiness flags, so
// a binding report states what this instance can actually run.

template<typename Precision>
std::uint64_t MaceBackboneKokkosT<Precision>::prepare_graph(
    const int num_nodes,const std::span<const int> node_types,
    const std::span<const int> num_neigh,
    const std::span<const int> neigh_indices,
    const std::span<const int> neigh_types)
{
    return prepare_factorized_graph(
        num_nodes,node_types,num_neigh,neigh_indices,neigh_types);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_geometry(
    const std::uint64_t graph_generation,
    const std::span<const double> reference_positions,
    const std::span<const double> reference_xyz,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,const std::span<const int> pbc)
{
    prepare_factorized_geometry(graph_generation,reference_positions,
        reference_xyz,cell,inverse_cell,pbc);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_prepared(
    const std::uint64_t graph_generation,const std::span<const double> xyz,
    const std::span<const double> distances)
{
    compute_prepared_factorized(graph_generation,xyz,distances);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reduce_forces(
    const std::uint64_t graph_generation)
{
    reduce_prepared_node_forces(graph_generation);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reduce_stress(
    const double volume,const std::uint64_t graph_generation)
{
    reduce_prepared_stress(volume,graph_generation);
}

template<typename Precision>
std::uint64_t MaceBackboneKokkosT<Precision>::graph_generation() const
{
    return factorized_prepared_graph_generation;
}

template<typename Precision>
std::uint64_t MaceBackboneKokkosT<Precision>::geometry_generation() const
{
    return factorized_prepared_geometry_graph_generation;
}

template<typename Precision>
symmetrix::execution::FamilyCapabilities
MaceBackboneKokkosT<Precision>::family_capabilities() const
{
    using symmetrix::execution::FamilyCapabilities;
    const bool host_build=
        symmetrix::execution::host_execution_space<Kokkos::DefaultExecutionSpace>;
    FamilyCapabilities capabilities;
    capabilities.target=host_build
        ?"host"
        :std::string(
            DeviceBackendTraits<Kokkos::DefaultExecutionSpace>::backend_name);
    capabilities.precision=
        std::is_same_v<Precision,float> ? "float32" : "float64";
    // The reference tier now reports only that this is a host build able to
    // run the prepared route without a generated artifact; mace-torch is the
    // reference implementation. The portable tier is the prepared Kokkos path,
    // which the MH-1 pair-spline contract admits without a generated artifact;
    // the generated tier is the JIT/RTC artifact of one of the MH-1 ABIs.
    capabilities.reference_ready=host_build&&supports_factorized();
    capabilities.portable_ready=
        supports_factorized()||mh1_pair_spline_ready();
    capabilities.generated_ready=jit_mh1_host_plugin_v7_ready()
        ||jit_mh1_cuda_plugin_v5_ready();
    // The prepared path owns a real stress reduction, and the field coupling
    // is a model property rather than a backend one.
    capabilities.stress=true;
    capabilities.field=has_field_coupling;
    capabilities.parameter_gradients=false;
    // A host artifact is always loadable; a device artifact needs a device
    // execution space the loader can target.
    capabilities.loads_host_artifact=true;
    capabilities.loads_device_artifact=device_cuda_available();
    return capabilities;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::mh1_layer_tensor_product_ready(
    const std::size_t index) const
{
    mh1_family.layer(index);
    return interactions.at(index).convolution.uses_direct_execution_plan();
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::mh1_layer_compiled_product_ready(
    const std::size_t index) const
{
    mh1_family.layer(index);
    return products.at(index).uses_compiled_plan();
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::mh1_layer_pair_conditioning_ready(
    const std::size_t index) const
{
    mh1_family.layer(index);
    const auto& interaction=interactions.at(index);
    return interaction.convolution_source_contributions.extent(0)>0
        &&interaction.convolution_target_contributions.extent(0)>0
        &&interaction.density_source_contributions.extent(0)>0
        &&interaction.density_target_contributions.extent(0)>0;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::mh1_layer_portable_ready(
    const std::size_t index) const
{
    mh1_family.layer(index);
    return mh1_family.compatible&&mh1_layer_tensor_product_ready(index)
        &&mh1_layer_compiled_product_ready(index)
        &&mh1_layer_pair_conditioning_ready(index);
}

template<typename Precision>
std::string MaceBackboneKokkosT<Precision>::mh1_layer_capability_reason(
    const std::size_t index) const
{
    const auto& layer=mh1_family.layer(index);
    if(!mh1_family.compatible) {
        const std::string prefix=
            "MH-1 layer "+std::to_string(layer.interaction_index)+" ";
        if(mh1_family.rejection_reason.starts_with(prefix))
            return mh1_family.rejection_reason;
        return "MH-1 architecture is not admitted: "+mh1_family.rejection_reason;
    }
    if(!mh1_layer_tensor_product_ready(index))
        return "External weighted uvu tensor plan is unavailable.";
    if(!mh1_layer_compiled_product_ready(index))
        return "Compiled correlation-three product plan is unavailable.";
    if(!mh1_layer_pair_conditioning_ready(index))
        return "Conditioned edge MLP plan is unavailable.";
    return "portable MH-1 layer admitted";
}

template<typename Precision>
symmetrix::execution::Program
MaceBackboneKokkosT<Precision>::compile_program() const
{
    using symmetrix::execution::BufferContract;
    using symmetrix::execution::LayoutContract;
    using symmetrix::execution::OperatorKind;
    using symmetrix::execution::OperatorNode;
    using symmetrix::execution::Program;
    const int l_max=mh1_l_max();
    const int node_channels=mh1_node_channels();
    // The one irreps string this family declares: one copy of every l up to the
    // model maximum, in the parity spelling the shared tensor kernels address.
    std::string harmonics_irreps;
    for(int l=0;l<=l_max;++l) {
        if(!harmonics_irreps.empty())
            harmonics_irreps+="+";
        harmonics_irreps+="1x"+std::to_string(l)+(l%2==0?"e":"o");
    }
    const std::size_t harmonics_width=
        static_cast<std::size_t>((l_max+1)*(l_max+1));
    Program program;
    program.family="mace-nonlinear";
    program.precision=
        std::is_same_v<Precision,float> ? "float32" : "float64";
    program.version=1;
    // Every buffer below has a runtime row count, so the leading extent stays
    // the interface's "no static extent" zero and the column carries the
    // static contract width where this family has one.
    const auto declare=[&program](const OperatorKind kind,const std::string& id,
        const std::string& capability_key) {
        OperatorNode node;
        node.kind=kind;
        node.id=id;
        node.capability_key=capability_key;
        program.operators.push_back(std::move(node));
        return &program.operators.back();
    };
    {
        OperatorNode node;
        node.kind=OperatorKind::geometry;
        node.id="mh1.geometry";
        node.capability_key="geometry";
        BufferContract edge_geometry;
        edge_geometry.name="edge_geometry";
        edge_geometry.dtype="float64";
        edge_geometry.shape={0};
        edge_geometry.layout=LayoutContract{"edge_major","",1};
        node.outputs.push_back(std::move(edge_geometry));
        node.parameters.emplace_back("r_cut",r_cut);
        program.operators.push_back(std::move(node));
    }
    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        const auto& layer_descriptor=
            mh1_layer_descriptor(static_cast<std::size_t>(layer));
        const int edge_channels=layer_descriptor.uvu_channels;
        const std::string prefix="mh1.interaction"+std::to_string(layer);
        auto* radial=declare(OperatorKind::radial,prefix+".r0","r0");
        radial->parameters.emplace_back("layer",layer);
        radial->parameters.emplace_back("radial_size",mh1_radial_size());
        auto* harmonics=declare(OperatorKind::spherical_harmonic,
            prefix+".harmonics","harmonics");
        BufferContract edge_harmonics;
        edge_harmonics.name="edge_harmonics";
        edge_harmonics.dtype="float64";
        edge_harmonics.shape={0,harmonics_width};
        edge_harmonics.layout=
            LayoutContract{"edge_major",harmonics_irreps,1};
        harmonics->outputs.push_back(std::move(edge_harmonics));
        harmonics->parameters.emplace_back("l_max",l_max);
        auto* product=
            declare(OperatorKind::tensor_product,prefix+".m0","m0");
        product->parameters.emplace_back("layer",layer);
        product->parameters.emplace_back("node_channels",node_channels);
        product->parameters.emplace_back("edge_channels",edge_channels);
        const auto& layer_interaction=
            interactions.at(static_cast<std::size_t>(layer));
        const auto& convolution=layer_interaction.convolution;
        product->parameters.emplace_back(
            "input_1_dimension",convolution.input_1_dimension());
        product->parameters.emplace_back(
            "input_2_dimension",convolution.input_2_dimension());
        product->parameters.emplace_back(
            "output_dimension",convolution.output_dimension());
        product->parameters.emplace_back("weight_size",convolution.weight_size());
        product->parameters.emplace_back(
            "edge_block_count",layer_descriptor.edge_blocks.size());
        for(std::size_t block=0;block<layer_descriptor.edge_blocks.size();++block) {
            const auto& value=layer_descriptor.edge_blocks[block];
            const std::string block_prefix=
                "edge_block_"+std::to_string(block)+"_";
            product->parameters.emplace_back(
                block_prefix+"multiplicity",value.multiplicity);
            product->parameters.emplace_back(block_prefix+"l",value.l);
            product->parameters.emplace_back(block_prefix+"parity",value.parity);
        }
        auto* node_program=declare(OperatorKind::node_program,
            prefix+".node_program","node_program");
        node_program->parameters.emplace_back("node_channels",node_channels);
        node_program->parameters.emplace_back("edge_channels",edge_channels);
        // The per-layer node-program dimensions are the model's own declared
        // extents.  They are read from the parsed interaction, product, and
        // readout tables rather than from the contract-derived node runtime
        // layout, so a program compiles before the execution contract is bound
        // and its identity does not move when the contract is.
        const auto& layer_product=products.at(static_cast<std::size_t>(layer));
        node_program->parameters.emplace_back(
            "product_output_block_count",
            layer_descriptor.product_output_blocks.size());
        for(std::size_t block=0;
            block<layer_descriptor.product_output_blocks.size();++block) {
            const auto& value=layer_descriptor.product_output_blocks[block];
            const std::string block_prefix=
                "product_output_block_"+std::to_string(block)+"_";
            node_program->parameters.emplace_back(
                block_prefix+"multiplicity",value.multiplicity);
            node_program->parameters.emplace_back(block_prefix+"l",value.l);
            node_program->parameters.emplace_back(
                block_prefix+"parity",value.parity);
        }
        node_program->parameters.emplace_back(
            "element_count",node_embedding.input_dimension());
        node_program->parameters.emplace_back(
            "input_dimension",layer_interaction.linear_up.input_dimension());
        node_program->parameters.emplace_back(
            "up_dimension",layer_interaction.linear_up.output_dimension());
        node_program->parameters.emplace_back(
            "residual_dimension",layer_interaction.linear_res.output_dimension());
        node_program->parameters.emplace_back(
            "skip_dimension",layer_interaction.skip.output_dimension());
        node_program->parameters.emplace_back(
            "message_dimension",layer_interaction.linear_1.input_dimension());
        node_program->parameters.emplace_back("interaction_output_dimension",
            layer_interaction.linear_2.output_dimension());
        node_program->parameters.emplace_back(
            "output_dimension",layer_product.output_dimension());
        node_program->parameters.emplace_back(
            "product_term_count",layer_product.compiled_term_count());
    }
    {
        OperatorNode node;
        node.kind=OperatorKind::readout;
        node.id="mh1.readout";
        node.capability_key="readout";
        program.operators.push_back(std::move(node));
    }
    {
        // The pair term is admitted unconditionally: the MH-1 contract always
        // carries it, so it is part of every compiled program.
        OperatorNode node;
        node.kind=OperatorKind::pair_energy;
        node.id="mh1.pair_energy";
        node.capability_key="pair_energy";
        node.parameters.emplace_back("r_cut",r_cut);
        program.operators.push_back(std::move(node));
    }
    program.fingerprint=symmetrix::execution::program_fingerprint(program);
    return program;
}

template<typename Precision>
symmetrix::execution::ImplementationRegistry
MaceBackboneKokkosT<Precision>::family_implementation_registry() const
{
    using symmetrix::execution::ImplementationDescriptor;
    using symmetrix::execution::ImplementationRegistry;
    using symmetrix::execution::ImplementationTier;
    using symmetrix::execution::LayoutCompatibility;
    using symmetrix::execution::OperatorKind;
    using symmetrix::execution::PrecisionPolicy;
    // The portable tier is the generic Kokkos implementation the prepared path
    // runs without an artifact and the generated tier is the JIT/RTC artifact
    // one of the MH-1 ABIs compiles.  Every predicate reads this evaluator's
    // own readiness flags, so the report states what this instance can run.
    const std::string target=family_capabilities().target;
    const std::string precision_name=
        std::is_same_v<Precision,float> ? "float32" : "float64";
    const PrecisionPolicy policy{precision_name,"float64"};
    const bool portable_ready=
        supports_factorized()||mh1_pair_spline_ready();
    const bool generated_ready=family_artifact_ready();
    ImplementationRegistry registry;
    const auto declare=[this,&registry,target,policy](const std::string& id,
        const OperatorKind kind,const std::string& capability_key,
        const ImplementationTier tier,std::function<bool()> qualified) {
        ImplementationDescriptor descriptor;
        descriptor.id=id;
        descriptor.kind=kind;
        descriptor.capability_key=capability_key;
        descriptor.tier=tier;
        descriptor.target=target;
        descriptor.precision=policy;
        descriptor.layout=LayoutCompatibility{"node_major","node_major"};
        descriptor.capabilities.target=target;
        descriptor.capabilities.precision=policy.compute;
        descriptor.identity_fingerprint=execution_mh1_generation_fingerprint();
        descriptor.qualified=
            [available=std::move(qualified)](const auto&) {return available();};
        registry.declare(std::move(descriptor));
    };
    declare("generic_kokkos_geometry",OperatorKind::geometry,"geometry",
        ImplementationTier::portable,[] {return true;});
    declare("generic_kokkos_r0",OperatorKind::radial,"r0",
        ImplementationTier::portable,
        [portable_ready] {return portable_ready;});
    declare("generated_r0",OperatorKind::radial,"r0",
        ImplementationTier::generated,
        [generated_ready] {return generated_ready;});
    declare("generic_kokkos_harmonics",OperatorKind::spherical_harmonic,
        "harmonics",ImplementationTier::portable,[] {return true;});
    declare("generic_kokkos_m0",OperatorKind::tensor_product,"m0",
        ImplementationTier::portable,
        [portable_ready] {return portable_ready;});
    declare("generated_m0",OperatorKind::tensor_product,"m0",
        ImplementationTier::generated,
        [generated_ready] {return generated_ready;});
    declare("generic_kokkos_node_program",OperatorKind::node_program,"node_program",
        ImplementationTier::portable,[this] {
            return supports_factorized();
        });
    declare("generated_node_program",OperatorKind::node_program,"node_program",
        ImplementationTier::generated,
        [generated_ready] {return generated_ready;});
    declare("generic_kokkos_readout",OperatorKind::readout,"readout",
        ImplementationTier::portable,[] {return true;});
    declare("generic_kokkos_pair_energy",OperatorKind::pair_energy,
        "pair_energy",ImplementationTier::portable,[] {return true;});
    return registry;
}

template<typename Precision>
bool MaceBackboneKokkosT<Precision>::family_artifact_ready() const
{
    return jit_mh1_host_plugin_v7_ready()||jit_mh1_cuda_plugin_v5_ready();
}

template<typename Precision>
symmetrix::execution::ArtifactReadiness
MaceBackboneKokkosT<Precision>::family_artifact_readiness() const
{
    using symmetrix::execution::ArtifactReadiness;
    const bool host_ready=jit_mh1_host_plugin_v7_ready();
    const bool device_ready=jit_mh1_cuda_plugin_v5_ready();
    ArtifactReadiness readiness;
    readiness.ready=host_ready||device_ready;
    readiness.target=family_capabilities().target;
    readiness.artifact_id=host_ready
        ?jit_mh1_host_plugin_artifact_id()
        :jit_mh1_cuda_plugin_artifact_id();
    readiness.generation_fingerprint=execution_mh1_generation_fingerprint();
    readiness.semantic_fingerprint=execution_mh1_semantic_fingerprint();
    readiness.structure_fingerprint=execution_mh1_structure_fingerprint();
    readiness.reason=readiness.ready
        ?"generated MH-1 artifact admitted"
        :"no generated MH-1 artifact is admitted";
    return readiness;
}

template<typename Precision>
symmetrix::execution::ArtifactReadiness
MaceBackboneKokkosT<Precision>::load_family_artifact(
    const symmetrix::execution::ArtifactRequest& request)
{
    // An empty path is the interface's readiness query and must not reach a
    // loader: no MH-1 loader admits an empty manifest path.
    const std::string target=request.target.empty()
        ?family_capabilities().target:request.target;
    if(target=="host") {
        if(!request.path.empty())
            load_jit_mh1_host_plugin_v7(request.path);
    } else if(!request.path.empty()) {
        throw std::invalid_argument(
            "Generation-19 device family artifacts require an explicit "
            "launch plan and must use the v5 module loader.");
    }
    auto readiness=family_artifact_readiness();
    readiness.target=target;
    if(target!="host") {
        // A device target reports the device artifact rather than a host one
        // that happens to be ready alongside it.
        readiness.ready=target==family_capabilities().target
            &&jit_mh1_cuda_plugin_v5_ready();
        readiness.artifact_id=readiness.ready
            ?jit_mh1_cuda_plugin_artifact_id():std::string();
        readiness.reason=readiness.ready
            ?"generated MH-1 device artifact admitted"
            :"no generated MH-1 device artifact is admitted";
    }
    return readiness;
}

template<typename Precision>
symmetrix::execution::FamilyDiagnostics
MaceBackboneKokkosT<Precision>::family_diagnostics() const
{
    using symmetrix::execution::FamilyDiagnostics;
    FamilyDiagnostics diagnostics;
    // The prepared path counts the evaluations it could not route through a
    // generated artifact; the backend name is the human-readable state.
    diagnostics.fallback_count=factorized_fallback_evaluation_count();
    diagnostics.diagnostic=execution_mh1_execution_backend();
    return diagnostics;
}

template<typename Precision>
symmetrix::execution::ImplementationBindingReport
MaceBackboneKokkosT<Precision>::family_binding_report() const
{
    const auto capabilities=family_capabilities();
    return symmetrix::execution::plan_program(compile_program(),
        family_implementation_registry(),capabilities.target,
        capabilities.precision,family_artifact_ready(),
        family_artifact_readiness().artifact_id);
}

#elif SYMMETRIX_MACE_NONLINEAR_KOKKOS_PART == 3

template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_Y(
    Kokkos::View<const double*> xyz,Kokkos::View<const double*> distances,
    const bool evaluator_stream,const bool retain_unit_directions)
{
    if(xyz.extent(0)%3!=0)
        throw std::invalid_argument(
            "Spherical-harmonic coordinates must have a multiple-of-three extent.");
    if(xyz.extent(0)/3>static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error(
            "Spherical-harmonic edge count exceeds the 32-bit graph ABI.");
    const int edges=static_cast<int>(xyz.extent(0)/3);
    if(retain_unit_directions
        &&distances.extent(0)!=static_cast<std::size_t>(edges))
        throw std::invalid_argument(
            "Unit-direction preparation requires one distance per edge.");
    const std::size_t harmonic_values=static_cast<std::size_t>(edges)*num_lm;
    ensure_view(Y,Y_storage,harmonic_values);
    ensure_view(Y_grad,Y_grad_storage,3*harmonic_values);
    ensure_view(
        xyz_shuffled,xyz_shuffled_storage,
        static_cast<std::size_t>(3)*edges);
    ensure_view(
        Y_grad_shuffled,Y_grad_shuffled_storage,
        3*harmonic_values);
    auto y=Y;
    auto grad=Y_grad;
    auto raw_grad=Y_grad_shuffled;
    auto shuffled=xyz_shuffled;
    const int nlm=num_lm;
    const Precision factor=Precision(2)*Precision(std::sqrt(M_PI));

#if defined(KOKKOS_ENABLE_HIP) && !defined(SYMMETRIX_SPHERICART_HIP)
    const auto execution_space=evaluator_stream
        ?factorized_execution_space:Kokkos::DefaultExecutionSpace();
    Kokkos::parallel_for(
        "nonlinear shuffle xyz",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space,0,edges),
        KOKKOS_LAMBDA(const std::size_t edge) {
            shuffled(3*edge)=xyz(3*edge+2);
            shuffled(3*edge+1)=xyz(3*edge);
            shuffled(3*edge+2)=xyz(3*edge+1);
        });
    symmetrix::launch_spherical_harmonics_device(
        execution_space,xyz_shuffled,Y,Y_grad_shuffled,edges,l_max);
    if(edges>0) {
        ++execution_sphericart_launches;
        ++execution_sphericart_async_launches;
    }
    Kokkos::parallel_for(
        "nonlinear normalize harmonics",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space,0,edges),
        KOKKOS_LAMBDA(const std::size_t edge) {
            for(int lm=0;lm<nlm;++lm) {
                y(edge*nlm+lm)*=factor;
                grad((3*edge+0)*nlm+lm)=factor
                    *raw_grad((3*edge+1)*nlm+lm);
                grad((3*edge+1)*nlm+lm)=factor
                    *raw_grad((3*edge+2)*nlm+lm);
                grad((3*edge+2)*nlm+lm)=factor
                    *raw_grad((3*edge+0)*nlm+lm);
            }
        });
#elif !defined(SYMMETRIX_SPHERICART_CUDA) && !defined(SYMMETRIX_SPHERICART_HIP)
    static_cast<void>(evaluator_stream);
    Kokkos::parallel_for(
        "nonlinear shuffle xyz",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(0,static_cast<std::size_t>(edges)),
        KOKKOS_LAMBDA(const std::size_t edge) {
            shuffled(3*edge)=xyz(3*edge+2);
            shuffled(3*edge+1)=xyz(3*edge);
            shuffled(3*edge+2)=xyz(3*edge+1);
        });
    const auto host_xyz=Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(),xyz_shuffled);
    auto host_y=Kokkos::create_mirror_view(Y);
    auto host_raw_grad=Kokkos::create_mirror_view(Y_grad_shuffled);
    spherical_harmonics_state->calculator.compute_array_with_gradients(
        host_xyz.data(),3*static_cast<std::size_t>(edges),
        host_y.data(),harmonic_values,
        host_raw_grad.data(),3*harmonic_values);
    if(edges>0)++execution_sphericart_launches;
    Kokkos::deep_copy(Y,host_y);
    Kokkos::deep_copy(Y_grad_shuffled,host_raw_grad);
    Kokkos::parallel_for(
        "nonlinear normalize harmonics",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(0,static_cast<std::size_t>(edges)),
        KOKKOS_LAMBDA(const std::size_t edge) {
            for(int lm=0;lm<nlm;++lm) {
                y(edge*nlm+lm)*=factor;
                grad((3*edge+0)*nlm+lm)=factor
                    *raw_grad((3*edge+1)*nlm+lm);
                grad((3*edge+1)*nlm+lm)=factor
                    *raw_grad((3*edge+2)*nlm+lm);
                grad((3*edge+2)*nlm+lm)=factor
                    *raw_grad((3*edge+0)*nlm+lm);
            }
        });
#else
    const auto execution_space=evaluator_stream
        ?factorized_execution_space:Kokkos::DefaultExecutionSpace();
    Kokkos::parallel_for(
        "nonlinear shuffle xyz",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space,0,edges),
        KOKKOS_LAMBDA(const std::size_t edge) {
            shuffled(3*edge)=xyz(3*edge+2);
            shuffled(3*edge+1)=xyz(3*edge);
            shuffled(3*edge+2)=xyz(3*edge+1);
        });
    if(evaluator_stream) {
        spherical_harmonics_state->calculator.compute_with_gradients_async(
            xyz_shuffled.data(),edges,Y.data(),Y_grad_shuffled.data(),
            symmetrix::native_device_stream(execution_space));
        if(edges>0)++execution_sphericart_async_launches;
    } else {
        execution_space.fence(
            "Prepare device MH-1 spherical-harmonic coordinates");
        spherical_harmonics_state->calculator.compute_with_gradients(
            xyz_shuffled.data(),edges,Y.data(),Y_grad_shuffled.data());
    }
    if(edges>0)++execution_sphericart_launches;
    Kokkos::parallel_for(
        "nonlinear normalize harmonics",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space,0,edges),
        KOKKOS_LAMBDA(const std::size_t edge) {
            for(int lm=0;lm<nlm;++lm) {
                y(edge*nlm+lm)*=factor;
                grad((3*edge+0)*nlm+lm)=factor
                    *raw_grad((3*edge+1)*nlm+lm);
                grad((3*edge+1)*nlm+lm)=factor
                    *raw_grad((3*edge+2)*nlm+lm);
                grad((3*edge+2)*nlm+lm)=factor
                    *raw_grad((3*edge+0)*nlm+lm);
            }
            if(retain_unit_directions) {
                const double inverse_distance=1.0/distances(edge);
                shuffled(3*edge+0)=static_cast<Precision>(
                    xyz(3*edge+0)*inverse_distance);
                shuffled(3*edge+1)=static_cast<Precision>(
                    xyz(3*edge+1)*inverse_distance);
                shuffled(3*edge+2)=static_cast<Precision>(
                    xyz(3*edge+2)*inverse_distance);
            }
        });
    if(!evaluator_stream)
        execution_space.fence("Complete CUDA MH-1 spherical harmonics");
#endif
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::compute_node_energies_forces(int num_feature_nodes,Kokkos::View<const int*> node_types,Kokkos::View<const int*> num_neigh,Kokkos::View<const int*> neigh_indices,Kokkos::View<const int*> neigh_types,Kokkos::View<const double*> xyz,Kokkos::View<const double*> distances,const std::uint64_t execution_graph_generation)
{
    const bool use_pair_spline=mh1_edge_executor_=="pair_spline_v1";
    if(!use_pair_spline&&uses_direct_execution(streamed_edges)
        &&!jit_mh1_host_plugin_v7_ready()
        &&!jit_mh1_cuda_plugin_v5_ready())
        throw std::runtime_error(
            "streamed_edges='direct' requires a loaded MH-1 RTC artifact; "
            "direct execution does not fall back to another algorithm.");
    if(execution_graph_generation!=0) {
        factorized_completed_evaluation_graph_generation=0;
        if(execution_graph_generation!=factorized_prepared_graph_generation
            ||execution_source_schedule_dirty)
            throw std::invalid_argument(
                "Execution R1 graph token is stale; prepare the graph again.");
        if(num_feature_nodes!=static_cast<int>(execution_prepared_node_types.extent(0))
            ||distances.extent(0)!=execution_prepared_neigh_indices.extent(0)
            ||xyz.extent(0)!=3*execution_prepared_neigh_indices.extent(0))
            throw std::invalid_argument(
                "Execution R1 prepared coordinates do not match the graph extents.");
        node_types=execution_prepared_node_types;
        num_neigh=execution_prepared_num_neigh;
        neigh_indices=execution_prepared_neigh_indices;
        neigh_types=execution_prepared_neigh_types;
        ++factorized_prepared_evaluations;
        ++factorized_topology_validation_skips;
    } else if(num_feature_nodes>0&&uses_prepared_execution(streamed_edges)) {
        ++factorized_fallback_evaluations;
        ++factorized_topology_validations;
    }
    if(num_feature_nodes==std::numeric_limits<int>::max()
        ||distances.extent(0)
            >static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error(
            "MACE_Nonlinear Kokkos graph exceeds int32 indexing limits.");
    if(num_feature_nodes<0||node_types.extent(0)!=static_cast<std::size_t>(num_feature_nodes)||num_neigh.extent(0)!=static_cast<std::size_t>(num_feature_nodes)||neigh_indices.extent(0)!=distances.extent(0)||neigh_types.extent(0)!=distances.extent(0)||xyz.extent(0)!=3*distances.extent(0))throw std::invalid_argument("MACE_Nonlinear Kokkos graph input sizes are inconsistent.");
    // The edge graph indexes all sources, while the node program only
    // consumes owned receivers. The prepared graph keeps its source extent.
    const bool distributed=static_cast<bool>(mh1_exchange_);
    const int num_nodes=distributed?mh1_owned_:num_feature_nodes;
    if(num_nodes<0||num_nodes>num_feature_nodes)
        throw std::invalid_argument("MH-1 halo owned rows exceed the graph.");
    const int edges=distances.size();
    if(execution_graph_generation==0) {
        const int local_types=atomic_numbers_host.size();
        int invalid_nodes=0;
        Kokkos::parallel_reduce("validate nonlinear nodes",num_feature_nodes,
            KOKKOS_LAMBDA(int node,int& invalid) {
                if(node_types(node)<0||node_types(node)>=local_types
                    ||num_neigh(node)<0||(node>=num_nodes&&num_neigh(node)!=0))
                    ++invalid;
            },invalid_nodes);
        if(invalid_nodes)throw std::invalid_argument("MACE_Nonlinear Kokkos graph has an invalid node type or neighbor count.");
        long long edge_total=0;
        Kokkos::parallel_reduce("validate nonlinear neighbor total",num_feature_nodes,KOKKOS_LAMBDA(int node,long long& total){total+=num_neigh(node);},edge_total);
        if(edge_total!=edges)throw std::invalid_argument("MACE_Nonlinear Kokkos neighbor counts do not match the edge arrays.");
        int invalid_edges=0;
        Kokkos::parallel_reduce("validate nonlinear edges",edges,KOKKOS_LAMBDA(int edge,int& invalid){if(neigh_indices(edge)<0||neigh_indices(edge)>=num_feature_nodes||neigh_types(edge)<0||neigh_types(edge)>=local_types||neigh_types(edge)!=node_types(neigh_indices(edge))||!Kokkos::isfinite(distances(edge))||!(distances(edge)>Precision(0))||!Kokkos::isfinite(xyz(3*edge))||!Kokkos::isfinite(xyz(3*edge+1))||!Kokkos::isfinite(xyz(3*edge+2)))++invalid;},invalid_edges);
        if(invalid_edges)throw std::invalid_argument("MACE_Nonlinear Kokkos graph has an invalid edge index, type, distance, or vector.");
    }
    // M5 Task-7: the LAMMPS bundle walk branch. When a bundle is loaded and
    // the walk is selected, evaluate through the native forward+reverse pair
    // and publish the walk's own per-atom-force and stress reductions. The
    // whole-module algorithm below stays untouched for the documented opt-out
    // and for models without a bundle; a `native` request without a bundle is
    // a loud refusal, never a silent fallback.
    //
    // `automatic` resolves PER BACKEND here, not just in the pair style: the
    // walk launches host stage artifacts, so a device build keeps the
    // whole-module algorithm (the pre-bundle device surface). An explicit
    // `native` on a device build still reaches the walk's device refusal.
    bool walk_selected = mh1_walk_selected();
    if(walk_selected) {
        if(mh1_pipeline_ready_) {
            compute_mh1_pipeline_walk(num_feature_nodes,node_types,num_neigh,
                neigh_indices,neigh_types,xyz,distances);
            ++factorized_evaluation_fences;
            factorized_completed_evaluation_graph_generation=
                execution_graph_generation;
            return;
        }
        if(mh1_walk_mode_==Mh1WalkMode::native)
            throw std::runtime_error(
                "the native MH1 bundle walk was requested but no MH1 stage "
                "bundle is loaded; the bundle path does not fall back to the "
                "whole-module algorithm.");
    }
    mh1_last_walk_=false;
    Kokkos::View<const int*> spline_node_types=node_types;
    Kokkos::View<const int*> spline_neigh_types=neigh_types;
    int spline_type_count=static_cast<int>(atomic_numbers_host.size());
    if(use_pair_spline) {
        nlohmann::json scratch;
        prepare_mh1_pair_spline_for_graph(
            node_types,neigh_types,execution_graph_generation,scratch);
        if(mh1_pair_spline_lazy_) {
            spline_node_types=mh1_spline_node_types_;
            spline_neigh_types=mh1_spline_neigh_types_;
            spline_type_count=mh1_spline_type_count_;
        }
    }
    bool retain_unit_directions=false;
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr(std::is_same_v<Precision,float>
        &&device_execution_space<Kokkos::DefaultExecutionSpace>)
        retain_unit_directions=use_pair_spline
            &&uses_direct_execution(streamed_edges)
            &&jit_mh1_cuda_plugin_v5_ready()
            &&jit_mh1_cuda_plugin_v4->has_spline_r_program();
#endif
    compute_Y(
        xyz,distances,true,retain_unit_directions);

    if(execution_graph_generation!=0) {
        offsets=execution_prepared_offsets;
        targets=execution_prepared_targets;
    } else {
        ensure_view(offsets,offsets_storage,num_nodes+1);
        ensure_view(targets,targets_storage,edges);
        ordered_kokkos_deep_copy(offsets,0);
        auto local_offsets_for_build=offsets;
        Kokkos::parallel_scan("nonlinear edge offsets",num_nodes,
            KOKKOS_LAMBDA(int node,int& update,bool final) {
                const int value=num_neigh(node);
                if(final) {
                    local_offsets_for_build(node)=update;
                    if(node==num_nodes-1)
                        local_offsets_for_build(num_nodes)=update+value;
                }
                update+=value;
            });
        auto local_targets_for_build=targets;
        Kokkos::parallel_for(
            "nonlinear edge targets",num_nodes,KOKKOS_LAMBDA(int node) {
                for(int edge=local_offsets_for_build(node);
                    edge<local_offsets_for_build(node+1);++edge)
                    local_targets_for_build(edge)=node;
            });
        if(uses_prepared_execution(streamed_edges))
            prepare_execution_source_schedule(
                num_feature_nodes,edges,neigh_indices,local_targets_for_build);
    }
    if(distributed&&!use_pair_spline)
        throw std::invalid_argument(
            "MH-1 whole-module halo exchange requires pair_spline_v1.");
    const auto receivers=std::make_pair(0,num_nodes);
    auto local_offsets=offsets;
    auto local_targets=targets;
    bool generated_node_program=false;
    bool generated_device_spline_node_adapter=false;
    bool generated_device_spline_r_program=false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
            generated_node_program=
                uses_direct_execution(streamed_edges)
                &&jit_mh1_cuda_plugin_v5_ready();
            generated_device_spline_r_program=
                generated_node_program&&use_pair_spline
                &&jit_mh1_cuda_plugin_v4->has_spline_r_program();
            generated_device_spline_node_adapter=
                generated_node_program&&use_pair_spline
                &&!generated_device_spline_r_program;
    } else
#endif
    if constexpr(symmetrix::execution::host_execution_space<
            Kokkos::DefaultExecutionSpace>)
        generated_node_program=
            (!use_pair_spline||jit_mh1_host_plugin_v7_ready())
            &&uses_direct_execution(streamed_edges)
            &&jit_mh1_host_plugin_v7_ready()
            &&execution_mh1_host_node_backend_request!="kokkos";
    if(mh1_exchange_&&generated_node_program)
        throw std::invalid_argument(
            "MH-1 halo exchange does not support whole-module RTC plugins.");
    const bool shared_host_product_program=
        jit_mh1_host_plugin_v7_ready();
    const bool shared_device_product_program=
        jit_mh1_cuda_plugin_v5_ready()
        &&jit_mh1_cuda_plugin_v4->split_phase_ready();
    const bool shared_product_program=
        shared_host_product_program||shared_device_product_program;
    if(shared_product_program&&!execution_mh1_product_modules_ready())
        throw std::runtime_error(
            "Execution MH-1 shared product composition is incomplete; fallback is forbidden.");
    if(shared_device_product_program
        &&std::any_of(execution_mh1_product_artifacts.begin(),
            execution_mh1_product_artifacts.end(),[](const auto& artifact) {
                return artifact.device_module==nullptr;
            }))
        throw std::runtime_error(
            "Execution MH-1 shared device product composition is incompatible; fallback is forbidden.");
    if(shared_product_program&&!generated_node_program)
        throw std::runtime_error(
            "Execution MH-1 shared product composition cannot execute on the "
            "selected route; fallback is forbidden.");
    Kokkos::View<int*> execution_mh1_spline_intervals;
    Kokkos::View<Precision*> execution_mh1_spline_coordinates;
    const bool needs_device_spline_points=generated_device_spline_node_adapter;
    if(needs_device_spline_points) {
        if(execution_mh1_spline_intervals_storage.extent(0)
            <static_cast<std::size_t>(edges))
            Kokkos::realloc(Kokkos::WithoutInitializing,
                execution_mh1_spline_intervals_storage,edges);
        if(execution_mh1_spline_coordinates_storage.extent(0)
            <static_cast<std::size_t>(edges))
            Kokkos::realloc(Kokkos::WithoutInitializing,
                execution_mh1_spline_coordinates_storage,edges);
        execution_mh1_spline_intervals=Kokkos::subview(
            execution_mh1_spline_intervals_storage,std::make_pair(0,edges));
        execution_mh1_spline_coordinates=Kokkos::subview(
            execution_mh1_spline_coordinates_storage,std::make_pair(0,edges));
    }
    ensure_view(product_elements,product_elements_storage,num_nodes);
    auto indices=model_indices;
    auto elements=product_elements;
    if(generated_node_program) {
        attrs={};
        attrs_storage={};
        features={};
        features_storage={};
        Kokkos::parallel_for(
            "nonlinear product elements",num_nodes,KOKKOS_LAMBDA(int node) {
                elements(node)=indices(node_types(node));
            });
    } else if(distributed) {
        // Layer zero depends on species alone. Materialize its embedding
        // and up projection once per type, so it requires neither a ghost
        // embedding nor a first-layer communication round.
        using Matrix=Kokkos::View<Precision**,Kokkos::LayoutRight>;
        const int input_width=node_embedding.output_dimension();
        const int up_width=interactions.front().linear_up.output_dimension();
        if(!mh1_species_up_.data()) {
            const int types=static_cast<int>(atomic_numbers_host.size());
            ensure_view(attrs,attrs_storage,types,model_num_elements);
            ordered_kokkos_deep_copy(attrs,Precision(0));
            const auto one_hot=attrs;
            Kokkos::parallel_for("MH1 species attributes",types,
                KOKKOS_LAMBDA(int type) {
                    one_hot(type,indices(type))=Precision(1);
                });
            Matrix embedding("MH1 species embedding",types,input_width);
            Matrix projected("MH1 species up",types,up_width);
            node_embedding.evaluate(attrs,embedding);
            interactions.front().linear_up.evaluate(embedding,projected);
            mh1_species_embedding_=embedding;
            mh1_species_up_=projected;
        }
        ensure_view(features,features_storage,num_nodes,input_width);
        auto& first=states.front();
        ensure_view(first.up,first.up_storage,num_nodes,up_width);
        const auto input=features;
        const auto up=first.up;
        const auto embedding=mh1_species_embedding_;
        const auto projected=mh1_species_up_;
        Kokkos::parallel_for("MH1 owned species features",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                {0,0},{num_nodes,std::max(input_width,up_width)}),
            KOKKOS_LAMBDA(int node,int c) {
                const int type=node_types(node);
                if(c==0) elements(node)=indices(type);
                if(c<input_width) input(node,c)=embedding(type,c);
                if(c<up_width) up(node,c)=projected(type,c);
            });
    } else {
        ensure_view(attrs,attrs_storage,num_nodes,model_num_elements);
        ordered_kokkos_deep_copy(attrs,Precision(0));
        symmetrix::mh1_pipeline::mh1_seam_embedding_attributes<Precision>(
            num_nodes,node_types,indices,attrs,product_elements);
        ensure_view(features,features_storage,num_nodes,
            node_embedding.output_dimension());
        node_embedding.evaluate(attrs,features);
    }
    bool generated_graphwide_program=false;
    bool generated_spline_r_program=false;
    if constexpr(std::is_same_v<Precision,float>) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
            generated_graphwide_program=
                !use_pair_spline&&uses_direct_execution(streamed_edges)&&edges>0
                &&jit_mh1_cuda_plugin_v5_ready();
        } else
#endif
        {
            generated_graphwide_program=
                !use_pair_spline&&uses_direct_execution(streamed_edges)
                &&edges>0&&jit_mh1_host_plugin_v7_ready();
        }
    }
    const bool shared_host_pair_spline_node_adapter=
        shared_host_product_program&&use_pair_spline
        &&!generated_spline_r_program;
    execution_mh1_retain_graph_embedding.assign(interactions.size(),0);
    execution_mh1_graph_embedding_scratch_slot.assign(interactions.size(),-1);
    execution_mh1_scratch_minimum=0;
    execution_mh1_scratch_planned=0;
    execution_mh1_scratch_retained=0;
    execution_mh1_scratch_recomputed=0;
    execution_mh1_scratch_recomputed_layers=0;
    std::vector<std::size_t> graph_embedding_bytes(interactions.size(),0);
    std::vector<int> scratch_widths;
    std::vector<std::vector<int>> scratch_layers;
    if(generated_graphwide_program) {
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
            auto& interaction=interactions[layer];
            const int width=interaction.convolution_weights
                .prefix_output_size(num_bessel);
            auto found=std::find(scratch_widths.begin(),scratch_widths.end(),width);
            int slot=static_cast<int>(found-scratch_widths.begin());
            if(found==scratch_widths.end()) {
                scratch_widths.push_back(width);
                scratch_layers.emplace_back();
            }
            execution_mh1_graph_embedding_scratch_slot[layer]=slot;
            scratch_layers[slot].push_back(layer);
            graph_embedding_bytes[layer]=sizeof(Precision)
                *static_cast<std::size_t>(edges)
                *static_cast<std::size_t>(width);
        }
        for(int slot=0;slot<static_cast<int>(scratch_layers.size());++slot) {
            const auto bytes=graph_embedding_bytes[scratch_layers[slot].front()];
            execution_mh1_scratch_minimum+=bytes;
        }
        if(execution_mh1_scratch_budget==std::numeric_limits<std::size_t>::max()) {
            for(const auto& layers:scratch_layers)
                for(const int layer:layers)
                    execution_mh1_retain_graph_embedding[layer]=1;
        } else {
            std::size_t planned=execution_mh1_scratch_minimum;
            std::vector<int> retained_per_slot(scratch_layers.size(),0);
            for(int layer=static_cast<int>(interactions.size())-1;
                layer>=0;--layer) {
                const int slot=execution_mh1_graph_embedding_scratch_slot[layer];
                if(slot<0)continue;
                const bool replaces_phase_buffer=retained_per_slot[slot]+1
                    ==static_cast<int>(scratch_layers[slot].size());
                const std::size_t increment=replaces_phase_buffer
                    ?0:graph_embedding_bytes[layer];
                if(increment!=0
                    &&(planned>execution_mh1_scratch_budget
                        ||increment>execution_mh1_scratch_budget-planned))
                    continue;
                execution_mh1_retain_graph_embedding[layer]=1;
                planned+=increment;
                ++retained_per_slot[slot];
            }
        }
        for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
            if(graph_embedding_bytes[layer]==0)continue;
            if(execution_mh1_retain_graph_embedding[layer])
                execution_mh1_scratch_retained+=graph_embedding_bytes[layer];
            else {
                execution_mh1_scratch_recomputed+=graph_embedding_bytes[layer];
                ++execution_mh1_scratch_recomputed_layers;
            }
        }
        execution_mh1_scratch_planned=execution_mh1_scratch_retained;
        for(const auto& layers:scratch_layers)
            if(std::any_of(layers.begin(),layers.end(),[&](const int layer) {
                    return !execution_mh1_retain_graph_embedding[layer];
                }))
                execution_mh1_scratch_planned+=graph_embedding_bytes[layers.front()];
    }
    if(scratch_widths!=execution_mh1_graph_embedding_scratch_widths) {
        execution_mh1_graph_embedding_scratch_storage.clear();
        execution_mh1_graph_embedding_adjoint_scratch_storage.clear();
        execution_mh1_graph_embedding_scratch_widths=scratch_widths;
    }
    execution_mh1_graph_embedding_scratch_storage.resize(scratch_widths.size());
    execution_mh1_graph_embedding_adjoint_scratch_storage.resize(
        scratch_widths.size());
    for(int slot=0;slot<static_cast<int>(scratch_layers.size());++slot) {
        const bool needs_scratch=std::any_of(
            scratch_layers[slot].begin(),scratch_layers[slot].end(),
            [&](const int layer) {
                return !execution_mh1_retain_graph_embedding[layer];
            });
        if(!needs_scratch)
            execution_mh1_graph_embedding_scratch_storage[slot]={};
    }
    for(int layer=0;layer<static_cast<int>(states.size());++layer) {
        auto& state=states[layer];
        state.execution_graph_embedding={};
        if(layer>=static_cast<int>(execution_mh1_retain_graph_embedding.size())
            ||!execution_mh1_retain_graph_embedding[layer])
            state.execution_graph_embedding_storage={};
        state.execution_graph_embedding_adj={};
        state.execution_graph_embedding_adj_storage={};
        state.execution_graph_harmonic_adj={};
        state.execution_graph_harmonic_adj_storage={};
        state.execution_graph_cutoff_adj={};
        state.execution_graph_cutoff_adj_storage={};
    }
    if(generated_node_program) reserve_execution_mh1_node_arena(num_nodes);
    ensure_view(node_energies,node_energies_storage,num_nodes);
    ordered_kokkos_deep_copy(node_energies,Precision(0));
    ensure_view(readout_contribution,readout_contribution_storage,num_nodes);

    if(use_pair_spline) {
        cutoffs={};
        radial={};
    } else {
        ensure_view(cutoffs,cutoffs_storage,edges);
        ensure_view(radial,radial_storage,edges,num_bessel);
    }
    ensure_view(edge_harmonics,edge_harmonics_storage,edges,num_lm);
    auto local_cutoffs=cutoffs;
    auto local_radial=radial;
    auto local_harmonics=edge_harmonics;
    auto bw=bessel_weights;
    auto radii=covalent_radii;
    auto model_z=model_atomic_numbers;
    auto flat_y=Y;
    // Device lambdas cannot read r_cut through the host evaluator. Keep the
    // spline cutoff comparison in double, including for an FP32 evaluator.
    const double spline_cutoff=r_cut;
    const Precision rc=r_cut,prefactor=radial_prefactor,a=agnesi_a,q=agnesi_q,p=agnesi_p;
    const int cp=cutoff_power,nb=num_bessel,nlm=num_lm;
    const bool agnesi=has_agnesi,embed_cutoff=apply_cutoff,
        pair_spline_execution=use_pair_spline;
    Kokkos::parallel_for("nonlinear radial",edges,KOKKOS_LAMBDA(int edge) {
        if(!pair_spline_execution) {
            const Precision distance=distances(edge);
            const Precision x=distance/rc;
            const Precision envelope=distance<rc
                ?Precision(1)-Precision(0.5)*(cp+Precision(1))
                        *(cp+Precision(2))*Kokkos::pow(x,cp)
                    +cp*(cp+Precision(2))*Kokkos::pow(x,cp+1)
                    -Precision(0.5)*cp*(cp+Precision(1))
                        *Kokkos::pow(x,cp+2)
                :Precision(0);
            local_cutoffs(edge)=envelope;
            Precision transformed=distance;
            if(agnesi) {
                const int source_z=model_z(indices(neigh_types(edge)));
                const int target_z=model_z(
                    indices(node_types(local_targets(edge))));
                const Precision r0=
                    Precision(0.5)*(radii(source_z)+radii(target_z));
                const Precision ratio=distance/r0;
                transformed=Precision(1)/(Precision(1)+a*Kokkos::pow(ratio,q)
                    /(Precision(1)+Kokkos::pow(ratio,q-p)));
            }
            for(int k=0;k<nb;++k)
                local_radial(edge,k)=prefactor*Kokkos::sin(bw(k)*transformed)
                    /transformed*(embed_cutoff?envelope:Precision(1));
        }
        for(int lm=0;lm<nlm;++lm)
            local_harmonics(edge,lm)=flat_y(edge*nlm+lm);
    });

    const auto launch_generated_conditioning_forward=
        [&](const int layer,Interaction& interaction,LayerState& state) {
        const auto convolution_source=
            interaction.convolution_source_contributions;
        const auto convolution_target=
            interaction.convolution_target_contributions;
        const auto density_source=interaction.density_source_contributions;
        const auto density_target=interaction.density_target_contributions;
        const auto convolution_parameters=interaction.convolution_weights
            .packed_runtime_parameters();
        const auto density_parameters=interaction.density
            .packed_runtime_parameters();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if constexpr(std::is_same_v<Precision,float>
            &&device_execution_space<Kokkos::DefaultExecutionSpace>) {
            std::uint32_t flags=0;
            if(!apply_cutoff)
                flags|=SYMMETRIX_JIT_MH1_CUDA_APPLY_EDGE_CUTOFF_V3;
            const SymmetrixJitMH1CudaConditioningForwardArgsV3 args{
                sizeof(SymmetrixJitMH1CudaConditioningForwardArgsV3),
                static_cast<std::uint32_t>(layer),flags,
                static_cast<std::uint32_t>(execution_graph_receiver_count),
                num_nodes,edges,
                reinterpret_cast<const std::int32_t*>(neigh_types.data()),
                reinterpret_cast<const std::int32_t*>(local_targets.data()),
                reinterpret_cast<const std::int32_t*>(node_types.data()),
                reinterpret_cast<const std::int32_t*>(
                    execution_graph_receivers.data()),
                reinterpret_cast<const std::int32_t*>(local_offsets.data()),
                radial.data(),cutoffs.data(),convolution_source.data(),
                convolution_target.data(),density_source.data(),
                density_target.data(),convolution_parameters.data(),
                density_parameters.data(),state.execution_graph_embedding.data(),
                state.densities.data()};
            Kokkos::DefaultExecutionSpace execution_space;
            ExecutionMH1CudaDeviceGuard device_guard(
                execution_mh1_device_ordinal(execution_space));
            const int persistent_blocks=execution_mh1_persistent_blocks();
            check_execution_mh1_cuda_status(
                jit_mh1_cuda_plugin_v5_ready()
                    ?jit_mh1_cuda_plugin_v4->launch_conditioning_forward(
                        &args,execution_mh1_device_stream(execution_space),
                        persistent_blocks)
                    :jit_mh1_cuda_plugin->descriptor()
                        .conditioning_launches[layer].forward_launch(
                            &args,execution_mh1_device_stream(execution_space),
                            persistent_blocks),
                "Launching graph-wide Execution MH-1 CUDA conditioning forward plugin");
            ++execution_mh1_generated_conditioning_forward_launches;
        }
        else
#endif
        if constexpr(std::is_same_v<Precision,float>) {
            std::uint32_t flags=0;
            if(!apply_cutoff)
                flags|=SYMMETRIX_JIT_MH1_HOST_APPLY_EDGE_CUTOFF_V3;
            const SymmetrixJitMH1HostConditioningForwardArgsV3 args{
                sizeof(SymmetrixJitMH1HostConditioningForwardArgsV3),
                static_cast<std::uint32_t>(layer),flags,
                static_cast<std::uint32_t>(execution_graph_receiver_count),
                num_nodes,edges,
                reinterpret_cast<const std::int32_t*>(neigh_types.data()),
                reinterpret_cast<const std::int32_t*>(local_targets.data()),
                reinterpret_cast<const std::int32_t*>(node_types.data()),
                reinterpret_cast<const std::int32_t*>(
                    execution_graph_receivers.data()),
                reinterpret_cast<const std::int32_t*>(local_offsets.data()),
                radial.data(),cutoffs.data(),convolution_source.data(),
                convolution_target.data(),density_source.data(),
                density_target.data(),convolution_parameters.data(),
                density_parameters.data(),state.execution_graph_embedding.data(),
                state.densities.data()};
            const auto owner=mh1_host_view.conditioning!=nullptr
                ?mh1_host_view.conditioning[layer].forward_owner
                :jit_mh1_host_plugin->descriptor()
                    .conditioning[layer].forward_owner;
            Kokkos::parallel_for(
                "ExecutionMH1HostPlugin::conditioning_forward",
                execution_graph_receiver_count,
                [=](int owner_index) { owner(&args,owner_index); });
            ++execution_mh1_generated_conditioning_forward_launches;
        }
    };

    const auto recompute_identity_graph_embedding=
        [&](Interaction& interaction,LayerState& state) {
        const int convolution_width=
            interaction.convolution_source_contributions.extent(1);
        const auto convolution_source=
            interaction.convolution_source_contributions;
        const auto convolution_target=
            interaction.convolution_target_contributions;
        for(int first_edge=0;first_edge<edges;
            first_edge+=streamed_edge_block_size) {
            const int samples=std::min(
                streamed_edge_block_size,edges-first_edge);
            ensure_view(state.convolution_contributions,
                state.convolution_contributions_storage,
                samples,convolution_width);
            auto contributions=state.convolution_contributions;
            Kokkos::parallel_for(
                "Execution MH-1 recompute identity-prefix conditioning",samples,
                KOKKOS_LAMBDA(int local_edge) {
                    const int edge=first_edge+local_edge;
                    const int source_type=neigh_types(edge);
                    const int target_type=node_types(local_targets(edge));
                    for(int column=0;column<convolution_width;++column)
                        contributions(local_edge,column)=
                            convolution_source(source_type,column)
                            +convolution_target(target_type,column);
                });
            auto radial_block=Kokkos::subview(
                radial,std::make_pair(first_edge,first_edge+samples),
                Kokkos::ALL);
            state.execution_embedding=Kokkos::subview(
                state.execution_graph_embedding,
                std::make_pair(first_edge,first_edge+samples),Kokkos::ALL);
            interaction.convolution_weights.evaluate_conditioned_prefix(
                radial_block,state.convolution_contributions,
                state.execution_embedding);
        }
    };

    for(int layer=0;layer<static_cast<int>(interactions.size());++layer) {
        auto& interaction=interactions[layer];
        auto& state=states[layer];
        const auto stage=stage_description.layer_index(
            static_cast<std::size_t>(layer));
        state.input=features;
        const int input_width=interaction.linear_up.input_dimension();
        const int up_width=interaction.linear_up.output_dimension();
        const int res_width=interaction.linear_res.output_dimension();
        const int skip_width=interaction.skip.output_dimension();
        const int message_width=interaction.convolution.output_dimension();
        const int output_width=interaction.linear_2.output_dimension();
        const int layer_output_width=products[layer].output_dimension();
        const bool spline_layer=use_pair_spline&&interaction.pair_spline_ready;
        bool packed_spline_messages=false;
        {
        ScopedKokkosProfileRegion profile(
            stage_description.edge_forward(stage).data());
        if(generated_node_program) {
            ensure_view(state.execution_input_ir_mul,
                state.execution_input_ir_mul_storage,num_nodes,up_width);
            if(generated_device_spline_node_adapter
                ||shared_host_pair_spline_node_adapter)
                ensure_view(state.up,state.up_storage,num_nodes,up_width);
            else state.up=state.execution_input_ir_mul;
            const auto& runtime=execution_mh1_node_runtime.at(layer);
            const SymmetrixJitMH1HostNodeForwardArgsV4 host_args{
                sizeof(SymmetrixJitMH1HostNodeForwardArgsV4),
                static_cast<std::uint32_t>(layer),
                SYMMETRIX_JIT_MH1_HOST_NODE_PRE_FORWARD_V4,0u,num_nodes,
                reinterpret_cast<const std::int32_t*>(product_elements.data()),
                nullptr,
                reinterpret_cast<const float*>(runtime.linear_parameters.data()),
                reinterpret_cast<const float*>(runtime.product_parameters.data()),
                reinterpret_cast<const float*>(runtime.readout_parameters.data()),
                layer==0?nullptr:reinterpret_cast<const float*>(features.data()),
                nullptr,nullptr,
                reinterpret_cast<float*>(
                    (generated_device_spline_node_adapter
                        ||shared_host_pair_spline_node_adapter)
                        ?state.execution_input_ir_mul.data():state.up.data()),
                nullptr,nullptr,
                reinterpret_cast<float*>(runtime.arena.data()),nullptr};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
                Kokkos::DefaultExecutionSpace execution_space;
                const int persistent_blocks=execution_mh1_persistent_blocks();
                for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                    const int rows=std::min(
                        runtime.tile_rows,num_nodes-first);
                    auto args=device_node_forward_tile_args(
                        host_args,first,rows,input_width,up_width,message_width,
                        layer_output_width,0,0,nullptr,nullptr,
                        sizeof(Precision));
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v4->launch_node_forward(
                            &args,execution_mh1_device_stream(execution_space),
                            persistent_blocks),
                        "Launching Execution MH-1 v4 CUDA node pre-forward");
                }
            } else
#endif
            {
                const auto split=shared_host_product_program
                    ?&jit_mh1_host_plugin_v7->descriptor().node_programs[layer]
                    :nullptr;
                const auto owner=split==nullptr
                    ?mh1_host_view.node_programs[layer].forward_phases[0].owner
                    :nullptr;
                for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                    const int rows=std::min(runtime.tile_rows,num_nodes-first);
                    const auto input_pointer=layer==0?nullptr:
                        reinterpret_cast<const float*>(features.data())
                        +static_cast<std::size_t>(first)*features.extent(1);
                    if(split!=nullptr) {
                        const SymmetrixJitMH1HostNodeForwardArgsV7 tile_args{
                            sizeof(SymmetrixJitMH1HostNodeForwardArgsV7),
                            static_cast<std::uint32_t>(layer),0u,0u,rows,
                            reinterpret_cast<const std::int32_t*>(
                                product_elements.data()+first),
                            nullptr,runtime.linear_parameters.data(),nullptr,
                            input_pointer,nullptr,nullptr,nullptr,
                            host_args.up_output
                                +static_cast<std::size_t>(first)*up_width,
                            nullptr,nullptr,
                            runtime.arena.data()};
                        const auto initial_owner=split->initial_forward_owner;
                        Kokkos::parallel_for(
                            "ExecutionMH1HostPluginV7::node_initial_forward",rows,
                            [=](int node) { initial_owner(&tile_args,node); });
                    } else {
                        auto tile_args=host_args;
                        tile_args.num_nodes=rows;
                        tile_args.element_indices+=first;
                        tile_args.layer_input=input_pointer;
                        tile_args.up_output+=
                            static_cast<std::size_t>(first)*up_width;
                        Kokkos::parallel_for(
                            "ExecutionMH1HostPluginV4::node_pre_forward",rows,
                            [=](int node) { owner(&tile_args,node); });
                    }
                }
            }
            if(generated_device_spline_node_adapter
                ||shared_host_pair_spline_node_adapter) {
                const auto input_mul_to_ir=
                    interaction.convolution.execution_input_1_mul_to_ir();
                auto input_ir_mul=state.execution_input_ir_mul;
                auto input_mul_ir=state.up;
                Kokkos::parallel_for(
                    "Execution MH-1 spline device input ir-mul to mul-ir",
                    Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                        {0,0},{num_nodes,up_width}),
                    KOKKOS_LAMBDA(int node,int mul_ir) {
                        input_mul_ir(node,mul_ir)=
                            input_ir_mul(node,input_mul_to_ir(mul_ir));
                    });
            }
        } else if(!distributed||layer>0) {
            ensure_view(state.up,state.up_storage,num_feature_nodes,up_width);
            interaction.linear_up.evaluate(
                features,Kokkos::subview(state.up,receivers,Kokkos::ALL));
            // Communicating after the linear makes all GEMMs owner-local.
            if(distributed)
                mh1_exchange_(false,HaloRows{state.up.data(),
                    static_cast<std::size_t>(num_feature_nodes),
                    static_cast<std::size_t>(up_width),false,{},{},{}});
        }

        if(generated_node_program) {
            ensure_view(state.execution_output_ir_mul,
                state.execution_output_ir_mul_storage,num_nodes,message_width);
            if(generated_device_spline_node_adapter
                ||shared_host_pair_spline_node_adapter)
                ensure_view(
                    state.messages,state.messages_storage,num_nodes,message_width);
            else {
                state.messages={};
                state.messages_storage={};
                state.messages=state.execution_output_ir_mul;
            }
        } else
            ensure_view(state.messages,state.messages_storage,num_nodes,message_width);
        ensure_view(state.densities,state.densities_storage,num_nodes);
        auto messages=state.messages;
        auto densities=state.densities;
        if(uses_prepared_execution(streamed_edges)) {
            const auto profile_name=stage_description.substage(
                SubstageKind::message,stage,"forward");
            ScopedKokkosProfileRegion profile(profile_name.c_str());
            ordered_kokkos_deep_copy(messages,Precision(0));
            ordered_kokkos_deep_copy(densities,Precision(0));
            const int convolution_width=
                interaction.convolution_source_contributions.extent(1);
            const int density_width=interaction.density_source_contributions.extent(1);
            const int weight_width=interaction.convolution.weight_size();
            auto convolution_source=interaction.convolution_source_contributions;
            auto convolution_target=interaction.convolution_target_contributions;
            auto density_source=interaction.density_source_contributions;
            auto density_target=interaction.density_target_contributions;
            const bool species_source=distributed&&layer==0;
            const auto source_rows=species_source?neigh_types:neigh_indices;
            const auto up=species_source?mh1_species_up_:state.up;
            const bool execution_layer=
                uses_prepared_execution(streamed_edges);
            const bool generated_execution_layer=
                uses_direct_execution(streamed_edges);
            bool generated_spline_forward=false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>)
                generated_spline_forward=false;
            else
#endif
            generated_spline_forward=spline_layer&&generated_execution_layer
                &&edges>0&&generated_spline_r_program;
            const bool generated_device_spline_forward=
                spline_layer&&edges>0&&generated_device_spline_r_program;
            // The Kokkos direct spline UVU forward belongs to the staged
            // device node program: it consumes the ir-mul node buffers that
            // program permutes and fills, and writes its messages into the
            // buffer that program reads afterwards.  Without a loaded artifact
            // no such program exists, so the compiler-free chunked Kokkos path
            // serves the executor instead of this branch.
            bool direct_device_spline_forward=false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>)
                direct_device_spline_forward=spline_layer
                    &&generated_execution_layer&&edges>0
                    &&generated_device_spline_node_adapter;
#endif
            bool generated_graphwide=false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(std::is_same_v<Precision,float>
                &&device_execution_space<Kokkos::DefaultExecutionSpace>)
                generated_graphwide=
                    !spline_layer&&generated_execution_layer&&edges>0
                    &&jit_mh1_cuda_plugin_v5_ready();
            else
#endif
            if constexpr(std::is_same_v<Precision,float>)
                generated_graphwide=
                    !spline_layer&&generated_execution_layer&&edges>0
                    &&jit_mh1_host_plugin_v7_ready();
            const int embedding_width=execution_layer
                ?interaction.convolution_weights.prefix_output_size(num_bessel):0;
            const bool identity_prefix=execution_layer
                &&interaction.convolution_weights
                    .factorized_prefix_is_identity(num_bessel);
            const bool generated_conditioning=
                generated_graphwide&&!identity_prefix;
            if(generated_graphwide) {
                if(!execution_mh1_retain_graph_embedding.at(layer)) {
                    const int slot=
                        execution_mh1_graph_embedding_scratch_slot.at(layer);
                    ensure_view(state.execution_graph_embedding,
                        execution_mh1_graph_embedding_scratch_storage.at(slot),
                        edges,embedding_width);
                } else
                    ensure_view(state.execution_graph_embedding,
                        state.execution_graph_embedding_storage,
                        edges,embedding_width);
                if(identity_prefix)
                    ensure_view(state.execution_graph_fixed_contribution,
                        state.execution_graph_fixed_contribution_storage,
                        edges,convolution_width);
                ensure_view(state.execution_input_ir_mul,
                    state.execution_input_ir_mul_storage,num_nodes,up_width);
                if(!generated_node_program)
                    ensure_view(state.execution_output_ir_mul,
                        state.execution_output_ir_mul_storage,
                        num_nodes,message_width);
                if(!generated_node_program) {
                    const auto input_mul_to_ir=
                        interaction.convolution.execution_input_1_mul_to_ir();
                    auto input_ir_mul=state.execution_input_ir_mul;
                    Kokkos::parallel_for(
                        "Execution MH-1 input mul-ir to ir-mul",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,up_width}),
                        KOKKOS_LAMBDA(int node,int mul_ir) {
                            input_ir_mul(node,input_mul_to_ir(mul_ir))=
                                up(node,mul_ir);
                        });
                }
                // Generated node programs also accumulate graph messages into
                // this buffer; their output is produced only after the graph
                // wide forward, so it must start from zero here as well.
                ordered_kokkos_deep_copy(
                    state.execution_output_ir_mul,Precision(0));
            }
            if(generated_conditioning) {
                const auto profile_name=stage_description.substage(
                    SubstageKind::conditioning,stage,"forward");
                ScopedKokkosProfileRegion profile(profile_name.c_str());
                launch_generated_conditioning_forward(layer,interaction,state);
            }
            if(generated_spline_forward) {
                const auto profile_name=stage_description.substage(
                    SubstageKind::radial,stage,"forward");
                ScopedKokkosProfileRegion profile(profile_name.c_str());
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
                    throw std::logic_error(
                        "MH-1 spline host R forward selected for a device backend.");
                } else
#endif
                {
                    ensure_view(state.execution_input_ir_mul,
                        state.execution_input_ir_mul_storage,num_nodes,up_width);
                    const auto& spline_program=
                        mh1_host_view.spline_r_programs[layer];
                    packed_spline_messages=(spline_program.flags
                        &SYMMETRIX_JIT_MH1_HOST_SPLINE_R_PACKED_FORWARD_MESSAGES_V5)
                        !=0;
                    if(!packed_spline_messages)
                        ensure_view(state.execution_output_ir_mul,
                            state.execution_output_ir_mul_storage,
                            num_nodes,message_width);
                    if(!generated_node_program) {
                        const auto input_mul_to_ir=interaction.convolution
                            .execution_input_1_mul_to_ir();
                        auto input_ir_mul=state.execution_input_ir_mul;
                        Kokkos::parallel_for(
                            "Execution MH-1 spline input mul-ir to ir-mul",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{num_nodes,up_width}),
                            KOKKOS_LAMBDA(int node,int mul_ir) {
                                input_ir_mul(node,input_mul_to_ir(mul_ir))=
                                    up(node,mul_ir);
                            });
                    }
                    if(!packed_spline_messages)
                        ordered_kokkos_deep_copy(
                            state.execution_output_ir_mul,Precision(0));
                    const auto pair_spline=interaction.pair_spline;
                    const auto output_mask=
                        interaction.convolution.execution_output_mask_ir_mul();
                    const SymmetrixJitMH1HostSplineRForwardArgsV5 args{
                        sizeof(SymmetrixJitMH1HostSplineRForwardArgsV5),
                        static_cast<std::uint32_t>(layer),0u,0u,
                        num_nodes,edges,
                        static_cast<std::int32_t>(spline_type_count),
                        pair_spline.edge_type_count(),
                        pair_spline.interval_count(),pair_spline.function_count(),
                        pair_spline.spline_h(),pair_spline.spline_x0(),
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_offsets.data()),
                            reinterpret_cast<const std::int32_t*>(spline_neigh_types.data()),
                            reinterpret_cast<const std::int32_t*>(spline_node_types.data()),
                        distances.data(),pair_spline.coefficient_data(),
                        edge_harmonics.data(),output_mask.data(),
                        state.execution_input_ir_mul.data(),
                        packed_spline_messages?messages.data()
                            :state.execution_output_ir_mul.data(),
                        densities.data()};
                    const auto owner=spline_program.forward_owner;
                    auto graph_receivers=execution_graph_receivers;
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPluginV5::spline_r_forward",
                        execution_graph_receiver_count,
                        [=](int owner_index) {
                            owner(&args,graph_receivers(owner_index));
                        });
                    if(generated_node_program) {
                        // A packed spline program already emits the ir-mul
                        // layout consumed by generated node owners.
                        state.messages=packed_spline_messages
                            ?messages:state.execution_output_ir_mul;
                    } else if(!packed_spline_messages) {
                        const auto output_mul_to_ir=
                            interaction.convolution.execution_output_mul_to_ir();
                        auto output_ir_mul=state.execution_output_ir_mul;
                        Kokkos::parallel_for(
                            "Execution MH-1 spline output ir-mul to mul-ir",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{num_nodes,message_width}),
                            KOKKOS_LAMBDA(int node,int mul_ir) {
                                messages(node,mul_ir)=output_ir_mul(
                                    node,output_mul_to_ir(mul_ir));
                            });
                    }
                    ++execution_mh1_generated_forward_launches;
                }
            }
            if(generated_device_spline_forward) {
                const auto profile_name=stage_description.substage(
                    SubstageKind::radial,stage,"forward");
                ScopedKokkosProfileRegion profile(profile_name.c_str());
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
                    ordered_kokkos_deep_copy(
                        state.execution_output_ir_mul,Precision(0));
                    const auto pair_spline=interaction.pair_spline;
                    const auto output_mask=
                        interaction.convolution.execution_output_mask_ir_mul();
                    const SymmetrixJitMH1CudaSplineV5 radial_packet{
                        sizeof(SymmetrixJitMH1CudaSplineV5),
                        static_cast<std::uint32_t>(
                            pair_spline.edge_type_count()),
                        static_cast<std::uint32_t>(
                            pair_spline.interval_count()),
                        static_cast<std::uint32_t>(
                            pair_spline.function_count()),
                        pair_spline.spline_h(),pair_spline.spline_x0(),
                        pair_spline.coefficient_data()};
                    const SymmetrixJitMH1CudaSplineRForwardArgsV5 args{
                        sizeof(SymmetrixJitMH1CudaSplineRForwardArgsV5),
                        static_cast<std::uint32_t>(layer),
                        static_cast<std::uint32_t>(spline_type_count),0u,
                        num_nodes,edges,
                        reinterpret_cast<const std::int32_t*>(spline_node_types.data()),
                        reinterpret_cast<const std::int32_t*>(num_neigh.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_offsets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(spline_neigh_types.data()),
                        distances.data(),
                        radial_packet,edge_harmonics.data(),
                        state.execution_input_ir_mul.data(),output_mask.data(),
                        state.densities.data(),
                        state.execution_output_ir_mul.data()};
                    Kokkos::DefaultExecutionSpace execution_space;
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v4->launch_spline_r_forward(
                            &args,execution_mh1_device_stream(execution_space),
                            execution_mh1_persistent_blocks()),
                        "Launching generated Execution MH-1 spline R forward");
                    ++execution_mh1_generated_forward_launches;
                }
#endif
            }
            if(direct_device_spline_forward) {
                ensure_view(state.execution_input_ir_mul,
                    state.execution_input_ir_mul_storage,num_nodes,up_width);
                ensure_view(state.execution_output_ir_mul,
                    state.execution_output_ir_mul_storage,
                    num_nodes,message_width);
                if(!generated_node_program) {
                    const auto input_mul_to_ir=
                        interaction.convolution.execution_input_1_mul_to_ir();
                    auto input_ir_mul=state.execution_input_ir_mul;
                    Kokkos::parallel_for(
                        "portable MH-1 spline input mul-ir to ir-mul",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,up_width}),
                        KOKKOS_LAMBDA(int node,int mul_ir) {
                            input_ir_mul(node,input_mul_to_ir(mul_ir))=
                                up(node,mul_ir);
                        });
                }
                if(layer==0)
                    interaction.pair_spline.prepare_evaluation_points(
                        distances,execution_mh1_spline_intervals,
                        execution_mh1_spline_coordinates);
                ordered_kokkos_deep_copy(
                    state.execution_output_ir_mul,Precision(0));
                const bool dispatched=interaction.convolution
                    .try_evaluate_execution_spline_uvu_from_nodes(
                        state.execution_input_ir_mul,neigh_indices,local_targets,
                        execution_graph_receivers,local_offsets,
                        spline_neigh_types,spline_node_types,distances,
                        execution_mh1_spline_intervals,
                        execution_mh1_spline_coordinates,
                        spline_type_count,
                        interaction.pair_spline,edge_harmonics,
                        state.execution_output_ir_mul,state.densities);
                if(!dispatched)
                    throw std::logic_error(
                        "Qualified MH-1 direct spline UVU forward did not dispatch.");
                const auto output_mul_to_ir=
                    interaction.convolution.execution_output_mul_to_ir();
                auto output_ir_mul=state.execution_output_ir_mul;
                Kokkos::parallel_for(
                    "portable MH-1 spline output ir-mul to mul-ir",
                    Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                        {0,0},{num_nodes,message_width}),
                    KOKKOS_LAMBDA(int node,int mul_ir) {
                        messages(node,mul_ir)=output_ir_mul(
                            node,output_mul_to_ir(mul_ir));
                    });
            }
            if(!generated_conditioning&&!generated_spline_forward
                &&!generated_device_spline_forward
                &&!direct_device_spline_forward)
            for(int first_edge=0;first_edge<edges;first_edge+=streamed_edge_block_size) {
                const int samples=std::min(streamed_edge_block_size,edges-first_edge);
                if(!spline_layer&&(!execution_layer||identity_prefix))
                    ensure_view(state.convolution_contributions,
                        state.convolution_contributions_storage,
                        samples,convolution_width);
                if(!spline_layer&&!execution_layer)
                    ensure_view(state.density_contributions,
                        state.density_contributions_storage,samples,density_width);
                if(!spline_layer&&!execution_layer) {
                    auto convolution_contributions=
                        state.convolution_contributions;
                    auto density_contributions=state.density_contributions;
                    Kokkos::parallel_for(
                        "stream nonlinear edge conditioning",samples,
                        KOKKOS_LAMBDA(int local_edge) {
                            const int edge=first_edge+local_edge;
                            const int source_type=neigh_types(edge);
                            const int target_type=
                                node_types(local_targets(edge));
                            for(int column=0;column<convolution_width;++column)
                                convolution_contributions(local_edge,column)=
                                    convolution_source(source_type,column)
                                    +convolution_target(target_type,column);
                            for(int column=0;column<density_width;++column)
                                density_contributions(local_edge,column)=
                                    density_source(source_type,column)
                                    +density_target(target_type,column);
                        });
                } else if(!spline_layer&&identity_prefix) {
                    auto convolution_contributions=
                        state.convolution_contributions;
                    Kokkos::parallel_for(
                        "Execution MH-1 identity-prefix conditioning",samples,
                        KOKKOS_LAMBDA(int local_edge) {
                            const int edge=first_edge+local_edge;
                            const int source_type=neigh_types(edge);
                            const int target_type=
                                node_types(local_targets(edge));
                            for(int column=0;column<convolution_width;++column)
                                convolution_contributions(local_edge,column)=
                                    convolution_source(source_type,column)
                                    +convolution_target(target_type,column);
                        });
                }
                auto radial_block=Kokkos::subview(
                    radial,std::make_pair(first_edge,first_edge+samples),Kokkos::ALL);
                auto harmonics_block=Kokkos::subview(
                    edge_harmonics,std::make_pair(first_edge,first_edge+samples),Kokkos::ALL);
                if(execution_layer&&!spline_layer) {
                    const int block=first_edge/streamed_edge_block_size;
                    const int receiver_count=
                        execution_block_receiver_counts_host.at(block);
                    auto active_receivers=Kokkos::subview(
                        execution_block_receivers,
                        std::make_pair(first_edge,first_edge+receiver_count));
                    Kokkos::View<const Precision**,Kokkos::LayoutRight>
                        edge_linear_contribution;
                    if(identity_prefix&&!generated_graphwide)
                        edge_linear_contribution=state.convolution_contributions;
                    if(generated_graphwide) {
                        state.execution_embedding=Kokkos::subview(
                            state.execution_graph_embedding,
                            std::make_pair(first_edge,first_edge+samples),
                            Kokkos::ALL);
                        if(identity_prefix) {
                            auto fixed_block=Kokkos::subview(
                                state.execution_graph_fixed_contribution,
                                std::make_pair(first_edge,first_edge+samples),
                                Kokkos::ALL);
                            auto contributions=state.convolution_contributions;
                            Kokkos::parallel_for(
                                "Execution MH-1 retain graph fixed contribution",
                                Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                    {0,0},{samples,convolution_width}),
                                KOKKOS_LAMBDA(int edge,int column) {
                                    fixed_block(edge,column)=
                                        contributions(edge,column);
                                });
                            edge_linear_contribution=fixed_block;
                        }
                    } else {
                        ensure_view(
                            state.execution_embedding,state.execution_embedding_storage,
                            samples,embedding_width);
                    }
                    if(identity_prefix)
                        interaction.convolution_weights
                            .evaluate_conditioned_prefix(
                                radial_block,state.convolution_contributions,
                                state.execution_embedding);
                    else
                        interaction.convolution_weights
                            .evaluate_conditioned_prefix_indexed(
                                radial_block,neigh_types,local_targets,node_types,
                                first_edge,convolution_source,
                                convolution_target,state.execution_embedding);
                    bool dispatched=generated_graphwide;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                    if constexpr(std::is_same_v<Precision,float>
                        &&device_execution_space<
                            Kokkos::DefaultExecutionSpace>) {
                        if(generated_execution_layer&&!generated_graphwide
                            &&jit_mh1_cuda_plugin_ready()) {
                            std::uint32_t flags=0;
                            if(!apply_cutoff)
                                flags|=
                                    SYMMETRIX_JIT_MH1_CUDA_APPLY_EDGE_CUTOFF_V3;
                            const auto linear_bias=interaction.convolution_weights
                                .final_linear_bias();
                            if(linear_bias.extent(0)!=0)
                                flags|=
                                    SYMMETRIX_JIT_MH1_CUDA_HAS_LINEAR_BIAS_V3;
                            if(edge_linear_contribution.size()!=0)
                                flags|=
                                    SYMMETRIX_JIT_MH1_CUDA_HAS_FIXED_CONTRIBUTION_V3;
                            const auto linear_weight=interaction.convolution_weights
                                .final_linear_weight_phi_major(num_bessel);
                            const auto output_mask=
                                interaction.convolution.execution_output_mask();
                            const SymmetrixJitMH1CudaForwardArgsV3 args{
                                sizeof(SymmetrixJitMH1CudaForwardArgsV3),
                                static_cast<std::uint32_t>(layer),flags,
                                static_cast<std::uint32_t>(receiver_count),
                                num_nodes,edges,first_edge,samples,
                                reinterpret_cast<const std::int32_t*>(
                                    neigh_indices.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    active_receivers.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    local_offsets.data()),
                                state.execution_embedding.data(),linear_weight.data(),
                                linear_bias.data(),edge_linear_contribution.data(),
                                harmonics_block.data(),cutoffs.data(),
                                state.up.data(),output_mask.data(),
                                state.messages.data(),
                                };
                            // Kokkos::Cuda's default instance and the surrounding
                            // unqualified Kokkos launches share the singleton stream.
                            Kokkos::DefaultExecutionSpace execution_space;
                            ExecutionMH1CudaDeviceGuard device_guard(
                                execution_mh1_device_ordinal(execution_space));
                            const int persistent_blocks=
                                execution_mh1_persistent_blocks();
                            const auto& launches=jit_mh1_cuda_plugin
                                ->descriptor().launches[layer];
                            check_execution_mh1_cuda_status(
                                launches.forward_launch(
                                    &args,execution_mh1_device_stream(
                                        execution_space),
                                    persistent_blocks),
                                "Launching the Execution MH-1 CUDA forward plugin");
                            ++execution_mh1_generated_forward_launches;
                            dispatched=true;
                        }
                    }
                    else
#endif
                    if constexpr(std::is_same_v<Precision,float>) {
                        if(generated_execution_layer&&!generated_graphwide
                            &&jit_mh1_host_plugin_ready()) {
                            std::uint32_t flags=0;
                            if(!apply_cutoff)
                                flags|=SYMMETRIX_JIT_MH1_HOST_APPLY_EDGE_CUTOFF_V3;
                            const auto linear_bias=interaction.convolution_weights
                                .final_linear_bias();
                            if(linear_bias.extent(0)!=0)
                                flags|=SYMMETRIX_JIT_MH1_HOST_HAS_LINEAR_BIAS_V3;
                            if(edge_linear_contribution.size()!=0)
                                flags|=
                                    SYMMETRIX_JIT_MH1_HOST_HAS_FIXED_CONTRIBUTION_V3;
                            const auto linear_weight=interaction.convolution_weights
                                .final_linear_weight(num_bessel);
                            const auto output_mask=
                                interaction.convolution.execution_output_mask();
                            const SymmetrixJitMH1HostForwardArgsV3 args{
                                sizeof(SymmetrixJitMH1HostForwardArgsV3),
                                static_cast<std::uint32_t>(layer),flags,0u,
                                num_nodes,edges,first_edge,samples,
                                reinterpret_cast<const std::int32_t*>(
                                    neigh_indices.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    local_targets.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    local_offsets.data()),
                                state.execution_embedding.data(),linear_weight.data(),
                                linear_bias.data(),edge_linear_contribution.data(),
                                harmonics_block.data(),cutoffs.data(),
                                output_mask.data(),state.up.data(),state.messages.data()};
                            const auto owner=jit_mh1_host_plugin
                                ->descriptor().forward_owner;
                            Kokkos::parallel_for(
                                "ExecutionMH1HostPlugin::forward",receiver_count,
                                [=](int owner_index) {
                                    owner(&args,active_receivers(owner_index));
                                });
                            ++execution_mh1_generated_forward_launches;
                            dispatched=true;
                        }
                    }
                    if(!dispatched)
                        dispatched=interaction.convolution
                        .try_evaluate_execution_uvu_from_nodes(
                            state.up,neigh_indices,local_targets,active_receivers,
                            local_offsets,
                            first_edge,state.execution_embedding,
                            interaction.convolution_weights
                                .final_linear_weight(num_bessel),
                            interaction.convolution_weights.final_linear_bias(),
                            edge_linear_contribution,
                            harmonics_block,cutoffs,!apply_cutoff,state.messages);
                    if(!dispatched)
                        throw std::logic_error(
                            "Qualified MH-1 Execution UVU forward did not dispatch.");
                } else {
                    ensure_view(state.weights,state.weights_storage,
                        samples,weight_width);
                    if(spline_layer) {
                        const auto pair_spline=interaction.pair_spline;
                        const int type_count=spline_type_count;
                        auto weights=state.weights;
                        Kokkos::parallel_for(
                            "MH-1 pair spline R1 weights",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{samples,weight_width}),
                            KOKKOS_LAMBDA(int local_edge,int function) {
                                const int edge=first_edge+local_edge;
                                const int pair=spline_neigh_types(edge)*type_count
                                    +spline_node_types(local_targets(edge));
                                weights(local_edge,function)=
                                    distances(edge)<spline_cutoff
                                        ?pair_spline.evaluate_function(
                                            pair,distances(edge),function)
                                        :Precision(0);
                            });
                    } else {
                        ensure_view(state.raw_weights,state.raw_weights_storage,
                            samples,weight_width);
                        interaction.convolution_weights.evaluate_conditioned(
                            radial_block,state.convolution_contributions,
                            state.raw_weights);
                        ordered_kokkos_deep_copy(state.weights,state.raw_weights);
                        if(!apply_cutoff) {
                            auto weights=state.weights;
                            Kokkos::parallel_for(
                                "stream nonlinear weight cutoff",weights.size(),
                                KOKKOS_LAMBDA(std::size_t flat) {
                                    const std::size_t local_edge=
                                        flat/weights.extent(1);
                                    weights(local_edge,flat%weights.extent(1))
                                        *=local_cutoffs(first_edge+local_edge);
                                });
                        }
                    }
                    ensure_view(state.edge_up,state.edge_up_storage,samples,up_width);
                    auto edge_up=state.edge_up;
                    Kokkos::parallel_for(
                        "stream nonlinear gather edge up",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{samples,up_width}),
                        KOKKOS_LAMBDA(int local_edge,int k) {
                            edge_up(local_edge,k)=
                                up(source_rows(first_edge+local_edge),k);
                        });
                    ensure_view(state.edge_messages,state.edge_messages_storage,
                        samples,message_width);
                    interaction.convolution.evaluate(
                        state.edge_up,harmonics_block,state.weights,
                        state.edge_messages);
                    auto edge_messages=state.edge_messages;
                    Kokkos::parallel_for(
                        "stream nonlinear gather messages",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,message_width}),
                        KOKKOS_LAMBDA(int node,int k) {
                            const int begin=local_offsets(node)>first_edge
                                ?local_offsets(node):first_edge;
                            const int block_end=first_edge+samples;
                            const int end=local_offsets(node+1)<block_end
                                ?local_offsets(node+1):block_end;
                            Precision value=Precision(0);
                            for(int edge=begin;edge<end;++edge)
                                value+=edge_messages(edge-first_edge,k);
                            messages(node,k)+=value;
                        });
                }
                ensure_view(state.density_matrix,state.density_matrix_storage,samples,1);
                if(spline_layer) {
                    const auto pair_spline=interaction.pair_spline;
                    const int density_function=interaction.pair_spline_weight_count;
                    const int type_count=spline_type_count;
                    auto density_matrix=state.density_matrix;
                    Kokkos::parallel_for(
                        "MH-1 pair spline R1 density",samples,
                        KOKKOS_LAMBDA(int local_edge) {
                            const int edge=first_edge+local_edge;
                            const int pair=spline_neigh_types(edge)*type_count
                                +spline_node_types(local_targets(edge));
                            density_matrix(local_edge,0)=
                                distances(edge)<spline_cutoff
                                    ?pair_spline.evaluate_function(
                                        pair,distances(edge),density_function)
                                    :Precision(0);
                        });
                } else if(execution_layer)
                    interaction.density.evaluate_conditioned_indexed(
                        radial_block,neigh_types,local_targets,node_types,
                        first_edge,density_source,density_target,
                        state.density_matrix);
                else
                    interaction.density.evaluate_conditioned(
                        radial_block,state.density_contributions,
                        state.density_matrix);
                auto density_matrix=state.density_matrix;
                if(execution_layer) {
                    const int block=first_edge/streamed_edge_block_size;
                    const int receiver_count=
                        execution_block_receiver_counts_host.at(block);
                    auto active_receivers=Kokkos::subview(
                        execution_block_receivers,
                        std::make_pair(first_edge,first_edge+receiver_count));
                    Kokkos::parallel_for(
                    "stream nonlinear gather density",receiver_count,
                    KOKKOS_LAMBDA(int owner) {
                        const int node=active_receivers(owner);
                        const int begin=local_offsets(node)>first_edge
                            ?local_offsets(node):first_edge;
                        const int block_end=first_edge+samples;
                        const int end=local_offsets(node+1)<block_end
                            ?local_offsets(node+1):block_end;
                        Precision value=Precision(0);
                        for(int edge=begin;edge<end;++edge) {
                            const Precision raw=density_matrix(edge-first_edge,0);
                            value+=spline_layer?raw:Kokkos::tanh(raw*raw)
                                *(embed_cutoff?Precision(1):local_cutoffs(edge));
                        }
                        densities(node)+=value;
                    });
                } else {
                    Kokkos::parallel_for(
                    "stream nonlinear gather density",num_nodes,
                    KOKKOS_LAMBDA(int node) {
                        const int begin=local_offsets(node)>first_edge
                            ?local_offsets(node):first_edge;
                        const int block_end=first_edge+samples;
                        const int end=local_offsets(node+1)<block_end
                            ?local_offsets(node+1):block_end;
                        Precision value=Precision(0);
                        for(int edge=begin;edge<end;++edge) {
                            const Precision raw=density_matrix(edge-first_edge,0);
                            value+=spline_layer?raw:Kokkos::tanh(raw*raw)
                                *(embed_cutoff?Precision(1):local_cutoffs(edge));
                        }
                        densities(node)+=value;
                    });
                }
            }
            if(generated_graphwide) {
                Kokkos::View<const Precision**,Kokkos::LayoutRight>
                    graph_fixed_contribution;
                if(identity_prefix)
                    graph_fixed_contribution=
                        state.execution_graph_fixed_contribution;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(std::is_same_v<Precision,float>
                    &&device_execution_space<
                        Kokkos::DefaultExecutionSpace>) {
                    std::uint32_t flags=0;
                    if(!apply_cutoff)
                        flags|=
                            SYMMETRIX_JIT_MH1_CUDA_APPLY_EDGE_CUTOFF_V3;
                    const auto linear_bias=interaction.convolution_weights
                        .final_linear_bias();
                    if(linear_bias.extent(0)!=0)
                        flags|=
                            SYMMETRIX_JIT_MH1_CUDA_HAS_LINEAR_BIAS_V3;
                    if(graph_fixed_contribution.size()!=0)
                        flags|=
                            SYMMETRIX_JIT_MH1_CUDA_HAS_FIXED_CONTRIBUTION_V3;
                    const auto linear_weight=interaction.convolution_weights
                        .final_linear_weight_phi_major(num_bessel);
                    const auto output_mask=interaction.convolution
                        .execution_output_mask_ir_mul();
                    const SymmetrixJitMH1CudaForwardArgsV3 args{
                        sizeof(SymmetrixJitMH1CudaForwardArgsV3),
                        static_cast<std::uint32_t>(layer),flags,
                        static_cast<std::uint32_t>(execution_graph_receiver_count),
                        num_nodes,edges,0,edges,
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_receivers.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_offsets.data()),
                        state.execution_graph_embedding.data(),linear_weight.data(),
                        linear_bias.data(),graph_fixed_contribution.data(),
                        edge_harmonics.data(),cutoffs.data(),
                        state.execution_input_ir_mul.data(),output_mask.data(),
                        state.execution_output_ir_mul.data(),
                        };
                    Kokkos::DefaultExecutionSpace execution_space;
                    ExecutionMH1CudaDeviceGuard device_guard(
                        execution_mh1_device_ordinal(execution_space));
                    const int persistent_blocks=execution_mh1_persistent_blocks();
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v5_ready()
                            ?jit_mh1_cuda_plugin_v4->launch_forward(
                                &args,execution_mh1_device_stream(
                                    execution_space),
                                persistent_blocks)
                            :jit_mh1_cuda_plugin->descriptor()
                                .launches[layer].forward_launch(
                                    &args,execution_mh1_device_stream(
                                        execution_space),
                                    persistent_blocks),
                        "Launching graph-wide Execution MH-1 CUDA forward plugin");
                    ++execution_mh1_generated_forward_launches;
                }
                else
#endif
                if constexpr(std::is_same_v<Precision,float>) {
                    std::uint32_t flags=0;
                    if(!apply_cutoff)
                        flags|=SYMMETRIX_JIT_MH1_HOST_APPLY_EDGE_CUTOFF_V3;
                    const auto linear_bias=interaction.convolution_weights
                        .final_linear_bias();
                    if(linear_bias.extent(0)!=0)
                        flags|=SYMMETRIX_JIT_MH1_HOST_HAS_LINEAR_BIAS_V3;
                    if(graph_fixed_contribution.size()!=0)
                        flags|=
                            SYMMETRIX_JIT_MH1_HOST_HAS_FIXED_CONTRIBUTION_V3;
                    const auto linear_weight=jit_mh1_host_plugin_v7_ready()
                        ?interaction.convolution_weights
                            .final_linear_weight_phi_major(num_bessel)
                        :interaction.convolution_weights
                            .final_linear_weight(num_bessel);
                    const auto output_mask=interaction.convolution
                        .execution_output_mask_ir_mul();
                    const SymmetrixJitMH1HostForwardArgsV3 args{
                        sizeof(SymmetrixJitMH1HostForwardArgsV3),
                        static_cast<std::uint32_t>(layer),flags,0u,
                        num_nodes,edges,0,edges,
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_offsets.data()),
                        state.execution_graph_embedding.data(),linear_weight.data(),
                        linear_bias.data(),graph_fixed_contribution.data(),
                        edge_harmonics.data(),cutoffs.data(),output_mask.data(),
                        state.execution_input_ir_mul.data(),
                        state.execution_output_ir_mul.data()};
                    const auto owner=mh1_host_view.node_programs_ready()
                        ?mh1_host_view.forward_owner
                        :jit_mh1_host_plugin->descriptor().forward_owner;
                    auto graph_receivers=execution_graph_receivers;
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPlugin::graph_forward",
                        execution_graph_receiver_count,
                        [=](int owner_index) {
                            owner(&args,graph_receivers(owner_index));
                        });
                    ++execution_mh1_generated_forward_launches;
                }
                if(generated_node_program)
                    state.messages=state.execution_output_ir_mul;
                else {
                    const auto output_mul_to_ir=
                        interaction.convolution.execution_output_mul_to_ir();
                    auto output_ir_mul=state.execution_output_ir_mul;
                    Kokkos::parallel_for(
                        "Execution MH-1 output ir-mul to mul-ir",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,message_width}),
                        KOKKOS_LAMBDA(int node,int mul_ir) {
                            messages(node,mul_ir)=
                                output_ir_mul(node,output_mul_to_ir(mul_ir));
                        });
                }
            }
            if(uses_prepared_execution(streamed_edges))
                ++factorized_forward_evaluations;
        }
        }

        if(shared_host_pair_spline_node_adapter) {
            ensure_view(state.execution_output_ir_mul,
                state.execution_output_ir_mul_storage,num_nodes,message_width);
            const auto output_mul_to_ir=
                interaction.convolution.execution_output_mul_to_ir();
            auto output_mul_ir=state.messages;
            auto output_ir_mul=state.execution_output_ir_mul;
            Kokkos::parallel_for(
                "Execution MH-1 pair spline output mul-ir to shared ir-mul",
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                    {0,0},{num_nodes,message_width}),
                KOKKOS_LAMBDA(int node,int mul_ir) {
                    output_ir_mul(node,output_mul_to_ir(mul_ir))=
                        output_mul_ir(node,mul_ir);
                });
            state.messages=state.execution_output_ir_mul;
        } else if(generated_device_spline_node_adapter&&!use_pair_spline) {
            const auto output_mul_to_ir=
                interaction.convolution.execution_output_mul_to_ir();
            auto output_mul_ir=state.messages;
            auto output_ir_mul=state.execution_output_ir_mul;
            Kokkos::parallel_for(
                "Execution MH-1 spline device output mul-ir to ir-mul",
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                    {0,0},{num_nodes,message_width}),
                KOKKOS_LAMBDA(int node,int mul_ir) {
                    output_ir_mul(node,output_mul_to_ir(mul_ir))=
                        output_mul_ir(node,mul_ir);
                });
        }
        ScopedKokkosProfileRegion profile(
            stage_description.node_forward(stage).data());
        auto densities=state.densities;
        if(!generated_node_program) {
            ensure_view(state.residual,state.residual_storage,num_nodes,res_width);
            ensure_view(state.skip,state.skip_storage,num_nodes,skip_width);
            const auto local_up=Kokkos::subview(state.up,receivers,Kokkos::ALL);
            if(uses_packed_node_linears())
                interaction.linear_res.evaluate_to_packed(
                    local_up,state.residual,false);
            else interaction.linear_res.evaluate(local_up,state.residual);
            interaction.skip.evaluate(features,state.skip);
        }
        if(generated_node_program) {
            ensure_view(state.output,state.output_storage,num_nodes,
                products[layer].output_dimension());
            const auto& runtime=execution_mh1_node_runtime.at(layer);
            if(runtime.retained_pre_gate_dimension>0)
                ensure_view(state.pre_gate,state.pre_gate_storage,num_nodes,
                    runtime.retained_pre_gate_dimension);
            else state.pre_gate={};
            if(shared_product_program
                &&runtime.retained_interaction_output_dimension>0)
                ensure_view(state.interaction_output,
                    state.interaction_output_storage,num_nodes,output_width);
            else if(runtime.retained_interaction_output_dimension>0)
                ensure_view(state.interaction_output,
                    state.interaction_output_storage,num_nodes,
                    runtime.retained_interaction_output_dimension);
            else state.interaction_output={};
            if(shared_product_program) {
                state.contraction_output={};
                state.contraction_output_storage={};
                state.contraction_output_adjoint={};
                state.contraction_output_adjoint_storage={};
                state.interaction_output_adj={};
                state.interaction_output_adj_storage={};
                ensure_view(state.agnostic_elements,
                    state.agnostic_elements_storage,num_nodes);
                ordered_kokkos_deep_copy(state.agnostic_elements,0);
            }
            const auto node_up=(generated_device_spline_node_adapter
                    ||shared_host_pair_spline_node_adapter)
                ?state.execution_input_ir_mul:state.up;
            const auto node_messages=(generated_device_spline_node_adapter
                    ||shared_host_pair_spline_node_adapter)
                ?state.execution_output_ir_mul:state.messages;
            Precision* retained_output=nullptr;
            if(retain_layer_features) {
                const int layers=static_cast<int>(interactions.size());
                if(static_cast<int>(retained_layer_features.size())!=layers)
                    retained_layer_features.assign(
                        static_cast<std::size_t>(layers),{});
                auto& retained=retained_layer_features.at(
                    static_cast<std::size_t>(layer));
                if(retained.extent(0)!=static_cast<std::size_t>(num_nodes)
                    ||retained.extent(1)!=
                        static_cast<std::size_t>(layer_output_width))
                    retained=Kokkos::View<Precision**,Kokkos::LayoutRight>(
                        "mh1 retained layer features",num_nodes,
                        layer_output_width);
                retained_output=retained.data();
            }
            const SymmetrixJitMH1HostNodeForwardArgsV4 host_args{
                sizeof(SymmetrixJitMH1HostNodeForwardArgsV4),
                static_cast<std::uint32_t>(layer),
                SYMMETRIX_JIT_MH1_HOST_NODE_POST_FORWARD_V4,0u,num_nodes,
                reinterpret_cast<const std::int32_t*>(product_elements.data()),
                reinterpret_cast<const float*>(state.densities.data()),
                reinterpret_cast<const float*>(runtime.linear_parameters.data()),
                reinterpret_cast<const float*>(runtime.product_parameters.data()),
                reinterpret_cast<const float*>(runtime.readout_parameters.data()),
                layer==0?nullptr:reinterpret_cast<const float*>(features.data()),
                reinterpret_cast<const float*>(node_up.data()),
                reinterpret_cast<const float*>(node_messages.data()),nullptr,
                reinterpret_cast<float*>(state.output.data()),
                reinterpret_cast<float*>(readout_contribution.data()),
                reinterpret_cast<float*>(runtime.arena.data()),
                reinterpret_cast<float*>(retained_output)};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
                Kokkos::DefaultExecutionSpace execution_space;
                const int persistent_blocks=execution_mh1_persistent_blocks();
                auto* retained_pre_gate=runtime.retained_pre_gate_dimension>0
                    ?reinterpret_cast<float*>(state.pre_gate.data()):nullptr;
                auto* retained_interaction_output=
                    runtime.retained_interaction_output_dimension>0
                        ?reinterpret_cast<float*>(
                            state.interaction_output.data()):nullptr;
                void* stream=execution_mh1_device_stream(execution_space);
                for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                    const int rows=std::min(
                        runtime.tile_rows,num_nodes-first);
                    auto args=device_node_forward_tile_args(
                        host_args,first,rows,input_width,up_width,message_width,
                        layer_output_width,runtime.retained_pre_gate_dimension,
                        runtime.retained_interaction_output_dimension,
                        retained_pre_gate,retained_interaction_output,
                        sizeof(Precision));
                    if(shared_device_product_program) {
                        const auto product_profile_name=stage_description.substage(
                            SubstageKind::product,stage,"forward");
                        ScopedKokkosProfileRegion product_profile(
                            product_profile_name.c_str());
                        auto& product_artifact=
                            execution_mh1_product_artifacts.at(layer);
                        const auto weights=
                            products[layer].runtime_compiled_coefficients();
                        const int product_channels=weights.extent_int(2);
                        const auto contracted_offset=output_width
                            +(layer==0?input_width:0)+layer_output_width;
                        auto external_args=args;
                        external_args.contraction_output=
                            reinterpret_cast<const float*>(
                                reinterpret_cast<Precision*>(args.node_arena)
                                    +contracted_offset);
                        external_args.phase=0u;
                        check_execution_mh1_cuda_status(
                            jit_mh1_cuda_plugin_v4
                                ->launch_split_forward(
                                    &external_args,stream,persistent_blocks,
                                    runtime.vendor_dense_parameters.data()),
                            "Launching Execution MH-1 device product pre-forward");
                        SymmetrixJitM0ArgsV2 product_args{{
                            sizeof(SymmetrixJitM0ArgsV1),0u,rows,
                            product_channels,0,state.agnostic_elements.data()+first,
                            args.node_arena,weights.data(),nullptr,
                            reinterpret_cast<Precision*>(args.node_arena)
                                +contracted_offset,nullptr,nullptr},
                            runtime.arena_dimension,runtime.arena_dimension,
                            runtime.arena_dimension,runtime.arena_dimension};
                        const auto ceil_div=[](const std::int64_t value,
                                               const std::int64_t divisor) {
                            return (value+divisor-1)/divisor;
                        };
                        product_artifact.forward_logical_tiles=
                            ceil_div(product_channels,product_artifact.channel_tile)
                            *ceil_div(rows,product_artifact.forward_node_tile)
                            *ceil_div(product_artifact.output_components,
                                product_artifact.forward_component_tile);
                        product_artifact.forward_required_blocks=ceil_div(
                            product_artifact.forward_logical_tiles,
                            product_artifact.logical_tiles_per_block);
                        product_artifact.forward_realized_blocks=std::min(
                            product_artifact.forward_required_blocks,
                            static_cast<std::int64_t>(
                                product_artifact.persistent_blocks));
                        if(product_artifact.kind=="M0")
                            product_artifact.device_module->launch_m0_forward_strided(
                                product_args,stream,
                                product_artifact.persistent_blocks);
                        else product_artifact.device_module->launch_m1_forward_strided(
                            product_args,stream,
                            product_artifact.persistent_blocks);
                        ++product_artifact.forward_launch_count;
                        external_args.phase=1u;
                        {
                            const auto readout_profile_name=stage_description.substage(
                                SubstageKind::readout,stage,"forward");
                            ScopedKokkosProfileRegion readout_profile(
                                readout_profile_name.c_str());
                            check_execution_mh1_cuda_status(
                                jit_mh1_cuda_plugin_v4
                                    ->launch_split_forward(
                                        &external_args,stream,persistent_blocks,
                                        runtime.vendor_dense_parameters.data()),
                                "Launching Execution MH-1 device product post-forward");
                        }
                        continue;
                    }
                    const auto readout_profile_name=stage_description.substage(
                        SubstageKind::readout,stage,"forward");
                    ScopedKokkosProfileRegion readout_profile(
                        readout_profile_name.c_str());
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v4->launch_node_forward(
                            &args,execution_mh1_device_stream(execution_space),
                            persistent_blocks),
                        "Launching Execution MH-1 v4 CUDA node post-forward");
                }
            } else
#endif
            {
                if(shared_host_product_program) {
                const auto& split=jit_mh1_host_plugin_v7->descriptor()
                    .node_programs[layer];
                auto& product_artifact=execution_mh1_product_artifacts.at(layer);
                const auto& product_descriptor=product_artifact.host_plugin->descriptor();
                const int channel_tile=(product_descriptor.capabilities
                        &SYMMETRIX_JIT_M0_HOST_CHANNEL_TILED_OWNER_V1)
                    ?static_cast<int>(product_descriptor.owner_channel_tile):1;
                const std::int64_t channel_tiles=
                    (product_descriptor.channels+channel_tile-1)/channel_tile;
                const auto weights=products[layer].runtime_compiled_coefficients();
                for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                    const int rows=std::min(runtime.tile_rows,num_nodes-first);
                    auto* interaction_output=
                        runtime.retained_interaction_output_dimension>0
                        ?state.interaction_output.data()
                            +static_cast<std::size_t>(first)
                                *split.contraction_input_dimension
                        :runtime.interaction_output.data();
                    const SymmetrixJitMH1HostNodeForwardArgsV7 tile_args{
                        sizeof(SymmetrixJitMH1HostNodeForwardArgsV7),
                        static_cast<std::uint32_t>(layer),0u,0u,rows,
                        reinterpret_cast<const std::int32_t*>(
                            product_elements.data()+first),
                        state.densities.data()+first,runtime.linear_parameters.data(),
                        runtime.readout_parameters.data(),
                        layer==0?nullptr:features.data()
                            +static_cast<std::size_t>(first)*input_width,
                        node_up.data()+static_cast<std::size_t>(first)*up_width,
                        node_messages.data()+static_cast<std::size_t>(first)
                            *message_width,
                        runtime.contraction_output.data(),interaction_output,
                        state.output.data()+static_cast<std::size_t>(first)
                            *layer_output_width,
                        readout_contribution.data()+first,
                        runtime.arena.data()};
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPluginV7::node_pre_product_forward",rows,
                        [=](int node) { split.pre_forward_owner(&tile_args,node); });
                    const SymmetrixJitM0HostArgsV1 product_args{
                        sizeof(SymmetrixJitM0HostArgsV1),0u,rows,
                        product_descriptor.channels,0,
                        state.agnostic_elements.data()+first,
                        interaction_output,
                        weights.data(),nullptr,
                        runtime.contraction_output.data(),
                        nullptr,nullptr};
                    const auto product_owner=product_descriptor.forward_owner;
                    {
                        const auto product_profile_name=stage_description.substage(
                            SubstageKind::product,stage,"forward");
                        ScopedKokkosProfileRegion product_profile(
                            product_profile_name.c_str());
                        Kokkos::parallel_for(
                            "ExecutionMH1SharedProduct::host_forward",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                Kokkos::IndexType<std::int64_t>>(
                                0,static_cast<std::int64_t>(rows)*channel_tiles),
                            [=](std::int64_t owner) {
                                product_owner(&product_args,owner);
                            });
                    }
                    ++product_artifact.forward_launch_count;
                    const auto readout_profile_name=stage_description.substage(
                        SubstageKind::readout,stage,"forward");
                    ScopedKokkosProfileRegion readout_profile(
                        readout_profile_name.c_str());
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPluginV7::node_post_product_forward",rows,
                        [=](int node) { split.post_forward_owner(&tile_args,node); });
                }
                } else {
                    const auto owner=mh1_host_view
                        .node_programs[layer].forward_phases[1].owner;
                    for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                        const int rows=std::min(runtime.tile_rows,num_nodes-first);
                        auto tile_args=host_args;
                        tile_args.num_nodes=rows;
                        tile_args.element_indices+=first;
                        tile_args.node_density+=first;
                        if(tile_args.layer_input!=nullptr)
                            tile_args.layer_input+=static_cast<std::size_t>(first)
                                *input_width;
                        tile_args.up+=static_cast<std::size_t>(first)*up_width;
                        tile_args.messages+=static_cast<std::size_t>(first)
                            *message_width;
                        tile_args.layer_output+=static_cast<std::size_t>(first)
                            *layer_output_width;
                        tile_args.readout_contribution+=first;
                        const auto readout_profile_name=stage_description.substage(
                            SubstageKind::readout,stage,"forward");
                        ScopedKokkosProfileRegion readout_profile(
                            readout_profile_name.c_str());
                        Kokkos::parallel_for(
                            "ExecutionMH1HostPluginV4::node_post_forward",rows,
                            [=](int node) { owner(&tile_args,node); });
                    }
                }
            }
            auto energies=node_energies;
            auto contribution=readout_contribution;
            Kokkos::parallel_for(
                "sum generated readout",num_nodes,KOKKOS_LAMBDA(int node) {
                    energies(node)+=contribution(node);
            });
            features=state.output;
            if(shared_product_program)
                retain_layer_output(layer,num_nodes,state.output,true);
            else if(retain_layer_features) {
                // The node-program fallback publishes the composed
                // contraction; the split product arm above publishes the
                // product itself. Only the fallback needs the composition.
                const std::size_t layers=interactions.size();
                if(retained_layer_products.size()!=layers)
                    retained_layer_products.assign(layers,{});
                std::size_t input_width=node_embedding.output_dimension();
                const Precision* input=nullptr;
                if(layer==0) {
                    ensure_view(attrs,attrs_storage,num_nodes,
                        model_num_elements);
                    ordered_kokkos_deep_copy(attrs,Precision(0));
                    symmetrix::mh1_pipeline::mh1_seam_embedding_attributes<
                        Precision>(num_nodes,node_types,indices,attrs,
                        product_elements);
                    auto& embedding_storage=
                        retained_product_embedding_storage;
                    if(embedding_storage.extent(0)
                            !=static_cast<std::size_t>(num_nodes)
                        ||embedding_storage.extent(1)!=input_width)
                        embedding_storage=
                            Kokkos::View<Precision**,Kokkos::LayoutRight>(
                                "mh1 retained product embedding",num_nodes,
                                input_width);
                    auto embedding_values=embedding_storage;
                    node_embedding.evaluate(attrs,embedding_values);
                    input=embedding_values.data();
                } else {
                    const auto& previous=
                        retained_layer_products[
                            static_cast<std::size_t>(layer-1)];
                    input_width=previous.extent(1);
                    input=previous.data();
                }
                materialize_retained_layer_product(layer,num_nodes,
                    state.output.data(),
                    /*contraction_level_major=*/false,input,
                    static_cast<int>(input_width),
                    /*input_ir_mul=*/false);
            }
            continue;
        }

        ensure_view(state.linear_1_output,state.linear_1_output_storage,num_nodes,
            interaction.linear_1.output_dimension());
        ensure_view(state.pre_gate,state.pre_gate_storage,num_nodes,res_width);
        ensure_view(state.gated,state.gated_storage,num_nodes,interaction.gate.output_size);
        ensure_view(state.interaction_output,state.interaction_output_storage,
            num_nodes,output_width);
        bool use_direct_block_major_product_input=false;
        if constexpr(std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>)
            use_direct_block_major_product_input=uses_packed_node_linears()
                &&products[layer].uses_standard_host_plan();
        if(uses_packed_node_linears()) {
            if(packed_spline_messages) {
                interaction.linear_1.evaluate_packed_to_packed(
                    state.messages,state.linear_1_output);
                ensure_view(state.normalization_inverse,
                    state.normalization_inverse_storage,num_nodes);
                auto normalization_inverse=state.normalization_inverse;
                auto densities=state.densities;
                const Precision alpha=interaction.alpha,beta=interaction.beta;
                Kokkos::parallel_for("mh1 packed normalization inverse",num_nodes,
                    KOKKOS_LAMBDA(int node) {
                        normalization_inverse(node)=Precision(1)
                            /(alpha+beta*densities(node));
                    });
            } else
                interaction.linear_1.evaluate_to_packed(
                    state.messages,state.linear_1_output,true,state.densities,
                    interaction.alpha,interaction.beta);
            interaction.gate.evaluate_normalized_to_packed(
                state.linear_1_output,state.residual,
                interaction.linear_res.runtime_active_output_mask(),state.densities,
                interaction.alpha,interaction.beta,state.pre_gate,state.gated,
                !packed_spline_messages,packed_spline_messages
                    ?Kokkos::View<const Precision*>(state.normalization_inverse)
                    :Kokkos::View<const Precision*>());
            if(use_direct_block_major_product_input)
                interaction.linear_2.evaluate_from_packed_to_block_major(
                    state.gated,
                    products[layer].prepare_block_major_input(num_nodes),
                    num_nodes);
            else interaction.linear_2.evaluate_from_packed(
                    state.gated,state.interaction_output);
        } else {
            interaction.linear_1.evaluate(state.messages,state.linear_1_output);
            auto linear_value=state.linear_1_output;
            auto residual=state.residual;
            auto pre_gate=state.pre_gate;
            const Precision alpha=interaction.alpha,beta=interaction.beta;
            symmetrix::mh1_pipeline::mh1_seam_node_program_normalization<Precision>(
                linear_value,residual,densities,alpha,beta,pre_gate);
            interaction.gate.evaluate(state.pre_gate,state.gated);
            interaction.linear_2.evaluate(state.gated,state.interaction_output);
        }
        ensure_view(state.output,state.output_storage,num_nodes,
            products[layer].output_dimension());
        Kokkos::View<const int*> layer_elements=product_elements;
        if(products[layer].is_agnostic()) {
            ensure_view(state.agnostic_elements,state.agnostic_elements_storage,num_nodes);
            ordered_kokkos_deep_copy(state.agnostic_elements,0);
            layer_elements=state.agnostic_elements;
        }
        products[layer].evaluate(
            state.interaction_output,state.skip,layer_elements,state.output,
            execution_graph_generation==0,
            use_direct_block_major_product_input
                ?E3ProductBasisKokkosT<Precision>::InputLayout::block_major
                :E3ProductBasisKokkosT<Precision>::InputLayout::native,
            interaction.skip.active_output_prefix_dimension());
        features=state.output;
        const bool generated_wide_final=generated_node_program
            &&mh1_portable_final_layer_ready_
            &&mh1_family.node_channels==512
            &&layer+1==static_cast<int>(interactions.size());
        if(!generated_wide_final)
            retain_layer_output(
                layer,num_nodes,state.output,generated_node_program);
    }

    for(int layer=0;!generated_node_program
        &&layer<static_cast<int>(readouts.size());++layer) {
        auto& state=states[layer];
        const auto readout_profile_name=stage_description.substage(
            SubstageKind::readout,static_cast<std::size_t>(layer),"forward");
        ScopedKokkosProfileRegion readout_profile(readout_profile_name.c_str());
        const bool portable_final=mh1_portable_final_layer_enabled_
            &&layer+1==static_cast<int>(readouts.size());
        if(portable_final) {
            readouts[layer].evaluate_portable_scalar(
                state.output,readout_contribution);
            ++mh1_portable_final_layer_evaluations_;
        } else readouts[layer].evaluate(state.output,readout_contribution);
        auto energies=node_energies;
        auto contribution=readout_contribution;
        symmetrix::mh1_pipeline::mh1_seam_readout_accumulate<Precision,double>(
            num_nodes,contribution,energies);
        ensure_view(state.layer_adjoint,state.layer_adjoint_storage,num_nodes,
            products[layer].output_dimension());
        if(portable_final)
            readouts[layer].reverse_portable_scalar(
                state.output,scale,state.layer_adjoint);
        else readouts[layer].reverse(state.output,scale,state.layer_adjoint);
    }
    if(generated_node_program)
        for(int layer=0;layer<static_cast<int>(states.size());++layer) {
            auto& state=states[layer];
            ensure_view(state.layer_adjoint,state.layer_adjoint_storage,
                num_nodes,products[layer].output_dimension());
            ordered_kokkos_deep_copy(state.layer_adjoint,Precision(0));
        }
    if(has_layer_product_seed()) {
        // Validate every adopted input before launching reverse work. The
        // actual merge is layer-local below: a successor's generated reverse
        // may initialize its predecessor's adjoint, so preloading every layer
        // here would let that propagation overwrite an external contribution.
        for(int layer=0;layer<static_cast<int>(states.size());++layer) {
            const auto& seed=layer_product_seeds.at(layer);
            if(seed.extent(0)!=static_cast<std::size_t>(num_nodes)
                ||seed.extent(1)!=static_cast<std::size_t>(
                    products[layer].output_dimension()))
                throw std::invalid_argument(
                    "MH-1 layer-product seed dimensions do not match the "
                    "current graph and product output.");
        }
    }
    auto energies=node_energies;
    auto e0=atomic_energies;
    const Precision energy_scale=scale,energy_shift=shift;
    Kokkos::parallel_for("scale nonlinear energies",num_nodes,KOKKOS_LAMBDA(int node) {
        energies(node)=e0(node_types(node))+energy_scale*energies(node)+energy_shift;
    });
    if(forward_only_evaluation_&&!has_zbl) {
        // The caller needs the node energies and the retained layer features
        // only; the reverse pass would produce forces nobody reads. No
        // completed-evaluation token is set, so force and stress reductions
        // refuse this evaluation.
        factorized_execution_space.fence(
            "MH-1 Execution forward-only evaluation");
        return;
    }

    ensure_view(harmonic_adjoints,harmonic_adjoints_storage,edges,num_lm);
    ordered_kokkos_deep_copy(harmonic_adjoints,Precision(0));
    if(use_pair_spline) {
        radial_adjoints={};
        cutoff_adjoints={};
        ensure_view(pair_spline_distance_adjoints,
            pair_spline_distance_adjoints_storage,edges);
        ordered_kokkos_deep_copy(
            pair_spline_distance_adjoints,Precision(0));
        if(generated_device_spline_r_program) {
            ensure_view(node_forces,node_forces_storage,xyz.size());
            ordered_kokkos_deep_copy(node_forces,0.0);
        }
    } else {
        ensure_view(radial_adjoints,radial_adjoints_storage,edges,num_bessel);
        ensure_view(cutoff_adjoints,cutoff_adjoints_storage,edges);
        ordered_kokkos_deep_copy(radial_adjoints,Precision(0));
        ordered_kokkos_deep_copy(cutoff_adjoints,Precision(0));
        pair_spline_distance_adjoints={};
    }
    auto radial_adjoint_values=radial_adjoints;
    auto harmonic_adjoint_values=harmonic_adjoints;
    auto cutoff_adjoint_values=cutoff_adjoints;

    int maximum_up_width=0;
    for(const auto& interaction:interactions)
        maximum_up_width=std::max(maximum_up_width,
            interaction.linear_up.output_dimension());
    const auto reserve=[](auto& storage,const std::size_t extent) {
        if(storage.extent(0)<extent)
            Kokkos::realloc(Kokkos::WithoutInitializing,storage,extent);
    };
    if(generated_node_program) {
        int maximum_message_width=0;
        for(const auto& interaction:interactions) {
            maximum_message_width=std::max(maximum_message_width,
                interaction.convolution.output_dimension());
        }
        for(auto& state:states) {
            if(!generated_device_spline_node_adapter) {
                state.message_adj={};
                state.message_adj_storage={};
                state.up_adj={};
                state.up_adj_storage={};
            }
            state.density_adj={};
            state.density_adj_storage={};
        }
        const bool reuse_message_adjoint=std::all_of(
            execution_mh1_node_runtime.begin(),
            execution_mh1_node_runtime.end(),
            [] (const auto& runtime) { return runtime.reuse_message_adjoint; });
        if(reuse_message_adjoint)
            execution_mh1_message_adjoint_scratch_storage={};
        else reserve(execution_mh1_message_adjoint_scratch_storage,
            static_cast<std::size_t>(num_nodes)*maximum_message_width);
        reserve(execution_mh1_up_adjoint_scratch_storage,
            static_cast<std::size_t>(num_nodes)*maximum_up_width);
        reserve(execution_mh1_density_adjoint_scratch_storage,num_nodes);
    } else {
        execution_mh1_message_adjoint_scratch_storage={};
        execution_mh1_up_adjoint_scratch_storage={};
        execution_mh1_density_adjoint_scratch_storage={};
    }
    for(auto& state:states) {
        state.execution_input_adjoint_ir_mul={};
        state.execution_input_adjoint_ir_mul_storage={};
    }
    if(generated_graphwide_program||generated_spline_r_program
        ||generated_device_spline_node_adapter
        ||shared_host_pair_spline_node_adapter) {
        reserve(execution_mh1_input_adjoint_scratch_storage,
            static_cast<std::size_t>(num_nodes)*maximum_up_width);
    } else execution_mh1_input_adjoint_scratch_storage={};

    layer_product_seed_propagation_valid=false;
    for(int layer=static_cast<int>(interactions.size())-1;layer>=0;--layer) {
        auto& interaction=interactions[layer];
        auto& state=states[layer];
        const auto stage=stage_description.layer_index(
            static_cast<std::size_t>(layer));
        const int input_width=interaction.linear_up.input_dimension();
        const int up_width=interaction.linear_up.output_dimension();
        const int message_width=interaction.convolution.output_dimension();
        const int interaction_width=interaction.linear_2.output_dimension();
        const int layer_output_width=products[layer].output_dimension();
        const int pre_gate_width=state.pre_gate.extent(1);
        const int skip_width=interaction.skip.output_dimension();
        const bool fold_product_seed=
            generated_node_program&&!shared_product_program;
        if(fold_product_seed) {
            if(has_layer_product_seed()
                ||layer_product_seed_propagation_valid)
                fold_layer_product_seed(layer,num_nodes,
                    state.layer_adjoint.data(),/*carrier_level_major=*/false,
                    /*carrier_ir_mul=*/true);
        } else if(has_layer_product_seed())
            add_layer_product_seed(
                layer,num_nodes,state.layer_adjoint,generated_node_program);
        const bool spline_layer=use_pair_spline&&interaction.pair_spline_ready;
        bool packed_spline_messages=false;
        if(generated_spline_r_program&&spline_layer)
            packed_spline_messages=(mh1_host_view
                    .spline_r_programs[layer].flags
                &SYMMETRIX_JIT_MH1_HOST_SPLINE_R_PACKED_FORWARD_MESSAGES_V5)!=0;

        {
        ScopedKokkosProfileRegion profile(
            stage_description.node_reverse(stage).data());
        if(generated_node_program) {
            // The ABI requires a packed row stride, so wrap each flat shared
            // owner with the current layer's exact width.
            const auto& runtime=execution_mh1_node_runtime.at(layer);
            auto node_message_adj=runtime.reuse_message_adjoint
                ?decltype(state.message_adj)(
                    state.execution_output_ir_mul.data(),num_nodes,message_width)
                :decltype(state.message_adj)(
                    execution_mh1_message_adjoint_scratch_storage.data(),
                    num_nodes,message_width);
            Kokkos::View<Precision**,Kokkos::LayoutRight> node_up_adj;
            if(generated_device_spline_node_adapter) {
                ensure_view(
                    state.message_adj,state.message_adj_storage,
                    num_nodes,message_width);
                ensure_view(state.up_adj,state.up_adj_storage,num_nodes,up_width);
                state.execution_input_adjoint_ir_mul=
                    decltype(state.execution_input_adjoint_ir_mul)(
                        execution_mh1_input_adjoint_scratch_storage.data(),
                        num_nodes,up_width);
                node_up_adj=state.execution_input_adjoint_ir_mul;
            } else if(shared_host_pair_spline_node_adapter) {
                ++execution_mh1_up_adjoint_scratch_reuses;
                state.message_adj=node_message_adj;
                state.up_adj=decltype(state.up_adj)(
                    execution_mh1_up_adjoint_scratch_storage.data(),
                    num_nodes,up_width);
                ordered_kokkos_deep_copy(state.up_adj,Precision(0));
                state.execution_input_adjoint_ir_mul=
                    decltype(state.execution_input_adjoint_ir_mul)(
                        execution_mh1_input_adjoint_scratch_storage.data(),
                        num_nodes,up_width);
                ordered_kokkos_deep_copy(
                    state.execution_input_adjoint_ir_mul,Precision(0));
                node_up_adj=state.execution_input_adjoint_ir_mul;
            } else {
                state.message_adj=node_message_adj;
                state.up_adj=decltype(state.up_adj)(
                    execution_mh1_up_adjoint_scratch_storage.data(),
                    num_nodes,up_width);
                node_up_adj=state.up_adj;
            }
            state.density_adj=decltype(state.density_adj)(
                execution_mh1_density_adjoint_scratch_storage.data(),num_nodes);
            auto previous_adjoint=layer==0
                ?Kokkos::View<Precision**,Kokkos::LayoutRight>()
                :states[layer-1].layer_adjoint;
            const auto node_up=(generated_device_spline_node_adapter
                    ||shared_host_pair_spline_node_adapter)
                ?state.execution_input_ir_mul:state.up;
            const auto node_messages=(generated_device_spline_node_adapter
                    ||shared_host_pair_spline_node_adapter)
                ?state.execution_output_ir_mul:state.messages;
            // Product seeds are accumulated above in the owning Kokkos view.
            // Keep the generated-kernel ABI field null so a wide final layer
            // cannot merge the same contribution a second time.
            const Precision* external_product_seed=nullptr;
            const SymmetrixJitMH1HostNodeReverseArgsV4 host_args{
                sizeof(SymmetrixJitMH1HostNodeReverseArgsV4),
                static_cast<std::uint32_t>(layer),
                SYMMETRIX_JIT_MH1_HOST_NODE_POST_REVERSE_V4,0u,
                static_cast<float>(scale),0u,num_nodes,
                reinterpret_cast<const std::int32_t*>(product_elements.data()),
                reinterpret_cast<const float*>(state.densities.data()),
                reinterpret_cast<const float*>(runtime.linear_parameters.data()),
                reinterpret_cast<const float*>(runtime.product_parameters.data()),
                reinterpret_cast<const float*>(runtime.readout_parameters.data()),
                layer==0?nullptr:reinterpret_cast<const float*>(state.input.data()),
                reinterpret_cast<const float*>(node_up.data()),
                reinterpret_cast<const float*>(node_messages.data()),
                reinterpret_cast<const float*>(state.output.data()),
                reinterpret_cast<float*>(runtime.arena.data()),
                reinterpret_cast<float*>(state.layer_adjoint.data()),
                reinterpret_cast<float*>(node_message_adj.data()),
                reinterpret_cast<float*>(node_up_adj.data()),
                layer==0?nullptr:reinterpret_cast<float*>(previous_adjoint.data()),
                reinterpret_cast<float*>(state.density_adj.data()),
                reinterpret_cast<const float*>(external_product_seed)};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
                Kokkos::DefaultExecutionSpace execution_space;
                const int persistent_blocks=execution_mh1_persistent_blocks();
                const auto* retained_pre_gate=
                    runtime.retained_pre_gate_dimension>0
                        ?reinterpret_cast<const float*>(state.pre_gate.data())
                        :nullptr;
                const auto* retained_interaction_output=
                    runtime.retained_interaction_output_dimension>0
                        ?reinterpret_cast<const float*>(
                            state.interaction_output.data()):nullptr;
                void* stream=execution_mh1_device_stream(execution_space);
                for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                    const int rows=std::min(
                        runtime.tile_rows,num_nodes-first);
                    auto args=device_node_reverse_tile_args(
                        host_args,first,rows,input_width,up_width,message_width,
                        layer_output_width,
                        runtime.retained_pre_gate_dimension,
                        runtime.retained_interaction_output_dimension,
                        retained_pre_gate,retained_interaction_output,
                        sizeof(Precision));
                    if(shared_device_product_program) {
                        auto& product_artifact=
                            execution_mh1_product_artifacts.at(layer);
                        const auto weights=
                            products[layer].runtime_compiled_coefficients();
                        const int product_channels=weights.extent_int(2);
                        const auto* interaction_output=
                            runtime.retained_interaction_output_dimension>0
                            ?args.retained_interaction_output:args.node_arena;
                        const auto interaction_stride=
                            runtime.retained_interaction_output_dimension>0
                            ?interaction_width:runtime.arena_dimension;
                        auto external_args=args;
                        external_args.contraction_output=interaction_output;
                        external_args.contraction_output_adjoint=
                            reinterpret_cast<float*>(
                                reinterpret_cast<Precision*>(args.node_arena)
                                    +interaction_width);
                        external_args.phase=2u;
                        {
                            const auto readout_profile_name=stage_description.substage(
                                SubstageKind::readout,stage,"reverse");
                            ScopedKokkosProfileRegion readout_profile(
                                readout_profile_name.c_str());
                            check_execution_mh1_cuda_status(
                                jit_mh1_cuda_plugin_v4
                                    ->launch_split_reverse(
                                        &external_args,stream,persistent_blocks,
                                        runtime.vendor_dense_parameters.data()),
                                "Launching Execution MH-1 device product post-reverse");
                        }
                        SymmetrixJitM0ArgsV2 product_reverse_args{{
                            sizeof(SymmetrixJitM0ArgsV1),0u,rows,
                            product_channels,0,state.agnostic_elements.data()+first,
                            interaction_output,weights.data(),
                            reinterpret_cast<Precision*>(args.node_arena)+interaction_width,
                            nullptr,
                            reinterpret_cast<Precision*>(args.node_arena)
                                +interaction_width+layer_output_width,nullptr},
                            interaction_stride,runtime.arena_dimension,
                            runtime.arena_dimension,runtime.arena_dimension};
                        const auto ceil_div=[](const std::int64_t value,
                                               const std::int64_t divisor) {
                            return (value+divisor-1)/divisor;
                        };
                        product_artifact.reverse_logical_tiles=
                            ceil_div(product_channels,product_artifact.channel_tile)
                            *ceil_div(rows,product_artifact.reverse_node_tile)
                            *ceil_div(product_artifact.input_components,
                                product_artifact.reverse_component_tile);
                        product_artifact.reverse_required_blocks=ceil_div(
                            product_artifact.reverse_logical_tiles,
                            product_artifact.logical_tiles_per_block);
                        product_artifact.reverse_realized_blocks=std::min(
                            product_artifact.reverse_required_blocks,
                            static_cast<std::int64_t>(
                                product_artifact.persistent_blocks));
                        {
                            const auto product_profile_name=stage_description.substage(
                                SubstageKind::product,stage,"reverse");
                            ScopedKokkosProfileRegion product_profile(
                                product_profile_name.c_str());
                            if(product_artifact.kind=="M0")
                                product_artifact.device_module->launch_m0_reverse_strided(
                                    product_reverse_args,stream,
                                    product_artifact.persistent_blocks);
                            else product_artifact.device_module->launch_m1_reverse_strided(
                                product_reverse_args,stream,
                                product_artifact.persistent_blocks);
                        }
                        ++product_artifact.reverse_launch_count;
                        external_args.phase=3u;
                        check_execution_mh1_cuda_status(
                            jit_mh1_cuda_plugin_v4
                                ->launch_split_reverse(
                                    &external_args,stream,persistent_blocks,
                                    runtime.vendor_dense_parameters.data()),
                            "Launching Execution MH-1 device product pre-reverse");
                        continue;
                    }
                    const auto readout_profile_name=stage_description.substage(
                        SubstageKind::readout,stage,"reverse");
                    ScopedKokkosProfileRegion readout_profile(
                        readout_profile_name.c_str());
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v4->launch_node_reverse(
                            &args,execution_mh1_device_stream(execution_space),
                            persistent_blocks),
                        "Launching Execution MH-1 v4 CUDA node post-reverse");
                }
            } else
#endif
            {
                if(shared_host_product_program) {
                const auto& split=jit_mh1_host_plugin_v7->descriptor()
                    .node_programs[layer];
                auto& product_artifact=execution_mh1_product_artifacts.at(layer);
                const auto& product_descriptor=product_artifact.host_plugin->descriptor();
                const int channel_tile=(product_descriptor.capabilities
                        &SYMMETRIX_JIT_M0_HOST_CHANNEL_TILED_OWNER_V1)
                    ?static_cast<int>(product_descriptor.owner_channel_tile):1;
                const std::int64_t channel_tiles=
                    (product_descriptor.channels+channel_tile-1)/channel_tile;
                const auto weights=products[layer].runtime_compiled_coefficients();
                for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                    const int rows=std::min(runtime.tile_rows,num_nodes-first);
                    auto* interaction_output=
                        runtime.retained_interaction_output_dimension>0
                        ?state.interaction_output.data()
                            +static_cast<std::size_t>(first)
                                *split.contraction_input_dimension
                        :runtime.interaction_output.data();
                    if(runtime.retained_interaction_output_dimension==0) {
                        const SymmetrixJitMH1HostNodeForwardArgsV7 recompute_args{
                            sizeof(SymmetrixJitMH1HostNodeForwardArgsV7),
                            static_cast<std::uint32_t>(layer),0u,0u,rows,
                            reinterpret_cast<const std::int32_t*>(
                                product_elements.data()+first),
                            state.densities.data()+first,
                            runtime.linear_parameters.data(),
                            runtime.readout_parameters.data(),
                            layer==0?nullptr:state.input.data()
                                +static_cast<std::size_t>(first)*input_width,
                            node_up.data()+static_cast<std::size_t>(first)*up_width,
                            node_messages.data()+static_cast<std::size_t>(first)
                                *message_width,nullptr,interaction_output,
                            nullptr,nullptr,runtime.arena.data()};
                        Kokkos::parallel_for(
                            "ExecutionMH1HostPluginV7::recompute_product_input",rows,
                            [=](int node) {
                                split.pre_forward_owner(&recompute_args,node);
                            });
                    }
                    const SymmetrixJitM0HostArgsV1 recompute_product_args{
                        sizeof(SymmetrixJitM0HostArgsV1),0u,rows,
                        product_descriptor.channels,0,
                        state.agnostic_elements.data()+first,interaction_output,
                        weights.data(),nullptr,runtime.contraction_output.data(),
                        nullptr,nullptr};
                    const auto product_forward_owner=
                        product_descriptor.forward_owner;
                    {
                        const auto product_profile_name=stage_description.substage(
                            SubstageKind::product,stage,"reverse");
                        ScopedKokkosProfileRegion product_profile(
                            product_profile_name.c_str());
                        Kokkos::parallel_for(
                            "ExecutionMH1SharedProduct::host_reverse_recompute",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                Kokkos::IndexType<std::int64_t>>(
                                0,static_cast<std::int64_t>(rows)*channel_tiles),
                            [=](std::int64_t owner) {
                                product_forward_owner(&recompute_product_args,owner);
                            });
                    }
                    ++product_artifact.forward_launch_count;
                    const SymmetrixJitMH1HostNodeReverseArgsV7 tile_args{
                        sizeof(SymmetrixJitMH1HostNodeReverseArgsV7),
                        static_cast<std::uint32_t>(layer),0u,0u,
                        static_cast<double>(scale),rows,
                        reinterpret_cast<const std::int32_t*>(
                            product_elements.data()+first),
                        state.densities.data()+first,runtime.linear_parameters.data(),
                        runtime.readout_parameters.data(),
                        layer==0?nullptr:state.input.data()
                            +static_cast<std::size_t>(first)*input_width,
                        node_up.data()+static_cast<std::size_t>(first)*up_width,
                        node_messages.data()+static_cast<std::size_t>(first)
                            *message_width,
                        runtime.contraction_output.data(),
                        state.output.data()+static_cast<std::size_t>(first)
                            *layer_output_width,
                        runtime.arena.data(),
                        state.layer_adjoint.data()+static_cast<std::size_t>(first)
                            *layer_output_width,
                        runtime.contraction_adjoint.data(),
                        node_message_adj.data()+static_cast<std::size_t>(first)
                            *message_width,
                        node_up_adj.data()+static_cast<std::size_t>(first)*up_width,
                        layer==0?nullptr:previous_adjoint.data()
                            +static_cast<std::size_t>(first)*input_width,
                        state.density_adj.data()+first};
                    const auto readout_profile_name=stage_description.substage(
                        SubstageKind::readout,stage,"reverse");
                    ScopedKokkosProfileRegion readout_profile(
                        readout_profile_name.c_str());
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPluginV7::node_post_product_reverse",rows,
                        [=](int node) { split.post_reverse_owner(&tile_args,node); });
                    const SymmetrixJitM0HostArgsV1 product_args{
                        sizeof(SymmetrixJitM0HostArgsV1),0u,rows,
                        product_descriptor.channels,0,
                        state.agnostic_elements.data()+first,
                        interaction_output,weights.data(),
                        runtime.contraction_adjoint.data(),nullptr,
                        runtime.interaction_adjoint.data(),
                        nullptr};
                    const auto product_owner=product_descriptor.reverse_owner;
                    {
                        const auto product_profile_name=stage_description.substage(
                            SubstageKind::product,stage,"reverse");
                        ScopedKokkosProfileRegion product_profile(
                            product_profile_name.c_str());
                        Kokkos::parallel_for(
                            "ExecutionMH1SharedProduct::host_reverse",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                Kokkos::IndexType<std::int64_t>>(
                                0,static_cast<std::int64_t>(rows)*channel_tiles),
                            [=](std::int64_t owner) {
                                product_owner(&product_args,owner);
                            });
                    }
                    ++product_artifact.reverse_launch_count;
                    auto pre_args=tile_args;
                    pre_args.contraction_output_adjoint=
                        runtime.interaction_adjoint.data();
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPluginV7::node_pre_product_reverse",rows,
                        [=](int node) { split.pre_reverse_owner(&pre_args,node); });
                }
                // The composed product changes only node-local contraction;
                // the retained graph reverse remains source-owned.
                factorized_source_owned_reverse_used=true;
                } else {
                    const auto owner=mh1_host_view
                        .node_programs[layer].reverse_phases[0].owner;
                    for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                        const int rows=std::min(runtime.tile_rows,num_nodes-first);
                        auto tile_args=host_args;
                        tile_args.num_nodes=rows;
                        tile_args.element_indices+=first;
                        tile_args.node_density+=first;
                        if(tile_args.layer_input!=nullptr)
                            tile_args.layer_input+=static_cast<std::size_t>(first)
                                *input_width;
                        tile_args.up+=static_cast<std::size_t>(first)*up_width;
                        tile_args.messages+=static_cast<std::size_t>(first)
                            *message_width;
                        tile_args.layer_output+=static_cast<std::size_t>(first)
                            *layer_output_width;
                        tile_args.layer_output_adjoint+=
                            static_cast<std::size_t>(first)*layer_output_width;
                        tile_args.message_adjoint+=static_cast<std::size_t>(first)
                            *message_width;
                        tile_args.up_adjoint+=static_cast<std::size_t>(first)
                            *up_width;
                        if(tile_args.layer_input_adjoint!=nullptr)
                            tile_args.layer_input_adjoint+=
                                static_cast<std::size_t>(first)*input_width;
                        tile_args.node_density_adjoint+=first;
                        const auto readout_profile_name=stage_description.substage(
                            SubstageKind::readout,stage,"reverse");
                        ScopedKokkosProfileRegion readout_profile(
                            readout_profile_name.c_str());
                        Kokkos::parallel_for(
                            "ExecutionMH1HostPluginV4::node_post_reverse",rows,
                            [=](int node) { owner(&tile_args,node); });
                    }
                }
            }
            if(generated_device_spline_node_adapter) {
                const auto input_mul_to_ir=
                    interaction.convolution.execution_input_1_mul_to_ir();
                const auto output_mul_to_ir=
                    interaction.convolution.execution_output_mul_to_ir();
                auto input_ir_mul_adjoint=state.execution_input_adjoint_ir_mul;
                auto input_mul_ir_adjoint=state.up_adj;
                auto output_ir_mul_adjoint=node_message_adj;
                auto output_mul_ir_adjoint=state.message_adj;
                Kokkos::parallel_for(
                    "Execution MH-1 spline device node adjoints ir-mul to mul-ir",
                    Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                        {0,0},{num_nodes,std::max(up_width,message_width)}),
                    KOKKOS_LAMBDA(int node,int column) {
                        if(column<up_width)
                            input_mul_ir_adjoint(node,column)=
                                input_ir_mul_adjoint(
                                    node,input_mul_to_ir(column));
                        if(column<message_width)
                            output_mul_ir_adjoint(node,column)=
                                output_ir_mul_adjoint(
                                    node,output_mul_to_ir(column));
                    });
            } else if(shared_host_pair_spline_node_adapter) {
                const auto output_mul_to_ir=
                    interaction.convolution.execution_output_mul_to_ir();
                auto output_ir_mul_adjoint=state.message_adj;
                // The permutation is generally non-identity.  Reuse the
                // forward ir-mul buffer as a distinct destination now that
                // node reverse has consumed its forward messages.
                auto output_mul_ir_adjoint=state.execution_output_ir_mul;
                Kokkos::parallel_for(
                    "Execution MH-1 shared adjoint ir-mul to pair spline mul-ir",
                    Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                        {0,0},{num_nodes,message_width}),
                    KOKKOS_LAMBDA(int node,int mul_ir) {
                        output_mul_ir_adjoint(node,mul_ir)=
                            output_ir_mul_adjoint(
                                node,output_mul_to_ir(mul_ir));
                    });
                state.message_adj=state.execution_output_ir_mul;
            }
        } else {
            ensure_view(state.interaction_output_adj,
                state.interaction_output_adj_storage,num_nodes,interaction_width);
            ensure_view(state.skip_adj,state.skip_adj_storage,num_nodes,skip_width);
            Kokkos::View<const int*> layer_elements=products[layer].is_agnostic()
                ?Kokkos::View<const int*>(state.agnostic_elements)
                :Kokkos::View<const int*>(product_elements);
            bool use_packed_product_adjoint=false;
            if constexpr(std::is_same_v<
                typename Kokkos::DefaultExecutionSpace::memory_space,
                Kokkos::HostSpace>)
                use_packed_product_adjoint=uses_packed_node_linears()
                    &&products[layer].uses_standard_host_plan()
                    &&interaction.linear_2.supports_packed_reverse();
            products[layer].reverse(
                state.interaction_output,layer_elements,state.layer_adjoint,
                state.interaction_output_adj,state.skip_adj,
                execution_graph_generation==0,
                !use_packed_product_adjoint,
                use_packed_product_adjoint
                    ?E3ProductBasisKokkosT<Precision>::InputLayout::block_major
                    :E3ProductBasisKokkosT<Precision>::InputLayout::native,
                interaction.skip.active_output_prefix_dimension());

            ensure_view(state.gated_adj,state.gated_adj_storage,num_nodes,
                state.gated.extent(1));
            ensure_view(state.pre_gate_adj,state.pre_gate_adj_storage,num_nodes,
                pre_gate_width);
            if(use_packed_product_adjoint)
                interaction.linear_2.reverse_packed_to_packed(
                    products[layer].packed_input_adjoint(),
                    state.gated_adj);
            else if(uses_packed_node_linears())
                interaction.linear_2.reverse_to_packed(
                    state.interaction_output_adj,state.gated_adj);
            else interaction.linear_2.reverse(
                state.interaction_output_adj,state.gated_adj);

            ensure_view(state.linear_adj,state.linear_adj_storage,
                num_nodes,pre_gate_width);
            ensure_view(state.density_adj,state.density_adj_storage,num_nodes);
            auto density_adj=state.density_adj;
            auto linear_adj=packed_spline_messages
                ?state.pre_gate_adj:state.linear_adj;
            if(uses_packed_node_linears()
                &&interaction.gate.supports_fused_normalized_reverse())
                interaction.gate.reverse_normalized_packed(
                    state.pre_gate,state.gated_adj,state.linear_1_output,
                    state.densities,interaction.alpha,interaction.beta,
                    state.pre_gate_adj,linear_adj,state.density_adj,true);
            else if(uses_fused_gate_normalization_reverse()
                &&interaction.gate.supports_fused_normalized_reverse())
                interaction.gate.reverse_normalized(
                    state.pre_gate,state.gated_adj,state.linear_1_output,
                    state.densities,interaction.alpha,interaction.beta,
                    state.pre_gate_adj,state.linear_adj,state.density_adj);
            else {
                interaction.gate.reverse(
                    state.pre_gate,state.gated_adj,state.pre_gate_adj);
                ordered_kokkos_deep_copy(state.density_adj,Precision(0));
                auto linear_adj=state.linear_adj;
                auto pre_gate_adj=state.pre_gate_adj;
                auto linear_forward=state.linear_1_output;
                auto layer_densities=state.densities;
                const Precision alpha=interaction.alpha,beta=interaction.beta;
                Kokkos::parallel_for("reverse nonlinear normalization",num_nodes,
                    KOKKOS_LAMBDA(int node) {
                        const Precision normalization=
                            alpha+beta*layer_densities(node);
                        Precision density_value=Precision(0);
                        for(int k=0;k<pre_gate_width;++k) {
                            linear_adj(node,k)=pre_gate_adj(node,k)/normalization;
                            density_value-=pre_gate_adj(node,k)
                                *linear_forward(node,k)*beta
                                /(normalization*normalization);
                        }
                        density_adj(node)=density_value;
                    });
            }

            ensure_view(state.message_adj,state.message_adj_storage,
                num_nodes,message_width);
            if(packed_spline_messages)
                interaction.linear_1.reverse_packed_to_packed(
                    linear_adj,state.message_adj);
            else if(uses_packed_node_linears())
                interaction.linear_1.reverse_from_packed(
                    state.linear_adj,state.message_adj);
            else interaction.linear_1.reverse(
                state.linear_adj,state.message_adj);
            if(packed_spline_messages) {
                ensure_view(state.execution_output_ir_mul,
                    state.execution_output_ir_mul_storage,
                    num_nodes,message_width);
                interaction.linear_1.reverse_normalize_packed_rows(
                    state.messages,state.message_adj,state.densities,
                    interaction.alpha,interaction.beta,
                    state.execution_output_ir_mul,state.density_adj,false);
            }
            else if(uses_packed_node_linears()) {
                auto messages=state.messages;
                auto message_adj=state.message_adj;
                auto densities=state.densities;
                auto density_adj=state.density_adj;
                const Precision alpha=interaction.alpha,beta=interaction.beta;
                Kokkos::parallel_for("mh1 reverse normalized messages",
                    num_nodes,KOKKOS_LAMBDA(int node) {
                        const Precision inverse=Precision(1)
                            /(alpha+beta*densities(node));
                        Precision density_value=Precision(0);
                        for(std::size_t feature=0;
                            feature<messages.extent(1);++feature) {
                            const Precision value=message_adj(node,feature)*inverse;
                            message_adj(node,feature)=value;
                            density_value-=beta*inverse*value
                                *messages(node,feature);
                        }
                        density_adj(node)=density_value;
                    });
            }
            if(distributed&&layer==0) {
                // A constant species projection has no input adjoint.
                state.up_adj={};
            } else {
                ensure_view(state.up_adj,state.up_adj_storage,
                    num_feature_nodes,up_width);
                if(layer>0) {
                    const auto local_adj=Kokkos::subview(
                        state.up_adj,receivers,Kokkos::ALL);
                    if(uses_packed_node_linears())
                        interaction.linear_res.reverse_from_packed(
                            state.pre_gate_adj,local_adj);
                    else interaction.linear_res.reverse(
                        state.pre_gate_adj,local_adj);
                    if(num_nodes<num_feature_nodes)
                        ordered_kokkos_deep_copy(Kokkos::subview(state.up_adj,
                            std::make_pair(num_nodes,num_feature_nodes),Kokkos::ALL),
                            Precision(0));
                } else ordered_kokkos_deep_copy(state.up_adj,Precision(0));
            }
        }
        }
        auto density_adj=state.density_adj;

        ScopedKokkosProfileRegion profile(
            stage_description.edge_reverse(stage).data());
        if(uses_prepared_execution(streamed_edges)) {
            const auto profile_name=stage_description.substage(
                SubstageKind::message,stage,"reverse");
            ScopedKokkosProfileRegion profile(profile_name.c_str());
            const int convolution_width=
                interaction.convolution_source_contributions.extent(1);
            const int density_width=interaction.density_source_contributions.extent(1);
            const int weight_width=interaction.convolution.weight_size();
            auto convolution_source=interaction.convolution_source_contributions;
            auto convolution_target=interaction.convolution_target_contributions;
            auto density_source=interaction.density_source_contributions;
            auto density_target=interaction.density_target_contributions;
            auto local_message_adj=state.message_adj;
            auto local_up_adj=state.up_adj;
            const bool species_source=distributed&&layer==0;
            const auto source_rows=species_source?neigh_types:neigh_indices;
            const auto up=species_source?mh1_species_up_:state.up;
            const bool execution_layer=
                uses_prepared_execution(streamed_edges);
            const bool generated_execution_layer=
                uses_direct_execution(streamed_edges);
            bool generated_graphwide=false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(std::is_same_v<Precision,float>
                &&device_execution_space<Kokkos::DefaultExecutionSpace>)
                generated_graphwide=
                    !spline_layer&&generated_execution_layer&&edges>0
                    &&jit_mh1_cuda_plugin_v5_ready();
            else
#endif
            if constexpr(std::is_same_v<Precision,float>)
                generated_graphwide=
                    !spline_layer&&generated_execution_layer&&edges>0
                    &&jit_mh1_host_plugin_v7_ready();
            const int embedding_width=execution_layer
                ?interaction.convolution_weights.prefix_output_size(num_bessel):0;
            const bool identity_prefix=execution_layer
                &&interaction.convolution_weights
                    .factorized_prefix_is_identity(num_bessel);
            const bool generated_conditioning=
                generated_graphwide&&!identity_prefix;
            if(generated_graphwide) {
                if(!execution_mh1_retain_graph_embedding.at(layer)) {
                    const int slot=
                        execution_mh1_graph_embedding_scratch_slot.at(layer);
                    ensure_view(state.execution_graph_embedding,
                        execution_mh1_graph_embedding_scratch_storage.at(slot),
                        edges,embedding_width);
                    if(generated_conditioning)
                        launch_generated_conditioning_forward(
                            layer,interaction,state);
                    else
                        recompute_identity_graph_embedding(interaction,state);
                    ++execution_mh1_conditioning_recomputations;
                }
                const int scratch_slot=
                    execution_mh1_graph_embedding_scratch_slot.at(layer);
                if(scratch_slot>=0)
                    ensure_view(state.execution_graph_embedding_adj,
                        execution_mh1_graph_embedding_adjoint_scratch_storage.at(
                            scratch_slot),edges,embedding_width);
                else
                    ensure_view(state.execution_graph_embedding_adj,
                        state.execution_graph_embedding_adj_storage,
                        edges,embedding_width);
                ensure_view(state.execution_graph_harmonic_adj,
                    execution_mh1_graph_harmonic_adjoint_scratch_storage,
                    edges,num_lm);
                ensure_view(state.execution_graph_cutoff_adj,
                    execution_mh1_graph_cutoff_adjoint_scratch_storage,edges);
                if(generated_node_program)
                    state.execution_output_ir_mul=state.message_adj;
                else ensure_view(state.execution_output_ir_mul,
                    state.execution_output_ir_mul_storage,num_nodes,message_width);
                state.execution_input_adjoint_ir_mul=
                    decltype(state.execution_input_adjoint_ir_mul)(
                        execution_mh1_input_adjoint_scratch_storage.data(),
                        num_nodes,up_width);
                if(!generated_node_program) {
                    const auto output_mul_to_ir=
                        interaction.convolution.execution_output_mul_to_ir();
                    auto output_ir_mul=state.execution_output_ir_mul;
                    Kokkos::parallel_for(
                        "Execution MH-1 output adjoint mul-ir to ir-mul",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,message_width}),
                        KOKKOS_LAMBDA(int node,int mul_ir) {
                            output_ir_mul(node,output_mul_to_ir(mul_ir))=
                                local_message_adj(node,mul_ir);
                        });
                }
                ordered_kokkos_deep_copy(
                    state.execution_input_adjoint_ir_mul,Precision(0));
                Kokkos::View<const Precision**,Kokkos::LayoutRight>
                    graph_fixed_contribution;
                if(identity_prefix)
                    graph_fixed_contribution=
                        state.execution_graph_fixed_contribution;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(std::is_same_v<Precision,float>
                    &&device_execution_space<
                        Kokkos::DefaultExecutionSpace>) {
                    std::uint32_t flags=0;
                    if(!apply_cutoff)
                        flags|=
                            SYMMETRIX_JIT_MH1_CUDA_APPLY_EDGE_CUTOFF_V3;
                    const auto linear_bias=interaction.convolution_weights
                        .final_linear_bias();
                    if(linear_bias.extent(0)!=0)
                        flags|=
                            SYMMETRIX_JIT_MH1_CUDA_HAS_LINEAR_BIAS_V3;
                    if(graph_fixed_contribution.size()!=0)
                        flags|=
                            SYMMETRIX_JIT_MH1_CUDA_HAS_FIXED_CONTRIBUTION_V3;
                    const auto linear_weight=interaction.convolution_weights
                        .final_linear_weight_phi_major(num_bessel);
                    const auto output_mask=interaction.convolution
                        .execution_output_mask_ir_mul();
                    const SymmetrixJitMH1CudaReverseArgsV3 args{
                        sizeof(SymmetrixJitMH1CudaReverseArgsV3),
                        static_cast<std::uint32_t>(layer),flags,0u,
                        num_nodes,edges,0,edges,execution_graph_source_owner_count,
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edge_offsets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edges.data()),
                        state.execution_graph_embedding.data(),linear_weight.data(),
                        linear_bias.data(),graph_fixed_contribution.data(),
                        edge_harmonics.data(),cutoffs.data(),
                        state.execution_input_ir_mul.data(),output_mask.data(),
                        state.execution_output_ir_mul.data(),
                        state.execution_input_adjoint_ir_mul.data(),
                        state.execution_graph_embedding_adj.data(),
                        state.execution_graph_harmonic_adj.data(),
                        state.execution_graph_cutoff_adj.data(),
                        };
                    Kokkos::DefaultExecutionSpace execution_space;
                    ExecutionMH1CudaDeviceGuard device_guard(
                        execution_mh1_device_ordinal(execution_space));
                    const int persistent_blocks=execution_mh1_persistent_blocks();
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v5_ready()
                            ?jit_mh1_cuda_plugin_v4->launch_reverse(
                                &args,execution_mh1_device_stream(
                                    execution_space),
                                persistent_blocks,persistent_blocks)
                            :jit_mh1_cuda_plugin->descriptor()
                                .launches[layer].reverse_launch(
                                    &args,execution_mh1_device_stream(
                                        execution_space),
                                    persistent_blocks,persistent_blocks),
                        "Launching graph-wide Execution MH-1 CUDA reverse plugin");
                    ++execution_mh1_generated_source_reverse_launches;
                    execution_mh1_generated_edge_reverse_launches+=
                        jit_mh1_cuda_plugin_v5_ready()
                            ?jit_mh1_cuda_plugin_v4->edge_launch_count(layer)
                            :jit_mh1_cuda_plugin->descriptor()
                                .interactions[layer]
                                .edge_reverse_physical_launch_count;
                }
                else
#endif
                if constexpr(std::is_same_v<Precision,float>) {
                    std::uint32_t flags=0;
                    if(!apply_cutoff)
                        flags|=SYMMETRIX_JIT_MH1_HOST_APPLY_EDGE_CUTOFF_V3;
                    const auto linear_bias=interaction.convolution_weights
                        .final_linear_bias();
                    if(linear_bias.extent(0)!=0)
                        flags|=SYMMETRIX_JIT_MH1_HOST_HAS_LINEAR_BIAS_V3;
                    if(graph_fixed_contribution.size()!=0)
                        flags|=
                            SYMMETRIX_JIT_MH1_HOST_HAS_FIXED_CONTRIBUTION_V3;
                    const auto linear_weight=interaction.convolution_weights
                        .final_linear_weight(num_bessel);
                    const auto output_mask=interaction.convolution
                        .execution_output_mask_ir_mul();
                    const SymmetrixJitMH1HostReverseArgsV3 args{
                        sizeof(SymmetrixJitMH1HostReverseArgsV3),
                        static_cast<std::uint32_t>(layer),flags,0u,
                        num_nodes,edges,0,edges,execution_graph_source_owner_count,
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edge_offsets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edges.data()),
                        state.execution_graph_embedding.data(),linear_weight.data(),
                        linear_bias.data(),graph_fixed_contribution.data(),
                        edge_harmonics.data(),cutoffs.data(),output_mask.data(),
                        state.execution_input_ir_mul.data(),
                        state.execution_output_ir_mul.data(),
                        state.execution_input_adjoint_ir_mul.data(),
                        state.execution_graph_embedding_adj.data(),
                        state.execution_graph_harmonic_adj.data(),
                        state.execution_graph_cutoff_adj.data()};
                    const auto source_owner=mh1_host_view.node_programs_ready()
                        ?mh1_host_view.source_reverse_owner
                        :jit_mh1_host_plugin->descriptor()
                            .source_reverse_owner;
                    const auto edge_owner=mh1_host_view.node_programs_ready()
                        ?mh1_host_view.edge_reverse_owner
                        :jit_mh1_host_plugin->descriptor()
                            .edge_reverse_owner;
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPlugin::graph_source_reverse",
                        execution_graph_source_owner_count,
                        [=](int owner) { source_owner(&args,owner); });
                    const bool source_owns_edge_reverse=
                        mh1_host_view.node_programs_ready()
                        &&(mh1_host_view.capabilities
                            &SYMMETRIX_JIT_MH1_HOST_SOURCE_OWNS_EDGE_REVERSE_V4)
                            !=0u;
                    if(!source_owns_edge_reverse) Kokkos::parallel_for(
                        "ExecutionMH1HostPlugin::graph_edge_reverse",edges,
                        [=](int edge) { edge_owner(&args,edge); });
                    ++execution_mh1_generated_source_reverse_launches;
                    ++execution_mh1_generated_edge_reverse_launches;
                    if(source_owns_edge_reverse)
                        factorized_source_owned_reverse_used=true;
                }
                auto input_adjoint_ir_mul=state.execution_input_adjoint_ir_mul;
                if(generated_node_program)
                    Kokkos::parallel_for(
                        "Execution MH-1 add input ir-mul adjoint",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,up_width}),
                        KOKKOS_LAMBDA(int node,int ir_mul) {
                            local_up_adj(node,ir_mul)+=
                                input_adjoint_ir_mul(node,ir_mul);
                        });
                else {
                    const auto input_mul_to_ir=
                        interaction.convolution.execution_input_1_mul_to_ir();
                    Kokkos::parallel_for(
                        "Execution MH-1 input adjoint ir-mul to mul-ir",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,up_width}),
                        KOKKOS_LAMBDA(int node,int mul_ir) {
                            local_up_adj(node,mul_ir)+=input_adjoint_ir_mul(
                                node,input_mul_to_ir(mul_ir));
                        });
                }
            }
            if(generated_conditioning) {
                const auto profile_name=stage_description.substage(
                    SubstageKind::conditioning,stage,"reverse");
                ScopedKokkosProfileRegion profile(profile_name.c_str());
                const auto convolution_parameters=interaction.convolution_weights
                    .packed_runtime_parameters();
                const auto density_parameters=interaction.density
                    .packed_runtime_parameters();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(std::is_same_v<Precision,float>
                    &&device_execution_space<
                        Kokkos::DefaultExecutionSpace>) {
                    std::uint32_t flags=0;
                    if(!apply_cutoff)
                        flags|=
                            SYMMETRIX_JIT_MH1_CUDA_APPLY_EDGE_CUTOFF_V3;
                    const SymmetrixJitMH1CudaConditioningReverseArgsV3 args{
                        sizeof(
                            SymmetrixJitMH1CudaConditioningReverseArgsV3),
                        static_cast<std::uint32_t>(layer),flags,0u,
                        num_nodes,edges,
                        reinterpret_cast<const std::int32_t*>(
                            neigh_types.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            node_types.data()),
                        radial.data(),cutoffs.data(),convolution_source.data(),
                        convolution_target.data(),density_source.data(),
                        density_target.data(),convolution_parameters.data(),
                        density_parameters.data(),
                        state.execution_graph_embedding_adj.data(),density_adj.data(),
                        radial_adjoint_values.data(),
                        state.execution_graph_cutoff_adj.data(),
                        };
                    Kokkos::DefaultExecutionSpace execution_space;
                    ExecutionMH1CudaDeviceGuard device_guard(
                        execution_mh1_device_ordinal(execution_space));
                    const int persistent_blocks=execution_mh1_persistent_blocks();
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v5_ready()
                            ?jit_mh1_cuda_plugin_v4->launch_conditioning_reverse(
                                &args,execution_mh1_device_stream(
                                    execution_space),
                                persistent_blocks)
                            :jit_mh1_cuda_plugin->descriptor()
                                .conditioning_launches[layer].reverse_launch(
                                    &args,execution_mh1_device_stream(
                                        execution_space),
                                    persistent_blocks),
                        "Launching graph-wide Execution MH-1 CUDA conditioning "
                        "reverse plugin");
                    ++execution_mh1_generated_conditioning_reverse_launches;
                }
                else
#endif
                if constexpr(std::is_same_v<Precision,float>) {
                    std::uint32_t flags=0;
                    if(!apply_cutoff)
                        flags|=SYMMETRIX_JIT_MH1_HOST_APPLY_EDGE_CUTOFF_V3;
                    const SymmetrixJitMH1HostConditioningReverseArgsV3 args{
                        sizeof(
                            SymmetrixJitMH1HostConditioningReverseArgsV3),
                        static_cast<std::uint32_t>(layer),flags,0u,
                        num_nodes,edges,
                        reinterpret_cast<const std::int32_t*>(
                            neigh_types.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            node_types.data()),
                        radial.data(),cutoffs.data(),convolution_source.data(),
                        convolution_target.data(),density_source.data(),
                        density_target.data(),convolution_parameters.data(),
                        density_parameters.data(),
                        state.execution_graph_embedding_adj.data(),density_adj.data(),
                        radial_adjoint_values.data(),
                        state.execution_graph_cutoff_adj.data()};
                    const auto owner=mh1_host_view.conditioning!=nullptr
                        ?mh1_host_view.conditioning[layer].reverse_owner
                        :jit_mh1_host_plugin->descriptor()
                            .conditioning[layer].reverse_owner;
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPlugin::conditioning_reverse",edges,
                        [=](int edge) { owner(&args,edge); });
                    ++execution_mh1_generated_conditioning_reverse_launches;
                }
                auto graph_harmonic_adj=state.execution_graph_harmonic_adj;
                auto graph_cutoff_adj=state.execution_graph_cutoff_adj;
                const int harmonic_width=num_lm;
                Kokkos::parallel_for(
                    "sum graph-wide Execution MH-1 edge adjoints",
                    Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                        {0,0},{edges,harmonic_width+1}),
                    KOKKOS_LAMBDA(int edge,int column) {
                        if(column<harmonic_width)
                            harmonic_adjoint_values(edge,column)+=
                                graph_harmonic_adj(edge,column);
                        else
                            cutoff_adjoint_values(edge)+=graph_cutoff_adj(edge);
                    });
                factorized_source_owned_reverse_used=true;
            }
            const bool generated_spline_reverse=
                generated_spline_r_program&&spline_layer;
            const bool generated_device_spline_reverse=
                generated_device_spline_r_program&&spline_layer&&edges>0;
            // Same staged-program contract as the forward branch: the Kokkos
            // direct spline UVU reverse consumes the evaluation points and the
            // ir-mul node buffers that the staged device node program owns.
            bool direct_device_spline_reverse=false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>)
                direct_device_spline_reverse=spline_layer
                    &&uses_direct_execution(streamed_edges)&&edges>0
                    &&generated_device_spline_node_adapter;
#endif
            if(generated_spline_reverse) {
                const auto profile_name=stage_description.substage(
                    SubstageKind::radial,stage,"reverse");
                ScopedKokkosProfileRegion profile(profile_name.c_str());
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
                    throw std::logic_error(
                        "MH-1 spline host R reverse selected for a device backend.");
                } else
#endif
                {
                    if(generated_node_program) {
                        state.execution_output_ir_mul=local_message_adj;
                    } else if(!packed_spline_messages) {
                        ensure_view(state.execution_output_ir_mul,
                            state.execution_output_ir_mul_storage,
                            num_nodes,message_width);
                        const auto output_mul_to_ir=
                            interaction.convolution.execution_output_mul_to_ir();
                        auto output_ir_mul=state.execution_output_ir_mul;
                        Kokkos::parallel_for(
                            "Execution MH-1 spline output adjoint mul-ir to ir-mul",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{num_nodes,message_width}),
                            KOKKOS_LAMBDA(int node,int mul_ir) {
                                output_ir_mul(node,output_mul_to_ir(mul_ir))=
                                    local_message_adj(node,mul_ir);
                            });
                    }
                    state.execution_input_adjoint_ir_mul=
                        decltype(state.execution_input_adjoint_ir_mul)(
                            execution_mh1_input_adjoint_scratch_storage.data(),
                            num_nodes,up_width);
                    ordered_kokkos_deep_copy(
                        state.execution_input_adjoint_ir_mul,Precision(0));
                    const auto pair_spline=interaction.pair_spline;
                    const auto output_mask=
                        interaction.convolution.execution_output_mask_ir_mul();
                    const SymmetrixJitMH1HostSplineRReverseArgsV5 args{
                        sizeof(SymmetrixJitMH1HostSplineRReverseArgsV5),
                        static_cast<std::uint32_t>(layer),0u,0u,
                        num_nodes,edges,execution_graph_source_owner_count,
                        static_cast<std::int32_t>(spline_type_count),
                        pair_spline.edge_type_count(),
                        pair_spline.interval_count(),pair_spline.function_count(),0,
                        pair_spline.spline_h(),pair_spline.spline_x0(),
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edge_offsets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edges.data()),
                        reinterpret_cast<const std::int32_t*>(spline_neigh_types.data()),
                        reinterpret_cast<const std::int32_t*>(spline_node_types.data()),
                        distances.data(),pair_spline.coefficient_data(),
                        edge_harmonics.data(),output_mask.data(),
                        state.execution_input_ir_mul.data(),
                        state.execution_output_ir_mul.data(),density_adj.data(),
                        state.execution_input_adjoint_ir_mul.data(),
                        harmonic_adjoint_values.data(),
                        pair_spline_distance_adjoints.data()};
                    const auto owner=mh1_host_view
                        .spline_r_programs[layer].source_reverse_owner;
                    Kokkos::parallel_for(
                        "ExecutionMH1HostPluginV5::spline_r_source_reverse",
                        execution_graph_source_owner_count,
                        [=](int source_owner) { owner(&args,source_owner); });
                    auto input_adjoint_ir_mul=
                        state.execution_input_adjoint_ir_mul;
                    if(generated_node_program) {
                        Kokkos::parallel_for(
                            "Execution MH-1 spline generated input adjoint",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{num_nodes,up_width}),
                            KOKKOS_LAMBDA(int node,int column) {
                                local_up_adj(node,column)+=
                                    input_adjoint_ir_mul(node,column);
                            });
                    } else {
                        const auto input_mul_to_ir=interaction.convolution
                            .execution_input_1_mul_to_ir();
                        Kokkos::parallel_for(
                            "Execution MH-1 spline input adjoint ir-mul to mul-ir",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{num_nodes,up_width}),
                            KOKKOS_LAMBDA(int node,int mul_ir) {
                                local_up_adj(node,mul_ir)+=input_adjoint_ir_mul(
                                    node,input_mul_to_ir(mul_ir));
                            });
                    }
                    ++execution_mh1_generated_source_reverse_launches;
                    ++execution_mh1_generated_edge_reverse_launches;
                    factorized_source_owned_reverse_used=true;
                }
            }
            if(generated_device_spline_reverse) {
                const auto profile_name=stage_description.substage(
                    SubstageKind::radial,stage,"reverse");
                ScopedKokkosProfileRegion profile(profile_name.c_str());
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(device_execution_space<Kokkos::DefaultExecutionSpace>) {
                    const auto pair_spline=interaction.pair_spline;
                    const auto output_mask=
                        interaction.convolution.execution_output_mask_ir_mul();
                    const SymmetrixJitMH1CudaSplineV5 radial_packet{
                        sizeof(SymmetrixJitMH1CudaSplineV5),
                        static_cast<std::uint32_t>(
                            pair_spline.edge_type_count()),
                        static_cast<std::uint32_t>(
                            pair_spline.interval_count()),
                        static_cast<std::uint32_t>(
                            pair_spline.function_count()),
                        pair_spline.spline_h(),pair_spline.spline_x0(),
                        pair_spline.coefficient_data()};
                    const SymmetrixJitMH1CudaSplineRSourceArgsV5 source_args{
                        sizeof(SymmetrixJitMH1CudaSplineRSourceArgsV5),
                        static_cast<std::uint32_t>(layer),
                        static_cast<std::uint32_t>(spline_type_count),0u,
                        num_nodes,edges,execution_graph_source_owner_count,
                        reinterpret_cast<const std::int32_t*>(spline_node_types.data()),
                        reinterpret_cast<const std::int32_t*>(
                            neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(spline_neigh_types.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edge_offsets.data()),
                        reinterpret_cast<const std::int32_t*>(
                            execution_graph_source_edges.data()),
                        reinterpret_cast<const std::int32_t*>(
                            local_targets.data()),
                        distances.data(),
                        radial_packet,local_message_adj.data(),
                        output_mask.data(),density_adj.data(),local_up_adj.data()};
                    const SymmetrixJitMH1CudaSplineREdgeArgsV5 edge_args{
                        sizeof(SymmetrixJitMH1CudaSplineREdgeArgsV5),
                        static_cast<std::uint32_t>(layer),
                        retain_unit_directions
                            ?static_cast<std::uint32_t>(sizeof(Precision))
                            :static_cast<std::uint32_t>(sizeof(double)),
                        retain_unit_directions?1u:0u,
                        num_nodes,edges,
                        retain_unit_directions
                            ?static_cast<const void*>(xyz_shuffled.data())
                            :static_cast<const void*>(xyz.data()),
                        distances.data(),radial_packet,
                        edge_harmonics.data(),Y_grad.data(),up.data(),
                        local_message_adj.data(),node_forces.data()};
                    Kokkos::DefaultExecutionSpace execution_space;
                    check_execution_mh1_cuda_status(
                        jit_mh1_cuda_plugin_v4->launch_spline_r_reverse(
                            &source_args,&edge_args,
                            execution_mh1_device_stream(execution_space),
                            execution_mh1_spline_reverse_persistent_blocks()),
                        "Launching generated Execution MH-1 spline R reverse");
                    ++execution_mh1_generated_source_reverse_launches;
                    ++execution_mh1_generated_edge_reverse_launches;
                    factorized_source_owned_reverse_used=true;
                }
#endif
            }
            if(direct_device_spline_reverse) {
                const bool dispatched=interaction.convolution
                    .try_reverse_execution_spline_uvu_from_nodes(
                        state.up,neigh_indices,local_targets,
                        execution_graph_source_edge_offsets,
                        execution_graph_source_edges,spline_neigh_types,
                        spline_node_types,
                        distances,execution_mh1_spline_intervals,
                        execution_mh1_spline_coordinates,
                        spline_type_count,
                        interaction.pair_spline,edge_harmonics,
                        local_message_adj,density_adj,local_up_adj,
                        harmonic_adjoint_values,
                        pair_spline_distance_adjoints);
                if(!dispatched)
                    throw std::logic_error(
                        "Qualified MH-1 direct spline UVU reverse did not dispatch.");
                factorized_source_owned_reverse_used=true;
            }
            if(!generated_conditioning&&!generated_spline_reverse
                &&!generated_device_spline_reverse
                &&!direct_device_spline_reverse)
            for(int first_edge=0;first_edge<edges;first_edge+=streamed_edge_block_size) {
                const int samples=std::min(streamed_edge_block_size,edges-first_edge);
                if(!spline_layer&&(!execution_layer||identity_prefix))
                    ensure_view(state.convolution_contributions,
                        state.convolution_contributions_storage,
                        samples,convolution_width);
                if(!spline_layer&&!execution_layer)
                    ensure_view(state.density_contributions,
                        state.density_contributions_storage,samples,density_width);
                if(!spline_layer&&!execution_layer) {
                    auto convolution_contributions=
                        state.convolution_contributions;
                    auto density_contributions=state.density_contributions;
                    Kokkos::parallel_for(
                        "stream reverse nonlinear edge conditioning",samples,
                        KOKKOS_LAMBDA(int local_edge) {
                            const int edge=first_edge+local_edge;
                            const int source_type=neigh_types(edge);
                            const int target_type=
                                node_types(local_targets(edge));
                            for(int column=0;column<convolution_width;++column)
                                convolution_contributions(local_edge,column)=
                                    convolution_source(source_type,column)
                                    +convolution_target(target_type,column);
                            for(int column=0;column<density_width;++column)
                                density_contributions(local_edge,column)=
                                    density_source(source_type,column)
                                    +density_target(target_type,column);
                        });
                } else if(!spline_layer&&identity_prefix) {
                    auto convolution_contributions=
                        state.convolution_contributions;
                    Kokkos::parallel_for(
                        "Execution MH-1 reverse identity-prefix conditioning",
                        samples,KOKKOS_LAMBDA(int local_edge) {
                            const int edge=first_edge+local_edge;
                            const int source_type=neigh_types(edge);
                            const int target_type=
                                node_types(local_targets(edge));
                            for(int column=0;column<convolution_width;++column)
                                convolution_contributions(local_edge,column)=
                                    convolution_source(source_type,column)
                                    +convolution_target(target_type,column);
                        });
                }
                auto radial_block=Kokkos::subview(
                    radial,std::make_pair(first_edge,first_edge+samples),Kokkos::ALL);
                auto harmonics_block=Kokkos::subview(
                    edge_harmonics,std::make_pair(first_edge,first_edge+samples),Kokkos::ALL);
                if(generated_graphwide)
                    state.edge_harmonic_adj=Kokkos::subview(
                        state.execution_graph_harmonic_adj,
                        std::make_pair(first_edge,first_edge+samples),
                        Kokkos::ALL);
                else
                    ensure_view(state.edge_harmonic_adj,
                        state.edge_harmonic_adj_storage,samples,num_lm);
                ensure_view(state.edge_feature_adj,state.edge_feature_adj_storage,
                    samples,num_bessel);
                if(execution_layer&&!spline_layer) {
                    Kokkos::View<const Precision**,Kokkos::LayoutRight>
                        edge_linear_contribution;
                    if(identity_prefix&&!generated_graphwide)
                        edge_linear_contribution=state.convolution_contributions;
                    if(generated_graphwide) {
                        state.execution_embedding=Kokkos::subview(
                            state.execution_graph_embedding,
                            std::make_pair(first_edge,first_edge+samples),
                            Kokkos::ALL);
                        state.execution_embedding_adj=Kokkos::subview(
                            state.execution_graph_embedding_adj,
                            std::make_pair(first_edge,first_edge+samples),
                            Kokkos::ALL);
                        state.execution_cutoff_adj=Kokkos::subview(
                            state.execution_graph_cutoff_adj,
                            std::make_pair(first_edge,first_edge+samples));
                    } else {
                        ensure_view(
                            state.execution_embedding,state.execution_embedding_storage,
                            samples,embedding_width);
                        ensure_view(
                            state.execution_embedding_adj,
                            state.execution_embedding_adj_storage,
                            samples,embedding_width);
                        ensure_view(
                            state.execution_cutoff_adj,
                            state.execution_cutoff_adj_storage,samples);
                    }
                    if(identity_prefix)
                        interaction.convolution_weights
                            .evaluate_conditioned_prefix(
                                radial_block,state.convolution_contributions,
                                state.execution_embedding);
                    else
                        interaction.convolution_weights
                            .evaluate_conditioned_prefix_indexed(
                                radial_block,neigh_types,local_targets,node_types,
                                first_edge,convolution_source,
                                convolution_target,state.execution_embedding);
                    const int block=first_edge/streamed_edge_block_size;
                    const int source_owner_begin=
                        execution_block_source_segments_host.at(block);
                    const int source_owner_end=
                        execution_block_source_segments_host.at(block+1);
                    const int source_owner_count=
                        source_owner_end-source_owner_begin;
                    auto source_offsets=Kokkos::subview(
                        execution_source_edge_offsets,
                        std::make_pair(source_owner_begin,source_owner_end+1));
                    auto source_edges=execution_source_edges;
                    bool dispatched=generated_graphwide;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                    if constexpr(std::is_same_v<Precision,float>
                        &&device_execution_space<
                            Kokkos::DefaultExecutionSpace>) {
                        if(generated_execution_layer&&!generated_graphwide
                            &&jit_mh1_cuda_plugin_ready()) {
                            std::uint32_t flags=0;
                            if(!apply_cutoff)
                                flags|=
                                    SYMMETRIX_JIT_MH1_CUDA_APPLY_EDGE_CUTOFF_V3;
                            const auto linear_bias=interaction.convolution_weights
                                .final_linear_bias();
                            if(linear_bias.extent(0)!=0)
                                flags|=
                                    SYMMETRIX_JIT_MH1_CUDA_HAS_LINEAR_BIAS_V3;
                            if(edge_linear_contribution.size()!=0)
                                flags|=
                                    SYMMETRIX_JIT_MH1_CUDA_HAS_FIXED_CONTRIBUTION_V3;
                            const auto linear_weight=interaction.convolution_weights
                                .final_linear_weight_phi_major(num_bessel);
                            const auto output_mask=
                                interaction.convolution.execution_output_mask();
                            const SymmetrixJitMH1CudaReverseArgsV3 args{
                                sizeof(SymmetrixJitMH1CudaReverseArgsV3),
                                static_cast<std::uint32_t>(layer),flags,0u,
                                num_nodes,edges,first_edge,samples,
                                source_owner_count,
                                reinterpret_cast<const std::int32_t*>(
                                    neigh_indices.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    local_targets.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    source_offsets.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    source_edges.data()),
                                state.execution_embedding.data(),linear_weight.data(),
                                linear_bias.data(),edge_linear_contribution.data(),
                                harmonics_block.data(),cutoffs.data(),
                                state.up.data(),output_mask.data(),
                                state.message_adj.data(),state.up_adj.data(),
                                state.execution_embedding_adj.data(),
                                state.edge_harmonic_adj.data(),
                                state.execution_cutoff_adj.data(),
                                };
                            // Keep the plugin and reverse-prefix work ordered on
                            // Kokkos::Cuda's singleton default stream.
                            Kokkos::DefaultExecutionSpace execution_space;
                            ExecutionMH1CudaDeviceGuard device_guard(
                                execution_mh1_device_ordinal(execution_space));
                            const int persistent_blocks=
                                execution_mh1_persistent_blocks();
                            const auto& launches=jit_mh1_cuda_plugin
                                ->descriptor().launches[layer];
                            check_execution_mh1_cuda_status(
                                launches.reverse_launch(
                                    &args,execution_mh1_device_stream(
                                        execution_space),
                                    persistent_blocks,persistent_blocks),
                                "Launching the Execution MH-1 CUDA reverse plugin");
                            ++execution_mh1_generated_source_reverse_launches;
                            ++execution_mh1_generated_edge_reverse_launches;
                            dispatched=true;
                        }
                    }
                    else
#endif
                    if constexpr(std::is_same_v<Precision,float>) {
                        if(generated_execution_layer&&!generated_graphwide
                            &&jit_mh1_host_plugin_ready()) {
                            std::uint32_t flags=0;
                            if(!apply_cutoff)
                                flags|=SYMMETRIX_JIT_MH1_HOST_APPLY_EDGE_CUTOFF_V3;
                            const auto linear_bias=interaction.convolution_weights
                                .final_linear_bias();
                            if(linear_bias.extent(0)!=0)
                                flags|=SYMMETRIX_JIT_MH1_HOST_HAS_LINEAR_BIAS_V3;
                            if(edge_linear_contribution.size()!=0)
                                flags|=
                                    SYMMETRIX_JIT_MH1_HOST_HAS_FIXED_CONTRIBUTION_V3;
                            const auto linear_weight=interaction.convolution_weights
                                .final_linear_weight(num_bessel);
                            const auto output_mask=
                                interaction.convolution.execution_output_mask();
                            const SymmetrixJitMH1HostReverseArgsV3 args{
                                sizeof(SymmetrixJitMH1HostReverseArgsV3),
                                static_cast<std::uint32_t>(layer),flags,0u,
                                num_nodes,edges,first_edge,samples,
                                source_owner_count,
                                reinterpret_cast<const std::int32_t*>(
                                    neigh_indices.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    local_targets.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    source_offsets.data()),
                                reinterpret_cast<const std::int32_t*>(
                                    source_edges.data()),
                                state.execution_embedding.data(),linear_weight.data(),
                                linear_bias.data(),edge_linear_contribution.data(),
                                harmonics_block.data(),cutoffs.data(),
                                output_mask.data(),state.up.data(),
                                state.message_adj.data(),state.up_adj.data(),
                                state.execution_embedding_adj.data(),
                                state.edge_harmonic_adj.data(),
                                state.execution_cutoff_adj.data()};
                            const auto& descriptor=
                                jit_mh1_host_plugin->descriptor();
                            const auto source_owner=descriptor.source_reverse_owner;
                            const auto edge_owner=descriptor.edge_reverse_owner;
                            Kokkos::parallel_for(
                                "ExecutionMH1HostPlugin::source_reverse",
                                source_owner_count,
                                [=](int owner) { source_owner(&args,owner); });
                            Kokkos::parallel_for(
                                "ExecutionMH1HostPlugin::edge_reverse",samples,
                                [=](int local_edge) {
                                    edge_owner(&args,local_edge);
                                });
                            ++execution_mh1_generated_source_reverse_launches;
                            ++execution_mh1_generated_edge_reverse_launches;
                            dispatched=true;
                        }
                    }
                    if(!dispatched)
                        dispatched=interaction.convolution
                        .try_reverse_execution_uvu_from_nodes(
                            state.up,neigh_indices,local_targets,first_edge,
                            source_offsets,source_edges,
                            state.execution_embedding,
                            interaction.convolution_weights
                                .final_linear_weight(num_bessel),
                            interaction.convolution_weights.final_linear_bias(),
                            edge_linear_contribution,
                            harmonics_block,cutoffs,!apply_cutoff,
                            state.message_adj,state.up_adj,
                            state.execution_embedding_adj,state.edge_harmonic_adj,
                            state.execution_cutoff_adj);
                    if(!dispatched)
                        throw std::logic_error(
                            "Qualified MH-1 Execution UVU reverse did not dispatch.");
                    interaction.convolution_weights.reverse_prefix_from_tape(
                        state.execution_embedding_adj,state.edge_feature_adj);
                    auto execution_cutoff_adj=state.execution_cutoff_adj;
                    Kokkos::parallel_for(
                        "stream sum execution cutoff adjoints",samples,
                        KOKKOS_LAMBDA(int local_edge) {
                            cutoff_adjoint_values(first_edge+local_edge)
                                +=execution_cutoff_adj(local_edge);
                        });
                    factorized_source_owned_reverse_used=true;
                } else {
                    ensure_view(state.weights,state.weights_storage,samples,weight_width);
                    if(spline_layer) {
                        const auto pair_spline=interaction.pair_spline;
                        const int type_count=spline_type_count;
                        auto weights=state.weights;
                        Kokkos::parallel_for(
                            "MH-1 pair spline R1 reverse weights",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{samples,weight_width}),
                            KOKKOS_LAMBDA(int local_edge,int function) {
                                const int edge=first_edge+local_edge;
                                const int pair=spline_neigh_types(edge)*type_count
                                    +spline_node_types(local_targets(edge));
                                weights(local_edge,function)=
                                    distances(edge)<spline_cutoff
                                        ?pair_spline.evaluate_function(
                                            pair,distances(edge),function)
                                        :Precision(0);
                            });
                    } else {
                        ensure_view(state.raw_weights,state.raw_weights_storage,
                            samples,weight_width);
                        interaction.convolution_weights.evaluate_conditioned(
                            radial_block,state.convolution_contributions,
                            state.raw_weights);
                        ordered_kokkos_deep_copy(state.weights,state.raw_weights);
                        if(!apply_cutoff) {
                            auto weights=state.weights;
                            Kokkos::parallel_for(
                                "stream reverse nonlinear weight cutoff",weights.size(),
                                KOKKOS_LAMBDA(std::size_t flat) {
                                    const std::size_t local_edge=
                                        flat/weights.extent(1);
                                    weights(local_edge,flat%weights.extent(1))
                                        *=local_cutoffs(first_edge+local_edge);
                                });
                        }
                    }
                    ensure_view(state.weight_adj,state.weight_adj_storage,
                        samples,weight_width);
                    const bool direct_node_reverse=uses_direct_node_tensor_reverse()
                        &&interaction.convolution.supports_direct_node_reverse();
                    if(direct_node_reverse) {
                        const bool dispatched=
                            interaction.convolution.try_reverse_from_nodes(
                                up,source_rows,first_edge,harmonics_block,
                                state.weights,state.message_adj,local_targets,
                                state.up_adj,state.edge_harmonic_adj,state.weight_adj);
                        if(!dispatched)
                            throw std::logic_error(
                                "Qualified direct-node tensor reverse did not dispatch.");
                    } else {
                        ensure_view(state.edge_up,state.edge_up_storage,samples,up_width);
                        auto edge_up=state.edge_up;
                        Kokkos::parallel_for(
                            "stream reverse nonlinear gather edge up",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{samples,up_width}),
                            KOKKOS_LAMBDA(int local_edge,int k) {
                                edge_up(local_edge,k)=
                                    up(source_rows(first_edge+local_edge),k);
                            });
                        // Forward edge messages are dead before the streamed reverse
                        // pass, so the equally shaped adjoint can reuse their capacity.
                        ensure_view(state.edge_message_adj,state.edge_messages_storage,
                            samples,message_width);
                        auto edge_message_adj=state.edge_message_adj;
                        Kokkos::parallel_for(
                            "stream gather edge message adjoint",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{samples,message_width}),
                            KOKKOS_LAMBDA(int local_edge,int k) {
                                edge_message_adj(local_edge,k)=
                                    local_message_adj(
                                        local_targets(first_edge+local_edge),k);
                            });
                        ensure_view(state.edge_up_adj,state.edge_up_adj_storage,
                            samples,up_width);
                        interaction.convolution.reverse(
                            state.edge_up,harmonics_block,state.weights,
                            state.edge_message_adj,state.edge_up_adj,
                            state.edge_harmonic_adj,state.weight_adj);
                        auto edge_up_adj=state.edge_up_adj;
                        if(!species_source) Kokkos::parallel_for(
                            "stream scatter edge up adjoint",
                            Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                                {0,0},{samples,up_width}),
                            KOKKOS_LAMBDA(int local_edge,int k) {
                                Kokkos::atomic_add(
                                    &local_up_adj(
                                        neigh_indices(first_edge+local_edge),k),
                                    edge_up_adj(local_edge,k));
                            });
                    }
                    if(!spline_layer) {
                        ensure_view(state.raw_weight_adj,state.raw_weight_adj_storage,
                            samples,weight_width);
                        auto raw_weight_adj=state.raw_weight_adj;
                        auto weight_adj=state.weight_adj;
                        auto raw_weights=state.raw_weights;
                        if(!apply_cutoff) {
                        if(direct_node_reverse) {
                            using cutoff_policy=Kokkos::TeamPolicy<>;
                            constexpr int warp_size=32;
                            const int cutoff_team_size=std::min(
                                128,std::max(
                                    warp_size,
                                    ((weight_width+warp_size-1)/warp_size)*warp_size));
                            Kokkos::parallel_for(
                                "stream reverse convolution cutoff team",
                                cutoff_policy(samples,cutoff_team_size),
                                KOKKOS_LAMBDA(
                                    const typename cutoff_policy::member_type& team) {
                                    const int local_edge=team.league_rank();
                                    const int edge=first_edge+local_edge;
                                    Precision cutoff_value=Precision(0);
                                    Kokkos::parallel_reduce(
                                        Kokkos::TeamThreadRange(team,weight_width),
                                        [&](const int k,Precision& update) {
                                            update+=weight_adj(local_edge,k)
                                                *raw_weights(local_edge,k);
                                            raw_weight_adj(local_edge,k)=
                                                weight_adj(local_edge,k)
                                                *local_cutoffs(edge);
                                        },cutoff_value);
                                    Kokkos::single(Kokkos::PerTeam(team),[&]() {
                                        cutoff_adjoint_values(edge)+=cutoff_value;
                                    });
                                });
                        } else {
                            Kokkos::parallel_for(
                                "stream reverse convolution cutoff",samples,
                                KOKKOS_LAMBDA(int local_edge) {
                                    const int edge=first_edge+local_edge;
                                    Precision cutoff_value=Precision(0);
                                    for(int k=0;k<weight_width;++k) {
                                        cutoff_value+=weight_adj(local_edge,k)
                                            *raw_weights(local_edge,k);
                                        raw_weight_adj(local_edge,k)=
                                            weight_adj(local_edge,k)
                                            *local_cutoffs(edge);
                                    }
                                    cutoff_adjoint_values(edge)+=cutoff_value;
                                });
                        }
                        } else ordered_kokkos_deep_copy(raw_weight_adj,weight_adj);
                        interaction.convolution_weights.reverse_from_tape(
                            state.raw_weight_adj,state.edge_feature_adj);
                    }
                }
                auto edge_harmonic_adj=state.edge_harmonic_adj;
                Kokkos::parallel_for(
                    "stream sum harmonic adjoints",
                    Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                        {0,0},{samples,num_lm}),
                    KOKKOS_LAMBDA(int local_edge,int lm) {
                        harmonic_adjoint_values(first_edge+local_edge,lm)
                            +=edge_harmonic_adj(local_edge,lm);
                    });

                if(spline_layer) {
                    const auto pair_spline=interaction.pair_spline;
                    const int density_function=interaction.pair_spline_weight_count;
                    const int type_count=spline_type_count;
                    auto weight_adj=state.weight_adj;
                    auto distance_adjoint=pair_spline_distance_adjoints;
                    Kokkos::parallel_for(
                        "MH-1 pair spline R1 radial reverse",samples,
                        KOKKOS_LAMBDA(int local_edge) {
                            const int edge=first_edge+local_edge;
                            if(!(distances(edge)<spline_cutoff))return;
                            const int pair=spline_neigh_types(edge)*type_count
                                +spline_node_types(local_targets(edge));
                            const auto point=
                                pair_spline.evaluation_point(distances(edge));
                            Precision radial_value=Precision(0);
                            for(int function=0;function<weight_width;++function) {
                                Precision value,derivative;
                                pair_spline.evaluate_function(
                                    pair,point,function,value,derivative);
                                radial_value+=weight_adj(local_edge,function)
                                    *derivative;
                            }
                            Precision density_value,density_derivative;
                            pair_spline.evaluate_function(
                                pair,point,density_function,
                                density_value,density_derivative);
                            radial_value+=density_adj(local_targets(edge))
                                *density_derivative;
                            distance_adjoint(edge)+=radial_value;
                        });
                } else {
                    ensure_view(state.density_matrix,
                        state.density_matrix_storage,samples,1);
                    if(execution_layer)
                        interaction.density.evaluate_conditioned_indexed(
                            radial_block,neigh_types,local_targets,node_types,
                            first_edge,density_source,density_target,
                            state.density_matrix);
                    else
                        interaction.density.evaluate_conditioned(
                            radial_block,state.density_contributions,
                            state.density_matrix);
                    ensure_view(state.density_raw_adj,
                        state.density_raw_adj_storage,samples,1);
                    auto density_matrix=state.density_matrix;
                    auto density_raw_adj=state.density_raw_adj;
                    Kokkos::parallel_for(
                        "stream reverse density envelope",samples,
                        KOKKOS_LAMBDA(int local_edge) {
                            const int edge=first_edge+local_edge;
                            const Precision raw=density_matrix(local_edge,0);
                            const Precision base=Kokkos::tanh(raw*raw);
                            Precision value=density_adj(local_targets(edge))
                                *(Precision(1)-base*base)*Precision(2)*raw;
                            if(!embed_cutoff) {
                                cutoff_adjoint_values(edge)+=
                                    density_adj(local_targets(edge))*base;
                                value*=local_cutoffs(edge);
                            }
                            density_raw_adj(local_edge,0)=value;
                        });
                    ensure_view(state.density_feature_adj,
                        state.density_feature_adj_storage,samples,num_bessel);
                    interaction.density.reverse_from_tape(
                        state.density_raw_adj,state.density_feature_adj);
                    auto edge_feature_adj=state.edge_feature_adj;
                    auto density_feature_adj=state.density_feature_adj;
                    Kokkos::parallel_for(
                        "stream sum radial adjoints",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{samples,num_bessel}),
                        KOKKOS_LAMBDA(int local_edge,int k) {
                            radial_adjoint_values(first_edge+local_edge,k)
                                +=edge_feature_adj(local_edge,k)
                                +density_feature_adj(local_edge,k);
                        });
                }
            }
            if(uses_prepared_execution(streamed_edges))
                ++factorized_reverse_evaluations;
        }

        if(generated_node_program) {
            if(layer>0) {
                const auto& runtime=execution_mh1_node_runtime.at(layer);
                auto previous=states[layer-1].layer_adjoint;
                if(generated_device_spline_node_adapter) {
                    const auto input_mul_to_ir=
                        interaction.convolution.execution_input_1_mul_to_ir();
                    auto input_mul_ir_adjoint=state.up_adj;
                    auto input_ir_mul_adjoint=
                        state.execution_input_adjoint_ir_mul;
                    Kokkos::parallel_for(
                        "Execution MH-1 spline device input adjoint mul-ir to ir-mul",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,up_width}),
                        KOKKOS_LAMBDA(int node,int mul_ir) {
                            input_ir_mul_adjoint(
                                node,input_mul_to_ir(mul_ir))=
                                input_mul_ir_adjoint(node,mul_ir);
                        });
                } else if(shared_host_pair_spline_node_adapter) {
                    const auto input_mul_to_ir=
                        interaction.convolution.execution_input_1_mul_to_ir();
                    auto input_mul_ir_adjoint=state.up_adj;
                    auto input_ir_mul_adjoint=
                        state.execution_input_adjoint_ir_mul;
                    Kokkos::parallel_for(
                        "Execution MH-1 shared input adjoint mul-ir to ir-mul",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {0,0},{num_nodes,up_width}),
                        KOKKOS_LAMBDA(int node,int mul_ir) {
                            input_ir_mul_adjoint(
                                node,input_mul_to_ir(mul_ir))+=
                                input_mul_ir_adjoint(node,mul_ir);
                        });
                }
                const auto node_up=(generated_device_spline_node_adapter
                        ||shared_host_pair_spline_node_adapter)
                    ?state.execution_input_ir_mul:state.up;
                const auto node_up_adjoint=(generated_device_spline_node_adapter
                        ||shared_host_pair_spline_node_adapter)
                    ?state.execution_input_adjoint_ir_mul:state.up_adj;
                const SymmetrixJitMH1HostNodeReverseArgsV4 host_args{
                    sizeof(SymmetrixJitMH1HostNodeReverseArgsV4),
                    static_cast<std::uint32_t>(layer),
                    SYMMETRIX_JIT_MH1_HOST_NODE_PRE_REVERSE_V4,0u,
                    static_cast<float>(scale),0u,num_nodes,
                    reinterpret_cast<const std::int32_t*>(
                        product_elements.data()),nullptr,
                    reinterpret_cast<const float*>(
                        runtime.linear_parameters.data()),
                    reinterpret_cast<const float*>(
                        runtime.product_parameters.data()),
                    reinterpret_cast<const float*>(
                        runtime.readout_parameters.data()),
                    reinterpret_cast<const float*>(state.input.data()),
                    reinterpret_cast<const float*>(node_up.data()),nullptr,nullptr,
                    reinterpret_cast<float*>(runtime.arena.data()),nullptr,nullptr,
                    reinterpret_cast<float*>(node_up_adjoint.data()),
                    reinterpret_cast<float*>(previous.data()),nullptr,nullptr};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                if constexpr(device_execution_space<
                    Kokkos::DefaultExecutionSpace>) {
                    Kokkos::DefaultExecutionSpace execution_space;
                    const int persistent_blocks=execution_mh1_persistent_blocks();
                    for(int first=0;first<num_nodes;
                        first+=runtime.tile_rows) {
                        const int rows=std::min(
                            runtime.tile_rows,num_nodes-first);
                        auto args=device_node_reverse_tile_args(
                            host_args,first,rows,input_width,up_width,
                            message_width,products[layer].output_dimension(),
                            0,0,nullptr,nullptr,sizeof(Precision));
                        check_execution_mh1_cuda_status(
                            jit_mh1_cuda_plugin_v4->launch_node_reverse(
                                &args,execution_mh1_device_stream(execution_space),
                                persistent_blocks),
                            "Launching Execution MH-1 v4 CUDA node pre-reverse");
                    }
                } else
#endif
                {
                    const auto split=shared_host_product_program
                        ?&jit_mh1_host_plugin_v7->descriptor().node_programs[layer]
                        :nullptr;
                    const auto owner=split==nullptr
                        ?mh1_host_view.node_programs[layer].reverse_phases[1].owner
                        :nullptr;
                    for(int first=0;first<num_nodes;first+=runtime.tile_rows) {
                        const int rows=std::min(
                            runtime.tile_rows,num_nodes-first);
                        if(split!=nullptr) {
                            const SymmetrixJitMH1HostNodeReverseArgsV7 tile_args{
                                sizeof(SymmetrixJitMH1HostNodeReverseArgsV7),
                                static_cast<std::uint32_t>(layer),0u,0u,
                                static_cast<double>(scale),rows,
                                reinterpret_cast<const std::int32_t*>(
                                    product_elements.data()+first),
                                nullptr,runtime.linear_parameters.data(),nullptr,
                                nullptr,nullptr,nullptr,nullptr,nullptr,
                                runtime.arena.data(),
                                nullptr,nullptr,nullptr,
                                node_up_adjoint.data()
                                    +static_cast<std::size_t>(first)*up_width,
                                layer==0?nullptr:previous.data()
                                    +static_cast<std::size_t>(first)*input_width,
                                nullptr};
                            const auto final_owner=split->final_reverse_owner;
                            Kokkos::parallel_for(
                                "ExecutionMH1HostPluginV7::node_final_reverse",rows,
                                [=](int node) { final_owner(&tile_args,node); });
                        } else {
                            auto tile_args=host_args;
                            tile_args.num_nodes=rows;
                            tile_args.element_indices+=first;
                            tile_args.layer_input+=static_cast<std::size_t>(first)
                                *input_width;
                            tile_args.up+=static_cast<std::size_t>(first)*up_width;
                            tile_args.up_adjoint+=static_cast<std::size_t>(first)
                                *up_width;
                            tile_args.layer_input_adjoint+=
                                static_cast<std::size_t>(first)*input_width;
                            Kokkos::parallel_for(
                                "ExecutionMH1HostPluginV4::node_pre_reverse",rows,
                                [=](int node) { owner(&tile_args,node); });
                        }
                    }
                }
            }
            continue;
        }

        if(layer>0) {
            auto previous=states[layer-1].layer_adjoint;
            // Apply the transpose of the forward exchange before reversing
            // the owner-only projection. The skip branch has no ghost rows.
            if(distributed)
                mh1_exchange_(true,HaloRows{state.up_adj.data(),
                    static_cast<std::size_t>(num_feature_nodes),
                    static_cast<std::size_t>(up_width),false,{},{},{}});
            interaction.linear_up.reverse(
                Kokkos::subview(state.up_adj,receivers,Kokkos::ALL),previous,false);
            interaction.skip.reverse(state.skip_adj,previous,false);
        }
    }

    ensure_view(node_forces,node_forces_storage,xyz.size());
    auto forces=node_forces;
    auto flat_grad=Y_grad;
    auto pair_spline_distance_adjoint_values=pair_spline_distance_adjoints;
    if(!generated_device_spline_r_program)
    Kokkos::parallel_for("nonlinear edge forces",edges,KOKKOS_LAMBDA(int edge) {
        const Precision distance=distances(edge);
        const Precision x=distance/rc;
        Precision envelope_derivative=Precision(0);
        if(distance<rc)
            envelope_derivative=(-Precision(0.5)*cp*(cp+Precision(1))*(cp+Precision(2))*Kokkos::pow(x,cp-1)
                +cp*(cp+Precision(1))*(cp+Precision(2))*Kokkos::pow(x,cp)
                -Precision(0.5)*cp*(cp+Precision(1))*(cp+Precision(2))*Kokkos::pow(x,cp+1))/rc;
        Precision transformed=distance,transform_derivative=Precision(1);
        if(agnesi) {
            const int source_z=model_z(indices(neigh_types(edge)));
            const int target_z=model_z(indices(node_types(local_targets(edge))));
            const Precision r0=Precision(0.5)*(radii(source_z)+radii(target_z));
            const Precision ratio=distance/r0;
            const Precision ratio_power=Kokkos::pow(ratio,q-p);
            const Precision denominator=Precision(1)+ratio_power;
            const Precision g=a*Kokkos::pow(ratio,q)/denominator;
            const Precision dgdx=a*(q*Kokkos::pow(ratio,q-Precision(1))*denominator
                -(q-p)*Kokkos::pow(ratio,Precision(2)*q-p-Precision(1)))
                /(denominator*denominator);
            transformed=Precision(1)/(Precision(1)+g);
            transform_derivative=-dgdx/(r0*(Precision(1)+g)*(Precision(1)+g));
        }
        Precision distance_adjoint=pair_spline_execution
            ?pair_spline_distance_adjoint_values(edge)
            :cutoff_adjoint_values(edge)*envelope_derivative;
        if(!pair_spline_execution)for(int k=0;k<nb;++k) {
            const Precision weight=bw(k);
            const Precision base=prefactor*Kokkos::sin(weight*transformed)/transformed;
            const Precision base_derivative=prefactor
                *(weight*Kokkos::cos(weight*transformed)*transformed
                    -Kokkos::sin(weight*transformed))
                /(transformed*transformed)*transform_derivative;
            const Precision derivative=embed_cutoff
                ?base_derivative*local_cutoffs(edge)+base*envelope_derivative
                :base_derivative;
            distance_adjoint+=radial_adjoint_values(edge,k)*derivative;
        }
        for(int component=0;component<3;++component) {
            const std::size_t coordinate=
                static_cast<std::size_t>(3)*edge+component;
            const std::size_t gradient=coordinate*nlm;
            Precision vector_adjoint=distance_adjoint*xyz(coordinate)/distance;
            for(int lm=0;lm<nlm;++lm)
                vector_adjoint+=harmonic_adjoint_values(edge,lm)
                    *flat_grad(gradient+lm);
            forces(coordinate)=-vector_adjoint;
        }
    });

    if(has_zbl) {
        ensure_view(zbl_energies,zbl_energies_storage,num_nodes);
        ensure_view(zbl_forces,zbl_forces_storage,xyz.size());
        ordered_kokkos_deep_copy(zbl_energies,Precision(0));
        ordered_kokkos_deep_copy(zbl_forces,Precision(0));
        if(uses_prepared_execution(streamed_edges)) {
            ++factorized_zbl_evaluator_stream_launches;
            zbl.compute_ZBL(
                factorized_execution_space,num_nodes,node_types,num_neigh,
                neigh_types,atomic_numbers,local_offsets,distances,xyz,
                zbl_energies,zbl_forces);
        } else
            zbl.compute_ZBL(
                num_nodes,node_types,num_neigh,neigh_types,atomic_numbers,
                distances,xyz,zbl_energies,zbl_forces);
        auto zbl_e=zbl_energies;
        auto zbl_f=zbl_forces;
        Kokkos::parallel_for("add zbl energy",num_nodes,KOKKOS_LAMBDA(int node) {
            energies(node)+=energy_scale*zbl_e(node);
        });
        Kokkos::parallel_for("add zbl forces",xyz.size(),KOKKOS_LAMBDA(int index) {
            forces(index)+=energy_scale*zbl_f(index);
        });
    }
    factorized_execution_space.fence(
        "MH-1 Execution energy and force evaluation");
    ++factorized_evaluation_fences;
    factorized_completed_evaluation_graph_generation=
        execution_graph_generation;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reduce_node_forces(
    const int num_nodes,Kokkos::View<const int*> edge_receivers,
    Kokkos::View<const int*> edge_sources)
{
    if(num_nodes<0||edge_receivers.extent(0)!=edge_sources.extent(0))
        throw std::invalid_argument(
            "MH-1 atom-force reduction extents are inconsistent.");
    const std::size_t num_edges=edge_sources.extent(0);
    if(node_forces.extent(0)<3*num_edges)
        throw std::invalid_argument(
            "MH-1 atom-force reduction exceeds the evaluated edge extent.");
    ensure_view(atom_forces,atom_forces_storage,
        3*static_cast<std::size_t>(num_nodes));
    Kokkos::deep_copy(factorized_execution_space,atom_forces,0.0);
    const auto reduced_forces=atom_forces;
    const auto directed_forces=node_forces;
    Kokkos::parallel_for(
        "MaceNonlinearKokkos::reduce_node_forces",
        Kokkos::RangePolicy<decltype(factorized_execution_space),
            Kokkos::IndexType<std::size_t>>(
            factorized_execution_space,0,num_edges),
        KOKKOS_LAMBDA(const std::size_t edge) {
            const int receiver=edge_receivers(edge);
            const int source=edge_sources(edge);
            for(int component=0;component<3;++component) {
                const double force=directed_forces(3*edge+component);
                Kokkos::atomic_add(
                    &reduced_forces(3*source+component),force);
                Kokkos::atomic_add(
                    &reduced_forces(3*receiver+component),-force);
            }
        });
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reduce_prepared_node_forces(
    const std::uint64_t graph_generation)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_completed_evaluation_graph_generation)
        throw std::invalid_argument(
            "MH-1 atom-force reduction requires the current completed graph.");
    const int num_nodes=
        static_cast<int>(execution_prepared_node_types.extent(0));
    // The native bundle walk already merged its directed forces per atom at
    // the end of its reverse composition; publish that reduction instead of
    // re-merging the candidate-indexed copy.
    if(mh1_last_walk_&&mh1_walk_plan_) {
        const auto walk_forces=mh1_walk_node_forces();
        const std::size_t extent=3*static_cast<std::size_t>(num_nodes);
        if(walk_forces.extent(0)<extent)
            throw std::logic_error(
                "the walk's atom forces are sized for a different graph.");
        ensure_view(atom_forces,atom_forces_storage,extent);
        Kokkos::deep_copy(factorized_execution_space,atom_forces,
            Kokkos::subview(walk_forces,
                std::make_pair(std::size_t(0),extent)));
        return;
    }
    reduce_node_forces(num_nodes,
        execution_prepared_targets,execution_prepared_neigh_indices);
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reduce_stress(
    const double volume,Kokkos::View<const double*> xyz)
{
    if(!std::isfinite(volume)||!(volume>0.0)||xyz.extent(0)%3!=0)
        throw std::invalid_argument(
            "MH-1 stress reduction inputs are inconsistent.");
    const std::size_t num_edges=xyz.extent(0)/3;
    if(node_forces.extent(0)<3*num_edges)
        throw std::invalid_argument(
            "MH-1 stress reduction exceeds the evaluated edge extent.");
    ensure_view(stress_tensor,stress_tensor_storage,9);
    const auto reduced_stress=stress_tensor;
    const auto directed_forces=node_forces;
    const double scale=-1.0/volume;
    for(int component=0;component<9;++component) {
        const int force_component=component/3;
        const int vector_component=component%3;
        Kokkos::parallel_reduce(
            "MaceNonlinearKokkos::reduce_stress_component",
            Kokkos::RangePolicy<decltype(factorized_execution_space),
                Kokkos::IndexType<std::size_t>>(
                factorized_execution_space,0,num_edges),
            KOKKOS_LAMBDA(const std::size_t edge,double& value) {
                value+=scale*directed_forces(3*edge+force_component)
                    *xyz(3*edge+vector_component);
            },
            Kokkos::subview(reduced_stress,component));
    }
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reduce_prepared_stress(
    const double volume,const std::uint64_t graph_generation)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_completed_evaluation_graph_generation)
        throw std::invalid_argument(
            "MH-1 stress reduction requires the current completed graph.");
    // The native bundle walk already reduced the compact `radius * unit
    // direction` virial at its unit denominator (`-sum f x`); only the volume
    // scale remains. The whole-module algorithm keeps the materialized
    // prepared-xyz reduction.
    if(mh1_last_walk_&&mh1_walk_plan_) {
        const double* walk_tensor=mh1_walk_stress_tensor();
        if(walk_tensor==nullptr)
            throw std::logic_error("the walk published no stress tensor.");
        ensure_view(stress_tensor,stress_tensor_storage,9);
        const auto host=Kokkos::create_mirror_view(stress_tensor);
        const double scale=1.0/volume;
        for(std::size_t component=0;component<9;++component)
            host(component)=scale*walk_tensor[component];
        Kokkos::deep_copy(stress_tensor,host);
        return;
    }
    const std::size_t num_edges=execution_prepared_neigh_indices.extent(0);
    reduce_stress(volume,Kokkos::subview(
        execution_prepared_xyz,
        std::make_pair(std::size_t(0),3*num_edges)));
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::prepare_factorized_batch(
    const std::uint64_t graph_generation,
    const std::span<const std::int64_t> edge_offsets)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "MH-1 batched stress requires the current prepared graph.");
    const std::size_t num_edges=execution_prepared_neigh_indices.extent(0);
    if(edge_offsets.size()<2||edge_offsets.front()!=0
        ||edge_offsets.back()!=static_cast<std::int64_t>(num_edges))
        throw std::invalid_argument(
            "MH-1 batched stress edge offsets do not cover the prepared graph.");
    for(std::size_t graph=0;graph+1<edge_offsets.size();++graph)
        if(edge_offsets[graph]<0||edge_offsets[graph]>edge_offsets[graph+1])
            throw std::invalid_argument(
                "MH-1 batched stress edge offsets must be monotonic.");

    if(graph_generation==factorized_prepared_batch_graph_generation
        &&std::equal(edge_offsets.begin(),edge_offsets.end(),
            execution_prepared_batch_edge_offsets_host.begin(),
            execution_prepared_batch_edge_offsets_host.end()))
        return;
    execution_prepared_batch_edge_offsets_host.assign(
        edge_offsets.begin(),edge_offsets.end());
    const auto host=Kokkos::View<
        const std::int64_t*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            edge_offsets.data(),edge_offsets.size());
    execution_prepared_batch_edge_offsets=Kokkos::View<std::int64_t*>(
        Kokkos::view_alloc(
            "MH-1 prepared batch edge offsets",Kokkos::WithoutInitializing),
        edge_offsets.size());
    Kokkos::deep_copy(factorized_execution_space,
        execution_prepared_batch_edge_offsets,host);
    factorized_prepared_batch_graph_generation=graph_generation;
}

template<typename Precision>
void MaceBackboneKokkosT<Precision>::reduce_prepared_batched_stress(
    const std::span<const double> volumes,
    const std::uint64_t graph_generation)
{
    if(graph_generation==0
        ||graph_generation!=factorized_prepared_graph_generation
        ||graph_generation!=factorized_prepared_batch_graph_generation
        ||graph_generation!=factorized_completed_evaluation_graph_generation)
        throw std::invalid_argument(
            "MH-1 batched stress requires the current completed batch graph.");
    const std::size_t graph_count=
        execution_prepared_batch_edge_offsets.extent(0)-1;
    if(volumes.size()!=graph_count
        ||!std::all_of(volumes.begin(),volumes.end(),[](const double volume) {
            return std::isfinite(volume)&&volume>0.0;
        }))
        throw std::invalid_argument(
            "MH-1 batched stress volumes are inconsistent.");

    if(execution_prepared_batch_volumes.extent(0)!=graph_count)
        execution_prepared_batch_volumes=Kokkos::View<double*>(
            Kokkos::view_alloc(
                "MH-1 prepared batch volumes",Kokkos::WithoutInitializing),
            graph_count);
    const auto volumes_host=Kokkos::View<
        const double*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            volumes.data(),volumes.size());
    Kokkos::deep_copy(factorized_execution_space,
        execution_prepared_batch_volumes,volumes_host);
    ensure_view(stress_tensor,stress_tensor_storage,9*graph_count);

    const auto reduced_stress=stress_tensor;
    const auto directed_forces=node_forces;
    const auto xyz=execution_prepared_xyz;
    const auto offsets=execution_prepared_batch_edge_offsets;
    const auto device_volumes=execution_prepared_batch_volumes;
    using team_policy=Kokkos::TeamPolicy<decltype(factorized_execution_space)>;
    Kokkos::parallel_for(
        "MaceNonlinearKokkos::reduce_batched_stress",
        team_policy(factorized_execution_space,9*graph_count,Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename team_policy::member_type& team) {
            const std::size_t owner=team.league_rank();
            const std::size_t graph=owner/9;
            const int component=owner%9;
            const int force_component=component/3;
            const int vector_component=component%3;
            const std::int64_t edge_begin=offsets(graph);
            const std::int64_t edge_end=offsets(graph+1);
            double value=0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team,edge_begin,edge_end),
                [&](const std::int64_t edge,double& update) {
                    const std::size_t index=static_cast<std::size_t>(edge);
                    update+=directed_forces(3*index+force_component)
                        *xyz(3*index+vector_component);
                },value);
            Kokkos::single(Kokkos::PerTeam(team),[&]() {
                reduced_stress(owner)=-value/device_volumes(graph);
            });
        });
}

template<typename Precision>
int MaceBackboneKokkosT<Precision>::load_metal_tensor_products()
{
#ifdef SYMMETRIX_ENABLE_METAL
    if constexpr(std::is_same_v<Precision,float>) {
        namespace metal=symmetrix::execution::metal;
        auto views=std::make_shared<metal::MetalViewRegistry>(
            metal::Device::system_default());
        auto module=std::make_shared<metal::MetalTensorProductModule>();
        module->set_host_memory(views->host_memory());
        int loaded=0;
        for(auto& interaction:interactions)
            if(interaction.convolution.has_direct_execution_plan()) {
                interaction.convolution.set_metal_execution(module,views);
                ++loaded;
            }
        if(loaded==0)
            throw std::logic_error(
                "No tensor product of this model has a direct execution plan.");
        metal_tensor_products_=std::move(module);
        metal_tensor_product_views_=std::move(views);
        return loaded;
    }
    throw std::invalid_argument("Metal tensor products require FP32.");
#else
    throw std::logic_error("Symmetrix was built without the Metal layer.");
#endif
}

template<typename Precision>
std::vector<double> MaceBackboneKokkosT<Precision>::metal_tensor_product_statistics() const
{
#ifdef SYMMETRIX_ENABLE_METAL
    if(metal_tensor_products_) {
        const auto& statistics=metal_tensor_products_->statistics();
        return {static_cast<double>(statistics.forward_launches),
            static_cast<double>(statistics.reverse_launches),
            statistics.gpu_seconds,statistics.staging_seconds};
    }
#endif
    return {0.0,0.0,0.0,0.0};
}

#else
#error "SYMMETRIX_MACE_NONLINEAR_KOKKOS_PART must select one implementation partition"
#endif

#if SYMMETRIX_MACE_NONLINEAR_KOKKOS_PART == 1
template void mh1_l0_project_pre_gate<float>(
    const float*, const float*, float*, int, int, int, int);
template void mh1_l0_project_pre_gate<double>(
    const double*, const double*, double*, int, int, int, int);
#endif

template class MaceBackboneKokkosT<float>;
template class MaceBackboneKokkosT<double>;
