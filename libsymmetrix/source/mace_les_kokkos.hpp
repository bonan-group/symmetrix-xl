#pragma once

#include "mace_les_kokkos_state.hpp"

template <typename Precision>
class MACELESKokkos final : public MACEKokkos<Precision> {
public:
    MACELESKokkos(
        std::string filename,
        std::string requested_head = {});
    ~MACELESKokkos() override;

    bool is_mace_les() const { return true; }
    int validate_les_position_count(std::size_t position_count) const;
    void set_les_geometry(
        std::span<const double> positions,
        std::span<const double> cell,
        std::span<const int> pbc);
    void set_les_segmented_geometry(
        std::span<const double> positions,
        std::span<const std::int64_t> atom_offsets,
        std::span<const double> cells,
        std::span<const int> pbcs);
    void configure_les_particle_mesh(
        std::int64_t nx,
        std::int64_t ny,
        std::int64_t nz,
        std::int64_t spline_order);
    void use_explicit_les_periodic();
    void configure_les_particle_mesh_for_testing(
        std::int64_t nx,
        std::int64_t ny,
        std::int64_t nz,
        std::int64_t spline_order);
    void use_explicit_les_periodic_for_testing();
    void fence_les_particle_mesh_owner(const char* label);
    static std::tuple<
        bool, bool, std::string, std::uint32_t, std::uint32_t, std::uint64_t>
    les_particle_mesh_stream_probe_for_testing();

    void initialize_les_readouts();
    void compute_les_charges(int num_nodes);
    void accumulate_les_charge_readout_adjoints(int num_nodes);
    void prepare_les_charge_readouts(int num_nodes);
    void evaluate_les_term(int num_nodes);
    void enqueue_les_energy_copy();
    void publish_les_energy();
    void add_les_explicit_forces(int num_nodes);
    void add_les_explicit_stress(double volume);
    void add_les_segmented_explicit_stress(std::span<const double> volumes);
    std::size_t les_charge_workspace_active_bytes() const;
    std::size_t les_charge_workspace_capacity_bytes() const;
    symmetrix::foundation_pipeline::FoundationPipelineReducedResult
    compute_tile_v4_les_evaluation(
        std::span<const double> positions,
        std::span<const int> node_types,
        std::span<const double> cell,
        std::span<const int> pbc,
        std::int64_t tile_atoms,
        double volume,
        std::size_t memory_budget_bytes = 0);

    MACELESState<Precision> les_;

protected:
    void begin_model_evaluation(int num_nodes) override;
    void prepare_model_readouts(int num_nodes) override;
    void evaluate_model_after_readouts(int num_nodes) override;
    void before_model_evaluation_fence() override;
    void after_model_evaluation_fence() override;
    void finish_model_evaluation(int num_nodes) override;
    void compose_model_forces(int num_nodes) override;
    void compose_model_stress(double volume) override;
    void compose_model_segmented_stress(
        std::span<const double> volumes) override;
    bool supports_foundation_pipeline() const override { return true; }
    void validate_model_capability(
        MACEModelCapability capability) const override;
    void on_model_execution_mode_change(
        ExecutionMode previous,
        ExecutionMode next) override;

private:
    explicit MACELESKokkos(const SelectedMACEModel& selected);
};
